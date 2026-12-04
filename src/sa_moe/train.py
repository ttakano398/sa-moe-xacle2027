"""Expert trainer (SPO loss, Adam, cosine schedule, early stopping on prepared validation SRCC).

The checkpoint is selected on the prepared validation list only; test is never read here.
`latest.pt` is written after every epoch, so an interrupted run resumes from the next epoch with the
same optimizer, scheduler and RNG state (`resume=True`).
"""
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import kendalltau, pearsonr, spearmanr
from tqdm import tqdm

from .common import atomic_torch_save, choose_device, move_to_device, save_json, seed_everything


class SPOLoss(nn.Module):
    """Clipped MSE (tau 0) + margin loss on pairwise score differences."""

    def __init__(self, weights=(1.0, 0.5), margin=0.1, tau=0.0):
        super().__init__()
        self.weights, self.margin, self.tau = weights, margin, tau

    def forward(self, pred, target):
        error = pred - target
        mse = (error.square() * (error.abs() > self.tau)).mean()
        pred_diff = pred[:, None] - pred[None, :]
        target_diff = target[:, None] - target[None, :]
        contrastive = torch.clamp((pred_diff - target_diff).abs() - self.margin, min=0).mean() / 2
        return self.weights[0] * mse + self.weights[1] * contrastive


def evaluate_all(pred, gt):
    pred, gt = np.asarray(pred, dtype=float), np.asarray(gt, dtype=float)
    constant = np.ptp(pred) == 0 or np.ptp(gt) == 0
    return {"SRCC": 0.0 if constant else float(spearmanr(pred, gt).statistic),
            "LCC": 0.0 if constant else float(pearsonr(pred, gt).statistic),
            "KTAU": 0.0 if constant else float(kendalltau(pred, gt, variant="b").statistic),
            "MSE": float(np.mean((pred - gt) ** 2)), "N": len(pred)}


def build_optimizer(model, cfg):
    opt = cfg.get("optimizer", {})
    params = [p for p in model.parameters() if p.requires_grad]
    if "head_lr" in opt:
        head = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("score_head.")]
        body = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("score_head.")]
        params = [{"params": head, "group_name": "head", "lr": float(opt["head_lr"])}]
        if body:
            params.insert(0, {"params": body, "group_name": "encoder", "lr": cfg["lr"]})
    return torch.optim.Adam(params, lr=cfg["lr"], weight_decay=float(opt.get("weight_decay", 0.0)),
                            betas=tuple(opt.get("betas", (0.9, 0.999))), eps=float(opt.get("eps", 1e-8)))


def random_state():
    import random
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_random_state(state):
    import random
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def train(cfg, run, resume=False, limit=None):
    """cfg: a resolved expert config (configs/experts/*.json + paths + train_standard_stats)."""
    from torch.utils.data import DataLoader
    from timm.scheduler import CosineLRScheduler
    from .data import XACLEDataset
    from .models import build_model
    run = Path(run)
    if (run / "training_summary.json").exists() and not (run / "latest.pt").exists():
        return run  # finished and pruned
    seed_everything(cfg["seed"])
    device = choose_device(cfg.get("device", "cuda"))
    if limit is None and device.type != "cuda":
        raise RuntimeError("Training requires CUDA; CPU only for an explicit --limit smoke run")
    state = None
    if resume and (run / "latest.pt").exists():
        state = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
        if state["config"] != cfg:
            raise ValueError(f"Configuration changed since {run} started; use a new run directory")
        if state["complete"]:
            return run
    elif (run / "latest.pt").exists():
        raise FileExistsError(f"{run} already holds a run; pass resume")
    run.mkdir(parents=True, exist_ok=True)
    save_json(run / "config.json", cfg)
    loaders = {}
    for split in ("train", "validation"):
        ds = XACLEDataset(cfg[f"{split}_list"], Path(cfg["wav_dir"]) / split, cfg["max_len"], 16000, labeled=True,
                          limit=limit, external_root=cfg.get("external_root"))
        loaders[split] = DataLoader(ds, batch_size=cfg["batch_size"] if split == "train" else 1,
                                    shuffle=split == "train", drop_last=split == "train" and limit is None,
                                    num_workers=0, collate_fn=ds.collate_fn)
    model = build_model(cfg, device)
    optimizer = build_optimizer(model, cfg)
    scheduler = CosineLRScheduler(optimizer, t_initial=cfg["epochs"], lr_min=0.0, warmup_t=cfg.get("lr_peak_epoch", 0),
                                  warmup_lr_init=0.0, warmup_prefix=True, t_in_epochs=True)
    loss_cfg = cfg.get("loss", {})
    loss_fn = SPOLoss(tuple(loss_cfg.get("weights", (1.0, 0.5))), loss_cfg.get("margin", 0.1))
    best, best_epoch, patience, history, start = float("-inf"), -1, 0, [], 0
    if state is not None:
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best, best_epoch, patience = state["best"], state["best_epoch"], state["patience"]
        history, start = state["history"], state["next_epoch"]
        restore_random_state(state["rng"])
        del state
        print(f"Resuming {run} at epoch {start}")

    def checkpoint(next_epoch, complete):
        atomic_torch_save({"config": cfg, "next_epoch": next_epoch, "complete": complete,
                           "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "scheduler": scheduler.state_dict(), "rng": random_state(), "history": history,
                           "best": best, "best_epoch": best_epoch, "patience": patience}, run / "latest.pt")

    if start == 0:
        checkpoint(0, False)
    for epoch in range(start, cfg["epochs"]):
        began = time.monotonic()
        model.train()
        total, count = 0.0, 0
        for batch in tqdm(loaders["train"], desc=f"epoch {epoch} train"):
            batch = move_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch)
            loss = loss_fn(pred, batch["scores"])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(pred)
            count += len(pred)
        model.eval()
        preds, targets = [], []
        with torch.inference_mode():
            for batch in tqdm(loaders["validation"], desc=f"epoch {epoch} validation"):
                batch = move_to_device(batch, device)
                preds.extend(model(batch).cpu().tolist())
                targets.extend(batch["scores"].cpu().tolist())
        metrics = evaluate_all(preds, targets)
        row = {"epoch": epoch, "train_loss": total / count, **metrics, "lr": optimizer.param_groups[0]["lr"],
               "seconds": time.monotonic() - began}
        print(row)
        scheduler.step(epoch + 1)
        improved = metrics["SRCC"] > best
        if improved:
            best, best_epoch, patience = metrics["SRCC"], epoch, 0
        else:
            patience += 1
        history.append(row)
        done = epoch + 1 == cfg["epochs"] or patience >= cfg["early_stop_patience"]
        checkpoint(epoch + 1, done)
        if improved:
            atomic_torch_save(model.state_dict(), run / "best_model.pt")
        with (run / "history.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        save_json(run / "training_summary.json", {"best_epoch": best_epoch, "best_validation_SRCC": best,
                                                  "completed_epochs": epoch + 1, "complete": done,
                                                  "selection": "prepared validation SRCC", "smoke": limit is not None})
        if done:
            break
    return run


def prune(run):
    """latest.pt only serves resumption; drop it once training is complete."""
    latest = Path(run) / "latest.pt"
    if latest.exists() and torch.load(latest, map_location="cpu", weights_only=False)["complete"]:
        latest.unlink()
