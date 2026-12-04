"""One expert of one scope: train it (fold metadata, SPO targets, the teacher mix for students) and
score a role with it. Each step runs in the expert's Python environment through `Workspace.call`.

Roles: oof (fold model on its purged Train rows, unrounded), external (external pairs, unrounded),
test / evaluation (2 decimals).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .common import read_json, save_json
from .workspace import SCOPES, owner, recipe, released, systems


def build_folds(ws):
    from .folds import build
    if not (ws.path / "folds" / "summary.json").exists():
        build(ws.dataset, ws.path / "folds")


def train_expert(ws, system, expert, scope, limit=None):
    """Prepare the SPO targets (mixed with the teacher for students) and train one expert of one scope."""
    from .data import prepare
    from .mixture import teacher_spec
    system = owner(system, expert)
    if released(ws, system, expert, scope) is not None:
        raise ValueError(f"{expert} ({system}, {scope}) is released; it is not trained in a release workspace")
    run = ws.run_dir(system, expert, scope)
    if (run / "krr.pt").exists() or ((run / "training_summary.json").exists() and not (run / "latest.pt").exists()):
        return run
    if scope != "full":
        build_folds(ws)
    lists, stats = prepare(ws.meta_dir(scope), run / "prepared", recipe(expert).get("screening_threshold", 5),
                           teacher_spec(ws, system, expert, scope, run / "prepared"))
    if expert == "krr":
        ws.call("main", "fit-krr", system, scope)
        return run
    cfg = ws.expert_config(system, expert, stats, lists)
    save_json(run / "resolved_config.json", cfg)
    ws.call(cfg["env"], "train", system, expert, scope, *(["--limit", limit] if limit else []))
    return run


def train_all(ws, system, scopes=SCOPES):
    """Every expert of `system` on every scope (experts reused from another model are trained there)."""
    for expert in systems()[system]["experts"]:
        for scope in scopes:
            train_expert(ws, system, expert, scope)


def fit_krr(ws, system, scope):
    from . import krr as kr
    system = owner(system, "krr")
    run = ws.run_dir(system, "krr", scope)
    train = pd.read_csv(run / "prepared" / "train_standard_average.csv")
    stats = read_json(run / "prepared" / "preprocessing_report.json")["train_standard_stats"]
    splits = ["train", "external"] if train.wav_file_name.str.startswith("ext/").any() else ["train"]
    for split in splits:
        ensure_features(ws, split)
    caches = {e: [ws.feature(e, s) for s in splits] for e in kr.ENCODERS}
    model = kr.fit_krr(kr.gather(caches, train), train.average_score.to_numpy(), **recipe("krr")["krr"])
    model["raw_stats"] = stats
    kr.save_model(model, run / "krr.pt")


def ensure_features(ws, split):
    from .krr import ENCODERS, ENVIRONMENT
    for encoder in ENCODERS:
        if not ws.feature(encoder, split).exists():
            ws.call(ENVIRONMENT[encoder], "features", encoder, split)


def extract_features(ws, encoder, split):
    from .krr import extract
    if split == "train":
        frame, wav, external = pd.read_csv(ws.dataset / "meta_data" / "train_average.csv"), ws.dataset / "wav" / "train", None
    elif split == "external":
        frame, wav, external = external_pairs(ws), None, ws.external_pool()
    else:
        frame, wav, external = ws.query_frame(split), ws.query_wav(split), None
    extract(encoder, ws.assets(), frame, wav, ws.feature(encoder, split), external_root=external)


def external_pairs(ws):
    """The external pairs as the students were trained on them: sorted by file name, under ext/."""
    from .external import training_table
    return training_table(pd.read_csv(ws.external_pool() / "pairs.csv"))


def role_frame(ws, scope, role):
    from .folds import purged_train
    if role == "oof":
        return purged_train(ws.dataset, ws.path / "folds", scope), ws.dataset / "wav" / "train", None
    if role == "external":
        return external_pairs(ws), None, ws.external_pool()
    return ws.query_frame(role), ws.query_wav(role), None


def decimals_of(role):
    return -1 if role in ("oof", "external") else 2


def predict(ws, system, expert, scope, role):
    system = owner(system, expert)
    out = ws.prediction(system, expert, scope, role)
    if not out.exists():
        if released(ws, system, expert, scope) is None:
            train_expert(ws, system, expert, scope)
        env = "main" if expert == "krr" else recipe(expert)["env"]
        ws.call(env, "predict", system, expert, scope, role)
    return out


def write_predictions(path, frame, pred, decimals):
    pred = np.asarray(pred, dtype=float)
    if len(pred) != len(frame) or not np.isfinite(pred).all():
        raise ValueError("Invalid predictions")
    if decimals >= 0:
        pred = np.round(pred, decimals)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pd.DataFrame({"wav_file_name": frame.wav_file_name, "pred_score": pred}).to_csv(tmp, index=False)
    os.replace(tmp, path)


def checkpoint_of(ws, system, expert, scope):
    system = owner(system, expert)
    path = released(ws, system, expert, scope)
    if path is not None:
        return path
    return ws.run_dir(system, expert, scope) / ("krr.pt" if expert == "krr" else "best_model.pt")


def predict_task(ws, system, expert, scope, role):
    """Score one role's rows with a trained (or released) expert."""
    system = owner(system, expert)
    frame, wav, external = role_frame(ws, scope, role)
    out = ws.prediction(system, expert, scope, role)
    path = checkpoint_of(ws, system, expert, scope)
    if expert == "krr":
        from . import krr as kr
        model = kr.load_model(path)
        split = "train" if role == "oof" else role
        ensure_features(ws, split)
        x = kr.gather({e: [ws.feature(e, split)] for e in kr.ENCODERS}, frame)
        return write_predictions(out, frame, kr.predict_raw(model, x), decimals_of(role))
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from .common import choose_device, move_to_device, seed_everything
    from .data import XACLEDataset
    from .models import build_model
    if released(ws, system, expert, scope) is not None:
        # Inference returns the raw score; the Train statistics only set the initial head bias (overwritten
        # by the checkpoint) or the training standardisation, so neutral values replace dataset statistics.
        cfg = ws.expert_config(system, expert, {"mean": 0.0, "std": 1.0})
    else:
        cfg = read_json(ws.run_dir(system, expert, scope) / "resolved_config.json")
    seed_everything(cfg["seed"])
    device = choose_device("cuda")
    ds = XACLEDataset(None, wav, cfg["max_len"], 16000, frame=frame[["wav_file_name", "text"]], external_root=external)
    model = build_model(cfg, device)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(path), device=str(device))
        model.load_release(state) if cfg["architecture"] == "finelap" else model.load_state_dict(state, strict=True)
    else:
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
    model.eval()
    preds = []
    with torch.inference_mode():
        for batch in tqdm(DataLoader(ds, batch_size=1, shuffle=False, collate_fn=ds.collate_fn),
                          desc=f"{expert} {scope} {role}"):
            preds.extend(model(move_to_device(batch, device), inference=True).cpu().tolist())
    write_predictions(out, frame, preds, decimals_of(role))
