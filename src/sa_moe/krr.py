"""Kernel ridge expert (`krr`): RBF kernel ridge regression on frozen pair features of three
pretrained encoders.

Features per (audio, caption) pair: FineLAP and M2D-CLAP pooled pair features, and PE-A-Frame (small)
pooled + frame-level similarity summaries. Encoders run once in eval mode and the features are cached
per split. The regressor (gamma = 0.5 / median squared distance, alpha = 1) is fitted in closed form
on standardised features and the prepared Train targets. Its file stores the standardised Train
features (kernel ridge predicts from them) and the coefficients: krr.pt when fitted here, krr.safetensors
in the release (`load_model` reads both).

PE-A-Frame needs transformers 5.x (the ALM environment); FineLAP and M2D run in the main environment.
"""
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from .common import atomic_torch_save, content_digest, save_json, sha256
from .data import XACLEDataset
from .models.finelap import pair_features

ENCODERS = ("finelap", "m2d", "pea_small")
MODE = {"finelap": "pooled", "m2d": "pooled", "pea_small": "local"}
ENVIRONMENT = {"finelap": "main", "m2d": "main", "pea_small": "alm"}


def frame_features(frames, text):
    """PE-A pooled pair features plus mean/std/min/max/q10/q50/q90 of the frame-caption similarities."""
    pooled = pair_features(frames.mean(1), text)
    sims = (F.normalize(frames.float(), dim=-1) * F.normalize(text.float(), dim=-1).unsqueeze(1)).sum(-1)
    quantiles = torch.quantile(sims, sims.new_tensor([.1, .5, .9]), dim=1).T
    local = torch.cat((sims.mean(1, keepdim=True), sims.std(1, keepdim=True, unbiased=False),
                       sims.min(1, keepdim=True).values, sims.max(1, keepdim=True).values, quantiles), dim=1)
    return pooled, torch.cat((pooled, local), dim=1)


class PairEncoder:
    def __init__(self, kind, assets, device):
        self.kind, self.device = kind, device
        if kind == "m2d":
            from .models.m2d import load_portable_m2d
            from .assets import require_model
            require_model("m2d", Path(assets["m2d"]["checkpoint"]).parent)
            Config, PortableM2D = load_portable_m2d()
            self.model = PortableM2D(str(assets["m2d"]["checkpoint"]), cfg=Config(), flat_features=True)
            self.model.get_clap_text_encoder()
            self.sample_rate = 16000
        elif kind == "finelap":
            from .models.finelap import load_finelap
            self.model = load_finelap(assets["finelap"])
            self.sample_rate = 16000
        elif kind == "pea_small":
            from transformers import PeAudioFrameLevelModel, PeAudioProcessor
            from .assets import require_model
            folder = str(assets["pea_small"]["local_dir"])
            require_model("pea_small", folder)
            self.model, info = PeAudioFrameLevelModel.from_pretrained(folder, local_files_only=True,
                                                                      output_loading_info=True,
                                                                      attn_implementation="eager")
            if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")):
                raise RuntimeError(f"PE-A-Frame did not load strictly: {info}")
            self.processor = PeAudioProcessor.from_pretrained(folder, local_files_only=True)
            self.sample_rate = self.processor.feature_extractor.sampling_rate
        else:
            raise ValueError(kind)
        self.model.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, row):
        import soundfile as sf
        wav = row["wav"][:row["wav_length"]]
        caption = [row["caption"]]
        if self.kind == "m2d":
            audio = self.model.encode_clap_audio(row["wav"].unsqueeze(0).to(self.device))
            text = self.model.encode_clap_text(caption, truncate=True)
        elif self.kind == "finelap":
            with tempfile.TemporaryDirectory(prefix="xacle-finelap-") as tmp:
                path = Path(tmp) / "prefix.wav"
                sf.write(path, wav.numpy(), self.sample_rate, subtype="FLOAT")
                audio = self.model.get_global_audio_embeds([str(path)])
                text = self.model.get_global_text_embeds(caption)
        else:
            inputs = dict(self.processor.feature_extractor([wav.numpy()], sampling_rate=self.sample_rate,
                                                           return_tensors="pt"))
            inputs.update(self.processor.tokenizer(caption, padding=True, truncation=True, return_tensors="pt"))
            outputs = self.model(**{k: v.to(self.device) for k, v in inputs.items()})
            frames = outputs.audio_embeds[:, :(row["wav_length"] + 1919) // 1920]
            pooled, local = frame_features(frames, outputs.text_audio_embeds)
            return {"pooled": pooled[0].cpu(), "local": local[0].cpu()}
        return {"pooled": pair_features(audio, text)[0].cpu()}


def extract(kind, assets, frame, wav_dir, output, device="cuda", external_root=None, chunk=64):
    """Features of every row of `frame` (wav_file_name, text) -> `output` (.pt). Resumable by chunks."""
    output = Path(output)
    if output.exists():
        return output
    encoder = PairEncoder(kind, assets, torch.device(device))
    ds = XACLEDataset(None, wav_dir, 10, encoder.sample_rate, frame=frame[["wav_file_name", "text"]],
                      external_root=external_root)
    parts = output.with_name(output.stem + "_parts")
    parts.mkdir(parents=True, exist_ok=True)
    request = content_digest({"kind": kind, "names": ds.df.wav_file_name.tolist(), "texts": ds.df.text.tolist()})
    rows = []
    for start in tqdm(range(0, len(ds), chunk), desc=f"{kind} features"):
        part = parts / f"{start:06d}.pt"
        if part.exists():
            saved = torch.load(part, weights_only=True, map_location="cpu")
            if saved["request"] != request:
                raise ValueError("Feature shard belongs to another request")
            values = saved["rows"]
        else:
            values = [encoder(ds[i]) for i in range(start, min(start + chunk, len(ds)))]
            atomic_torch_save({"request": request, "rows": values}, part)
        rows.extend(values)
    cache = {"names": ds.df.wav_file_name.tolist(), "texts": ds.df.text.tolist()}
    for mode in rows[0]:
        values = torch.stack([r[mode] for r in rows]).float()
        if not torch.isfinite(values).all():
            raise ValueError("Non-finite features")
        cache[mode] = values
    atomic_torch_save(cache, output)
    for part in parts.glob("*.pt"):
        part.unlink()
    parts.rmdir()
    return output


def gather(caches, frame):
    """Concatenate the encoders' features for the rows of `frame`; caches: {encoder: [cache files]}."""
    blocks = []
    for encoder in ENCODERS:
        lookup = {}
        for path in caches[encoder]:
            data = torch.load(path, map_location="cpu", weights_only=True)
            for name, text, value in zip(data["names"], data["texts"], data[MODE[encoder]]):
                lookup[name] = (text, value)
        rows = []
        for row in frame.itertuples():
            text, value = lookup[row.wav_file_name]
            if text != row.text:
                raise ValueError(f"Feature caption mismatch: {row.wav_file_name}")
            rows.append(value)
        blocks.append(torch.stack(rows))
    return torch.cat(blocks, 1).numpy()


def fit_krr(x, y, gamma_scale=0.5, alpha=1.0, device="cuda"):
    x = torch.as_tensor(x, dtype=torch.float64, device=device)
    y = torch.as_tensor(y, dtype=torch.float64, device=device)
    mu, sd = x.mean(0), x.std(0).clamp_min(1e-6)
    x = (x - mu) / sd
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[:2000].to(device)
    median = float(torch.cdist(x[order], x[order]).square().median())
    gamma = float(gamma_scale) / median
    offset = y.mean()
    K = torch.exp(-gamma * torch.cdist(x, x).square())
    coef = torch.linalg.solve(K + float(alpha) * torch.eye(len(x), device=device, dtype=x.dtype), y - offset)
    return {"kind": "krr", "mean": mu.cpu(), "std": sd.cpu(), "train": x.cpu(), "coef": coef.cpu(),
            "offset": offset.cpu(), "gamma": gamma, "alpha": alpha, "gamma_scale": gamma_scale}


def krr_predict(model, x, device="cpu"):
    mean, sd, train, coef = (model[k].to(device) for k in ("mean", "std", "train", "coef"))
    x = (torch.as_tensor(x, dtype=train.dtype, device=device) - mean) / sd
    out = [(torch.exp(-model["gamma"] * torch.cdist(b, train).square()) @ coef + model["offset"].to(device)).cpu()
           for b in x.split(256)]
    return torch.cat(out).numpy()


def predict_raw(model, x):
    """Raw 0-10 scale: the regressor works in prepared (standardised) units."""
    stats = model["raw_stats"]
    return krr_predict(model, x) * stats["std"] + stats["mean"]


def load_model(path):
    """A fitted regressor: krr.pt (trained here) or krr.safetensors (released: tensors + JSON metadata)."""
    path = Path(path)
    if path.suffix == ".safetensors":
        import json
        from safetensors import safe_open
        with safe_open(str(path), framework="pt") as f:
            meta = f.metadata()
            model = {k: f.get_tensor(k) for k in f.keys()}
        if json.loads(meta["encoders"]) != list(ENCODERS):
            raise ValueError(f"{path}: features of {meta['encoders']}, expected {list(ENCODERS)}")
        model.update(kind="krr", gamma=float(meta["gamma"]), raw_stats=json.loads(meta["raw_stats"]))
        return model
    return torch.load(path, map_location="cpu", weights_only=True)


def save_model(model, path):
    atomic_torch_save(model, path)
    save_json(Path(path).with_suffix(".json"), {"sha256": sha256(path), "gamma": model["gamma"],
                                                "alpha": model["alpha"], "raw_stats": model["raw_stats"],
                                                "encoders": list(ENCODERS), "rows": int(model["train"].shape[0])})
