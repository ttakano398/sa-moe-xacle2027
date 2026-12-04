"""XACLE metadata, audio loading, SPO target preparation and pseudo-score mixing.

Preparation follows SPO-CLAPScore: listener screening (keep a rating if another listener of the
same clip is within 5 points), per-listener standardisation of Train ratings, global standardisation
of validation ratings with the Train statistics, and averaging per clip. Test is never read here.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .common import save_json, sha256

ALIASES = {"Caption": "text", "REL": "score", "listener id": "listener_id"}
EXTERNAL_PREFIX = "ext/"


def read_metadata(path, *, listener=False, labeled=False):
    df = pd.read_csv(path).rename(columns=ALIASES)
    required = ["wav_file_name", "text"] + (["listener_id", "score"] if listener else
                                            ["average_score"] if labeled else [])
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    if df.empty or df[required].isna().any().any():
        raise ValueError(f"Empty metadata or missing values: {path}")
    for name in df["wav_file_name"]:
        p = Path(name)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(f"Unsafe audio path: {name}")
    if not listener and df["wav_file_name"].duplicated().any():
        raise ValueError(f"Duplicate wav_file_name in {path}")
    if listener or labeled:
        key = "score" if listener else "average_score"
        df[key] = pd.to_numeric(df[key], errors="raise")
        if not np.isfinite(df[key]).all():
            raise ValueError(f"Non-finite scores: {path}")
    if listener:
        if not df["score"].between(0, 10).all():
            raise ValueError(f"Listener scores outside [0, 10]: {path}")
        if df.duplicated(["wav_file_name", "listener_id"]).any():
            raise ValueError(f"Repeated listener/audio ratings: {path}")
    return df


def audio_path(wav_dir, name, external_root=None):
    """`ext/<path>` rows (approved external pairs) live in the external pool, the rest under wav_dir."""
    if name.startswith(EXTERNAL_PREFIX):
        if external_root is None:
            raise ValueError(f"External pair without an external pool: {name}")
        return Path(external_root) / name[len(EXTERNAL_PREFIX):]
    return Path(wav_dir) / name


class XACLEDataset:
    """Mono waveform, resampled if needed, prefix-cropped and zero-padded to `max_sec`."""

    def __init__(self, csv_path, wav_dir, max_sec=10, sr=16000, labeled=False, limit=None, external_root=None,
                 frame=None):
        self.df = frame.reset_index(drop=True) if frame is not None else read_metadata(csv_path, labeled=labeled)
        if limit is not None:
            self.df = self.df.iloc[:limit].copy()
        self.paths = [audio_path(wav_dir, n, external_root) for n in self.df["wav_file_name"]]
        missing = [str(p) for p in self.paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} missing audio files, e.g. {missing[:3]}")
        self.sr, self.max_samples, self.labeled = sr, round(max_sec * sr), labeled

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        import soundfile as sf
        import torch
        import torch.nn.functional as F
        import torchaudio
        row = self.df.iloc[idx]
        audio, rate = sf.read(self.paths[idx], dtype="float32", always_2d=True)
        if len(audio) == 0 or not np.isfinite(audio).all():
            raise ValueError(f"Empty or non-finite audio: {row['wav_file_name']}")
        wav = torch.from_numpy(audio.mean(axis=1))
        if rate != self.sr:
            wav = torchaudio.functional.resample(wav, rate, self.sr)
        wav = wav[:self.max_samples]
        length = wav.numel()
        wav = F.pad(wav, (0, self.max_samples - wav.numel()))
        item = {"wav": wav, "wav_length": length, "caption": row["text"], "wav_file_name": row["wav_file_name"]}
        if self.labeled:
            item["score"] = float(row["average_score"])
        return item

    def collate_fn(self, batch):
        import torch
        out = {"wavs": torch.stack([b["wav"] for b in batch]),
               "wav_lengths": torch.tensor([b["wav_length"] for b in batch]),
               "caption_tokens": [b["caption"] for b in batch],
               "wav_file_names": [b["wav_file_name"] for b in batch]}
        if self.labeled:
            out["scores"] = torch.tensor([b["score"] for b in batch], dtype=torch.float32)
        return out


# ----------------------------------------------------------------------------- SPO preparation

def apply_screening(df, threshold):
    if threshold is None:
        return df.copy()
    keep = []
    for _, group in df.groupby("wav_file_name", sort=False):
        scores = group["score"].to_numpy()
        close = np.abs(scores[:, None] - scores[None, :]) <= threshold
        np.fill_diagonal(close, False)
        keep.extend(group.index[close.any(axis=1)])
    return df.loc[sorted(keep)].copy()


def listener_stats(df):
    stats = df.groupby("listener_id")["score"].agg(["mean", "std"])
    stats["std"] = stats["std"].replace(0, 1).fillna(1)
    return stats, {"mean": float(stats["mean"].mean()), "std": float(np.sqrt(np.mean(stats["std"] ** 2)))}


def standardize(df, stats, global_stats, is_train):
    out = df.copy()
    if is_train:
        mean, std = out["listener_id"].map(stats["mean"]), out["listener_id"].map(stats["std"])
    else:
        mean, std = global_stats["mean"], global_stats["std"]
    out["standard_score"] = (out["score"] - mean) / std
    out["global_mean"] = global_stats["mean"]
    out["global_std"] = global_stats["std"]
    return out


def aggregate_average(df):
    fields = {"text": ("text", "first"), "average_score": ("standard_score", "mean"),
              "global_mean": ("global_mean", "first"), "global_std": ("global_std", "first"),
              "n_ratings": ("score", "size")}
    for key in ("model_ID", "model_name"):
        if key in df:
            fields[key] = (key, "first")
    return df.groupby("wav_file_name", sort=False).agg(**fields).reset_index()


def prepare(meta_dir, out_dir, threshold=5, teacher_mix=None):
    """Write prepared Train/validation lists from <meta_dir>/{train,validation}.csv (listener ratings);
    return their paths and the Train standardisation statistics."""
    meta_dir, out_dir = Path(meta_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report, paths, stats, global_stats = {"screening_threshold": threshold, "splits": {}}, {}, None, None
    for split in ("train", "validation"):
        source = meta_dir / f"{split}.csv"
        original = read_metadata(source, listener=True)
        screened = apply_screening(original, threshold)
        if split == "train":
            stats, global_stats = listener_stats(screened)
        averaged = aggregate_average(standardize(screened, stats, global_stats, split == "train"))
        if split == "train" and teacher_mix:
            averaged, report["teacher_mix"] = mix_teacher(averaged, teacher_mix)
        paths[split] = out_dir / f"{split}_standard_average.csv"
        averaged.to_csv(paths[split], index=False)
        report["splits"][split] = {"source_sha256": sha256(source), "ratings": len(original),
                                   "kept_ratings": len(screened), "clips": len(averaged),
                                   "output_sha256": sha256(paths[split])}
    report["train_standard_stats"] = global_stats
    save_json(out_dir / "preprocessing_report.json", report)
    return paths, global_stats


# ----------------------------------------------------------------------------- distillation targets

def mix_teacher(averaged, spec):
    """target = (1 - w) * human + w * pseudo, the pseudo scores moment-matched to the human Train units.

    spec: {"path": teacher CSV (wav_file_name, text, pseudo_score; raw 0-10 units), "weight": w,
           "external": optional CSV of teacher-only external rows (wav_file_name under ext/)}.
    External rows get the same affine map and weight 1 on the pseudo score.
    """
    weight = float(spec["weight"])
    if not 0 < weight <= 1:
        raise ValueError("teacher weight must be in (0, 1]")
    teacher = pd.read_csv(spec["path"])
    if teacher.wav_file_name.duplicated().any() or not np.isfinite(teacher.pseudo_score).all():
        raise ValueError("Teacher CSV has duplicate IDs or non-finite scores")
    teacher = teacher.set_index("wav_file_name")
    if set(teacher.index) - set(averaged.wav_file_name):
        raise ValueError("Teacher rows absent from the prepared Train list")
    out = averaged.copy()
    rows = out.wav_file_name.isin(teacher.index).to_numpy()
    if rows.sum() < min(1000, len(out)):
        raise ValueError(f"Only {int(rows.sum())} Train rows have a pseudo score")
    names = out.loc[rows, "wav_file_name"]
    if (teacher.loc[names, "text"].to_numpy() != out.loc[rows, "text"].to_numpy()).any():
        raise ValueError("Teacher captions differ from the prepared Train list")
    human = out.loc[rows, "average_score"].to_numpy(float)
    pseudo = teacher.loc[names, "pseudo_score"].to_numpy(float)
    matched = (pseudo - pseudo.mean()) / pseudo.std() * human.std() + human.mean()
    out["human_average_score"] = out["average_score"]
    out["pseudo_teacher"] = np.nan
    out.loc[rows, "pseudo_teacher"] = matched
    out.loc[rows, "average_score"] = (1 - weight) * human + weight * matched
    report = {"teacher_sha256": sha256(spec["path"]), "weight": weight, "rows_mixed": int(rows.sum()),
              "rows_total": len(out)}
    if spec.get("external"):
        frame = pd.read_csv(spec["external"])
        if not frame.wav_file_name.str.startswith(EXTERNAL_PREFIX).all():
            raise ValueError("External rows must be named ext/...")
        if frame.wav_file_name.duplicated().any() or set(frame.wav_file_name) & set(out.wav_file_name):
            raise ValueError("External rows are duplicated or collide with Train IDs")
        value = (frame.pseudo_score.to_numpy(float) - pseudo.mean()) / pseudo.std() * human.std() + human.mean()
        extra = pd.DataFrame({"wav_file_name": frame.wav_file_name, "text": frame.text, "average_score": value,
                              "global_mean": out["global_mean"].iloc[0], "global_std": out["global_std"].iloc[0],
                              "n_ratings": 0, "model_ID": -1, "model_name": "external",
                              "human_average_score": np.nan, "pseudo_teacher": value})
        out = pd.concat([out, extra[[c for c in out.columns if c in extra]]], ignore_index=True)
        report["external"] = {"sha256": sha256(spec["external"]), "rows": len(extra)}
    return out, report
