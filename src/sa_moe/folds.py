"""Leave-one-pair-out (LOPO) folds A-D over the generator pairs of the development data.

Each caption is rated with one AudioCaps clip and two clips from a fixed generator pair, so a
fold removes a whole pair. Clips are linked by normalised caption and decoded PCM; every
Train/validation clip connected to a held-out generator clip is purged from the fold. The
purged Train clips of the four folds give out-of-fold (OOF) predictions for all 7,500 Train rows,
which train the gating module and the distillation teacher. The written fold files are checked against the
SHA-256 values in configs/folds.json, so every user trains on the same split.
"""
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .common import read_json, save_json, sha256, CONFIGS
from .data import read_metadata

SPLITS = ("train", "validation", "test")
REFERENCE_MODEL = "audiocaps"


def caption_key(text):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(text).lower())).strip()


def pcm_sha256(path):
    import soundfile as sf
    audio, rate = sf.read(path, dtype="int16", always_2d=True)
    digest = hashlib.sha256(f"{rate}:{audio.shape[1]}:".encode())
    digest.update(audio.tobytes())
    return digest.hexdigest()


def load_clips(root, workers=4):
    frames = []
    for split in SPLITS:
        df = read_metadata(root / "meta_data" / f"{split}_average.csv", labeled=True)
        df = df[["wav_file_name", "text", "average_score", "model_ID", "model_name"]].copy()
        df["split"] = split
        frames.append(df)
    clips = pd.concat(frames, ignore_index=True)
    if clips["wav_file_name"].duplicated().any():
        raise ValueError("wav_file_name must be unique across splits")
    paths = [root / "wav" / s / n for s, n in zip(clips["split"], clips["wav_file_name"])]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        clips["pcm_sha256"] = list(pool.map(pcm_sha256, paths))
    clips["caption_key"] = clips["text"].map(caption_key)
    return clips


def connected_components(clips, keys=("caption_key", "pcm_sha256")):
    parent = list(range(len(clips)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for key in keys:
        for members in clips.groupby(key, sort=True).indices.values():
            first = find(members[0])
            for other in members[1:]:
                root = find(other)
                if root != first:
                    parent[root] = first
    roots = [find(i) for i in range(len(clips))]
    out = clips.copy()
    out["component"] = pd.Series(clips["wav_file_name"].to_numpy()).groupby(roots).transform("min").to_numpy()
    return out


def assign_fold(clips, held_out):
    held_out = set(held_out)
    touched = set(clips.loc[clips["model_name"].isin(held_out), "component"])
    in_touched = clips["component"].isin(touched)
    parts = {"train": clips[(clips["split"] == "train") & ~in_touched],
             "selection": clips[(clips["split"] == "validation") & ~in_touched],
             "heldout": clips[clips["split"].isin(("validation", "test")) & clips["model_name"].isin(held_out)],
             "purged_train": clips[(clips["split"] == "train") & in_touched]}
    if set(parts["train"]["component"]) & set(parts["heldout"]["component"]):
        raise AssertionError("Held-out generator leaked into fold training data")
    return parts


def _write_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
    return sha256(path)


def build(dataset_root, output, workers=4, config=None):
    """Write <output>/<fold>/meta_data/*.csv and components.csv; verify against configs/folds.json."""
    config = config or read_json(CONFIGS / "folds.json")
    root, output = Path(dataset_root), Path(output)
    clips = connected_components(load_clips(root, workers))
    output.mkdir(parents=True, exist_ok=True)
    columns = ["wav_file_name", "split", "model_name", "caption_key", "pcm_sha256", "component"]
    components_sha = _write_csv(clips.sort_values("wav_file_name")[columns], output / "components.csv")
    problems = []
    if config.get("components_sha256") and components_sha != config["components_sha256"]:
        problems.append("components.csv")
    for name, members in config["pairs"].items():
        parts = assign_fold(clips, members)
        meta = output / name / "meta_data"
        tables = {}
        for split, part in (("train", "train"), ("validation", "selection")):
            keep = set(parts[part]["wav_file_name"])
            for suffix in ("", "_average"):
                original = pd.read_csv(root / "meta_data" / f"{split}{suffix}.csv")
                tables[f"{split}{suffix}.csv"] = original[original["wav_file_name"].isin(keep)]
        held = []
        for split in ("validation", "test"):
            average = pd.read_csv(root / "meta_data" / f"{split}_average.csv")
            ids = set(parts["heldout"].loc[parts["heldout"]["split"] == split, "wav_file_name"])
            part = average[average["wav_file_name"].isin(ids)].copy()
            part["source_split"] = split
            held.append(part)
        tables["heldout_average.csv"] = pd.concat(held, ignore_index=True)
        for filename, table in tables.items():
            digest = _write_csv(table, meta / filename)
            expected = config.get("expected_sha256", {}).get(name, {}).get(filename)
            if expected and digest != expected:
                problems.append(f"{name}/{filename}")
    if problems:
        raise ValueError("The fold files differ from the registered split (different dataset version?): "
                         + ", ".join(problems))
    save_json(output / "summary.json", {"pairs": config["pairs"], "components_sha256": components_sha})
    return output


def fold_dataset(folds_root, fold, dataset_root):
    """Paths of one fold: metadata from the fold folder, audio from the original dataset."""
    meta = Path(folds_root) / fold / "meta_data"
    return {"meta": meta, "wav": Path(dataset_root) / "wav", "heldout": meta / "heldout_average.csv"}


def purged_train(dataset_root, folds_root, fold):
    """Train rows (labels and generator) removed from fold `fold`: that fold model's OOF rows."""
    original = pd.read_csv(Path(dataset_root) / "meta_data" / "train_average.csv")
    kept = pd.read_csv(Path(folds_root) / fold / "meta_data" / "train_average.csv")
    purged = original[~original["wav_file_name"].isin(set(kept["wav_file_name"]))].reset_index(drop=True)
    if purged.empty or len(purged) + len(kept) != len(original):
        raise ValueError(f"Fold {fold} Train does not partition the original Train")
    return purged
