"""The mixture side: the Train OOF bank, the gating module fitted on it (with its q/T search), the scores
of a set, and the distillation teacher (cross-fitted on Train, per scope on the external pairs)."""
import os

import numpy as np
import pandas as pd

from .common import read_json, save_json, sha256
from .experts import build_folds, external_pairs, predict, write_predictions
from .workspace import FOLDS, is_student, owner, released, systems

GATE_MODES = ("search", "published")


def bank(ws, system):
    """Train OOF bank of `system`: each purged Train row of fold X with the scores of the fold-X models of
    its six experts (DistSA-MoE: its students for the ALMs, SA-MoE's fold models for the reused experts)."""
    from .folds import purged_train
    path = ws.system_dir(system) / "bank.csv"
    if path.exists():
        return pd.read_csv(path)
    experts = systems()[system]["experts"]
    build_folds(ws)
    used, parts = set(), []
    for fold in FOLDS:
        merged = purged_train(ws.dataset, ws.path / "folds", fold).sort_values("wav_file_name").reset_index(drop=True)
        for expert in experts:
            pred = pd.read_csv(predict(ws, system, expert, fold, "oof")).set_index("wav_file_name").pred_score
            merged[expert] = merged.wav_file_name.map(pred)
        merged = merged[~merged.wav_file_name.isin(used)].copy()  # a row purged twice belongs to the earlier fold
        used.update(merged.wav_file_name)
        merged["fold"] = fold
        parts.append(merged)
    frame = pd.concat(parts, ignore_index=True)
    if not np.isfinite(frame[experts].to_numpy()).all():
        raise ValueError("Missing OOF scores")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return frame


def gate_mode(ws):
    """How this workspace sets q and T: "search" (default; the paper's procedure) or "published"."""
    mode = ws.settings.get("gate_mode") or "search"
    if mode not in GATE_MODES:
        raise ValueError(f"gate mode must be one of {GATE_MODES}")
    return mode


def gate_settings(ws, system):
    """q and T of `system`'s gate: searched on this workspace's OOF bank (Optuna, gate.search), or the
    published values of configs/models/<model>.json."""
    from . import gate
    info = systems()[system]
    if gate_mode(ws) == "published":
        if not info.get("gate"):
            raise ValueError(f"configs/models/{system}.json has no published gate q/T yet; use --gate search")
        return {"q": info["gate"]["q"], "T": info["gate"]["T"], "source": "published"}
    folder = ws.gate_dir(system) / "search"
    result = folder / "search.json"
    if result.exists():
        return read_json(result)["best"]
    frame = bank(ws, system)
    experts = info["experts"]
    records, best = gate.search(frame[experts].to_numpy(float), frame.average_score.to_numpy(float),
                                frame.fold.to_numpy(), experts, folder, trials=gate.SEARCH_TRIALS)
    pd.DataFrame([{**{k: v for k, v in r.items() if k != "folds"},
                   **{f"fold_{k}": v for k, v in (r["folds"] or {}).items()}} for r in records]).to_csv(
        folder / "trials.csv", index=False)
    choice = {"q": best["q"], "T": best["T"], "source": "search", "trial": best["number"],
              "objective": best["objective"], "folds": best["folds"]}
    save_json(result, {"objective": "mean SRCC over the Train OOF folds A-D (fit on the other three)",
                       "sampler": f"Optuna TPE seed {gate.SEARCH_SEED}, {len([r for r in records if r['state'] == 'COMPLETE'])} trials",
                       "space": gate.SEARCH_SPACE, "bank_sha256": sha256(ws.system_dir(system) / "bank.csv"),
                       "uses_validation": False, "uses_test": False, "best": choice})
    return choice


def fit_gate(ws, system):
    """The gate of `system`, refitted on this workspace's whole OOF bank with the searched (or published) q, T."""
    from . import gate
    path = ws.gate_dir(system) / "gate.json"
    if path.exists():
        return gate.load(path)
    settings = gate_settings(ws, system)
    frame = bank(ws, system)
    experts = systems()[system]["experts"]
    model = gate.fit(frame[experts].to_numpy(float), frame.average_score.to_numpy(float),
                     settings["q"], settings["T"], experts)
    model["settings"] = settings
    path.parent.mkdir(parents=True, exist_ok=True)
    gate.save(model, path)
    save_json(path.with_name("bank.json"), {"bank_sha256": sha256(ws.system_dir(system) / "bank.csv"),
                                            "rows": len(frame)})
    return model


def score_set(ws, system, role, model):
    """Scores of one set: the full-Train experts (released or trained here) combined by the gate."""
    from . import gate
    from .metrics import subset_metrics
    experts = model["columns"]
    frame = ws.query_frame(role).sort_values("wav_file_name").reset_index(drop=True)
    for expert in experts:
        pred = pd.read_csv(predict(ws, system, expert, "full", role)).set_index("wav_file_name").pred_score
        frame[expert] = frame.wav_file_name.map(pred)
    if not np.isfinite(frame[experts].to_numpy()).all():
        raise ValueError(f"Missing {role} predictions")
    out = ws.system_dir(system) / "outputs" / f"{role}.csv"
    write_predictions(out, frame, gate.predict(model, frame[experts].to_numpy(float)), 2)
    if "average_score" in frame:
        pred = pd.read_csv(out).pred_score.to_numpy()
        metrics = {"set": role, "model": subset_metrics(frame.assign(pred_score=pred)),
                   "experts": {e: subset_metrics(frame.assign(pred_score=frame[e])) for e in experts},
                   "gate": model.get("approximation", "as fitted"),
                   "sources": {e: {"of": owner(system, e), "checkpoint": "released" if released(ws, system, e, "full")
                                   else "trained here"} for e in experts}}
        save_json(out.with_suffix(".metrics.json"), metrics)
    return out


def score_expert(ws, system, expert, role, name=None):
    """One full-Train expert alone on one set, 2 decimals: <model>/outputs/<expert>/<set>.csv, or
    <name>/outputs/<set>.csv for a model id that is a single expert (distqwen3)."""
    import shutil
    from .metrics import subset_metrics
    source = predict(ws, system, expert, "full", role)
    folder = ws.system_dir(name) / "outputs" if name else ws.system_dir(system) / "outputs" / expert
    out = folder / f"{role}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, out)
    frame = ws.query_frame(role)
    if "average_score" in frame:
        pred = pd.read_csv(out).set_index("wav_file_name").pred_score
        metrics = {"set": role, "expert": expert, "of": owner(system, expert),
                   "checkpoint": "released" if released(ws, system, expert, "full") else "trained here",
                   "metrics": subset_metrics(frame.assign(pred_score=frame.wav_file_name.map(pred)))}
        save_json(out.with_suffix(".metrics.json"), metrics)
    return out


def build_teacher(ws, teacher="sa-moe"):
    """Cross-fitted Train teacher: for each fold, the teacher's gate (same q, T) refitted without that
    fold's bank rows scores those rows. The per-fold gates also label the external pairs of fold students."""
    from . import gate
    folder = ws.teacher_dir(teacher)
    if (folder / "train_teacher.csv").exists():
        return
    experts = systems()[teacher]["experts"]
    model = fit_gate(ws, teacher)
    frame = bank(ws, teacher)
    scores, target = frame[experts].to_numpy(float), frame.average_score.to_numpy(float)
    out = np.full(len(frame), np.nan)
    folder.mkdir(parents=True, exist_ok=True)
    for fold in FOLDS:
        held = (frame.fold == fold).to_numpy()
        fitted = gate.fit(scores[~held], target[~held], model["q"], model["T"], experts)
        gate.save(fitted, folder / f"gate_{fold}.json")
        out[held] = gate.predict(fitted, scores[held])
    tmp = folder / "train_teacher.csv.tmp"
    frame[["wav_file_name", "text", "fold"]].assign(pseudo_score=out).to_csv(tmp, index=False)
    os.replace(tmp, folder / "train_teacher.csv")


def build_external_teacher(ws, scope, teacher="sa-moe"):
    """External pairs scored by the teacher of `scope`: full = the teacher's gate over its full-Train experts;
    fold X = the fold-X teacher gate over the fold-X experts, so a fold-X student never sees fold X."""
    from . import gate
    path = ws.teacher_dir(teacher) / f"external_teacher_{scope}.csv"
    if path.exists():
        return path
    build_teacher(ws, teacher)
    experts = systems()[teacher]["experts"]
    model = gate.load(ws.gate_dir(teacher) / "gate.json" if scope == "full"
                      else ws.teacher_dir(teacher) / f"gate_{scope}.json")
    pairs = external_pairs(ws)
    scores = []
    for expert in experts:
        pred = pd.read_csv(predict(ws, teacher, expert, scope, "external")).set_index("wav_file_name").pred_score
        scores.append(pairs.wav_file_name.map(pred).to_numpy(float))
    scores = np.stack(scores, 1)
    if not np.isfinite(scores).all():
        raise ValueError(f"Missing external predictions ({scope})")
    tmp = path.with_name(path.name + ".tmp")
    pairs[["wav_file_name", "text"]].assign(pseudo_score=gate.predict(model, scores)).to_csv(tmp, index=False)
    os.replace(tmp, path)
    return path


def teacher_spec(ws, system, expert, scope, out_dir):
    """Distillation targets of one student: the cross-fitted Train teacher on its own Train rows and the
    external teacher of its scope. None for an initial expert."""
    if not is_student(system, expert):
        return None
    info = systems()[system]
    teacher = info["teacher"]
    build_teacher(ws, teacher)
    table = pd.read_csv(ws.teacher_dir(teacher) / "train_teacher.csv")
    own = set(pd.read_csv(ws.meta_dir(scope) / "train.csv").wav_file_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "teacher.csv"
    table[table.wav_file_name.isin(own)][["wav_file_name", "text", "pseudo_score"]].to_csv(path, index=False)
    spec = {"path": str(path), "weight": info["alpha"]}
    if info.get("external"):
        spec["external"] = str(build_external_teacher(ws, scope, teacher))
    return spec
