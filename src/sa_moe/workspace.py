"""Workspace layout (under work/) and the models: SA-MoE, DistSA-MoE, SA-MoE-DQ and DistQwen3.

work/release/ or work/scratch/
  workspace.json                 paths (defaults: README layout), Python per env and the track:
                                 "scratch" (work/scratch, `train`: every expert trained here) or "release"
                                 (work/release, `prepare` / `infer`: released checkpoints + M2D-CLAP
                                 trained here)
  folds/<A-D>/meta_data/         LOPO fold metadata (folds.py)
  features/<encoder>/<split>.pt  kernel-ridge features (split: train / test / evaluation / external)
  <model>/                       sa-moe | distsa-moe | sa-moe-dq
    experts/<expert>/<scope>/    a training run (best_model.pt) or the kernel ridge regressor (krr.pt)
    predictions/<expert>/<scope>/<role>.csv
                                 scope: full or A-D; role: oof (fold models on their purged Train rows, unrounded),
                                 test / evaluation (2 decimals), external (teacher experts only, unrounded)
    bank.csv                     Train OOF bank (one column per expert, plus the fold)
    gate/gate.json, gate/search/ the gating module and its q/T search
    outputs/<set>.csv, outputs/<set>.metrics.json
  sa-moe/teacher/                cross-fitted Train teacher, fold gates and external teachers (per scope)

An expert lives in the folder of the model that trains it (its "owner"): DistSA-MoE reuses SA-MoE's
M2D-CLAP, FineLAP and krr, and SA-MoE-DQ reuses SA-MoE's experts and DistSA-MoE's Qwen3-Omni student
(configs/models/<model>.json, "reuse"). DistQwen3 is DistSA-MoE's Qwen3-Omni student used alone.

Stages write their outputs atomically and are skipped when the outputs exist, so a stopped run continues
where it stopped; neural training also resumes inside a run from latest.pt.
"""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from .common import CONFIGS, CUBLAS_WORKSPACE_CONFIG, ROOT, read_json, save_json, sha256

FOLDS = ("A", "B", "C", "D")
SCOPES = ("full", *FOLDS)
SYSTEMS = ("sa-moe", "distsa-moe", "sa-moe-dq")
SINGLE = {"distqwen3": ("distsa-moe", "qwen3")}  # model id -> (model, expert) used alone
MODELS = (*SYSTEMS, *SINGLE)
EXPERTS = ("aurola", "af3", "qwen3", "m2d", "finelap", "krr")
SETS = ("test", "evaluation")
DATA = ROOT / "data"
WORK = {"release": ROOT / "work" / "release", "scratch": ROOT / "work" / "scratch"}


def systems():
    """{model id: configs/models/<id>.json} in pipeline order (the teacher first)."""
    return {name: read_json(CONFIGS / "models" / f"{name}.json") for name in SYSTEMS}


def owner(system, expert):
    """The model whose folder holds `expert` of `system` (follows "reuse" in configs/models)."""
    seen = []
    while True:
        info = systems()[system]
        if expert not in info["experts"]:
            raise ValueError(f"{expert} is not an expert of {system}: {info['experts']}")
        nxt = info.get("reuse", {}).get(expert)
        if nxt is None:
            return system
        if nxt in seen:
            raise ValueError(f"Circular reuse of {expert}: {seen}")
        seen.append(system)
        system = nxt


def is_student(system, expert):
    """True for an expert that `system` trains itself from its teacher's scores."""
    info = systems()[system]
    return owner(system, expert) == system and expert in info.get("students", [])


def resolve(model, expert=None):
    """Model id (incl. distqwen3) and optional expert -> (model, expert)."""
    if model in SINGLE:
        if expert not in (None, SINGLE[model][1]):
            raise ValueError(f"{model} is a single expert; --expert does not apply")
        return SINGLE[model]
    if model not in SYSTEMS:
        raise ValueError(f"model must be one of {MODELS}")
    return model, expert


def recipe(expert):
    return read_json(CONFIGS / "experts" / f"{expert}.json")


def release_info():
    return read_json(CONFIGS / "release.json")


def default_settings():
    """The directory layout of the README; every path is relative to the repository root."""
    evaluation = DATA / "XACLE2027_evaluation_dataset"
    return {"dataset": str(DATA / "XACLE_Challenge_2027_development_dataset"),
            "evaluation": {"metadata": str(evaluation / "meta_data" / "evaluation.csv"),
                           "wav": str(evaluation / "wav" / "evaluation")},
            "pretrained": str(ROOT / "pretrained"), "checkpoints": str(ROOT / "checkpoints"),
            "external_pool": str(DATA / "external_pool"),
            "python": {"main": None, "alm": None}, "track": None}


class Workspace:
    """Outputs of one track: work/release (`prepare`, `infer`) or work/scratch (`train`).
    workspace.json (written on first use) records the paths, so they can be edited there if needed."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        file = self.path / "workspace.json"
        self.settings = read_json(file) if file.exists() else default_settings()
        self.dataset = Path(self.settings["dataset"])
        self.pretrained = Path(self.settings["pretrained"])

    @staticmethod
    def of(track, work=None):
        ws = Workspace(work or WORK[track])
        ws.claim(track)
        return ws

    def claim(self, track):
        """A workspace either trains every expert ("scratch") or builds on the released checkpoints
        ("release"); the two never share predictions, gates or teachers."""
        current = self.settings.get("track")
        if current and current != track:
            raise ValueError(f"{self.path} is a {current!r} workspace; use another --work for {track!r}")
        if not current:
            self.settings["track"] = track
            self.path.mkdir(parents=True, exist_ok=True)
            save_json(self.path / "workspace.json", self.settings)

    def python(self, env):
        configured = self.settings["python"].get(env)
        if configured:
            return configured
        alm = ROOT / ".venv-alm" / "bin" / "python"
        return str(alm) if env == "alm" and alm.exists() else sys.executable

    def default_sets(self):
        return ["test", "evaluation"] if Path(self.settings["evaluation"]["metadata"]).exists() else ["test"]

    # ------------------------------------------------------------------ paths
    def system_dir(self, system):
        return self.path / system

    def run_dir(self, system, expert, scope):
        return self.system_dir(owner(system, expert)) / "experts" / expert / scope

    def prediction(self, system, expert, scope, role):
        return self.system_dir(owner(system, expert)) / "predictions" / expert / scope / f"{role}.csv"

    def gate_dir(self, system):
        return self.system_dir(system) / "gate"

    def release_dir(self, system):
        return Path(self.settings["checkpoints"]) / release_info()["models"][system]["folder"]

    def meta_dir(self, scope):
        return self.dataset / "meta_data" if scope == "full" else self.path / "folds" / scope / "meta_data"

    def feature(self, encoder, split):
        return self.path / "features" / encoder / f"{split}.pt"

    def teacher_dir(self, teacher="sa-moe"):
        return self.system_dir(teacher) / "teacher"

    def external_pool(self):
        pool = Path(self.settings["external_pool"])
        if not (pool / "pairs.csv").exists():
            raise FileNotFoundError(f"No external pool at {pool}; build it first (docs/external_pool.md)")
        return pool

    def query_frame(self, role):
        if role == "test":
            return pd.read_csv(self.dataset / "meta_data" / "test_average.csv")
        if role == "evaluation":
            if not Path(self.settings["evaluation"]["metadata"]).exists():
                raise FileNotFoundError(f"No evaluation set at {self.settings['evaluation']['metadata']}")
            return pd.read_csv(self.settings["evaluation"]["metadata"])
        if role.startswith("query-"):  # pairs given to the Python API (api.py)
            return pd.read_csv(self.path / "queries" / role / "metadata.csv")
        raise ValueError(role)

    def query_wav(self, role):
        if role.startswith("query-"):
            return self.path / "queries" / role / "wav"
        return Path(self.settings["evaluation"]["wav"]) if role == "evaluation" else self.dataset / "wav" / role

    def assets(self):
        p = self.pretrained
        return {"m2d": {"checkpoint": p / "m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025" / "checkpoint-30.pth"},
                "finelap": {"local_dir": p / "finelap", "roberta_dir": p / "finelap_roberta"},
                "pea_small": {"local_dir": p / "pea_frame_small"}}

    def expert_config(self, system, expert, stats, lists=None):
        system = owner(system, expert)
        cfg = recipe(expert)
        cfg.pop("description", None)
        cfg.update(device="cuda", wav_dir=str(self.dataset / "wav"), train_standard_stats=stats)
        if cfg["architecture"] == "alm":
            cfg["backbone"]["local_dir"] = str(self.pretrained / cfg["backbone"]["local_dir"])
        elif cfg["architecture"] == "finelap":
            cfg["backbone"] = {k: str(v) for k, v in self.assets()["finelap"].items()}
        elif cfg["architecture"] == "m2d":
            cfg["m2d"]["checkpoint"] = str(self.assets()["m2d"]["checkpoint"])
        if is_student(system, expert):
            cfg.update(systems()[system].get("student_overrides", {}).get(expert, {}))
            if systems()[system].get("external"):
                cfg["external_root"] = str(self.external_pool())
        if lists is not None:
            cfg.update(train_list=str(lists["train"]), validation_list=str(lists["validation"]))
        return cfg

    def call(self, env, *args):
        """Run one task in the expert's environment (ALMs need transformers 5.x, M2D/FineLAP 4.57)."""
        command = [self.python(env), "-m", "sa_moe", "task", "--work", str(self.path), *map(str, args)]
        print("+", " ".join(command), flush=True)
        path = os.pathsep.join(p for p in (str(ROOT / "src"), os.environ.get("PYTHONPATH")) if p)
        subprocess.run(command, cwd=ROOT, check=True,
                       env={"CUBLAS_WORKSPACE_CONFIG": CUBLAS_WORKSPACE_CONFIG, **os.environ, "PYTHONPATH": path,
                            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})


def released(ws, system, expert, scope):
    """The released checkpoint of (system, expert, scope) in a release workspace, else None.
    Only full-Train experts are released; the file sits in the folder of the expert's owner."""
    if ws.settings.get("track") != "release" or scope != "full":
        return None
    system = owner(system, expert)
    name = release_info()["models"][system]["experts"].get(expert)
    return None if name is None else ws.release_dir(system) / name


def unreleased(system):
    """Experts of `system` that `prepare` trains (M2D-CLAP)."""
    return [e for e in systems()[system]["experts"]
            if e not in release_info()["models"][owner(system, e)]["experts"]]


def release_files(system, expert=None):
    """[(model, file name, sha256)] that `system` (or one of its experts) reads from checkpoints/."""
    models = release_info()["models"]
    files = []
    if expert is None:
        files.append((system, models[system]["gate"], models[system]["sha256"][models[system]["gate"]]))
    for e in [expert] if expert else systems()[system]["experts"]:
        home = owner(system, e)
        name = models[home]["experts"].get(e)
        if name is not None:
            files.append((home, name, models[home]["sha256"][name]))
    return files


def check_release(ws, system, expert=None):
    """Released files of `system` (expert: only that expert's file)."""
    problems = []
    for home, name, digest in release_files(system, expert):
        path = ws.release_dir(home) / name
        if not path.exists():
            problems.append(f"missing {path}")
        elif digest and sha256(path) != digest:
            problems.append(f"SHA-256 mismatch: {path}")
    if problems:
        raise FileNotFoundError("Released files are not in place (README, 'Downloads'):\n  "
                                + "\n  ".join(problems))


def checkpoint_ready(ws, system, expert):
    run = ws.run_dir(system, expert, "full")
    return (run / "krr.pt").exists() if expert == "krr" else (
        (run / "best_model.pt").exists() and (run / "training_summary.json").exists()
        and read_json(run / "training_summary.json").get("complete"))
