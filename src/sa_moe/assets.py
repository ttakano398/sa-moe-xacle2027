"""Checks of the hand-downloaded inputs: pretrained models, portable_m2d.py and released checkpoints."""
from pathlib import Path

from .common import CONFIGS, ROOT, read_json, sha256

OPTIONAL = {"README.md"}


def pins():
    return read_json(CONFIGS / "pretrained.json")


def check_files(folder, files):
    """Problems of one folder against its pinned {relative name: sha256}."""
    folder, problems = Path(folder), []
    for name, digest in files.items():
        path = folder / name
        if not path.is_file():
            if name not in OPTIONAL:
                problems.append(f"missing {path}")
        elif name not in OPTIONAL and sha256(path) != digest:
            problems.append(f"SHA-256 differs: {path}")
    return problems


def require_model(name, folder):
    problems = check_files(folder, pins()["models"][name]["files_sha256"])
    if problems:
        raise FileNotFoundError(f"{name} is not the pinned snapshot:\n  " + "\n  ".join(problems))


def check(ws):
    """Print what is in place; "needed for" says which commands use it."""
    from .workspace import SINGLE, owner, release_files, release_info, systems
    rows = []

    def add(name, needed, problems):
        rows.append((name, needed, [p for p in problems if p]))

    dataset = ws.dataset
    add(rel(dataset), "all", [f"missing {rel(dataset / p)}" for p in
                              ("meta_data/train.csv", "meta_data/validation.csv", "meta_data/test_average.csv",
                               "wav/train", "wav/validation", "wav/test") if not (dataset / p).exists()])
    evaluation = Path(ws.settings["evaluation"]["metadata"])
    add(rel(evaluation.parents[1]), "--set evaluation", [] if evaluation.exists() else ["not found (optional)"])
    for name, spec in pins()["models"].items():
        add(rel(ws.pretrained / spec["folder"]), "all", check_files(ws.pretrained / spec["folder"], spec["files_sha256"]))
    vendor = pins()["portable_m2d"]
    path = ROOT / vendor["path"]
    add(vendor["path"], "all", [f"missing {path}"] if not path.is_file() else
        [] if sha256(path) == vendor["sha256"] else [f"SHA-256 differs: {path}"])
    for system in systems():
        info = release_info()["models"][system]
        folder = ws.release_dir(system)
        users = [s for s in systems() if any(home == system for home, _, _ in release_files(s))]
        users += [m for m, (s, e) in SINGLE.items() if owner(s, e) == system]
        add(rel(folder), "infer " + ", ".join(users),
            [f"missing {rel(folder / n)}" if not (folder / n).is_file() else
             f"SHA-256 differs: {rel(folder / n)}" if d and sha256(folder / n) != d else "" for n, d in info["sha256"].items()])
    pool = Path(ws.settings["external_pool"])
    add(rel(pool), "train distsa-moe / sa-moe-dq / distqwen3",
        [] if (pool / "pairs.csv").exists() else ["not built (docs/external_pool.md)"])
    width = max(len(r[0]) for r in rows)
    for name, needed, problems in rows:
        print(f"{'ok ' if not problems else 'NO '} {name:<{width}}  ({needed})")
        for problem in problems[:3]:
            print(f"      {problem}")
        if len(problems) > 3:
            print(f"      ... {len(problems) - 3} more")
    return 0


def rel(path):
    path = Path(path)
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
