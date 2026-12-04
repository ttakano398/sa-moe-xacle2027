"""The three commands: `train` (everything from scratch), `prepare` and `infer` (released checkpoints)."""
from .common import save_json
from .experts import build_folds, train_all, train_expert
from .mixture import GATE_MODES, fit_gate, score_expert, score_set
from .workspace import (SINGLE, SYSTEMS, check_release, checkpoint_ready, owner, release_info, released, resolve,
                        systems, unreleased)


def set_gate_mode(ws, mode):
    """Record how this workspace sets the gate q/T; a workspace keeps one mode (teachers depend on it)."""
    if mode not in GATE_MODES:
        raise ValueError(f"gate mode must be one of {GATE_MODES}")
    current = ws.settings.get("gate_mode")
    if current and current != mode:
        raise ValueError(f"{ws.path} uses --gate {current}; use another --work for --gate {mode}")
    if not current:
        ws.settings["gate_mode"] = mode
        save_json(ws.path / "workspace.json", ws.settings)


def run(ws, model, sets=("test",), gate="search"):
    """Train every expert of every scope, search q/T and fit the gate, then score the requested sets.
    Students first build their teacher (SA-MoE, with all its fold models). distqwen3 trains the full-Train
    Qwen3-Omni student of DistSA-MoE only (its teacher still needs every SA-MoE fold model)."""
    ws.claim("scratch")
    set_gate_mode(ws, gate)
    build_folds(ws)
    if model in SINGLE:
        system, expert = SINGLE[model]
        train_expert(ws, system, expert, "full")
        return [score_expert(ws, system, expert, role, name=model) for role in sets]
    train_all(ws, model)
    fitted = fit_gate(ws, model)
    return [score_set(ws, model, role, fitted) for role in sets]


def prepare_release(ws):
    """Train what `infer` needs besides the released checkpoints: the full-Train M2D-CLAP of SA-MoE (its
    licence forbids sharing it). Every released model uses this one M2D-CLAP, so it is trained once."""
    ws.claim("release")
    needed = {(owner(s, e), e) for s in SYSTEMS for e in unreleased(s)}
    return [train_expert(ws, system, expert, "full") for system, expert in sorted(needed)]


def released_gate(ws, system, without=()):
    """The released gate of `system`, after checking that every expert it uses is in place: released
    checkpoints, plus this workspace's full-Train M2D-CLAP from `prepare` (unless `without`)."""
    from . import gate
    ws.claim("release")
    check_release(ws, system)
    model = gate.load(ws.release_dir(system) / release_info()["models"][system]["gate"])
    if without:
        model = gate.without(model, set(without))
    missing = [e for e in model["columns"] if released(ws, system, e, "full") is None
               and not checkpoint_ready(ws, system, e)]
    if missing:
        raise FileNotFoundError(f"{', '.join(missing)} not trained yet: run `python scripts/prepare.py` "
                                f"(or leave them out with without={missing})")
    return model


def ready_expert(ws, system, expert):
    """Check one expert of `system` for use on its own (released, or M2D-CLAP from `prepare`)."""
    ws.claim("release")
    if expert not in systems()[system]["experts"]:
        raise ValueError(f"{expert} is not an expert of {system}: {systems()[system]['experts']}")
    if released(ws, system, expert, "full") is not None:
        check_release(ws, system, expert)
    elif not checkpoint_ready(ws, system, expert):
        raise FileNotFoundError(f"{expert} is not released: train it with `python scripts/prepare.py`")


def infer(ws, model, sets=("test",), without=(), expert=None):
    """Score the development test set and/or the evaluation set with a released model, or with one of
    its experts alone (`expert`, or a single-expert model id such as distqwen3)."""
    system, expert = resolve(model, expert)
    if expert:
        ready_expert(ws, system, expert)
        name = model if model in SINGLE else None
        return [score_expert(ws, system, expert, role, name=name) for role in sets]
    fitted = released_gate(ws, system, without)
    return [score_set(ws, system, role, fitted) for role in sets]
