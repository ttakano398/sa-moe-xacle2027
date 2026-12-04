"""Score-adaptive gating module of SA-MoE (paper, "Score-adaptive gating module").

For the expert scores s_j of one audio-caption pair:

1. Calibration: s~_j = a_j s_j + b_j, fitted per expert by least squares on the ground truth scores.
2. Preliminary score: s_pre = sum_j p_j s~_j with non-negative weights p_j (NNLS on s~_j - mu, normalised
   to sum 1), where mu is the mean ground truth score of the fitting rows.
3. Gating coefficient: g = sigmoid((s_pre - tau) / T), where the threshold tau is the q-quantile of s_pre
   on the fitting rows. The expert weights are w_j = (1 - g) w_j^low + g w_j^high, with w^low and w^high
   fitted jointly by NNLS, and the output is y = mu + sum_j w_j (s~_j - mu).

The gate is fitted on the out-of-fold (OOF) Train bank: each Train row is scored by the fold model that
never saw it. q and T are selected by `search` (Optuna TPE, seed 0, 100 trials): for each trial the gate
is fitted on three folds and scored by SRCC on the fourth, and the objective is the mean over the four
folds. The best trial is then refitted on the whole bank. Validation and test never enter the fit or the
search. The values selected for the released models are recorded in configs/models/<model>.json.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
from scipy.stats import spearmanr

KIND = "score-adaptive"
SEARCH_SPACE = {"q": (0.05, 0.95), "T": (0.05, 4.0)}  # T on a log scale
SEARCH_TRIALS = 100
SEARCH_SEED = 0


def srcc(pred, target):
    value = float(spearmanr(pred, target).statistic)
    if not np.isfinite(value):
        raise ValueError("Undefined SRCC")
    return value


def calibrate(scores, y):
    """Calibration (a_j, b_j), calibrated scores, mu and the preliminary-score weights p_j."""
    calibration = np.stack([np.polyfit(scores[:, i], y, 1) for i in range(scores.shape[1])])
    calibrated = scores * calibration[:, 0] + calibration[:, 1]
    mu = float(np.mean(y))
    p, _ = nnls(calibrated - mu, y - mu)
    if p.sum() <= 0:
        raise ValueError("No non-negative preliminary-score weights fitted")
    return calibration, calibrated, mu, p / p.sum()


def coefficient(preliminary, tau, T):
    return 1 / (1 + np.exp(-np.clip((preliminary - tau) / T, -80, 80)))


def fit(scores, y, q, T, columns):
    scores, y = np.asarray(scores, dtype=float), np.asarray(y, dtype=float)
    calibration, calibrated, mu, p = calibrate(scores, y)
    preliminary = calibrated @ p
    tau = float(np.quantile(preliminary, q))
    g = coefficient(preliminary, tau, T)
    X = np.c_[(calibrated - mu) * (1 - g[:, None]), (calibrated - mu) * g[:, None]]
    weights, _ = nnls(X, y - mu)
    k = len(p)
    return {"kind": KIND, "columns": list(columns), "calibration": calibration.tolist(), "mu": mu,
            "preliminary_weights": p.tolist(), "q": float(q), "tau": tau, "T": float(T),
            "w_low": weights[:k].tolist(), "w_high": weights[k:].tolist()}


def predict(model, scores, return_weights=False):
    if model.get("kind") != KIND:
        raise ValueError(f"Not a score-adaptive gate: {model.get('kind')}")
    calibration = np.asarray(model["calibration"], dtype=float)
    calibrated = np.asarray(scores, dtype=float) * calibration[:, 0] + calibration[:, 1]
    g = coefficient(calibrated @ np.asarray(model["preliminary_weights"], dtype=float), model["tau"], model["T"])
    W = (1 - g[:, None]) * np.asarray(model["w_low"], dtype=float) + g[:, None] * np.asarray(model["w_high"], dtype=float)
    out = model["mu"] + ((calibrated - model["mu"]) * W).sum(1)
    return (out, W) if return_weights else out


def cross_validate(scores, y, folds, q, T, columns):
    """Mean SRCC over the folds: fit on the other folds, score the held-out one."""
    scores, y, folds = np.asarray(scores, dtype=float), np.asarray(y, dtype=float), np.asarray(folds)
    per_fold = {}
    for fold in sorted(set(folds)):
        held = folds == fold
        model = fit(scores[~held], y[~held], q, T, columns)
        per_fold[str(fold)] = srcc(predict(model, scores[held]), y[held])
    return float(np.mean(list(per_fold.values()))), per_fold


def search(scores, y, folds, columns, folder, trials=SEARCH_TRIALS):
    """Optuna search of (q, T) on the OOF bank; resumable through <folder>/optuna.db.

    TPE (seed 0) asks trials one after another, so an uninterrupted search is deterministic. A trial
    interrupted by a stopped run is marked FAIL on resume and does not count. Returns the trial records
    and the best completed trial (highest objective, then lowest number)."""
    import optuna
    from optuna.trial import TrialState
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(study_name="gate", storage=f"sqlite:///{folder / 'optuna.db'}", direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEARCH_SEED), load_if_exists=True)
    for stale in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        study.tell(stale.number, state=TrialState.FAIL)
    while len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))) < trials:
        trial = study.ask()
        q = trial.suggest_float("q", *SEARCH_SPACE["q"])
        T = trial.suggest_float("T", *SEARCH_SPACE["T"], log=True)
        value, per_fold = cross_validate(scores, y, folds, q, T, columns)
        trial.set_user_attr("folds", per_fold)
        study.tell(trial, value)
    records = [{"number": t.number, "state": t.state.name, "q": t.params.get("q"), "T": t.params.get("T"),
                "objective": t.value, "folds": t.user_attrs.get("folds")} for t in study.get_trials()]
    done = [r for r in records if r["state"] == "COMPLETE"]
    return records, max(done, key=lambda r: (r["objective"], -r["number"]))


def without(model, removed):
    """Gate over the remaining experts, without refitting: drop `removed` and rescale p, w^low and w^high
    so that each set keeps its total weight. An approximation for running the released checkpoints when
    an expert (e.g. M2D-CLAP) has not been trained; its scores differ from the published ones."""
    keep = [i for i, c in enumerate(model["columns"]) if c not in removed]
    if not keep or len(keep) == len(model["columns"]):
        raise ValueError("Name at least one, but not every, gate expert to remove")
    out = dict(model, columns=[model["columns"][i] for i in keep], calibration=[model["calibration"][i] for i in keep],
               approximation=f"without {sorted(removed)}: weights rescaled, not refitted")
    for key in ("preliminary_weights", "w_low", "w_high"):
        values = np.asarray(model[key], dtype=float)
        kept = values[keep]
        out[key] = (kept * values.sum() / kept.sum() if kept.sum() > 0 else kept).tolist()
    return out


def save(model, path):
    Path(path).write_text(json.dumps(model, indent=1) + "\n")


def load(path):
    return json.loads(Path(path).read_text())
