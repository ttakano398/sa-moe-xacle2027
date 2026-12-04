"""SRCC (the challenge metric) with LCC/KTAU/MSE, per generator, and macro / worst over the generators."""
import numpy as np

from .train import evaluate_all

REFERENCE_MODEL = "audiocaps"


def subset_metrics(df):
    out = evaluate_all(df["pred_score"], df["average_score"])
    if "model_name" in df:
        generators = {name: evaluate_all(g["pred_score"], g["average_score"])["SRCC"]
                      for name, g in df[df["model_name"] != REFERENCE_MODEL].groupby("model_name") if len(g) >= 2}
        if generators:
            worst = min(generators, key=generators.get)
            out.update(macro_SRCC=float(np.mean(list(generators.values()))), worst_SRCC=generators[worst],
                       worst_generator=worst, per_generator_SRCC=generators)
    return out
