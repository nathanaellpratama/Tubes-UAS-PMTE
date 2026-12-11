"""Subject-wise 5-fold cross-validation on the official UCI HAR train subjects (phase 2, stage A).

Folds: the 21 train subjects sorted by ID; fold k = subjects at sorted positions k, k+5, k+10, ...
For each fold: train = the other 4 folds, evaluation = the held-out fold (features z-scored with the
statistics of the training part). The official test set is never used here.

CV metric of a candidate: mean +- std of the held-out accuracy at the LAST iteration over the 5 folds,
plus macro F1 and three target error rates computed from the pooled predictions of the 5 folds.
1-SE rule: SE = std / sqrt(5) of the best candidate; every candidate whose mean is >= best mean - SE is
"equivalent"; among those the simplest/lightest is chosen.
"""
from __future__ import annotations

import json

import numpy as np

from .data import CLASS_NAMES, ROOT
from .metrics import classification_metrics

N_FOLDS = 5
TRAIN_SUBJECTS = (1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30)
TARGET_ERRORS = {"Sitting->Standing": (3, 4), "Standing->Sitting": (4, 3), "Walking->Downstairs": (0, 2)}


def cv_folds(write: bool = False) -> list[list[int]]:
    subj = sorted(TRAIN_SUBJECTS)
    folds = [subj[k::N_FOLDS] for k in range(N_FOLDS)]
    if write:
        out = ROOT / "results" / "cv_folds.json"
        out.write_text(json.dumps({"rule": "21 official train subjects sorted by ID; fold k = positions k, k+5, k+10, ...",
                                   "folds": {str(k): f for k, f in enumerate(folds)}}, indent=1), encoding="utf-8")
    return folds


def target_error_rates(cm) -> dict:
    cm = np.asarray(cm, dtype=float)
    return {name: float(cm[i, j] / cm[i].sum()) for name, (i, j) in TARGET_ERRORS.items()}


def aggregate(results: list[dict], key: str = "last") -> dict:
    """results: the 5 fold result dicts of one candidate (train_proposed output)."""
    accs = np.array([r[key]["accuracy"] for r in sorted(results, key=lambda r: r["config"]["fold"])])
    y = np.concatenate([r["y_eval"] for r in results])
    p = np.concatenate([r[f"pred_{key}"] for r in results])
    m = classification_metrics(y, p)
    n = len(accs)
    return {"n_folds": n, "fold_acc": accs.tolist(), "mean_acc": float(accs.mean()),
            "std_acc": float(accs.std(ddof=1)) if n > 1 else float("nan"),
            "se_acc": float(accs.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
            "pooled_acc": m["accuracy"], "macro_f1": m["macro_f1"],
            "f1_per_class": m["f1_per_class"], **target_error_rates(m["confusion_matrix"]),
            "confusion_matrix": m["confusion_matrix"],
            "params": results[0]["n_params"], "s_per_iter": float(np.mean([r["s_per_iter"] for r in results]))}


def one_se(table: list[dict]) -> dict:
    """table rows: {name, mean_acc, se_acc, mflops, params}. Returns best, threshold, equivalent set and
    choice = the lightest equivalent candidate: fewest FLOPs per window (rounded to 0.1 MFLOP, so that
    differences of a few input features do not count), then fewest parameters; if the model cost is
    identical (same architecture, different training recipe), the higher CV mean."""
    best = max(table, key=lambda r: r["mean_acc"])
    thr = best["mean_acc"] - best["se_acc"]
    eq = [r for r in table if r["mean_acc"] >= thr]
    choice = min(eq, key=lambda r: (round(r["mflops"], 1), r["params"], -r["mean_acc"]))
    return {"best": best["name"], "best_mean": best["mean_acc"], "se": best["se_acc"], "threshold": thr,
            "equivalent": [r["name"] for r in sorted(eq, key=lambda r: -r["mean_acc"])], "choice": choice["name"]}


__all__ = ["cv_folds", "aggregate", "one_se", "target_error_rates", "CLASS_NAMES"]
