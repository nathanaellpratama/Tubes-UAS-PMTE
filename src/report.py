"""Aggregation of run results into tables / figures (used by the notebooks)."""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .data import CLASS_NAMES
from .train import RESULTS_DIR

FIG_DIR = RESULTS_DIR / "figures"

PAPER = {
    "accuracy": 97.63, "f1": 97.62, "acc_w50": 94.35,
    "per_class": {  # (accuracy = recall, F1) from Table 4
        "Walking": (99.40, 99.60), "Upstairs": (100.0, 99.47), "Downstairs": (98.81, 99.04),
        "Sitting": (90.04, 93.61), "Standing": (98.20, 94.71), "Lying": (100.0, 99.82)},
    "table5": {"CNN+stat+centering": 97.63, "CNN+stat": 96.06, "CNN+stat+norm": 95.48,
               "CNN": 95.31, "CNN+centering": 92.35, "CNN+norm": 90.77},
    "throughput_seg_s": 149600,
}


def load_run(run_id: str) -> dict:
    with open(RESULTS_DIR / f"{run_id}.json") as f:
        return json.load(f)


def load_group(prefix: str) -> list[dict]:
    """All seeds of a run family, e.g. prefix 'P_author_w128' -> P_author_w128_s0..."""
    pat = re.compile(re.escape(prefix) + r"_s(\d+)\.json$")   # exact family (C_t5_cnn != C_t5_cnn_stat)
    files = sorted((p for p in glob.glob(str(RESULTS_DIR / f"{prefix}_s*.json")) if pat.search(Path(p).name)),
                   key=lambda p: int(pat.search(Path(p).name).group(1)))
    out = []
    for p in files:
        with open(p) as f:
            out.append(json.load(f))
    return out


def mean_std(vals):
    v = np.asarray(vals, dtype=float) * 100
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def fmt(m, s):
    return f"{m:.2f} ± {s:.2f}"


def summary_row(name: str, runs: list[dict], which: str = "selected") -> dict:
    acc = [r[which]["accuracy"] for r in runs]
    mf1 = [r[which]["macro_f1"] for r in runs]
    wf1 = [r[which]["weighted_f1"] for r in runs]
    row = {"run": name, "selection": (runs[0][which].get("rule", "last_iter") if which == "selected" else "last_iter"),
           "n_seeds": len(runs),
           "acc_mean": mean_std(acc)[0], "acc_std": mean_std(acc)[1],
           "macro_f1_mean": mean_std(mf1)[0], "macro_f1_std": mean_std(mf1)[1],
           "weighted_f1_mean": mean_std(wf1)[0], "weighted_f1_std": mean_std(wf1)[1],
           "acc_per_seed": [round(a * 100, 2) for a in acc],
           "iters": [r[which].get("iter") for r in runs]}
    return row


def median_seed(runs: list[dict], which: str = "selected", key: str | None = None) -> dict:
    """Seed whose selection value is the median (for odd n: the middle one)."""
    if key is None:
        key = "val_acc" if runs[0]["config"]["protocol"] == "C" and which == "selected" else "accuracy"
    vals = [r[which][key] for r in runs]
    order = np.argsort(vals, kind="stable")
    return runs[order[len(order) // 2]]


def per_class_table(run: dict, which: str = "selected", with_paper: bool = True) -> pd.DataFrame:
    m = run[which]
    rows = []
    for c in CLASS_NAMES:
        r = {"class": c, "acc(recall)": 100 * m["recall_per_class"][c], "F1": 100 * m["f1_per_class"][c]}
        if with_paper:
            r["paper acc"], r["paper F1"] = PAPER["per_class"][c]
        rows.append(r)
    return pd.DataFrame(rows).set_index("class").round(2)


def plot_confusion(run: dict, which: str = "selected", title: str = "", fname: str | None = None, ax=None):
    cm = np.array(run[which]["confusion_matrix"]); cmn = np.array(run[which]["confusion_matrix_norm"])
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(5.6, 4.8))
    annot = np.array([[f"{cm[i, j]}\n{100 * cmn[i, j]:.1f}%" for j in range(6)] for i in range(6)])
    sns.heatmap(cmn * 100, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=100, cbar=False,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax, annot_kws={"fontsize": 7})
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=10)
    ax.tick_params(axis="x", rotation=35)
    if own:
        plt.tight_layout()
        if fname:
            save_fig(fname)
    return ax


def save_fig(name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_DIR / f"{name}.png", dpi=200, bbox_inches="tight")


def load_timing(run_id: str) -> dict | None:
    p = RESULTS_DIR / f"timing_{run_id}.json"
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def timing_table(run_ids: dict) -> pd.DataFrame:
    rows = []
    for name, rid in run_ids.items():
        t = load_timing(rid)
        if t is None:
            continue
        r = {"model": name, "params": None}
        for dev, lab in (("cpu_ftz", "CPU"), ("cuda", "GPU"), ("cpu", "CPU no-FTZ")):
            if dev in t:
                r[f"{lab} model-only (ms)"] = 1e3 * t[dev]["latency_model_only"]["median_s"]
                r[f"{lab} end-to-end (ms)"] = 1e3 * t[dev]["latency_end_to_end"]["median_s"]
        r["subnormal weights (%)"] = 100 * t.get("subnormal_weight_fraction", float("nan"))
        try:
            r["params"] = load_run(rid)["n_params"]
        except FileNotFoundError:
            pass
        if "cuda" in t:
            r["GPU throughput (seg/s)"] = t["cuda"]["throughput_full_test_batch"]["segments_per_s"]
        rows.append(r)
    if not rows:
        return pd.DataFrame({"note": ["no timing_*.json yet - run `python -m src.benchmark`"]})
    return pd.DataFrame(rows).set_index("model").round(3)
