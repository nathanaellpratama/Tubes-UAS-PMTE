"""Tables, statistics and figures for phase 2 (proposed method).

Stage A: CV table of the candidates + 1-SE rule (`cv_table`, `selection`).
Stage B: test-set summary, per-class table, significance vs M0 (McNemar per seed + paired t-test),
efficiency (parameters, FLOPs, latency, throughput).
"""
from __future__ import annotations

import json
import logging
import math

import numpy as np
import pandas as pd
import torch

from .cv import aggregate, one_se, target_error_rates
from .data import CLASS_NAMES, ROOT
from .metrics import classification_metrics, time_fn
from .models import count_params
from .models_proposed import ARCH, N_FEATS, build
from .train_proposed import RESULTS2

logging.getLogger("torch.utils.flop_counter").setLevel(logging.ERROR)   # "triton not found" (no triton kernels used)
RESULTS = ROOT / "results"
FIG_DIR = RESULTS / "figures"

CAND_DESC = {
    "A0": "M0 Ignatov (flatten + 40 features)",
    "A1": "M1 = M0 with [GAP, GMP] instead of flatten",
    "A2": "M2 = M1 + gravity stream + 3 tilt angles",
    "A2b": "M2-lite = M1 + 3 tilt angles + 3 mean-gravity features",
    "A3": "M3 = M2 with multi-scale conv (k 4/16/32) + SE",
    "A3d": "M3 + second MS-SE block with residual",
    "A3h": "M3 with head dropout 0.5",
    "A4": "M3 + augmentation (scale, time-warp, jitter) + label smoothing",
    "A4n": "M3 + augmentation without time-warp + label smoothing",
    "A5": "end-to-end: M3 without hand-crafted features + BiGRU",
}


def load(run_id: str) -> dict:
    return json.loads((RESULTS2 / f"{run_id}.json").read_text())


def available(run_id: str) -> bool:
    return (RESULTS2 / f"{run_id}.json").exists()


# --------------------------------------------------------------------------- latency (cost for 1-SE ties)
def cpu_latency_ms(arch: str, head_dropout: float = 0.95, window: int = 128, n_rep: int = 300) -> float:
    """Median batch-1 CPU latency (model only, FTZ on, randomly initialised weights)."""
    torch.set_flush_denormal(True)
    m = build(arch, window, head_dropout).eval()
    c = 6 if ARCH[arch]["inputs"] == "tg" else 9
    x = torch.randn(1, window, c); f = torch.randn(1, N_FEATS[ARCH[arch]["feats"]])

    def fn():
        with torch.inference_mode():
            return m(x, f)
    t = time_fn(fn, torch.device("cpu"), 30, n_rep)["median_s"] * 1e3
    torch.set_flush_denormal(False)
    return t


# --------------------------------------------------------------------------- stage A
def cv_table(cands: dict, prefix: str = "A_", desc: dict | None = None, latency: bool = True) -> pd.DataFrame:
    rows = []
    for c, kw in cands.items():
        runs = [f"{prefix}{c}_f{k}" for k in range(5)]
        if not all(available(r) for r in runs):
            continue
        agg = aggregate([load(r) for r in runs])
        arch = kw["arch"]
        row = {"candidate": c, "description": (desc or CAND_DESC).get(c, ""), "arch": arch,
               "params": agg["params"], "cv_mean_acc": 100 * agg["mean_acc"], "cv_std_acc": 100 * agg["std_acc"],
               "cv_se_acc": 100 * agg["se_acc"], "pooled_acc": 100 * agg["pooled_acc"],
               "macro_f1": 100 * agg["macro_f1"],
               **{f"err_{k}": 100 * agg[k] for k in ("Sitting->Standing", "Standing->Sitting", "Walking->Downstairs")},
               **{f"f1_{k}": 100 * v for k, v in agg["f1_per_class"].items()},
               **{f"fold{i}": 100 * a for i, a in enumerate(agg["fold_acc"])},
               "ms_per_iter_train": 1e3 * agg["s_per_iter"],
               "mflops": flops(arch, 128, kw.get("head_dropout", 0.95))["flops"] / 1e6,
               "n_iter": load(runs[0])["config"]["n_iter"], "lr": load(runs[0])["config"]["lr"]}
        if latency:
            row["cpu_latency_ms"] = cpu_latency_ms(arch, kw.get("head_dropout", 0.95))
        rows.append(row)
    return pd.DataFrame(rows)


def selection(df: pd.DataFrame) -> dict:
    tab = [{"name": r["candidate"], "mean_acc": r["cv_mean_acc"], "se_acc": r["cv_se_acc"], "params": r["params"],
            "mflops": r["mflops"]} for _, r in df.iterrows()]
    return one_se(tab)


# --------------------------------------------------------------------------- stage B
def m0_result(seed: int) -> dict:
    """Phase-1 M0 run (protocol C, 100k iterations) mapped to the phase-2 result layout."""
    r = json.loads((RESULTS / f"C_correct_w128_s{seed}.json").read_text())
    return {"config": {**r["config"], "arch": "M0"}, "n_params": r["n_params"], "last": r["last"],
            "best_val": r["selected"], "pred_last": r["pred_test_last"], "pred_best_val": r["pred_test_selected"],
            "y_eval": r["y_test"], "s_per_iter": r["s_per_iter"], "train_time_s": r["train_time_s"]}


def stage_b_runs(name: str, seeds=range(5)) -> list[dict]:
    if name == "M0":
        return [m0_result(s) for s in seeds]
    return [load(f"B_{name}_s{s}") for s in seeds if available(f"B_{name}_s{s}")]


def summarize(name: str, runs: list[dict]) -> dict:
    la = np.array([r["last"]["accuracy"] for r in runs]) * 100
    bv = np.array([r["best_val"]["accuracy"] for r in runs]) * 100
    mf = np.array([r["last"]["macro_f1"] for r in runs]) * 100
    y = np.concatenate([r["y_eval"] for r in runs]); p = np.concatenate([r["pred_last"] for r in runs])
    pooled = classification_metrics(y, p)
    return {"model": name, "n_seeds": len(runs), "params": runs[0]["n_params"],
            "test_acc_last_mean": la.mean(), "test_acc_last_std": la.std(ddof=1) if len(la) > 1 else np.nan,
            "test_acc_bestval_mean": bv.mean(), "test_acc_bestval_std": bv.std(ddof=1) if len(bv) > 1 else np.nan,
            "macro_f1_last_mean": mf.mean(), "macro_f1_last_std": mf.std(ddof=1) if len(mf) > 1 else np.nan,
            **{f"err_{k}": 100 * v for k, v in target_error_rates(pooled["confusion_matrix"]).items()},
            "per_seed_last": la.round(2).tolist()}


def per_class(name: str, runs: list[dict]) -> list[dict]:
    rows = []
    for c in CLASS_NAMES:
        f1 = np.array([r["last"]["f1_per_class"][c] for r in runs]) * 100
        rc = np.array([r["last"]["recall_per_class"][c] for r in runs]) * 100
        rows.append({"model": name, "class": c, "recall_mean": rc.mean(), "recall_std": rc.std(ddof=1),
                     "f1_mean": f1.mean(), "f1_std": f1.std(ddof=1)})
    return rows


def mcnemar(y, p_a, p_b) -> dict:
    """McNemar test of two classifiers on the same samples. b = A right & B wrong, c = A wrong & B right.
    Exact binomial test if b + c < 25, otherwise chi-square with continuity correction."""
    from scipy.stats import binomtest, chi2
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    ra, rb = p_a == y, p_b == y
    b, c = int((ra & ~rb).sum()), int((~ra & rb).sum())
    if b + c == 0:
        return {"b": b, "c": c, "method": "none", "p": 1.0}
    if b + c < 25:
        return {"b": b, "c": c, "method": "exact", "p": float(binomtest(b, b + c, 0.5).pvalue)}
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return {"b": b, "c": c, "method": "chi2_cc", "stat": float(stat), "p": float(chi2.sf(stat, 1))}


def significance(ref: list[dict], other: list[dict]) -> dict:
    """Paired by seed (same seed index). Returns McNemar per seed and a paired t-test on accuracies."""
    from scipy.stats import ttest_rel
    per = []
    for a, b in zip(ref, other):
        m = mcnemar(a["y_eval"], a["pred_last"], b["pred_last"])
        m["seed"] = b["config"]["seed"]; m["acc_ref"] = 100 * a["last"]["accuracy"]
        m["acc_other"] = 100 * b["last"]["accuracy"]
        per.append(m)
    xa = np.array([a["last"]["accuracy"] for a in ref[:len(other)]]) * 100
    xb = np.array([b["last"]["accuracy"] for b in other]) * 100
    t = ttest_rel(xb, xa) if len(xb) > 1 else None
    return {"mcnemar": per, "n_seeds_p_lt_005": int(sum(m["p"] < 0.05 for m in per)),
            "mean_diff": float((xb - xa).mean()), "t": float(t.statistic) if t else math.nan,
            "p_t": float(t.pvalue) if t else math.nan}


# --------------------------------------------------------------------------- post-hoc explanatory analyses
POSTHOC_DESC = {"nograv": "final without gravity stream", "nornn": "final without BiGRU ([GAP, GMP] after MaxPool)",
                "f40": "final + 40 statistical features"}


def posthoc_runs(name: str, seeds=range(5)) -> list[dict]:
    """Post-hoc explanatory runs H_{name}_s{seed} (after the test; the final model is unchanged)."""
    return [load(f"H_{name}_s{s}") for s in seeds if available(f"H_{name}_s{s}")]


def per_subject(runs_by_model: dict[str, list[dict]], subjects: list[int]) -> pd.DataFrame:
    """Accuracy per test subject and seed (last iteration). `subjects`: subject id of every test window
    (same order for all models, checked via y). Returns long table model/seed/subject/n/acc/sit_stand_err."""
    subj = np.asarray(subjects); rows = []
    y0 = np.asarray(next(iter(runs_by_model.values()))[0]["y_eval"])
    for name, runs in runs_by_model.items():
        for k, r in enumerate(runs):
            y, p = np.asarray(r["y_eval"]), np.asarray(r["pred_last"])
            assert np.array_equal(y, y0), "test order differs between models"
            for sid in np.unique(subj):
                m = subj == sid; ss = m & np.isin(y, (3, 4))
                rows.append({"model": name, "seed": k, "subject": int(sid), "n": int(m.sum()),
                             "acc": 100 * float((p[m] == y[m]).mean()),
                             "sit_stand_err": 100 * float(((p[ss] != y[ss]) & np.isin(p[ss], (3, 4))).mean())})
    return pd.DataFrame(rows)


def per_subject_test(long: pd.DataFrame, a: str = "M0", b: str = "final") -> tuple[pd.DataFrame, dict]:
    """Per-subject table (mean over seeds) and Wilcoxon signed-rank test (paired by subject, exact)."""
    from scipy.stats import wilcoxon
    g = long.groupby(["model", "subject"]).agg(n=("n", "first"), acc=("acc", "mean"), acc_sd=("acc", "std"),
                                               sit_stand_err=("sit_stand_err", "mean")).reset_index()
    wide = g.pivot(index="subject", columns="model")
    seedwise = long.pivot_table(index=["subject", "seed"], columns="model", values="acc")
    better = (seedwise[b] > seedwise[a]).groupby("subject").sum()
    t = pd.DataFrame({"windows": wide[("n", a)], f"{a} acc": wide[("acc", a)], f"{b} acc": wide[("acc", b)],
                      "Δ (pp)": wide[("acc", b)] - wide[("acc", a)], f"seeds {b} > {a}": better,
                      f"{a} Sit↔Stand err": wide[("sit_stand_err", a)],
                      f"{b} Sit↔Stand err": wide[("sit_stand_err", b)]})
    w = wilcoxon(t[f"{b} acc"], t[f"{a} acc"], method="exact")
    stat = {"n_subjects": len(t), "subjects_improved": int((t["Δ (pp)"] > 0).sum()),
            "median_diff": float(t["Δ (pp)"].median()), "mean_diff": float(t["Δ (pp)"].mean()),
            "wilcoxon_W": float(w.statistic), "wilcoxon_p": float(w.pvalue),
            "label": "post-hoc explanatory"}
    return t, stat


def plot_per_subject(t: pd.DataFrame, long: pd.DataFrame, a: str = "M0", b: str = "final", name: str = "posthoc_per_subject"):
    import matplotlib.pyplot as plt
    order = t.sort_values(f"{a} acc").index.tolist()
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
    xs = np.arange(len(order))
    for off, m, c in ((-0.12, a, "#7f7f7f"), (0.12, b, "#1f77b4")):
        sd = long[long.model == m].groupby("subject")["acc"].std().reindex(order)
        ax[0].errorbar(xs + off, t.loc[order, f"{m} acc"], yerr=sd, fmt="o", color=c, capsize=3, label=m)
    ax[0].set_xticks(xs, [str(s) for s in order]); ax[0].set_xlabel("test subject (sorted by M0 accuracy)")
    ax[0].set_ylabel("accuracy (%), mean ± sd over 5 seeds"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_title("Per-subject test accuracy (post-hoc explanatory)")
    d = t.loc[order, "Δ (pp)"]
    ax[1].bar(xs, d, color=["#2ca02c" if v > 0 else "#d62728" for v in d])
    ax[1].axhline(0, color="k", lw=0.8); ax[1].set_xticks(xs, [str(s) for s in order])
    ax[1].set_xlabel("test subject"); ax[1].set_ylabel(f"Δ accuracy {b} − {a} (pp)"); ax[1].grid(alpha=0.3, axis="y")
    fig.tight_layout(); save_fig(fig, name)
    return fig


# --------------------------------------------------------------------------- efficiency
def flops(arch: str, window: int = 128, head_dropout: float = 0.95) -> dict:
    """FLOPs of one forward pass at batch 1, counted with torch.utils.flop_counter.FlopCounterMode
    (counts matmul/conv/GRU-matmul FLOPs = 2 x MACs; element-wise ops are not counted)."""
    from torch.utils.flop_counter import FlopCounterMode
    m = build(arch, window, head_dropout).eval()
    c = 6 if ARCH[arch]["inputs"] == "tg" else 9
    x = torch.randn(1, window, c); f = torch.randn(1, N_FEATS[ARCH[arch]["feats"]])
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        m(x, f)
    tot = fc.get_total_flops()
    return {"flops": int(tot), "macs": int(tot // 2), "params": count_params(m)}


def save_fig(fig, name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=200, bbox_inches="tight")


def plot_cv(df: pd.DataFrame, sel: dict, title: str, name: str):
    import matplotlib.pyplot as plt
    d = df.sort_values("cv_mean_acc", ascending=False)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    eq = set(sel["equivalent"])
    cols = ["tab:green" if c == sel["choice"] else ("tab:blue" if c in eq else "tab:gray") for c in d.candidate]
    ax[0].bar(d.candidate, d.cv_mean_acc, yerr=d.cv_se_acc, color=cols, capsize=3)
    for i, c in enumerate(d.candidate):
        ax[0].scatter([i] * 5, [d.iloc[i][f"fold{k}"] for k in range(5)], s=8, color="k", zorder=3)
    ax[0].axhline(sel["threshold"], ls="--", color="tab:red", lw=1, label=f"1-SE threshold {sel['threshold']:.2f}")
    lo = min(d[[f"fold{k}" for k in range(5)]].min().min(), d.cv_mean_acc.min()) - 0.5
    ax[0].set_ylim(lo, 100); ax[0].set_ylabel("CV accuracy (%) at last iteration")
    ax[0].set_title(title); ax[0].legend(fontsize=8); ax[0].tick_params(axis="x", rotation=45)
    errs = ["err_Sitting->Standing", "err_Standing->Sitting", "err_Walking->Downstairs"]
    x = np.arange(len(d)); w = 0.27
    for j, e in enumerate(errs):
        ax[1].bar(x + (j - 1) * w, d[e], w, label=e[4:])
    ax[1].set_xticks(x); ax[1].set_xticklabels(d.candidate, rotation=45)
    ax[1].set_ylabel("error rate (%) pooled over folds"); ax[1].set_title("Target confusions"); ax[1].legend(fontsize=8)
    plt.tight_layout(); save_fig(fig, name)
    return fig


def stage_a_outputs():
    """results/cv_candidates.csv, results/phase2/selection_stageA.json, figure cv_candidates.png."""
    from .run_phase2 import CANDIDATES
    df = cv_table(CANDIDATES)
    sel = selection(df)
    df.to_csv(RESULTS / "cv_candidates.csv", index=False, encoding="utf-8-sig")
    (RESULTS2 / "selection_stageA.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    plot_cv(df, sel, "Stage A: 5-fold subject-wise CV (50k it., seed 0)", "cv_candidates")
    return df, sel


def refine_outputs():
    """results/cv_refinement.csv (refined configurations + their stage-A versions),
    results/phase2/selection_refine.json = 1-SE rule over ALL CV-evaluated configurations (stage A + refinement),
    figure cv_refinement.png."""
    from .run_phase2 import CANDIDATES
    spec = json.loads((RESULTS2 / "refine_configs.json").read_text(encoding="utf-8"))
    dfa = pd.read_csv(RESULTS / "cv_candidates.csv", encoding="utf-8-sig")
    dfr = cv_table(spec["candidates"], prefix="R_", desc=spec["descriptions"])
    allc = pd.concat([dfa, dfr], ignore_index=True)
    sel = selection(allc)
    bases = sorted({k.split("_")[0] for k in spec["candidates"]})
    out = pd.concat([dfa[dfa.candidate.isin(bases)], dfr], ignore_index=True)
    out.to_csv(RESULTS / "cv_refinement.csv", index=False, encoding="utf-8-sig")
    allc.to_csv(RESULTS2 / "cv_all_configs.csv", index=False, encoding="utf-8-sig")
    (RESULTS2 / "selection_refine.json").write_text(json.dumps(
        {**sel, "pool": "all CV-evaluated configurations: 10 stage-A candidates + refinement"}, indent=1), encoding="utf-8")
    plot_cv(allc, sel, "Stage A + refinement: 5-fold subject-wise CV", "cv_refinement")
    return allc, sel


if __name__ == "__main__":
    import sys
    if "refine" in sys.argv:
        df, sel = refine_outputs()
        print(df[["candidate", "params", "mflops", "n_iter", "lr", "cv_mean_acc", "cv_std_acc", "cv_se_acc", "macro_f1",
                  "err_Sitting->Standing", "err_Standing->Sitting", "err_Walking->Downstairs"]].round(3).to_string())
        print(json.dumps(sel, indent=1))
    if "stageA" in sys.argv:
        df, sel = stage_a_outputs()
        print(df[["candidate", "params", "cv_mean_acc", "cv_std_acc", "cv_se_acc", "pooled_acc", "macro_f1",
                  "err_Sitting->Standing", "err_Standing->Sitting", "err_Walking->Downstairs",
                  "cpu_latency_ms"]].round(3).to_string())
        print(json.dumps(sel, indent=1))
