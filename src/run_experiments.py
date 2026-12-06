"""Experiment suites.

    python -m src.run_experiments --suite main [--quick] [--only REGEX] [--force]
    python -m src.run_experiments --suite ablation [--group 1,2,3]
    python -m src.run_experiments --suite phase1_extra [--group t5p,cv10,core,full,diag] [--cheapest_first] [--list]

Finished runs (results/<run_id>.json present) are skipped unless --force.
"""
from __future__ import annotations

import argparse
import re
import sys
import time

import torch

from .train import Config, RESULTS_DIR, CKPT_DIR, train_run


def main_suite():
    runs = [Config(f"P_author_w128_s{s}", protocol="P", layout="author", seed=s) for s in range(3)]
    runs += [Config(f"C_correct_w128_s{s}", protocol="C", layout="correct", seed=s) for s in range(5)]
    return runs


TABLE5_C = {  # name: (use_stats, preprocess); CNN+stat+centering = C main run (reused)
    "C_t5_cnn": (False, "none"),
    "C_t5_cnn_center": (False, "center"),
    "C_t5_cnn_norm": (False, "norm"),
    "C_t5_cnn_stat": (True, "none"),
    "C_t5_cnn_stat_norm": (True, "norm"),
}


def ablation_suite(groups=(1, 2, 3, 4, 5)):
    seeds = range(3)
    runs = []
    if 1 in groups:
        runs += [Config(f"P_correct_w128_s{s}", protocol="P", layout="correct", seed=s) for s in seeds]
    if 2 in groups:
        runs += [Config(f"P_author_w50_s{s}", protocol="P", layout="author", window=50, seed=s) for s in seeds]
    if 3 in groups:
        for name, (st, pp) in TABLE5_C.items():
            runs += [Config(f"{name}_s{s}", protocol="C", layout="correct", use_stats=st, preprocess=pp, seed=s)
                     for s in seeds]
    if 4 in groups:
        runs += [Config(f"C_dropout005_s{s}", protocol="C", layout="correct", dropout_p=0.05, seed=s) for s in seeds]
    if 5 in groups:
        runs += [Config(f"C_acc_only_s{s}", protocol="C", layout="correct", channels="acc", seed=s) for s in seeds]
    return runs


TABLE5_P = {name.replace("C_", "P_"): v for name, v in TABLE5_C.items()}   # CNN+stat+center = P_author_w128

KEEP_PROBS = (0.02, 0.1, 0.3, 0.5, 0.8, 1.0)    # 0.05 = P_author_w128_s0
FILTERS = (4, 16, 32, 64, 128, 512)            # 196 = P_author_w128_s0
HIDDEN = (8, 32, 128, 512)                     # 1024
KERNELS = (2, 4, 8, 24, 32)                    # 16


def cv10_folds(n_subjects: int = 30, k: int = 10):
    """Subjects sorted by ID; fold f = subjects at indices f, f+10, f+20 -> {f+1, f+11, f+21}."""
    subj = list(range(1, n_subjects + 1))
    return [subj[f::k] for f in range(k)]


def phase1_extra_suite(groups=("t5p", "cv10", "core", "full", "diag")):
    P = dict(protocol="P", layout="author", window=128)
    runs = []
    if "t5p" in groups:                         # rencana kerja 0: Table 5 under protocol P
        for name, (st, pp) in TABLE5_P.items():
            runs += [Config(f"{name}_s{s}", **P, use_stats=st, preprocess=pp, seed=s) for s in range(3)]
    if "cv10" in groups:                        # 0b: 10-fold subject-wise CV (paper 4.2)
        runs += [Config(f"P_cv10_f{f}", **P, seed=0, test_users=list(t)) for f, t in enumerate(cv10_folds())]
    if "core" in groups:                        # 0d-inti
        runs += [Config(f"P_tiny_s{s}", **P, n_filters=64, n_hidden=32, seed=s) for s in range(3)]
        runs += [Config(f"P_keep{int(round(kp * 100)):03d}_s0", **P, dropout_p=round(1 - kp, 4), seed=0)
                 for kp in KEEP_PROBS]
    if "full" in groups:                        # 0d-penuh
        runs += [Config(f"P_filt{n}_s0", **P, n_filters=n, seed=0) for n in FILTERS]
        runs += [Config(f"P_hid{n}_s0", **P, n_hidden=n, seed=0) for n in HIDDEN]
        runs += [Config(f"P_ker{k}_s0", **P, kernel=k, seed=0) for k in KERNELS]
        runs += [Config("P_arch_conv2_s0", **P, extra_conv=True, seed=0),
                 Config("P_arch_fc2_s0", **P, extra_fc=True, seed=0),
                 Config("P_arch_tanh_s0", **P, activation="tanh", seed=0),
                 Config("P_arch_sigmoid_s0", **P, activation="sigmoid", seed=0)]
    if "diag" in groups:                        # D28: is keep_prob 0.05 what breaks the narrow-FC nets?
        runs += [Config("P_tiny_keep050_s0", **P, n_filters=64, n_hidden=32, dropout_p=0.5, seed=0),
                 Config("P_tiny_keep100_s0", **P, n_filters=64, n_hidden=32, dropout_p=0.0, seed=0),
                 Config("P_hid32_keep050_s0", **P, n_hidden=32, dropout_p=0.5, seed=0),
                 Config("P_hid8_keep050_s0", **P, n_hidden=8, dropout_p=0.5, seed=0)]
    return runs


def est_macs(cfg: Config) -> float:
    """Rough per-sample MACs (forward), used only to run the cheapest configurations first."""
    W, C, Fn, k, H = cfg.window, 6 if cfg.channels == "acc_gyro" else 3, cfg.n_filters, cfg.kernel, cfg.n_hidden
    L = -(-W // 4)
    macs = W * C * Fn * k
    if cfg.extra_conv:
        macs += L * Fn * Fn * k
        L = -(-L // 2)
    flat = L * Fn + 40
    macs += flat * H + H * 6 + (H * H if cfg.extra_fc else 0)
    return macs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["main", "ablation", "phase1_extra"], required=True)
    ap.add_argument("--quick", action="store_true", help="2000 iterations smoke test")
    ap.add_argument("--only", default=None, help="regex filter on run_id")
    ap.add_argument("--group", default=None, help="ablation: 1,2,3,4,5 | phase1_extra: t5p,cv10,core,full,diag")
    ap.add_argument("--cheapest_first", action="store_true", help="sort runs by estimated MACs")
    ap.add_argument("--list", action="store_true", help="print runs (params, MACs) and exit")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)

    if a.device == "cuda":
        if not torch.cuda.is_available():
            print("CUDA not available - abort", flush=True); sys.exit(2)
        print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, flush=True)

    if a.suite == "main":
        runs = main_suite()
    elif a.suite == "ablation":
        runs = ablation_suite(tuple(int(g) for g in (a.group or "1,2,3,4,5").split(",")))
    else:
        runs = phase1_extra_suite(tuple((a.group or "t5p,cv10,core,full,diag").split(",")))
    if a.only:
        runs = [r for r in runs if re.search(a.only, r.run_id)]
    if a.cheapest_first:
        runs = sorted(runs, key=est_macs)        # stable: original order among equal cost
    if a.list:
        from .models import count_params
        from .train import build_model
        for r in runs:
            print(f"{r.run_id:28s} params={count_params(build_model(r, 6 if r.channels == 'acc_gyro' else 3)):>11,d} "
                  f"MACs/sample={est_macs(r)/1e6:8.2f}M")
        return
    res_dir, ck_dir = RESULTS_DIR, CKPT_DIR
    if a.quick:
        res_dir, ck_dir = RESULTS_DIR / "quick", CKPT_DIR / "quick"
        for r in runs:
            r.n_iter = 2000
    print(f"{len(runs)} runs: {[r.run_id for r in runs]}", flush=True)
    t0 = time.time()
    for r in runs:
        if (res_dir / f"{r.run_id}.json").exists() and not a.force:
            print(f"skip {r.run_id} (exists)", flush=True); continue
        train_run(r, device=a.device, log=lambda m: print(m, flush=True), results_dir=res_dir, ckpt_dir=ck_dir)
        print(f"elapsed total {(time.time() - t0)/60:.1f} min", flush=True)
    print("SUITE DONE", flush=True)


if __name__ == "__main__":
    main()
