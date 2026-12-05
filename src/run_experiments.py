"""Experiment suites.

    python -m src.run_experiments --suite main [--quick] [--only REGEX] [--force]
    python -m src.run_experiments --suite ablation [--group 1,2,3]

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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["main", "ablation"], required=True)
    ap.add_argument("--quick", action="store_true", help="2000 iterations smoke test")
    ap.add_argument("--only", default=None, help="regex filter on run_id")
    ap.add_argument("--group", default="1,2,3,4,5", help="ablation groups")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)

    if a.device == "cuda":
        if not torch.cuda.is_available():
            print("CUDA not available - abort", flush=True); sys.exit(2)
        print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, flush=True)

    runs = main_suite() if a.suite == "main" else ablation_suite(tuple(int(g) for g in a.group.split(",")))
    if a.only:
        runs = [r for r in runs if re.search(a.only, r.run_id)]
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
