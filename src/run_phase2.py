"""Phase-2 experiment runner (proposed method).

    python -m src.run_phase2 --suite smoke                       # 2000 iterations per candidate, fold 0
    python -m src.run_phase2 --suite throughput --cands A1 A4    # 1/2/3 parallel training processes
    python -m src.run_phase2 --suite stageA  [--workers N]       # 10 candidates x 5 folds (fold by fold)
    python -m src.run_phase2 --suite refine  [--workers N]       # configurations in results/phase2/refine_configs.json
    python -m src.run_phase2 --suite stageB  [--workers N]       # runs in results/phase2/stageB_runs.json
    python -m src.run_phase2 --suite stageA --list

The runner is resumable: a run whose results/phase2/<run_id>.json exists is skipped. With --workers N,
N worker processes share the ordered run list (a run is claimed atomically with a claim file), so the
training mathematics and seeds of every run are unchanged; the parent process logs the GPU
temperature / SM clock every 10 minutes (logs/phase2_gpu.log).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from .data import ROOT
from .train_proposed import RESULTS2, PConfig

LOG_DIR = ROOT / "logs"
CLAIMS = RESULTS2 / "claims"

# stage A candidates (rencana kerja section 3); head = M0 head unless stated otherwise
CANDIDATES = {
    "A0":  dict(arch="M0"),
    "A1":  dict(arch="M1"),
    "A2":  dict(arch="M2"),
    "A2b": dict(arch="M2lite"),
    "A3":  dict(arch="M3"),
    "A3d": dict(arch="M3res"),
    "A3h": dict(arch="M3", head_dropout=0.5),
    "A4":  dict(arch="M3", augment="full", label_smoothing=0.1),
    "A4n": dict(arch="M3", augment="nowarp", label_smoothing=0.1),
    "A5":  dict(arch="M3e2e"),
}
STAGE_A_ITERS = 50_000


def stage_a():
    return [PConfig(f"A_{c}_f{k}", data="cv", fold=k, seed=0, n_iter=STAGE_A_ITERS, **kw)
            for k in range(5) for c, kw in CANDIDATES.items()]


def _from_json(name: str):
    spec = json.loads((RESULTS2 / name).read_text(encoding="utf-8-sig"))
    return [PConfig(**r) for r in spec["runs"]]


def suite_runs(suite: str):
    if suite == "stageA":
        return stage_a()
    if suite == "refine":
        return _from_json("refine_configs.json")
    if suite == "stageB":
        return _from_json("stageB_runs.json")
    if suite == "posthoc":
        return _from_json("posthoc_runs.json")
    raise ValueError(suite)


POSTHOC = {  # post-hoc explanatory ablations of the frozen final model (do NOT change the final model)
    "nograv": ("M3e2e_nograv", "final without the gravity stream"),
    "nornn": ("M3e2e_nornn", "final without the BiGRU ([GAP, GMP] directly after MaxPool)"),
    "f40": ("M3e2e_f40", "final + the 40 statistical features of M0"),
}


def make_posthoc(final: dict, seeds=range(5)) -> dict:
    """Writes results/phase2/posthoc_runs.json (label: post-hoc explanatory)."""
    fc = {k: final["config"][k] for k in ("arch",) + RECIPE_KEYS}
    runs = []
    for s in seeds:
        for name, (arch, _) in POSTHOC.items():
            runs.append({"run_id": f"H_{name}_s{s}", "data": "C", "seed": s, **{**fc, "arch": arch}})
    for s in range(3):
        runs.append({"run_id": f"H_final_P50causal_s{s}", "data": "P", "window": 50, "seed": s,
                     "gravity": "causal", **fc})
    spec = {"label": "post-hoc explanatory (after the test; the final model is unchanged)",
            "variants": {k: {"arch": a, "description": d} for k, (a, d) in POSTHOC.items()}, "runs": runs}
    (RESULTS2 / "posthoc_runs.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    return spec


CHAIN = {  # ablation chain from M1 to the final architecture (stage B)
    "M1": ["M1"], "M2lite": ["M1", "M2lite"], "M2": ["M1", "M2"], "M3": ["M1", "M2", "M3"],
    "M3res": ["M1", "M2", "M3", "M3res"], "M3e2e": ["M1", "M2", "M3", "M3e2e"],
}
RECIPE_KEYS = ("n_iter", "lr", "head_dropout", "augment", "label_smoothing")


def make_stage_b(final: dict, seeds=range(5)) -> dict:
    """final: {"name", "config": {arch, n_iter, lr, head_dropout, augment, label_smoothing}}.
    Writes results/phase2/stageB_runs.json. Order: final model first, then chain, M0 (same recipe),
    precision control, 1-second windows."""
    fc = {k: final["config"][k] for k in ("arch",) + RECIPE_KEYS}
    recipe = {"n_iter": fc["n_iter"], "lr": fc["lr"]}
    models = [{"name": "final", "kw": fc, "role": "final model"}]
    chain = CHAIN[fc["arch"]]
    plain_final = not (fc["augment"] or fc["label_smoothing"] or fc["head_dropout"] != 0.95)
    for a in chain:
        if a == fc["arch"] and plain_final:
            continue                                  # identical to the final model
        models.append({"name": a, "kw": {"arch": a, **recipe}, "role": "ablation chain"})
    same_as_phase1 = recipe == {"n_iter": 100_000, "lr": 5e-4}
    if not same_as_phase1:
        models.append({"name": "M0r", "kw": {"arch": "M0", **recipe}, "role": "M0 with the final recipe"})
    runs = []
    for s in seeds:
        for m in models:
            runs.append({"run_id": f"B_{m['name']}_s{s}", "data": "C", "seed": s, **m["kw"]})
    runs.append({"run_id": "B_final_tf32off_s0", "data": "C", "seed": 0, "tf32": False, **fc})
    for s in range(3):
        runs.append({"run_id": f"B_final_P50_s{s}", "data": "P", "window": 50, "seed": s, **fc})
    spec = {"final": final, "chain": chain, "models": models, "m0_reused_from_phase1": True,
            "m0_rerun_with_final_recipe": not same_as_phase1, "runs": runs}
    (RESULTS2 / "stageB_runs.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    return spec


def done(run_id: str) -> bool:
    return (RESULTS2 / f"{run_id}.json").exists()


def gpu_status() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,utilization.gpu,memory.used,"
                               "clocks_throttle_reasons.sw_thermal_slowdown,clocks_throttle_reasons.hw_slowdown",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:                       # noqa: BLE001
        return f"nvidia-smi failed: {e}"


def log_line(path: Path, msg: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}\n")


# --------------------------------------------------------------------------- worker / parent
def is_exclusive(cfg: PConfig) -> bool:
    """Runs that are GPU-bound (throughput does not grow with parallel processes, see
    results/phase2/parallel_policy.json) are trained alone; the others share the GPU."""
    p = RESULTS2 / "parallel_policy.json"
    if not p.exists():
        return False
    pol = json.loads(p.read_text(encoding="utf-8-sig"))
    if cfg.augment:                               # augmented runs are CPU-bound (feature recomputation)
        return bool(pol.get("exclusive_augment", False))
    return cfg.arch in pol.get("exclusive_archs", [])


EXCL = "_exclusive.lock"


def _try_create(path: Path, wid: int) -> bool:
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(wid).encode()); os.close(fd)
        return True
    except FileExistsError:
        return False


def worker(suite: str, wid: int):
    import torch
    from .train_proposed import run
    assert torch.cuda.is_available(), "GPU not available"
    CLAIMS.mkdir(parents=True, exist_ok=True)
    excl = CLAIMS / EXCL
    for cfg in suite_runs(suite):
        if done(cfg.run_id):
            continue
        claim = CLAIMS / f"{cfg.run_id}.claim"
        if claim.exists():
            continue
        exclusive = is_exclusive(cfg)
        # wait while another worker holds the GPU exclusively (keeps the fold-by-fold order)
        while excl.exists() and not done(cfg.run_id):
            time.sleep(5)
        if done(cfg.run_id) or claim.exists():
            continue
        if exclusive:
            if not _try_create(excl, wid):
                while excl.exists():
                    time.sleep(5)
                if not _try_create(excl, wid):
                    continue
            if done(cfg.run_id) or not _try_create(claim, wid):
                excl.unlink(missing_ok=True)
                continue
            while [c for c in CLAIMS.glob("*.claim") if c != claim]:   # let running shared runs finish
                time.sleep(5)
        elif not _try_create(claim, wid):
            continue
        for attempt in range(1, 4):
            try:
                run(cfg, log=lambda m: print(m, flush=True))
                break
            except Exception as e:               # noqa: BLE001
                print(f"[{cfg.run_id}] attempt {attempt} FAILED: {e!r}", flush=True)
                torch.cuda.empty_cache()
                if attempt == 3:
                    log_line(LOG_DIR / "phase2_failures.log", f"{cfg.run_id} failed 3x: {e!r}")
        claim.unlink(missing_ok=True)
        if exclusive:
            excl.unlink(missing_ok=True)


def parent(suite: str, n_workers: int):
    CLAIMS.mkdir(parents=True, exist_ok=True)
    for c in list(CLAIMS.glob("*.claim")) + [CLAIMS / EXCL]:   # stale claims of an interrupted session
        c.unlink(missing_ok=True)
    runs = suite_runs(suite)
    todo = [c.run_id for c in runs if not done(c.run_id)]
    gpu_log = LOG_DIR / "phase2_gpu.log"
    log_line(LOG_DIR / "phase2_pipeline.log", f"START {suite}: {len(runs)} runs, {len(todo)} to do, {n_workers} workers")
    procs = []
    for w in range(n_workers):
        lf = open(LOG_DIR / f"phase2_{suite}_w{w}.log", "a", encoding="utf-8")
        procs.append(subprocess.Popen([sys.executable, "-W", "ignore", "-m", "src.run_phase2", "--suite", suite,
                                       "--worker_id", str(w)], cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT))
        time.sleep(20)                            # stagger start-up (data loading, cuDNN autotuning)
    last = 0.0
    while any(p.poll() is None for p in procs):
        if time.time() - last >= 600:
            n_done = sum(done(c.run_id) for c in runs)
            log_line(gpu_log, f"{suite} {n_done}/{len(runs)} done | {gpu_status()}")
            last = time.time()
        time.sleep(15)
    n_done = sum(done(c.run_id) for c in runs)
    log_line(LOG_DIR / "phase2_pipeline.log", f"END {suite}: {n_done}/{len(runs)} done, exit codes "
             f"{[p.returncode for p in procs]}")


# --------------------------------------------------------------------------- smoke test / throughput
def smoke(cands, n_iter: int = 2000):
    from .train_proposed import run
    out = {}
    for c in cands:
        cfg = PConfig(f"smoke_{c}", data="cv", fold=0, seed=0, n_iter=n_iter, **CANDIDATES[c])
        t0 = time.perf_counter()
        r = run(cfg, save=False, log=lambda m: print(m, flush=True))
        wall = time.perf_counter() - t0
        out[c] = {"heldout_acc": r["last"]["accuracy"], "macro_f1": r["last"]["macro_f1"],
                  "ms_per_iter": r["s_per_iter"] * 1e3, "params": r["n_params"], "wall_s": wall,
                  "pass": r["last"]["accuracy"] > 0.90}
        print(c, out[c], flush=True)
    est = {c: v["ms_per_iter"] * STAGE_A_ITERS * 5 / 1e3 / 60 for c, v in out.items()}
    summary = {"n_iter": n_iter, "fold": 0, "candidates": out,
               "estimate_stageA_minutes_sequential": {**{c: round(v, 1) for c, v in est.items()},
                                                      "total": round(sum(est.values()), 1)},
               "gpu": gpu_status()}
    RESULTS2.mkdir(parents=True, exist_ok=True)
    (RESULTS2 / "smoke.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log_line(LOG_DIR / "phase2_pipeline.log", f"SMOKE {json.dumps({c: (round(v['heldout_acc'], 4), round(v['ms_per_iter'], 2)) for c, v in out.items()})}"
             f" | estimated stage A sequential {summary['estimate_stageA_minutes_sequential']['total']} min")
    return summary


def bench_one(cand: str, iters: int):
    from .train_proposed import run
    cfg = PConfig(f"bench_{cand}", data="cv", fold=0, seed=0, n_iter=STAGE_A_ITERS, **CANDIDATES[cand])
    r = run(cfg, save=False, max_iter=iters, log=lambda m: None)
    print("BENCH " + json.dumps(r), flush=True)


def throughput(cands, ks=(1, 2, 3), iters: int = 3000, out_name: str = "throughput.json"):
    res = {"iters_per_process": iters, "measured_after_warmup_iters": 200, "runs": []}
    for c in cands:
        for k in ks:
            procs = [subprocess.Popen([sys.executable, "-W", "ignore", "-m", "src.run_phase2", "--bench", c,
                                       "--iters", str(iters)], cwd=ROOT, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True) for _ in range(k)]
            samples = []
            while any(p.poll() is None for p in procs):
                samples.append(gpu_status()); time.sleep(10)
            outs = [p.communicate()[0] for p in procs]
            ms = []
            mem = []
            for o in outs:
                line = [l for l in o.splitlines() if l.startswith("BENCH ")]
                if not line:
                    ms.append(None); continue
                j = json.loads(line[-1][6:]); ms.append(j["ms_per_iter"]); mem.append(j["max_mem_mb"])
            ok = all(m is not None for m in ms)
            runs_h = sum(3600 / (m * STAGE_A_ITERS / 1e3) for m in ms) if ok else 0.0
            temps = [int(float(s.split(",")[0])) for s in samples if s and s[0].isdigit()]
            clocks = [int(s.split(",")[1].strip().split()[0]) for s in samples if s and s[0].isdigit()]
            mems = [int(s.split(",")[3].strip().split()[0]) for s in samples if s and s[0].isdigit()]
            row = {"cand": c, "k": k, "ok": ok, "ms_per_iter_each": ms, "runs_per_hour_50k": round(runs_h, 2),
                   "max_torch_mem_mb_each": mem, "gpu_mem_used_max_mb": max(mems) if mems else None,
                   "temp_max": max(temps) if temps else None, "sm_clock_min": min(clocks) if clocks else None,
                   "sm_clock_median": sorted(clocks)[len(clocks) // 2] if clocks else None,
                   "throttle_samples": [s for s in samples if ", Active" in s][:3]}
            if not ok:
                row["error_tail"] = [o[-500:] for o in outs]
            res["runs"].append(row)
            print(json.dumps(row), flush=True)
            time.sleep(30)                         # cool down between measurements
    best = {}
    for c in cands:
        rows = [r for r in res["runs"] if r["cand"] == c and r["ok"]]
        best[c] = max(rows, key=lambda r: r["runs_per_hour_50k"])["k"]
    res["best_k"] = best
    (RESULTS2 / out_name).write_text(json.dumps(res, indent=1), encoding="utf-8")
    log_line(LOG_DIR / "phase2_pipeline.log", f"THROUGHPUT best k {best}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--worker_id", type=int, default=None)
    ap.add_argument("--cands", nargs="*", default=None)
    ap.add_argument("--bench", default=None)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--ks", nargs="*", type=int, default=[1, 2, 3])
    ap.add_argument("--out", default="throughput.json")
    a = ap.parse_args()
    if a.bench:
        bench_one(a.bench, a.iters)
    elif a.suite == "smoke":
        smoke(a.cands or list(CANDIDATES))
    elif a.suite == "throughput":
        throughput(a.cands or ["A1", "A4"], ks=tuple(a.ks), iters=a.iters, out_name=a.out)
    elif a.list:
        for c in suite_runs(a.suite):
            print(c.run_id, "done" if done(c.run_id) else "todo", json.dumps(asdict(c)))
    elif a.worker_id is not None:
        worker(a.suite, a.worker_id)
    else:
        parent(a.suite, a.workers)
