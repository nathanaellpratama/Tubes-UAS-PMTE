"""Inference-time benchmark (run when the GPU is otherwise idle).

    python -m src.benchmark --runs P_author_w128_s0 C_correct_w128_s0

For each trained run (checkpoint) it measures, after 50 warm-up calls, the median of 1000 calls:
  * batch=1 latency on CPU and GPU: (a) model only, (b) end-to-end
    (raw window -> centering + 40 statistical features + z-score -> model -> argmax);
  * GPU throughput on the whole test set in one batch (segments / second, model only).
Writes results/timing_<run_id>.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from .data import load_C, load_P
from .features import stat_features
from .metrics import hardware_info, time_fn
from .train import CKPT_DIR, RESULTS_DIR, Config, build_model, prepare_data, preprocess_signal


def _raw_test_and_feat_stats(cfg: Config):
    """Raw (un-preprocessed) test windows and the z-score stats used for the features."""
    if cfg.protocol == "P":
        d = load_P(cfg.window, round_signal=cfg.round_signal)
        raw, fte = d["test"]["X"], d["test"]["feats"]
        ref = fte                                   # author: test features use test statistics
    else:
        d = load_C()
        raw, ref = d["test"]["X"], d["train"]["feats"]
    sd = ref.std(0); sd = np.where(sd == 0, 1.0, sd)
    ch = 6 if cfg.channels == "acc_gyro" else 3
    return raw[:, :, :ch].astype(np.float64), ref.mean(0), sd


def benchmark_run(run_id: str, n_warmup: int = 50, n_rep: int = 1000) -> dict:
    ck = torch.load(CKPT_DIR / f"{run_id}.pt", map_location="cpu")
    cfg = Config(**ck["config"])
    data = prepare_data(cfg)
    Xte, Fte, _ = data["test"]
    raw, mu, sd = _raw_test_and_feat_stats(cfg)
    sd_w = [v for v in ck["best"].values()]
    n_sub = sum(int(((v.abs() > 0) & (v.abs() < torch.finfo(torch.float32).tiny)).sum()) for v in sd_w)
    out = {"run_id": run_id, "hardware": hardware_info(), "n_test": int(len(Xte)),
           "n_warmup": n_warmup, "n_rep": n_rep,
           "subnormal_weight_fraction": n_sub / sum(v.numel() for v in sd_w)}
    # "cpu": default float handling; "cpu_ftz": subnormal numbers flushed to zero. Many FC1 weights
    # decay (L2 + 95 % dropout) into the subnormal range, which is very slow on x86 CPUs.
    for dev_name in (["cpu", "cpu_ftz", "cuda"] if torch.cuda.is_available() else ["cpu", "cpu_ftz"]):
        torch.set_flush_denormal(dev_name == "cpu_ftz")
        dev = torch.device("cpu" if dev_name.startswith("cpu") else dev_name)
        model = build_model(cfg, Xte.shape[2]); model.load_state_dict(ck["best"]); model.to(dev).eval()
        x1 = torch.from_numpy(Xte[:1]).to(dev); f1 = torch.from_numpy(Fte[:1]).to(dev)
        w = raw[0]

        def model_only():
            with torch.inference_mode():
                return model(x1, f1).argmax(1)

        def end_to_end():
            f = (stat_features(w[:, :3]) - mu) / sd
            x = preprocess_signal(w[None], cfg.preprocess)
            xt = torch.from_numpy(x.astype(np.float32)).to(dev)
            ft = torch.from_numpy(f[None].astype(np.float32)).to(dev)
            with torch.inference_mode():
                return int(model(xt, ft).argmax(1).item())

        r = {"latency_model_only": time_fn(model_only, dev, n_warmup, n_rep),
             "latency_end_to_end": time_fn(end_to_end, dev, n_warmup, n_rep)}
        if dev_name == "cuda":
            XA = torch.from_numpy(Xte).to(dev); FA = torch.from_numpy(Fte).to(dev)

            def full_batch():
                with torch.inference_mode():
                    return model(XA, FA).argmax(1)

            t = time_fn(full_batch, dev, n_warmup, min(n_rep, 300))
            r["throughput_full_test_batch"] = {**t, "batch": int(len(Xte)),
                                               "segments_per_s": float(len(Xte) / t["median_s"])}
        out[dev_name] = r
        torch.set_flush_denormal(False)
        print(f"[{run_id}] {dev_name}: model-only {r['latency_model_only']['median_s']*1e3:.3f} ms, "
              f"e2e {r['latency_end_to_end']['median_s']*1e3:.3f} ms"
              + (f", throughput {r['throughput_full_test_batch']['segments_per_s']:.0f} seg/s"
                 if dev_name == "cuda" else ""), flush=True)
    with open(RESULTS_DIR / f"timing_{run_id}.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--n_rep", type=int, default=1000)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    for rid in a.runs:
        benchmark_run(rid, n_rep=a.n_rep)
