"""Inference-time benchmark of the phase-2 models (stage B), same method as `src/benchmark.py`.

    python -m src.benchmark_phase2 --models M0 B_M1 B_final ...

For each model (seed-0 checkpoint, last-iteration weights): parameters, FLOPs/MACs (FlopCounterMode),
batch-1 latency on CPU (subnormals flushed to zero, FTZ) and GPU after 50 warm-up calls, median of
1000 calls, (a) model only and (b) end-to-end: raw 9-channel window -> hand-crafted features (numpy) +
z-score -> centring / gravity -> model -> argmax; and GPU throughput on the whole test set in one batch.
Run when the GPU is otherwise idle. Writes results/phase2/timing_<name>.json.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from .data import load_C9
from .features import stat_features
from .features_torch import gravity_features_np
from .metrics import hardware_info, time_fn
from .models_proposed import ARCH, build
from .report_phase2 import flops
from .train_proposed import CKPT2, RESULTS2, make_inputs
from .train import CKPT_DIR


def _load(name: str):
    """Returns (arch, head_dropout, state_dict, feat_mu, feat_sd)."""
    if name == "M0":
        ck = torch.load(CKPT_DIR / "C_correct_w128_s0.pt", map_location="cpu")
        d = load_C9()
        f = d["train"]["feats"]
        sd = f.std(0); sd = np.where(sd == 0, 1.0, sd)
        return "M0", 0.95, ck["last"], f.mean(0), sd
    ck = torch.load(CKPT2 / f"{name}_s0.pt", map_location="cpu")
    c = ck["config"]
    return c["arch"], c["head_dropout"], ck["last"], ck["feat_mu"].numpy(), ck["feat_sd"].numpy()


def numpy_features(w: np.ndarray, arch: str) -> np.ndarray:
    """w: one raw window (W, 9). Hand-crafted features as in training (numpy)."""
    fs = ARCH[arch]["feats"]
    if fs == "none":
        return np.zeros((0,))
    f = [stat_features(w[:, :3].astype(np.float64))]
    if fs != "f40":
        g = (w[:, :3] - w[:, 3:6]).astype(np.float64)[None]
        f.append(gravity_features_np(g, with_mean=(fs == "f40+ang+gmean"))[0])
    return np.concatenate(f)


def numpy_signal(w: np.ndarray, arch: str) -> np.ndarray:
    tot, body, gyr = w[:, 0:3], w[:, 3:6], w[:, 6:9]
    if ARCH[arch]["inputs"] == "tg":
        dyn = np.concatenate([tot, gyr], 1)
        return dyn - dyn.mean(0, keepdims=True)
    dyn = np.concatenate([body, gyr], 1)
    return np.concatenate([dyn - dyn.mean(0, keepdims=True), tot - body], 1)


def benchmark(name: str, n_warmup: int = 50, n_rep: int = 1000) -> dict:
    arch, hd, state, mu, sd = _load(name)
    d = load_C9()
    raw = d["test"]["X"]
    Xall, Fraw = make_inputs(torch.from_numpy(raw), arch)
    Fall = ((Fraw - torch.from_numpy(np.asarray(mu))) / torch.from_numpy(np.asarray(sd))).float()
    out = {"name": name, "arch": arch, "hardware": hardware_info(), "n_test": int(len(raw)),
           "n_warmup": n_warmup, "n_rep": n_rep, **flops(arch, 128, hd)}
    for dev_name in (["cpu_ftz", "cuda"] if torch.cuda.is_available() else ["cpu_ftz"]):
        torch.set_flush_denormal(dev_name == "cpu_ftz")
        dev = torch.device("cpu" if dev_name.startswith("cpu") else "cuda")
        model = build(arch, 128, hd); model.load_state_dict(state); model.to(dev).eval()
        x1, f1 = Xall[:1].to(dev), Fall[:1].to(dev)
        w = raw[0]

        def model_only():
            with torch.inference_mode():
                return model(x1, f1).argmax(1)

        def end_to_end():
            f = (numpy_features(w, arch) - mu) / sd
            x = numpy_signal(w, arch)
            xt = torch.from_numpy(x[None].astype(np.float32)).to(dev)
            ft = torch.from_numpy(np.asarray(f, dtype=np.float32)[None]).to(dev)
            with torch.inference_mode():
                return int(model(xt, ft).argmax(1).item())

        r = {"latency_model_only": time_fn(model_only, dev, n_warmup, n_rep),
             "latency_end_to_end": time_fn(end_to_end, dev, n_warmup, n_rep)}
        if dev_name == "cuda":
            XA, FA = Xall.to(dev), Fall.to(dev)

            def full_batch():
                with torch.inference_mode():
                    return model(XA, FA).argmax(1)
            t = time_fn(full_batch, dev, n_warmup, min(n_rep, 300))
            r["throughput_full_test_batch"] = {**t, "batch": int(len(raw)),
                                               "segments_per_s": float(len(raw) / t["median_s"])}
        out[dev_name] = r
        torch.set_flush_denormal(False)
        print(f"[{name}] {dev_name}: model-only {r['latency_model_only']['median_s']*1e3:.3f} ms, "
              f"e2e {r['latency_end_to_end']['median_s']*1e3:.3f} ms"
              + (f", throughput {r['throughput_full_test_batch']['segments_per_s']:.0f} seg/s"
                 if dev_name == "cuda" else ""), flush=True)
    RESULTS2.mkdir(parents=True, exist_ok=True)
    (RESULTS2 / f"timing_{name}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--n_rep", type=int, default=1000)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    for m in a.models:
        benchmark(m, n_rep=a.n_rep)
