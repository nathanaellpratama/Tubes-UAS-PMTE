"""Phase-2 gate checks: data, CV folds, torch-vs-numpy features, augmentation, forward pass, parameters.

    python -m src.gates_phase2          -> results/phase2/gates.json
"""
from __future__ import annotations

import json

import numpy as np
import torch

from .augment import Augmenter
from .cv import TRAIN_SUBJECTS, cv_folds
from .data import load_C9, load_P9
from .features_torch import gate as feature_gate
from .models import count_params
from .models_proposed import ARCH, build
from .train_proposed import RESULTS2, make_inputs


def run_gates(device: str = "cuda") -> dict:
    assert torch.cuda.is_available(), "GPU not available"
    out = {"gpu": torch.cuda.get_device_name(0)}
    d = load_C9()
    subj = sorted(np.unique(d["train_full"]["subject"]).tolist())
    folds = cv_folds(write=True)
    out["data_C9"] = {"train_full": list(d["train_full"]["X"].shape), "test": list(d["test"]["X"].shape),
                      "train_subjects_match": subj == sorted(TRAIN_SUBJECTS),
                      "fold_sizes": [int(np.isin(d["train_full"]["subject"], f).sum()) for f in folds],
                      "folds": folds}
    g = d["train_full"]["X"][:, :, :3] - d["train_full"]["X"][:, :, 3:6]
    out["data_C9"]["gravity_norm_mean"] = float(np.linalg.norm(g.mean(1), axis=1).mean())
    out["features_C9_all_train"] = feature_gate(d["train_full"]["X"], device)
    p50 = load_P9(50)
    out["data_P9_w50"] = {"train": list(p50["train"]["X"].shape), "test": list(p50["test"]["X"].shape),
                          "gravity_norm_mean": float(np.linalg.norm(
                              (p50["train"]["X"][:, :, :3] - p50["train"]["X"][:, :, 3:6]).mean(1), axis=1).mean())}
    out["features_P9_w50"] = feature_gate(np.concatenate([p50["train"]["X"], p50["test"]["X"]]), device)
    out["features_C9_test"] = feature_gate(d["test"]["X"], device)
    # augmentation sanity: shapes, gravity of scaled+jittered (no warp) = scaled gravity
    x = torch.from_numpy(d["train_full"]["X"][:256]).to(device)
    gen = torch.Generator(device=device); gen.manual_seed(0)
    aug = Augmenter(x.double().std(dim=(0, 1)), warp=(0.9, 1.1), generator=gen)
    xa = aug(x)
    out["augment"] = {"shape_ok": list(xa.shape) == list(x.shape), "finite": bool(torch.isfinite(xa).all()),
                      "mean_abs_change": float((xa - x).abs().mean())}
    # forward pass + parameters
    arch = {}
    for a in ARCH:
        for w in (128, 50):
            m = build(a, w).to(device)
            xx, ff = make_inputs(x[:8, :w] if w == 128 else torch.from_numpy(p50["train"]["X"][:8]).to(device), a)
            y = m(xx, ff.float())
            arch[f"{a}_w{w}"] = {"params": count_params(m), "out_shape": list(y.shape),
                                 "flat_dim": getattr(m, "flat_dim", None), "in_shape": list(xx.shape),
                                 "n_feats": int(ff.shape[1]), "ok": list(y.shape) == [8, 6] and bool(torch.isfinite(y).all())}
    out["models"] = arch
    out["M0_w128_params_equal_6489674"] = arch["M0_w128"]["params"] == 6_489_674
    out["pass"] = bool(out["data_C9"]["train_subjects_match"] and out["features_C9_all_train"]["pass"]
                       and out["features_P9_w50"]["pass"] and out["features_C9_test"]["pass"] and all(v["ok"] for v in arch.values())
                       and out["augment"]["shape_ok"] and out["augment"]["finite"])
    RESULTS2.mkdir(parents=True, exist_ok=True)
    (RESULTS2 / "gates.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def run_posthoc_gates(device: str = "cuda") -> dict:
    """Gates for the post-hoc explanatory runs: forward pass / parameters of the three ablations of the final
    model, and causality of the gravity estimate used for dataset P (gravity at t must not change when the
    recording is cut right after t)."""
    from scipy.signal import butter, sosfilt, sosfilt_zi
    from .data import FS, GRAVITY_CUTOFF_HZ, _read_raw
    out = {"models": {}}
    for a in ("M3e2e", "M3e2e_nograv", "M3e2e_nornn", "M3e2e_f40"):
        for w in (128, 50):
            torch.manual_seed(0)
            m = build(a, window=w).to(device).eval()
            raw = torch.randn(8, w, 9, device=device)
            x, f = make_inputs(raw, a)
            with torch.no_grad():
                y = m(x, f.float())
            out["models"][f"{a}_w{w}"] = {"params": count_params(m), "n_feats": int(f.shape[1]),
                                          "ok": bool(tuple(y.shape) == (8, 6) and torch.isfinite(y).all())}
    sos = butter(3, GRAVITY_CUTOFF_HZ, btype="low", fs=FS, output="sos")
    acc = _read_raw("acc", 1, 1)
    zi = sosfilt_zi(sos)[:, :, None] * acc[0][None, None, :]
    full = sosfilt(sos, acc, axis=0, zi=zi)[0]
    diffs = [float(np.abs(sosfilt(sos, acc[:t], axis=0, zi=zi)[0] - full[:t]).max()) for t in (500, 2000, 5000)]
    out["causal_prefix_max_diff"] = max(diffs)
    zp, ca = load_P9(50), load_P9(50, causal=True)
    out["P9_w50_causal"] = {s: {"n": int(len(ca[s]["y"])), "same_labels_as_zerophase": bool((ca[s]["y"] == zp[s]["y"]).all()),
                                "same_total_acc": bool(np.array_equal(ca[s]["X"][:, :, :3], zp[s]["X"][:, :, :3])),
                                "mean_abs_grav_diff_vs_zerophase": float(np.abs((ca[s]["X"][:, :, :3] - ca[s]["X"][:, :, 3:6])
                                                                          - (zp[s]["X"][:, :, :3] - zp[s]["X"][:, :, 3:6])).mean())}
                            for s in ("train", "test")}
    out["pass"] = (all(v["ok"] for v in out["models"].values()) and out["causal_prefix_max_diff"] < 1e-12
                   and all(v["same_labels_as_zerophase"] and v["same_total_acc"] for v in out["P9_w50_causal"].values()))
    (RESULTS2 / "gates_posthoc.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    import sys
    print(json.dumps(run_posthoc_gates() if "posthoc" in sys.argv else run_gates(), indent=1))
