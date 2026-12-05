"""Gate checks (data counts, shapes, features, model size, padding, layout).

    python -m src.checks          -> prints a report and writes results/gate_checks.json
"""
from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import load_P, load_C, check_gate_P128, class_counts
from .features import stat_features, stat_features_reference
from .models import IgnatovCNN, apply_layout, count_params
from .train import RESULTS_DIR


def run_checks() -> dict:
    rep = {}
    # ---- dataset P
    P = load_P(128)
    rep["P128"] = check_gate_P128(P)
    P50 = load_P(50)
    rep["P50"] = {"n_train": len(P50["train"]["y"]), "n_test": len(P50["test"]["y"]),
                  "train_counts": class_counts(P50["train"]["y"]), "test_counts": class_counts(P50["test"]["y"])}
    xu, xr = P["train"]["X_unrounded"], P["train"]["X_rounded"]
    rep["P128"]["rounding_max_abs_err"] = float(np.abs(xu - xr).max())
    rep["P128"]["rounding_max_rel_err"] = float((np.abs(xu - xr) / np.maximum(np.abs(xu), 1e-12)).max())

    # ---- dataset C
    C = load_C()
    rep["C"] = {"train_full_shape": list(C["train_full"]["X"].shape), "test_shape": list(C["test"]["X"].shape),
                "train_shape": list(C["train"]["X"].shape), "val_shape": list(C["val"]["X"].shape),
                "val_subjects": sorted(set(C["val"]["subject"].tolist())),
                "train_counts": class_counts(C["train"]["y"]), "val_counts": class_counts(C["val"]["y"]),
                "test_counts": class_counts(C["test"]["y"])}
    rep["C"]["pass"] = (rep["C"]["train_full_shape"] == [7352, 128, 6] and rep["C"]["test_shape"] == [2947, 128, 6])

    # ---- features: vectorised vs loop reference
    rng = np.random.default_rng(0)
    idx = rng.choice(len(xu), 300, replace=False)
    vec = stat_features(xu[idx, :, :3])
    ref = np.stack([stat_features_reference(xu[i, :, :3]) for i in idx])
    const = np.tile(np.array([[1.0, 2.0, 3.0]]), (128, 1))  # constant window edge case
    rep["features"] = {"max_abs_diff_vs_reference": float(np.abs(vec - ref).max()),
                       "const_window_hist_x": stat_features(const)[10:20].tolist(),
                       "n_features": int(vec.shape[1])}

    # ---- model
    m = IgnatovCNN(6, 128)
    rep["model"] = {"params_w128": count_params(m), "params_gate": 6_489_674,
                    "pass": count_params(m) == 6_489_674, "flat_dim": m.flat_dim,
                    "params_w50": count_params(IgnatovCNN(6, 50)), "flat_dim_w50": IgnatovCNN(6, 50).flat_dim,
                    "conv_pad": list(m.conv_pad), "pool_pad_w50": list(IgnatovCNN(6, 50).pool_pad)}
    # TF SAME (7 left / 8 right) vs PyTorch padding='same'
    conv_same = nn.Conv1d(6, 196, 16, padding="same")
    with torch.no_grad():
        conv_same.weight.copy_(m.conv.weight); conv_same.bias.copy_(m.conv.bias)
        x = torch.randn(4, 6, 128)
        a = m.conv(F.pad(x, (7, 8))); b = conv_same(x)
        # explicit check of the asymmetric split: an impulse at t=0 must land at output t=7
        imp = torch.zeros(1, 1, 128); imp[0, 0, 0] = 1.0
        k = torch.arange(16, dtype=torch.float32).view(1, 1, 16) + 1
        out = F.conv1d(F.pad(imp, (7, 8)), k)
    rep["model"]["torch_same_equals_tf_same"] = bool(torch.allclose(a, b, atol=1e-6))
    rep["model"]["impulse_check_value_at_t0"] = float(out[0, 0, 0])  # = k[7] = 8 if left pad = 7

    # ---- layout
    xx = torch.arange(128 * 6, dtype=torch.float32).view(1, 6, 128).permute(0, 2, 1)  # value = c*128 + t
    au = apply_layout(xx, "author")[0]          # (6, 128)
    rep["layout"] = {"author_t0_channels": au[:, 0].tolist(),  # expect [0..5] = 6 samples of acc_x
                     "author_t21_channels": au[:, 21].tolist(),  # expect [126,127,128,...] mixed acc_x/acc_y
                     "correct_t0_channels": apply_layout(xx, "correct")[0][:, 0].tolist()}
    return rep


if __name__ == "__main__":
    rep = run_checks()
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "gate_checks.json", "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))
