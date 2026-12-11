"""GPU (torch) version of the 40 statistical features + gravity features (phase 2).

`stat_features_t` reproduces `features.stat_features` (numpy) operation by operation in float64,
including the vectorised MATLAB-style histogram, so that features can be recomputed on the GPU from
AUGMENTED signals inside the training loop. Gate: max |torch - numpy| < 1e-5 (see `gate`).

Gravity features (per window, from g = total_acc - body_acc):
    mean gravity  g_bar_k = mean_t g_k[t]
    tilt angles   theta_k = arccos(g_bar_k / ||g_bar||),  k in {x, y, z}
"""
from __future__ import annotations

import numpy as np
import torch

from .features import N_BINS, stat_features


def hist_counts_t(a: torch.Tensor, n_bins: int = N_BINS) -> torch.Tensor:
    """Torch port of features._hist_counts. a: (N, W) float64 -> (N, n_bins) float64 counts."""
    n, w = a.shape
    mn = a.amin(dim=1, keepdim=True)
    mx = a.amax(dim=1, keepdim=True)
    span = mx - mn
    const = span[:, 0] == 0
    safe = torch.where(span == 0, torch.ones_like(span), span)
    idx = torch.floor((a - mn) * (n_bins / safe)).long().clamp(0, n_bins - 1)
    # np.linspace(start, stop, n_bins + 1, axis=1): arange * ((stop - start) / n_bins) + start, last = stop.
    # Computed on the CPU: on the GPU the result can differ in the last bit (e.g. an edge that cancels to
    # ~1e-10), which moves samples lying exactly on an edge into the neighbouring bin.
    mn_c, safe_c = mn.cpu(), safe.cpu()
    stop = mn_c + safe_c
    step = (stop - mn_c) / n_bins
    edges = torch.arange(n_bins + 1, dtype=a.dtype)[None, :] * step + mn_c
    edges[:, -1] = stop[:, 0]
    edges = edges.to(a.device)
    lo = edges.gather(1, idx)
    hi = edges.gather(1, idx + 1)
    idx = idx - (a < lo).long() + ((a >= hi) & (idx != n_bins - 1)).long()
    idx = idx.clamp(0, n_bins - 1)
    idx[const] = n_bins // 2
    counts = torch.zeros((n, n_bins), dtype=a.dtype, device=a.device)
    counts.scatter_add_(1, idx, torch.ones_like(a))
    return counts


def stat_features_t(acc: torch.Tensor) -> torch.Tensor:
    """acc: raw (un-centred) accelerometer windows (N, W, 3). Returns (N, 40) float64."""
    acc = acc.to(torch.float64)
    n, w, _ = acc.shape
    mean = acc.mean(dim=1)
    std = acc.std(dim=1, correction=1)
    mad = (acc - mean[:, None, :]).abs().mean(dim=1)
    mag = torch.sqrt((acc ** 2).sum(dim=2)).mean(dim=1, keepdim=True)
    hist = hist_counts_t(acc.permute(0, 2, 1).reshape(n * 3, w)) / w        # rows: (window, axis)
    return torch.cat([mean, std, mad, mag, hist.reshape(n, 3 * hist.shape[1])], dim=1)


def gravity_features_t(grav: torch.Tensor, with_mean: bool = False) -> torch.Tensor:
    """grav: (N, W, 3) gravity component. Returns tilt angles (N, 3) [+ mean gravity (N, 3)], float64."""
    g = grav.to(torch.float64).mean(dim=1)
    ang = torch.arccos((g / g.norm(dim=1, keepdim=True).clamp_min(1e-12)).clamp(-1.0, 1.0))
    return torch.cat([ang, g], dim=1) if with_mean else ang


def gravity_features_np(grav: np.ndarray, with_mean: bool = False) -> np.ndarray:
    g = np.asarray(grav, dtype=np.float64).mean(axis=1)
    ang = np.arccos(np.clip(g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12), -1.0, 1.0))
    return np.concatenate([ang, g], axis=1) if with_mean else ang


def gate(X9: np.ndarray, device: str = "cuda", n: int | None = None) -> dict:
    """Max |torch - numpy| of the 40 features (from total_acc) and of the gravity features.
    X9: (N, W, 9) [total_acc, body_acc, gyro]."""
    X = X9 if n is None else X9[:n]
    f_np = stat_features(X[:, :, :3].astype(np.float64))
    f_t = stat_features_t(torch.from_numpy(X[:, :, :3]).to(device)).cpu().numpy()
    g = X[:, :, :3].astype(np.float64) - X[:, :, 3:6].astype(np.float64)
    g_np = gravity_features_np(g, with_mean=True)
    g_t = gravity_features_t(torch.from_numpy(g).to(device), with_mean=True).cpu().numpy()
    d40, dg = float(np.abs(f_np - f_t).max()), float(np.abs(g_np - g_t).max())
    return {"n_windows": int(len(X)), "max_abs_diff_40": d40, "max_abs_diff_gravity": dg,
            "pass": bool(d40 < 1e-5 and dg < 1e-5)}
