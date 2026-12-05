"""40 statistical features of Ignatov (2018), port of `Extract_basic_features.m`.

Output order (40): mean xyz (3), std xyz ddof=1 (3), mean absolute deviation xyz (3),
mean magnitude (1), 10-bin histogram of x, y, z over each window's own [min, max] / N (30).

Note on the MATLAB original: the function is called with ROW vectors, so ``n = size(x, 1)``
equals 1 and the histogram is NOT divided by the window length (raw counts are written).
Because every feature is z-scored afterwards, a constant scale factor has no effect on the
model input; we divide by N as the paper describes (see DECISIONS.md).
"""
from __future__ import annotations

import numpy as np

N_FEATURES = 40
N_BINS = 10


def _hist_counts(a: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """Vectorised MATLAB ``hist(a, n_bins)`` along axis 1.

    a: (N, W). Bins are equal-width over each row's own [min, max]; the maximum falls into
    the last bin (same as ``np.histogram(row, bins=10, range=(min, max))``).
    When min == max, MATLAB widens the range around the value; all samples then fall in
    bin index ``n_bins // 2`` (0-based), which we reproduce.
    """
    n, w = a.shape
    mn = a.min(axis=1, keepdims=True)
    mx = a.max(axis=1, keepdims=True)
    span = mx - mn
    const = (span[:, 0] == 0)
    safe = np.where(span == 0, 1.0, span)
    # same arithmetic as np.histogram's uniform-bin fast path (incl. edge corrections)
    idx = np.floor((a - mn) * (n_bins / safe)).astype(np.int64)
    idx = np.clip(idx, 0, n_bins - 1)
    edges = np.linspace(mn[:, 0], mn[:, 0] + safe[:, 0], n_bins + 1, axis=1)  # (N, bins+1)
    lo = np.take_along_axis(edges, idx, axis=1)
    hi = np.take_along_axis(edges, idx + 1, axis=1)
    idx = idx - (a < lo) + ((a >= hi) & (idx != n_bins - 1))
    idx = np.clip(idx, 0, n_bins - 1)
    idx[const] = n_bins // 2
    counts = np.zeros((n, n_bins), dtype=np.float64)
    rows = np.repeat(np.arange(n), w)
    np.add.at(counts, (rows, idx.ravel()), 1.0)
    return counts


def stat_features(acc: np.ndarray) -> np.ndarray:
    """Compute the 40 features.

    acc: raw (un-centred) accelerometer windows, shape (N, W, 3) or (W, 3).
    returns (N, 40) float64 (or (40,) for a single window).
    """
    single = acc.ndim == 2
    if single:
        acc = acc[None]
    acc = np.asarray(acc, dtype=np.float64)
    n, w, _ = acc.shape
    mean = acc.mean(axis=1)                                   # (N,3)
    std = acc.std(axis=1, ddof=1)                             # (N,3)
    mad = np.abs(acc - mean[:, None, :]).mean(axis=1)         # (N,3)
    mag = np.sqrt((acc ** 2).sum(axis=2)).mean(axis=1, keepdims=True)  # (N,1)
    hists = [_hist_counts(acc[:, :, c]) / w for c in range(3)]
    out = np.concatenate([mean, std, mad, mag] + hists, axis=1)
    assert out.shape[1] == N_FEATURES
    return out[0] if single else out


def stat_features_reference(acc_window: np.ndarray) -> np.ndarray:
    """Slow, loop-based reference implementation used to check the vectorised version."""
    x, y, z = (acc_window[:, i].astype(np.float64) for i in range(3))
    n = len(x)
    f = [x.mean(), y.mean(), z.mean(), x.std(ddof=1), y.std(ddof=1), z.std(ddof=1),
         np.abs(x - x.mean()).mean(), np.abs(y - y.mean()).mean(), np.abs(z - z.mean()).mean(),
         np.sqrt(x ** 2 + y ** 2 + z ** 2).mean()]
    for a in (x, y, z):
        if a.min() == a.max():
            h = np.zeros(N_BINS); h[N_BINS // 2] = n
        else:
            h = np.histogram(a, bins=N_BINS, range=(a.min(), a.max()))[0]
        f.extend(list(h / n))
    return np.array(f)


def standardize(train: np.ndarray, *others: np.ndarray, own_stats: bool = False):
    """Z-score features (np.std, ddof=0).

    own_stats=False (clean protocol): every array uses the train mean/std.
    own_stats=True (author's code): every array uses its OWN mean/std (test leakage).
    """
    def stats(a):
        mu = a.mean(axis=0)
        sd = a.std(axis=0)
        sd = np.where(sd == 0, 1.0, sd)
        return mu, sd

    mu, sd = stats(train)
    outs = [(train - mu) / sd]
    for o in others:
        if own_stats:
            m2, s2 = stats(o)
            outs.append((o - m2) / s2)
        else:
            outs.append((o - mu) / sd)
    return outs, (mu, sd)
