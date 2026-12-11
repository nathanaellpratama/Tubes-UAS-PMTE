"""Dataset construction.

Dataset P (paper / author-faithful): raw HAPT/UCI recordings shipped in the author's repo
(github.com/aiff22/HAR, data_processing/datasets.zip -> datasets/uci_raw_data), segmented
exactly like `run_UCI.m`.

Dataset C (clean): the official UCI HAR `Inertial Signals` (total_acc + body_gyro) with the
official train/test subject split; validation = train subjects {1, 11, 21, 30}.

All arrays are returned as (N, W, C) with channel order [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z]
and labels 0..5 (= activity id 1..6 minus one).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from .features import stat_features

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "uci_raw" / "uci_raw_data"
UCI_DIR = DATA_DIR / "uci_har" / "UCI HAR Dataset"
CACHE_DIR = DATA_DIR / "cache"


def available() -> bool:
    """True if both datasets (P raw recordings and official UCI HAR) are present under data/."""
    return RAW_DIR.is_dir() and UCI_DIR.is_dir()

TEST_USERS_P = (2, 4, 9, 10, 12, 13, 18, 20, 24)
VAL_SUBJECTS_C = (1, 11, 21, 30)
CLASS_NAMES = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying"]

GATE_P128 = {
    "n_train": 7406, "n_test": 2993,
    "train_counts": {1: 1224, 2: 1072, 3: 987, 4: 1290, 5: 1421, 6: 1412},
    "test_counts": {1: 496, 2: 470, 3: 419, 4: 507, 5: 556, 6: 545},
}


# --------------------------------------------------------------------------- utilities
def round_sig(a: np.ndarray, digits: int) -> np.ndarray:
    """Round to `digits` significant digits exactly like MATLAB dlmwrite '%.<digits>g'."""
    fmt = "%." + str(digits) + "g"
    flat = a.ravel()
    out = np.fromiter((float(fmt % v) for v in flat), dtype=np.float64, count=flat.size)
    return out.reshape(a.shape)


def segment_starts(start: int, end: int, w: int):
    """`run_UCI.m` loop with MATLAB 1-based inclusive indices; returns 0-based slice starts."""
    k = start
    out = []
    while k + w <= end:
        out.append(k - 1)
        k += w // 2
    return out


# --------------------------------------------------------------------------- dataset P
def _read_raw(kind: str, exp: int, user: int) -> np.ndarray:
    fn = RAW_DIR / f"{kind}_exp{exp:02d}_user{user:02d}.txt"
    return pd.read_csv(fn, sep=r"\s+", header=None).to_numpy(dtype=np.float64)


def build_P(w: int = 128):
    labels = pd.read_csv(RAW_DIR / "labels.txt", sep=r"\s+", header=None,
                         names=["exp", "user", "act", "start", "end"])
    # MATLAB `unique(idx_files, 'rows')` -> sorted by (exp, user)
    pairs = labels[["exp", "user"]].drop_duplicates().sort_values(["exp", "user"]).to_numpy()
    out = {s: {"X": [], "y": [], "subject": []} for s in ("train", "test")}
    for exp, user in pairs:
        acc = _read_raw("acc", exp, user)
        gyr = _read_raw("gyro", exp, user)
        sig = np.concatenate([acc, gyr], axis=1)          # (T, 6)
        split = "test" if user in TEST_USERS_P else "train"
        rows = labels[labels.exp == exp]                   # find(exp_id == ...) keeps file order
        for _, r in rows.iterrows():
            if r.act >= 7:
                continue
            for s in segment_starts(int(r.start), int(r.end), w):
                out[split]["X"].append(sig[s:s + w])
                out[split]["y"].append(int(r.act) - 1)
                out[split]["subject"].append(int(user))
    res = {}
    for s in out:
        X = np.stack(out[s]["X"]).astype(np.float64)
        res[s] = {"X_unrounded": X,
                  "y": np.array(out[s]["y"], dtype=np.int64),
                  "subject": np.array(out[s]["subject"], dtype=np.int64)}
    return res


def load_P(w: int = 128, round_signal: bool = True, use_cache: bool = True):
    """Returns dict(train=..., test=...) each with X (N,W,6) float32, feats (N,40) raw float64,
    y, subject. Signals are rounded to 4 significant digits (dlmwrite 'precision', 4) and the
    features (computed from UNROUNDED acc, like MATLAB) to 5 significant digits (dlmwrite default)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"P_w{w}.npz"
    if use_cache and cache.exists():
        z = np.load(cache)
        d = {}
        for s in ("train", "test"):
            d[s] = {"X_unrounded": z[f"{s}_Xu"], "X_rounded": z[f"{s}_Xr"], "feats": z[f"{s}_F"],
                    "y": z[f"{s}_y"], "subject": z[f"{s}_s"]}
    else:
        d = build_P(w)
        for s in d:
            d[s]["X_rounded"] = round_sig(d[s]["X_unrounded"], 4)
            d[s]["feats"] = round_sig(stat_features(d[s]["X_unrounded"][:, :, :3]), 5)
        np.savez_compressed(cache, **{f"{s}_{k}": d[s][v] for s in d
                                     for k, v in (("Xu", "X_unrounded"), ("Xr", "X_rounded"),
                                                  ("F", "feats"), ("y", "y"), ("s", "subject"))})
    for s in d:
        d[s]["X"] = (d[s]["X_rounded"] if round_signal else d[s]["X_unrounded"]).astype(np.float32)
    return d


# --------------------------------------------------------------------------- dataset C
def _load_inertial(split: str):
    base = UCI_DIR / split / "Inertial Signals"
    names = ["total_acc_x", "total_acc_y", "total_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z"]
    chans = [np.loadtxt(base / f"{n}_{split}.txt", dtype=np.float64) for n in names]
    X = np.stack(chans, axis=2)                            # (N, 128, 6)
    y = np.loadtxt(UCI_DIR / split / f"y_{split}.txt", dtype=np.int64) - 1
    subj = np.loadtxt(UCI_DIR / split / f"subject_{split}.txt", dtype=np.int64)
    return X, y, subj


def load_C(use_cache: bool = True):
    """Returns dict(train, val, test, train_full) with X (N,128,6) float32, feats (N,40), y, subject."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / "C.npz"
    if use_cache and cache.exists():
        z = np.load(cache)
        full = {"train": (z["train_X"], z["train_y"], z["train_s"]),
                "test": (z["test_X"], z["test_y"], z["test_s"])}
    else:
        full = {s: _load_inertial(s) for s in ("train", "test")}
        np.savez_compressed(cache, **{f"{s}_{k}": full[s][i] for s in full
                                     for i, k in enumerate(("X", "y", "s"))})
    d = {}
    for s, (X, y, subj) in full.items():
        d[s if s == "test" else "train_full"] = {
            "X": X.astype(np.float32), "feats": stat_features(X[:, :, :3]), "y": y, "subject": subj}
    tf = d["train_full"]
    is_val = np.isin(tf["subject"], VAL_SUBJECTS_C)
    d["train"] = {k: v[~is_val] for k, v in tf.items()}
    d["val"] = {k: v[is_val] for k, v in tf.items()}
    return d


# --------------------------------------------------------------------------- 9-channel data (phase 2)
CH9 = ["total_acc_x", "total_acc_y", "total_acc_z", "body_acc_x", "body_acc_y", "body_acc_z",
       "body_gyro_x", "body_gyro_y", "body_gyro_z"]


def load_C9(use_cache: bool = True):
    """Official UCI HAR with 9 channels [total_acc xyz, body_acc xyz, body_gyro xyz] (gravity =
    total_acc - body_acc). Returns dict(train_full, train, val, test) with X (N,128,9) float32,
    feats (N,40) (from total_acc, like load_C), y, subject. train/val = protocol C split."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / "C9.npz"
    if use_cache and cache.exists():
        z = np.load(cache)
        full = {s: (z[f"{s}_X"], z[f"{s}_y"], z[f"{s}_s"]) for s in ("train", "test")}
    else:
        full = {}
        for s in ("train", "test"):
            base = UCI_DIR / s / "Inertial Signals"
            X = np.stack([np.loadtxt(base / f"{n}_{s}.txt", dtype=np.float64) for n in CH9], axis=2)
            y = np.loadtxt(UCI_DIR / s / f"y_{s}.txt", dtype=np.int64) - 1
            subj = np.loadtxt(UCI_DIR / s / f"subject_{s}.txt", dtype=np.int64)
            full[s] = (X, y, subj)
        np.savez_compressed(cache, **{f"{s}_{k}": full[s][i] for s in full
                                     for i, k in enumerate(("X", "y", "s"))})
    d = {}
    for s, (X, y, subj) in full.items():
        d[s if s == "test" else "train_full"] = {
            "X": X.astype(np.float32), "feats": stat_features(X[:, :, :3]), "y": y, "subject": subj}
    tf = d["train_full"]
    is_val = np.isin(tf["subject"], VAL_SUBJECTS_C)
    d["train"] = {k: v[~is_val] for k, v in tf.items()}
    d["val"] = {k: v[is_val] for k, v in tf.items()}
    return d


GRAVITY_CUTOFF_HZ = 0.3     # UCI HAR: body/gravity separation with a 0.3 Hz Butterworth low-pass
FS = 50


def load_P9(w: int = 50, use_cache: bool = True, causal: bool = False):
    """Dataset P (author's raw recordings, `run_UCI.m` segmentation) with 9 channels
    [acc xyz, body_acc xyz, gyro xyz]. The raw recordings have no body/gravity split, so gravity is
    estimated per recording with a 3rd-order Butterworth low-pass at 0.3 Hz (zero-phase, applied to the
    whole recording before segmentation, as in the UCI HAR pre-processing) and body = acc - gravity.
    Signals are NOT rounded (the 4-digit rounding of P only mimics the author's CSV export).
    causal=True (post-hoc control): the same filter applied in ONE direction (`sosfilt`), initial state = steady
    state of the first sample of the recording, so the gravity estimate at time t uses only samples <= t
    (inside and before the window), as a real-time system would."""
    from scipy.signal import butter, sosfilt, sosfilt_zi, sosfiltfilt
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / (f"P9_w{w}_causal.npz" if causal else f"P9_w{w}.npz")
    if use_cache and cache.exists():
        z = np.load(cache)
        return {s: {"X": z[f"{s}_X"], "feats": z[f"{s}_F"], "y": z[f"{s}_y"], "subject": z[f"{s}_s"]}
                for s in ("train", "test")}
    sos = butter(3, GRAVITY_CUTOFF_HZ, btype="low", fs=FS, output="sos")
    labels = pd.read_csv(RAW_DIR / "labels.txt", sep=r"\s+", header=None,
                         names=["exp", "user", "act", "start", "end"])
    pairs = labels[["exp", "user"]].drop_duplicates().sort_values(["exp", "user"]).to_numpy()
    out = {s: {"X": [], "y": [], "subject": []} for s in ("train", "test")}
    for exp, user in pairs:
        acc = _read_raw("acc", exp, user)
        gyr = _read_raw("gyro", exp, user)
        if causal:
            zi = sosfilt_zi(sos)[:, :, None] * acc[0][None, None, :]       # (n_sections, 2, 3)
            grav = sosfilt(sos, acc, axis=0, zi=zi)[0]
        else:
            grav = sosfiltfilt(sos, acc, axis=0)
        sig = np.concatenate([acc, acc - grav, gyr], axis=1)          # (T, 9)
        split = "test" if user in TEST_USERS_P else "train"
        for _, r in labels[labels.exp == exp].iterrows():
            if r.act >= 7:
                continue
            for s in segment_starts(int(r.start), int(r.end), w):
                out[split]["X"].append(sig[s:s + w])
                out[split]["y"].append(int(r.act) - 1)
                out[split]["subject"].append(int(user))
    res = {}
    for s in out:
        X = np.stack(out[s]["X"])
        res[s] = {"X": X.astype(np.float32), "feats": stat_features(X[:, :, :3]),
                  "y": np.array(out[s]["y"], dtype=np.int64),
                  "subject": np.array(out[s]["subject"], dtype=np.int64)}
    np.savez_compressed(cache, **{f"{s}_{k}": res[s][v] for s in res
                                 for k, v in (("X", "X"), ("F", "feats"), ("y", "y"), ("s", "subject"))})
    return res


def class_counts(y: np.ndarray) -> dict:
    u, c = np.unique(y, return_counts=True)
    return {int(k) + 1: int(v) for k, v in zip(u, c)}


def check_gate_P128(d) -> dict:
    res = {"n_train": len(d["train"]["y"]), "n_test": len(d["test"]["y"]),
           "train_counts": class_counts(d["train"]["y"]), "test_counts": class_counts(d["test"]["y"])}
    res["pass"] = all(res[k] == GATE_P128[k] for k in GATE_P128)
    return res
