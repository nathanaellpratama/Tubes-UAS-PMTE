"""Classification metrics and inference-time measurement."""
from __future__ import annotations

import platform
import statistics
import time

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score

from .data import CLASS_NAMES


def classification_metrics(y_true, y_pred, n_classes: int = 6) -> dict:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    labels = list(range(n_classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    with np.errstate(invalid="ignore", divide="ignore"):
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
    f1_pc = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_per_class": {CLASS_NAMES[i]: float(f1_pc[i]) for i in labels},
        # per-class "accuracy" as in Table 4 of the paper = recall of each class
        "recall_per_class": {CLASS_NAMES[i]: float(cm_norm[i, i]) for i in labels},
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_norm": np.nan_to_num(cm_norm).tolist(),
    }


# --------------------------------------------------------------------------- timing
def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def time_fn(fn, device, n_warmup: int = 50, n_rep: int = 1000) -> dict:
    """Median wall time of fn() over n_rep repetitions after n_warmup warm-up calls (seconds)."""
    for _ in range(n_warmup):
        fn()
    _sync(device)
    ts = []
    for _ in range(n_rep):
        t0 = time.perf_counter()
        fn()
        _sync(device)
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts)
    return {"median_s": float(np.median(ts)), "mean_s": float(ts.mean()),
            "p10_s": float(np.percentile(ts, 10)), "p90_s": float(np.percentile(ts, 90)),
            "n_warmup": n_warmup, "n_rep": n_rep}


def hardware_info() -> dict:
    info = {"python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "platform": platform.platform(), "cpu": platform.processor(),
            "torch_threads": torch.get_num_threads()}
    try:
        import subprocess
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Processor).Name"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        if out:
            info["cpu"] = out
    except Exception:
        pass
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info
