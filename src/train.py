"""Training loop faithful to `cnn_uci.py` (Ignatov 2018), PyTorch version."""
from __future__ import annotations

import copy
import json
import random
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import ROOT, load_C, load_P
from .features import standardize
from .metrics import classification_metrics, hardware_info
from .models import IgnatovCNN, count_params

RESULTS_DIR = ROOT / "results"
CKPT_DIR = ROOT / "checkpoints"


@dataclass
class Config:
    run_id: str
    protocol: str = "P"            # "P" (author data, max-over-test) or "C" (official data, val selection)
    window: int = 128              # P only (C is fixed at 128)
    layout: str = "author"         # "author" | "correct"
    preprocess: str = "center"     # "center" | "norm" | "none"
    use_stats: bool = True
    use_conv: bool = True
    channels: str = "acc_gyro"     # "acc_gyro" | "acc"
    dropout_p: float = 0.95        # = keep_prob 0.05 in the author's TF code
    l2: float = 5e-4
    lr: float = 5e-4
    batch_size: int = 200
    n_iter: int = 100_000
    eval_every: int = 1000
    seed: int = 0
    round_signal: bool = True      # P only: dlmwrite 'precision', 4
    feature_stats: str = ""        # "" -> "own" for P (author), "train" for C
    tf32: bool = True              # TF32 tensor cores for matmul (cuDNN conv uses TF32 by default anyway)
    # --- architecture (defaults = Ignatov 2018 UCI model) ---
    n_filters: int = 196
    kernel: int = 16
    n_hidden: int = 1024
    activation: str = "relu"       # "relu" | "tanh" | "sigmoid" (conv and hidden FC)
    extra_conv: bool = False       # + Conv(196, k16, SAME) + act + MaxPool(2)
    extra_fc: bool = False         # + second hidden FC (n_hidden) + act + dropout
    # --- P only: custom held-out subjects (subject-wise CV); None = official test users ---
    test_users: list | None = None
    extra: dict = field(default_factory=dict)


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def preprocess_signal(X: np.ndarray, mode: str) -> np.ndarray:
    """Per-window, per-channel preprocessing. X: (N, W, C)."""
    if mode == "none":
        return X
    mu = X.mean(axis=1, keepdims=True)
    if mode == "center":
        return X - mu
    if mode == "norm":
        sd = X.std(axis=1, keepdims=True)
        return (X - mu) / np.where(sd == 0, 1.0, sd)
    raise ValueError(mode)


def prepare_data(cfg: Config) -> dict:
    """Returns dict of splits -> (X float32 (N,W,C), feats float32 (N,40), y int64)."""
    if cfg.protocol == "P":
        d = load_P(cfg.window, round_signal=cfg.round_signal)
        splits = {"train": d["train"], "test": d["test"]}
        if cfg.test_users is not None:            # re-split all 30 subjects (subject-wise CV)
            keys = ("X", "feats", "y", "subject")
            allp = {k: np.concatenate([d["train"][k], d["test"][k]]) for k in keys}
            is_te = np.isin(allp["subject"], list(cfg.test_users))
            splits = {"train": {k: v[~is_te] for k, v in allp.items()},
                      "test": {k: v[is_te] for k, v in allp.items()}}
        fs = cfg.feature_stats or "own"
    else:
        d = load_C()
        splits = {"train": d["train"], "val": d["val"], "test": d["test"]}
        fs = cfg.feature_stats or "train"
    names = list(splits)
    feats, _ = standardize(*[splits[s]["feats"] for s in names], own_stats=(fs == "own"))
    ch = slice(0, 6) if cfg.channels == "acc_gyro" else slice(0, 3)
    out = {}
    for s, f in zip(names, feats):
        X = preprocess_signal(splits[s]["X"][:, :, ch].astype(np.float64), cfg.preprocess)
        out[s] = (X.astype(np.float32), f.astype(np.float32), splits[s]["y"].astype(np.int64))
    return out


def build_model(cfg: Config, n_channels: int) -> IgnatovCNN:
    return IgnatovCNN(in_channels=n_channels, window=cfg.window, dropout_p=cfg.dropout_p,
                      use_stats=cfg.use_stats, use_conv=cfg.use_conv, layout=cfg.layout,
                      n_filters=cfg.n_filters, kernel=cfg.kernel, n_hidden=cfg.n_hidden,
                      activation=cfg.activation, extra_conv=cfg.extra_conv, extra_fc=cfg.extra_fc)


@torch.no_grad()
def evaluate(model, X, Fe, y, chunk: int = 4096):
    model.eval()
    logits = torch.cat([model(X[i:i + chunk], Fe[i:i + chunk]) for i in range(0, len(X), chunk)])
    model.train()
    loss = F.cross_entropy(logits, y, reduction="sum").item()
    pred = logits.argmax(1)
    acc = (pred == y).float().mean().item()
    return acc, loss, pred


def train_run(cfg: Config, device: str = "cuda", log=print, save: bool = True,
              results_dir: Path = RESULTS_DIR, ckpt_dir: Path = CKPT_DIR) -> dict:
    if cfg.protocol == "C":
        cfg.window = 128
    set_seed(cfg.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = cfg.tf32
    torch.backends.cudnn.allow_tf32 = cfg.tf32
    dev = torch.device(device)
    data = prepare_data(cfg)
    T = {s: tuple(torch.from_numpy(a).to(dev) for a in v) for s, v in data.items()}
    Xtr, Ftr, ytr = T["train"]
    n_train, n_ch = Xtr.shape[0], Xtr.shape[2]
    model = build_model(cfg, n_ch).to(dev)
    n_params = count_params(model)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, betas=(0.9, 0.999), eps=1e-8)
    gen = torch.Generator(device=dev); gen.manual_seed(cfg.seed)
    log(f"[{cfg.run_id}] params={n_params:,} train={n_train} "
        + " ".join(f"{s}={len(v[2])}" for s, v in data.items() if s != "train"))

    curve = {"iter": [], "train_batch_loss": [], "test_acc": [], "test_loss": [], "val_acc": [], "val_loss": []}
    sel_split = "test" if cfg.protocol == "P" else "val"
    best = {"acc": -1.0, "iter": -1, "state": None}
    t_start = time.perf_counter()
    t_last = t_start
    for i in range(cfg.n_iter):
        idx = torch.randint(0, n_train, (cfg.batch_size,), device=dev, generator=gen)  # with replacement
        logits = model(Xtr[idx], Ftr[idx])
        loss = F.cross_entropy(logits, ytr[idx], reduction="sum")
        loss = loss + cfg.l2 * (model.fc1.weight.pow(2).sum() / 2 + model.fc1.bias.pow(2).sum() / 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i % cfg.eval_every == 0 or i == cfg.n_iter - 1:
            curve["iter"].append(i); curve["train_batch_loss"].append(loss.item())
            if cfg.protocol == "P":
                acc, l, _ = evaluate(model, *T["test"])
                curve["test_acc"].append(acc); curve["test_loss"].append(l)
                # author: `if max_accuracy < train_accuracy` -> first occurrence of the max
                better = acc > best["acc"]
            else:
                acc, l, _ = evaluate(model, *T["val"])
                curve["val_acc"].append(acc); curve["val_loss"].append(l)
                better = acc >= best["acc"]               # ties -> later iteration
            if better:
                best = {"acc": acc, "iter": i,
                        "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            now = time.perf_counter()
            log(f"[{cfg.run_id}] it {i:6d} loss {loss.item():9.3f} {sel_split}_acc {acc:.4f} "
                f"best {best['acc']:.4f}@{best['iter']} ({(now - t_last):.1f}s)")
            t_last = now
    train_time = time.perf_counter() - t_start

    last_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    res = {"config": asdict(cfg), "n_params": n_params, "train_time_s": train_time,
           "s_per_iter": train_time / cfg.n_iter, "curve": curve, "hardware": hardware_info(),
           "sizes": {s: int(len(v[2])) for s, v in data.items()},
           "y_test": data["test"][2].tolist()}
    # final model (last iteration)
    _, _, pred_last = evaluate(model, *T["test"])
    res["last"] = classification_metrics(data["test"][2], pred_last.cpu().numpy())
    res["last"]["iter"] = cfg.n_iter - 1
    res["pred_test_last"] = pred_last.cpu().tolist()
    # selected model: P -> max over test evaluations (paper style); C -> best validation
    model.load_state_dict(best["state"])
    _, _, pred_sel = evaluate(model, *T["test"])
    res["selected"] = classification_metrics(data["test"][2], pred_sel.cpu().numpy())
    res["selected"]["iter"] = best["iter"]
    res["selected"]["rule"] = "max_over_test" if cfg.protocol == "P" else "best_val"
    if cfg.protocol == "C":
        res["selected"]["val_acc"] = best["acc"]
    res["pred_test_selected"] = pred_sel.cpu().tolist()
    log(f"[{cfg.run_id}] done in {train_time/60:.1f} min | selected({res['selected']['rule']}@{best['iter']}) "
        f"test acc {res['selected']['accuracy']:.4f} macroF1 {res['selected']['macro_f1']:.4f} | "
        f"last test acc {res['last']['accuracy']:.4f}")
    if save:
        results_dir.mkdir(exist_ok=True, parents=True); ckpt_dir.mkdir(exist_ok=True, parents=True)
        with open(results_dir / f"{cfg.run_id}.json", "w") as f:
            json.dump(res, f)
        torch.save({"config": asdict(cfg), "best": {k: v.cpu() for k, v in best["state"].items()},
                    "best_iter": best["iter"], "last": {k: v.cpu() for k, v in last_state.items()}},
                   ckpt_dir / f"{cfg.run_id}.pt")
    return res
