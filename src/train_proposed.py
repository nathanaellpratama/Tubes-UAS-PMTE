"""Training loop for the phase-2 candidates (same recipe as `train.train_run` / M0).

Recipe (unchanged from M0): Adam (lr 5e-4, betas (0.9, 0.999), eps 1e-8), batches of 200 drawn WITH
replacement, summed cross-entropy (+ optional label smoothing) + 5e-4 (||W1||^2/2 + ||b1||^2/2) on the
first head layer only, TF32 on, evaluation every 1000 iterations.

Data modes
* "cv": subject-wise 5-fold CV on the official TRAIN subjects (`cv.cv_folds`), fold k held out.
        The test set is never loaded. Reported metric = held-out fold at the LAST iteration.
* "C":  protocol C (train 17 subjects, val {1, 11, 21, 30}, official test). Main = last iteration,
        secondary = best validation checkpoint. Test evaluated only after training.
* "P":  author's raw recordings (dataset P, 9 channels, `data.load_P9`), official P test users;
        last iteration and max-over-test (paper protocol), for the 1-second window experiment.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .augment import Augmenter
from .data import ROOT, load_C9, load_P9
from .features_torch import gravity_features_t, stat_features_t
from .metrics import classification_metrics, hardware_info
from .models import count_params
from .models_proposed import ARCH, build

RESULTS2 = ROOT / "results" / "phase2"
CKPT2 = ROOT / "checkpoints" / "phase2"


@dataclass
class PConfig:
    run_id: str
    arch: str = "M1"
    data: str = "cv"               # "cv" | "C" | "P"
    fold: int = 0                  # cv only
    window: int = 128              # P only (cv / C are 128)
    seed: int = 0
    n_iter: int = 50_000
    lr: float = 5e-4
    batch_size: int = 200
    l2: float = 5e-4
    eval_every: int = 1000
    tf32: bool = True
    head_dropout: float = 0.95
    augment: str = ""              # "" | "full" (scale + time-warp + jitter) | "nowarp" (scale + jitter)
    label_smoothing: float = 0.0
    save_ckpt: bool = True
    gravity: str = "zerophase"     # P only: "zerophase" (sosfiltfilt, default) | "causal" (post-hoc control)


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def load_splits(cfg: PConfig) -> dict:
    """dict split -> (raw X (N,W,9) float32, y, subject). Split names: train + eval splits."""
    if cfg.data == "cv":
        from .cv import cv_folds
        d = load_C9()["train_full"]
        held = np.isin(d["subject"], cv_folds()[cfg.fold])
        return {"train": (d["X"][~held], d["y"][~held], d["subject"][~held]),
                "heldout": (d["X"][held], d["y"][held], d["subject"][held])}
    if cfg.data == "C":
        d = load_C9()
        return {s: (d[s]["X"], d[s]["y"], d[s]["subject"]) for s in ("train", "val", "test")}
    if cfg.data == "P":
        d = load_P9(cfg.window, causal=(cfg.gravity == "causal"))
        return {s: (d[s]["X"], d[s]["y"], d[s]["subject"]) for s in ("train", "test")}
    raise ValueError(cfg.data)


def make_inputs(raw: torch.Tensor, arch: str):
    """raw (N, W, 9) float32 [total_acc, body_acc, gyro] -> (x float32 (N, W, 6|9), feats float64 (N, F))."""
    spec = ARCH[arch]
    tot, body, gyr = raw[:, :, 0:3], raw[:, :, 3:6], raw[:, :, 6:9]
    if spec["inputs"] == "tg":
        dyn = torch.cat([tot, gyr], dim=2)
        x = dyn - dyn.mean(dim=1, keepdim=True)
    else:
        dyn = torch.cat([body, gyr], dim=2)
        x = torch.cat([dyn - dyn.mean(dim=1, keepdim=True), tot - body], dim=2)
    fs = spec["feats"]
    if fs == "none":
        f = torch.zeros((raw.shape[0], 0), dtype=torch.float64, device=raw.device)
    else:
        parts = [stat_features_t(tot)]
        if fs != "f40":
            parts.append(gravity_features_t(tot - body, with_mean=(fs == "f40+ang+gmean")))
        f = torch.cat(parts, dim=1)
    return x.contiguous(), f


def _inputs_chunked(raw: torch.Tensor, arch: str, chunk: int = 4096):
    xs, fs = zip(*[make_inputs(raw[i:i + chunk], arch) for i in range(0, len(raw), chunk)])
    return torch.cat(xs), torch.cat(fs)


@torch.no_grad()
def evaluate(model, X, Fe, y, chunk: int = 2048):
    model.eval()
    logits = torch.cat([model(X[i:i + chunk], Fe[i:i + chunk]) for i in range(0, len(X), chunk)])
    model.train()
    pred = logits.argmax(1)
    return (pred == y).float().mean().item(), pred, logits


def run(cfg: PConfig, device: str = "cuda", log=print, save: bool = True, max_iter: int | None = None) -> dict:
    """Train one configuration. `max_iter` (benchmarks only) stops early without saving."""
    if cfg.data != "P":
        cfg.window = 128
    set_seed(cfg.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = cfg.tf32
    torch.backends.cudnn.allow_tf32 = cfg.tf32
    dev = torch.device(device)
    splits = load_splits(cfg)
    R = {s: torch.from_numpy(v[0]).to(dev) for s, v in splits.items()}
    Y = {s: torch.from_numpy(v[1]).to(dev) for s, v in splits.items()}
    XF = {s: _inputs_chunked(R[s], cfg.arch) for s in splits}
    mu = XF["train"][1].mean(0)
    sd = XF["train"][1].std(0, correction=0)
    sd = torch.where(sd == 0, torch.ones_like(sd), sd)
    Fz = {s: ((XF[s][1] - mu) / sd).float() for s in splits}
    Xs = {s: XF[s][0] for s in splits}
    Rtr, Xtr, Ftr, ytr = R["train"], Xs["train"], Fz["train"], Y["train"]
    n_train = len(ytr)

    model = build(cfg.arch, cfg.window, cfg.head_dropout).to(dev)
    n_params = count_params(model)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, betas=(0.9, 0.999), eps=1e-8)
    gen = torch.Generator(device=dev); gen.manual_seed(cfg.seed)
    aug = None
    if cfg.augment:
        gen_aug = torch.Generator(device=dev); gen_aug.manual_seed(10_000 + cfg.seed)
        ch_std = Rtr.double().std(dim=(0, 1), correction=0)
        aug = Augmenter(ch_std, warp=(0.9, 1.1) if cfg.augment == "full" else None, generator=gen_aug)
    sel = {"cv": "heldout", "C": "val", "P": "test"}[cfg.data]
    log(f"[{cfg.run_id}] arch={cfg.arch} params={n_params:,} train={n_train} "
        + " ".join(f"{s}={len(Y[s])}" for s in splits if s != "train") + f" device={torch.cuda.get_device_name(0)}")

    curve = {"iter": [], "train_batch_loss": [], f"{sel}_acc": []}
    best = {"acc": -1.0, "iter": -1, "state": None}
    n_iter = cfg.n_iter if max_iter is None else max_iter
    t_start = t_last = time.perf_counter()
    t_bench = None
    for i in range(n_iter):
        if max_iter is not None and i == 200:
            torch.cuda.synchronize(); t_bench = time.perf_counter()
        idx = torch.randint(0, n_train, (cfg.batch_size,), device=dev, generator=gen)   # with replacement
        if aug is None:
            xb, fb = Xtr[idx], Ftr[idx]
        else:
            xb, fr = make_inputs(aug(Rtr[idx]), cfg.arch)
            fb = ((fr - mu) / sd).float()
        logits = model(xb, fb)
        loss = F.cross_entropy(logits, ytr[idx], reduction="sum", label_smoothing=cfg.label_smoothing)
        loss = loss + cfg.l2 * (model.fc1.weight.pow(2).sum() / 2 + model.fc1.bias.pow(2).sum() / 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if max_iter is None and (i % cfg.eval_every == 0 or i == n_iter - 1):
            acc, _, _ = evaluate(model, Xs[sel], Fz[sel], Y[sel])
            curve["iter"].append(i); curve["train_batch_loss"].append(loss.item()); curve[f"{sel}_acc"].append(acc)
            if cfg.data != "cv":
                better = acc > best["acc"] if cfg.data == "P" else acc >= best["acc"]
                if better:
                    best = {"acc": acc, "iter": i,
                            "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            if i % (10 * cfg.eval_every) == 0 or i == n_iter - 1:
                now = time.perf_counter()
                log(f"[{cfg.run_id}] it {i:6d} loss {loss.item():9.3f} {sel}_acc {acc:.4f} ({now - t_last:.1f}s)")
                t_last = now
    torch.cuda.synchronize()
    if max_iter is not None:
        ms = (time.perf_counter() - t_bench) / (n_iter - 200) * 1e3
        return {"run_id": cfg.run_id, "arch": cfg.arch, "ms_per_iter": ms, "n_params": n_params,
                "max_mem_mb": torch.cuda.max_memory_allocated() / 2**20}
    train_time = time.perf_counter() - t_start

    ev = "heldout" if cfg.data == "cv" else "test"
    _, pred_last, logits_last = evaluate(model, Xs[ev], Fz[ev], Y[ev])
    y_ev = splits[ev][1]
    res = {"config": asdict(cfg), "n_params": n_params, "train_time_s": train_time,
           "s_per_iter": train_time / cfg.n_iter, "curve": curve, "hardware": hardware_info(),
           "sizes": {s: int(len(Y[s])) for s in splits}, "eval_split": ev,
           "y_eval": y_ev.tolist(), "subject_eval": splits[ev][2].tolist(),
           "last": classification_metrics(y_ev, pred_last.cpu().numpy()),
           "pred_last": pred_last.cpu().tolist()}
    res["last"]["iter"] = cfg.n_iter - 1
    last_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if cfg.data != "cv":
        model.load_state_dict(best["state"])
        _, pred_sel, _ = evaluate(model, Xs[ev], Fz[ev], Y[ev])
        key = "best_val" if cfg.data == "C" else "max_over_test"
        res[key] = classification_metrics(y_ev, pred_sel.cpu().numpy())
        res[key]["iter"] = best["iter"]; res[key]["sel_acc"] = best["acc"]
        res[f"pred_{key}"] = pred_sel.cpu().tolist()
        res["logits_last"] = logits_last.cpu().numpy().round(5).tolist()
    msg = f"[{cfg.run_id}] done in {train_time/60:.1f} min | last {ev} acc {res['last']['accuracy']:.4f} " \
          f"macroF1 {res['last']['macro_f1']:.4f}"
    if cfg.data != "cv":
        msg += f" | {key}@{best['iter']} acc {res[key]['accuracy']:.4f}"
    log(msg)
    if save:
        RESULTS2.mkdir(parents=True, exist_ok=True)
        tmp = RESULTS2 / f"{cfg.run_id}.json.tmp"
        with open(tmp, "w") as f:
            json.dump(res, f)
        tmp.replace(RESULTS2 / f"{cfg.run_id}.json")
        if cfg.save_ckpt and cfg.data != "cv":
            CKPT2.mkdir(parents=True, exist_ok=True)
            torch.save({"config": asdict(cfg), "last": last_state, "feat_mu": mu.cpu(), "feat_sd": sd.cpu(),
                        "best": {k: v.cpu() for k, v in best["state"].items()}, "best_iter": best["iter"]},
                       CKPT2 / f"{cfg.run_id}.pt")
    return res
