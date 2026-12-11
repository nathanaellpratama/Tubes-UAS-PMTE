"""Proposed models (phase 2, stage A candidates).

All models take x: (B, W, C) and feats: (B, F) (standardized hand-crafted features, F may be 0):
    channels 0..5  = dynamic stream input (pre-processed: centred per window and channel),
    channels 6..8  = gravity g = total_acc - body_acc (NOT centred), only if `grav_conv`.
The head is the one of M0: concat -> Linear(., 1024) -> ReLU -> Dropout(p) -> Linear(1024, 6);
L2 is applied only to the first head layer (`fc1`), exactly like M0.

Building blocks
* single conv (M1, M2):     Conv1d(6, 196, k=16, TF SAME) -> ReLU -> MaxPool(4)
* multi-scale + SE (M3):    [Conv1d(Cin, 64, k) for k in (4, 16, 32)] -> concat 192 -> ReLU
                            -> SE(192 -> 24 -> 192, sigmoid) -> MaxPool(4)
* residual (M3d):           MS-SE(6) -> MaxPool(2) -> h + MS-SE(192)(h) -> MaxPool(2)
* temporal pooling:         "flatten" (M0 style) or [GAP, GMP] (mean and max over time)
* gravity stream (M2, M3):  Conv1d(3, 32, k=16, SAME) -> ReLU -> GAP
* recurrent (A5):           BiGRU(192 -> 2 x 64) after the pooled conv features, then [GAP, GMP]
Initialisation of Conv1d/Linear as M0 (truncated normal std 0.01, bias 0.01); GRU: PyTorch default.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import IgnatovCNN, tf_same_pad


def _pool_same(h: torch.Tensor, p: int) -> torch.Tensor:
    pad = tf_same_pad(h.shape[-1], p, p)
    if pad != (0, 0):
        h = F.pad(h, pad, value=float("-inf"))
    return F.max_pool1d(h, p, p)


class SameConv(nn.Module):
    def __init__(self, cin: int, cout: int, k: int):
        super().__init__()
        self.k = k
        self.conv = nn.Conv1d(cin, cout, k, padding=0)

    def forward(self, x):
        return self.conv(F.pad(x, tf_same_pad(x.shape[-1], self.k, 1)))


class SE(nn.Module):
    def __init__(self, c: int, r: int = 8):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(c, c // r), nn.Linear(c // r, c)

    def forward(self, x):                                   # x: (B, C, T)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(x.mean(-1)))))
        return x * s[:, :, None]


class MultiScaleSE(nn.Module):
    def __init__(self, cin: int, per_branch: int = 64, kernels=(4, 16, 32), se: bool = True):
        super().__init__()
        self.branches = nn.ModuleList([SameConv(cin, per_branch, k) for k in kernels])
        self.out_ch = per_branch * len(kernels)
        self.se = SE(self.out_ch) if se else nn.Identity()

    def forward(self, x):
        return self.se(F.relu(torch.cat([b(x) for b in self.branches], dim=1)))


class ProposedNet(nn.Module):
    def __init__(self, window: int = 128, n_feats: int = 40, dyn: str = "single", pooling: str = "gap_gmp",
                 grav_conv: bool = False, rnn: bool = False, head_dropout: float = 0.95,
                 n_hidden: int = 1024, n_classes: int = 6, n_filters: int = 196, kernel: int = 16, pool: int = 4):
        super().__init__()
        self.dyn, self.pooling, self.pool, self.n_feats = dyn, pooling, pool, n_feats
        self.grav_conv, self.rnn = grav_conv, rnn
        if dyn == "single":
            self.block = SameConv(6, n_filters, kernel); c = n_filters
        elif dyn == "multiscale":
            self.block = MultiScaleSE(6); c = self.block.out_ch
        elif dyn == "multiscale_res":
            self.block = MultiScaleSE(6); c = self.block.out_ch
            self.block2 = MultiScaleSE(c)
        else:
            raise ValueError(dyn)
        t = math.ceil(window / pool)
        if rnn:
            self.gru = nn.GRU(c, 64, batch_first=True, bidirectional=True); c = 128
        d = c * t if pooling == "flatten" else 2 * c
        if grav_conv:
            self.gconv = SameConv(3, 32, 16); d += 32
        d += n_feats
        self.flat_dim = d
        self.fc1 = nn.Linear(d, n_hidden)
        self.drop = nn.Dropout(head_dropout)
        self.fc2 = nn.Linear(n_hidden, n_classes)
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, mean=0.0, std=0.01, a=-0.02, b=0.02)
                nn.init.constant_(m.bias, 0.01)

    def forward(self, x: torch.Tensor, feats: torch.Tensor | None = None) -> torch.Tensor:
        xd = x[:, :, :6].permute(0, 2, 1)                       # (B, 6, W)
        if self.dyn == "single":
            h = _pool_same(F.relu(self.block(xd)), self.pool)
        elif self.dyn == "multiscale":
            h = _pool_same(self.block(xd), self.pool)
        else:                                                   # two MS-SE blocks with a skip connection
            h = _pool_same(self.block(xd), 2)
            h = _pool_same(h + self.block2(h), 2)
        if self.rnn:
            h = self.gru(h.permute(0, 2, 1))[0].permute(0, 2, 1)   # (B, 128, T)
        if self.pooling == "flatten":
            z = [h.permute(0, 2, 1).reshape(h.shape[0], -1)]
        else:
            z = [h.mean(-1), h.amax(-1)]
        if self.grav_conv:
            g = x[:, :, 6:9].permute(0, 2, 1)
            z.append(F.relu(self.gconv(g)).mean(-1))
        if self.n_feats:
            z.append(feats)
        return self.fc2(self.drop(F.relu(self.fc1(torch.cat(z, dim=1)))))


# --------------------------------------------------------------------------- candidate specs
# inputs: "tg" = centred [total_acc, gyro] (6 ch, M0 input);
#         "bg+g" = centred [body_acc, gyro] (6 ch) + raw gravity (3 ch)
# feats:  "f40" | "f40+ang" (43) | "f40+ang+gmean" (46) | "none"
ARCH = {
    "M0":     dict(kind="ignatov", inputs="tg", feats="f40"),
    "M1":     dict(kind="proposed", inputs="tg", feats="f40", dyn="single"),
    "M2":     dict(kind="proposed", inputs="bg+g", feats="f40+ang", dyn="single", grav_conv=True),
    "M2lite": dict(kind="proposed", inputs="tg", feats="f40+ang+gmean", dyn="single"),
    "M3":     dict(kind="proposed", inputs="bg+g", feats="f40+ang", dyn="multiscale", grav_conv=True),
    "M3res":  dict(kind="proposed", inputs="bg+g", feats="f40+ang", dyn="multiscale_res", grav_conv=True),
    "M3e2e":  dict(kind="proposed", inputs="bg+g", feats="none", dyn="multiscale", grav_conv=True, rnn=True),
    # post-hoc explanatory ablations of the final model (stage B, after the test; NOT selection candidates)
    "M3e2e_nograv": dict(kind="proposed", inputs="bg+g", feats="none", dyn="multiscale", grav_conv=False, rnn=True),
    "M3e2e_nornn":  dict(kind="proposed", inputs="bg+g", feats="none", dyn="multiscale", grav_conv=True, rnn=False),
    "M3e2e_f40":    dict(kind="proposed", inputs="bg+g", feats="f40", dyn="multiscale", grav_conv=True, rnn=True),
}
N_FEATS = {"f40": 40, "f40+ang": 43, "f40+ang+gmean": 46, "none": 0}


def build(arch: str, window: int = 128, head_dropout: float = 0.95) -> nn.Module:
    spec = ARCH[arch]
    if spec["kind"] == "ignatov":
        return IgnatovCNN(6, window, layout="correct", dropout_p=head_dropout)
    kw = {k: v for k, v in spec.items() if k not in ("kind", "inputs", "feats")}
    return ProposedNet(window=window, n_feats=N_FEATS[spec["feats"]], head_dropout=head_dropout, **kw)
