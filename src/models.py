"""Ignatov (2018) CNN in PyTorch (port of `cnn_uci.py`, TF1)."""
from __future__ import annotations

import math
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

# PyTorch warns that padding='same' with an even kernel (16) may copy the input. Only the gate check
# (checks.py: TF SAME vs torch 'same') uses padding='same'; the model pads explicitly. The warning text
# contains local install paths, so it is filtered for clean notebook output.
warnings.filterwarnings("ignore", message=r"Using padding='same' with even kernel lengths", category=UserWarning)


def apply_layout(x: torch.Tensor, layout: str) -> torch.Tensor:
    """x: (B, W, C) correctly ordered (time x channel). Returns (B, C, W) for Conv1d.

    layout="correct": plain permute.
    layout="author":  reproduces the author's TF code, which builds the flat vector
        [ch0(W), ch1(W), ..., ch5(W)] (channel blocks) and then calls
        tf.reshape(x, [-1, 1, W, C]). Row-major reshape makes "time step" t contain
        flat[C*t : C*t + C], i.e. C consecutive samples of ONE sensor, and the CNN channels
        are no longer sensors.
    """
    b, w, c = x.shape
    if layout == "correct":
        return x.permute(0, 2, 1)
    if layout == "author":
        flat = x.permute(0, 2, 1).reshape(b, c * w)        # [ch0 block, ch1 block, ...]
        return flat.reshape(b, w, c).permute(0, 2, 1)
    raise ValueError(layout)


def tf_same_pad(length: int, kernel: int, stride: int):
    out = math.ceil(length / stride)
    total = max((out - 1) * stride + kernel - length, 0)
    return total // 2, total - total // 2


class IgnatovCNN(nn.Module):
    def __init__(self, in_channels: int = 6, window: int = 128, n_filters: int = 196,
                 kernel: int = 16, pool: int = 4, n_features: int = 40, n_hidden: int = 1024,
                 n_classes: int = 6, dropout_p: float = 0.95, use_stats: bool = True,
                 use_conv: bool = True, layout: str = "correct", activation: str = "relu",
                 extra_conv: bool = False, extra_fc: bool = False, pool2: int = 2):
        super().__init__()
        self.layout, self.use_stats, self.use_conv = layout, use_stats, use_conv
        self.window, self.kernel, self.pool = window, kernel, pool
        self.act = {"relu": F.relu, "tanh": torch.tanh, "sigmoid": torch.sigmoid}[activation]
        self.conv_pad = tf_same_pad(window, kernel, 1)              # (7, 8) for k=16 (TF SAME)
        self.pool_pad = tf_same_pad(window, pool, pool)             # (0, 0) for W=128, (1, 1) for W=50
        flat = 0
        if use_conv:
            self.conv = nn.Conv1d(in_channels, n_filters, kernel, stride=1, padding=0)
            length = math.ceil(window / pool)
            if extra_conv:
                # second block (configuration not given in the paper, see DECISIONS D24)
                self.conv2 = nn.Conv1d(n_filters, n_filters, kernel, stride=1, padding=0)
                self.conv2_pad = tf_same_pad(length, kernel, 1)
                self.pool2, self.pool2_pad = pool2, tf_same_pad(length, pool2, pool2)
                length = math.ceil(length / pool2)
            flat += length * n_filters
        else:
            flat += in_channels * window                            # raw (pre-processed) signal
        self.extra_conv = extra_conv and use_conv
        if use_stats:
            flat += n_features
        self.flat_dim = flat
        self.fc1 = nn.Linear(flat, n_hidden)
        self.drop = nn.Dropout(dropout_p)
        self.fc1b = nn.Linear(n_hidden, n_hidden) if extra_fc else None
        self.fc2 = nn.Linear(n_hidden, n_classes)
        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                # tf.truncated_normal(stddev=0.01): resample beyond 2 std
                nn.init.trunc_normal_(m.weight, mean=0.0, std=0.01, a=-0.02, b=0.02)
                nn.init.constant_(m.bias, 0.01)

    def forward(self, x: torch.Tensor, feats: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, W, C) preprocessed signal (time x channel), feats: (B, 40) standardized."""
        h = apply_layout(x, self.layout)                            # (B, C, W)
        if self.use_conv:
            h = F.pad(h, self.conv_pad)
            h = self.act(self.conv(h))
            if self.pool_pad != (0, 0):
                # TF max-pool SAME ignores padding -> pad with -inf (= zero padding after ReLU)
                h = F.pad(h, self.pool_pad, value=float("-inf"))
            h = F.max_pool1d(h, self.pool, self.pool)               # (B, 196, ceil(W/4))
            if self.extra_conv:
                h = self.act(self.conv2(F.pad(h, self.conv2_pad)))
                if self.pool2_pad != (0, 0):
                    h = F.pad(h, self.pool2_pad, value=float("-inf"))
                h = F.max_pool1d(h, self.pool2, self.pool2)
            # TF flattens NHWC (time-major, filters fastest); keep same order for fidelity
            h = h.permute(0, 2, 1).reshape(h.shape[0], -1)
        else:
            h = h.permute(0, 2, 1).reshape(h.shape[0], -1)
        if self.use_stats:
            h = torch.cat([h, feats], dim=1)
        h = self.drop(self.act(self.fc1(h)))
        if self.fc1b is not None:
            h = self.drop(self.act(self.fc1b(h)))
        return self.fc2(h)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
