"""Signal augmentation on the GPU (phase 2, candidates A4 / A4n).

Input batch x: (B, W, 9) RAW channels [total_acc xyz, body_acc xyz, body_gyro xyz] (gravity is
total_acc - body_acc). Applied in this order, independently per window:

1. scaling: s ~ N(1, 0.1^2) per axis; the SAME factor multiplies total_acc_k and body_acc_k (so also the
   gravity of axis k); the gyroscope axes get their own factors;
2. time-warp (optional): factor f ~ U(0.9, 1.1); the window is resampled to length round(W f) by linear
   interpolation, then randomly cropped (f > 1) or padded with its last value (f < 1) back to W;
3. jitter: e ~ N(0, (0.05 sigma_c)^2), sigma_c = std of channel c over the (clean) training windows;
   the same noise is added to body_acc_k and total_acc_k (gravity unchanged), gyro has its own noise.

No rotation (it would destroy the gravity cue). Features are recomputed from the augmented signal by the
caller (`features_torch`).
"""
from __future__ import annotations

import torch


class Augmenter:
    def __init__(self, ch_std: torch.Tensor, jitter: float = 0.05, scale: float = 0.1,
                 warp: tuple[float, float] | None = (0.9, 1.1), generator: torch.Generator | None = None):
        """ch_std: (9,) std per raw channel over the clean training windows."""
        self.sig_body = (jitter * ch_std[3:6]).float()
        self.sig_gyro = (jitter * ch_std[6:9]).float()
        self.scale, self.warp, self.gen = scale, warp, generator

    def _randn(self, *shape, device):
        return torch.randn(*shape, device=device, generator=self.gen)

    def _rand(self, *shape, device):
        return torch.rand(*shape, device=device, generator=self.gen)

    def time_warp(self, x: torch.Tensor) -> torch.Tensor:
        b, w, c = x.shape
        dev = x.device
        lo, hi = self.warp
        f = lo + (hi - lo) * self._rand(b, 1, device=dev)                       # (B,1)
        length = torch.round(w * f)                                               # resampled length
        # position of output sample t in the resampled sequence: t + crop offset (f > 1 only)
        off = torch.floor(self._rand(b, 1, device=dev) * (length - w + 1).clamp_min(1))
        off = torch.where(length > w, off, torch.zeros_like(off))
        t = torch.arange(w, device=dev, dtype=x.dtype)[None, :] + off             # (B,W)
        t = torch.minimum(t, length - 1)                                          # pad with last value
        # resampled sample j corresponds to original position j * (w-1) / (length-1) (align_corners)
        pos = t * (w - 1) / (length - 1)
        i0 = pos.floor().long().clamp(0, w - 1)
        i1 = (i0 + 1).clamp(max=w - 1)
        a = (pos - i0.to(x.dtype))[:, :, None]
        g0 = x.gather(1, i0[:, :, None].expand(b, w, c))
        g1 = x.gather(1, i1[:, :, None].expand(b, w, c))
        return g0 * (1 - a) + g1 * a

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        b, w, _ = x.shape
        dev = x.device
        s_acc = 1 + self.scale * self._randn(b, 1, 3, device=dev)
        s_gyr = 1 + self.scale * self._randn(b, 1, 3, device=dev)
        x = torch.cat([x[:, :, 0:3] * s_acc, x[:, :, 3:6] * s_acc, x[:, :, 6:9] * s_gyr], dim=2)
        if self.warp is not None:
            x = self.time_warp(x)
        e_acc = self._randn(b, w, 3, device=dev) * self.sig_body
        e_gyr = self._randn(b, w, 3, device=dev) * self.sig_gyro
        return torch.cat([x[:, :, 0:3] + e_acc, x[:, :, 3:6] + e_acc, x[:, :, 6:9] + e_gyr], dim=2)
