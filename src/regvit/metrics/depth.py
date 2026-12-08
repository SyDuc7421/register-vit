from __future__ import annotations

import torch

# Eigen et al. crop on the 480x640 NYU frame (used by BTS / DINOv2 depth evaluation)
EIGEN_CROP = (45, 471, 41, 601)


class DepthMetrics:
    def __init__(self, min_depth=1e-3, max_depth=10.0, eigen_crop=True):
        self.min, self.max, self.crop = min_depth, max_depth, eigen_crop
        self.sums = {"rmse": 0.0, "abs_rel": 0.0, "log10": 0.0, "d1": 0.0, "d2": 0.0, "d3": 0.0}
        self.n = 0

    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        """per-image metrics averaged over images (standard NYU practice). pred, gt [H,W] metres."""
        valid = (gt > self.min) & (gt < self.max)
        if self.crop and gt.shape == (480, 640):
            m = torch.zeros_like(valid); t, b, l, r = EIGEN_CROP; m[t:b, l:r] = True; valid &= m
        p = pred[valid].clamp(self.min, self.max).double(); g = gt[valid].double()
        if g.numel() == 0:
            return
        thr = torch.maximum(p / g, g / p)
        self.sums["rmse"] += float(((p - g) ** 2).mean().sqrt())
        self.sums["abs_rel"] += float(((p - g).abs() / g).mean())
        self.sums["log10"] += float((p.log10() - g.log10()).abs().mean())
        for k, t in [("d1", 1.25), ("d2", 1.25 ** 2), ("d3", 1.25 ** 3)]:
            self.sums[k] += float((thr < t).double().mean())
        self.n += 1

    def compute(self) -> dict:
        return {k: v / max(self.n, 1) for k, v in self.sums.items()} | {"num_images": self.n}
