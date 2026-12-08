"""Linear monocular-depth probe on NYU Depth v2 (paper Table 2, NYUd RMSE column).

Follows DINOv2 'lin. 1' as described in the DINOv2 paper: last-layer patch tokens with the CLS
token concatenated to each, bilinearly upsampled x4, then a linear layer that classifies depth
into 256 uniform bins in [min_depth, max_depth]; depth = sum(bin_centre * normalised score).
ASSUMPTIONS: score normalisation = relu + eps then divide by the sum ('linear' norm in DINOv2's
BNHead); loss = scale-invariant log loss (SigLoss, as in DINOv2's depth configs; their extra
gradient loss is omitted); BatchNorm before the linear layer; trained on the 795 labeled images.
Evaluation: prediction upsampled to 480x640, Eigen crop, depth in (1e-3, 10) m."""
from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

from ..data.nyu import NYUDepthLabeled
from ..metrics.depth import DepthMetrics
from .common import iterate, make_loader

log = logging.getLogger("regvit")


class LinearDepthHead(nn.Module):
    def __init__(self, dim, n_bins=256, min_depth=1e-3, max_depth=10.0, upsample=4):
        super().__init__()
        self.bn = nn.BatchNorm2d(dim)
        self.conv = nn.Conv2d(dim, n_bins, 1)
        self.upsample = upsample
        self.register_buffer("centres", torch.linspace(min_depth, max_depth, n_bins))

    def forward(self, f):  # f [B,gh,gw,D] -> depth [B,1,gh*up,gw*up]
        x = f.permute(0, 3, 1, 2).float()
        x = F.interpolate(x, scale_factor=self.upsample, mode="bilinear", align_corners=False)
        s = F.relu(self.conv(self.bn(x))) + 0.1
        s = s / s.sum(1, keepdim=True)
        return (s * self.centres.view(1, -1, 1, 1)).sum(1, keepdim=True)


def sig_loss(pred, gt, min_depth=1e-3, max_depth=10.0, lam=0.15):
    valid = (gt > min_depth) & (gt < max_depth)
    g = torch.log(pred[valid].clamp(min=min_depth)) - torch.log(gt[valid])
    return torch.sqrt(g.var() + lam * g.mean() ** 2 + 1e-8)


def _combine(patches, cls, mode: str):
    """patches [B,gh,gw,D], cls [B,D] -> head input. CLS is broadcast lazily per batch to keep
    the cached features at half the size (ViT-L: ~2.5 GB for the 795 train images)."""
    if mode == "patch+cls":
        b, gh, gw, _ = patches.shape
        return torch.cat([patches, cls.view(b, 1, 1, -1).expand(b, gh, gw, -1)], -1)
    return patches


def extract(cfg, backbone, device, split):
    d = cfg["data"]
    ds = NYUDepthLabeled(d["root"], split=split, size=tuple(d.get("size", [476, 644])),
                         max_images=d.get("max_train_images" if split == "train" else "max_val_images"))
    pats, clss, depths = [], [], []
    for x, depth, _ in iterate(make_loader(ds, cfg), device, f"extract {split}", cfg["run"].get("amp", True)):
        o = backbone(x)
        pats.append(o.patches.view(x.shape[0], *o.grid, -1).half().cpu())
        clss.append(o.cls.half().cpu())
        depths.append(depth)
    return torch.cat(pats), torch.cat(clss), torch.cat(depths)


def run(cfg: dict, backbone, out_dir: Path, device: torch.device) -> dict:
    e = cfg["experiment"]
    mode = e.get("features", "patch+cls")
    ptr, ctr, dtr = extract(cfg, backbone, device, "train")
    pte, cte, dte = extract(cfg, backbone, device, "test")
    dim = ptr.shape[-1] * (2 if mode == "patch+cls" else 1)
    torch.manual_seed(cfg["run"].get("seed", 0))
    mn, mx = e.get("min_depth", 1e-3), e.get("max_depth", 10.0)
    head = LinearDepthHead(dim, e.get("n_bins", 256), mn, mx, e.get("upsample", 4)).to(device)
    bs = e.get("batch_size", 8)
    iters = e.get("iterations") or e.get("epochs", 30) * math.ceil(len(ptr) / bs)
    opt = torch.optim.AdamW(head.parameters(), lr=e.get("lr", 1e-3), weight_decay=e.get("weight_decay", 1e-4))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, iters))
    losses = []
    head.train()
    for it in tqdm(range(iters), desc="train depth head", leave=False, mininterval=10):
        idx = torch.randint(0, len(ptr), (bs,))
        f, gt = _combine(ptr[idx].to(device), ctr[idx].to(device), mode), dtr[idx].to(device)
        if torch.rand(()) < 0.5:  # horizontal flip augmentation on features + depth
            f, gt = f.flip(2), gt.flip(-1)
        pred = F.interpolate(head(f), size=gt.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        loss = sig_loss(pred, gt, mn, mx)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        losses.append(loss.item())
    head.eval()
    met = DepthMetrics(mn, mx, eigen_crop=e.get("eigen_crop", True))
    with torch.no_grad():
        for i in range(0, len(pte), bs):
            f = _combine(pte[i:i + bs].to(device), cte[i:i + bs].to(device), mode)
            pred = F.interpolate(head(f), size=dte.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
            for p, g in zip(pred.cpu(), dte[i:i + bs]):
                met.update(p, g)
    torch.save(head.state_dict(), out_dir / "head.pt")
    return met.compute() | {"train_images": len(ptr), "features": mode,
                            "train_loss_last100": float(np.mean(losses[-100:])) if losses else None}
