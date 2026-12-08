"""Exp 3: linear semantic-segmentation probe on frozen patch tokens (Pascal VOC 2012).

Protocol (ASSUMPTION, simplified from DINOv2's 'linear' setting): square resize to image_size,
final normed patch tokens, BatchNorm + 1x1 conv head, logits bilinearly upsampled to the
mask resolution, cross-entropy (ignore 255), AdamW. Evaluate mIoU on VOC val at image_size.
Features are extracted once and kept in RAM as fp16 (cached to disk if cache_dir is set)."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import IGNORE_INDEX, VOC_CLASSES, VOCSegmentation
from ..metrics.segmentation import ConfusionMatrix
from .common import iterate, make_loader

log = logging.getLogger("regvit")


def extract(cfg, backbone, device, split):
    d = cfg["data"]
    size = d.get("image_size", 448)
    max_images = d.get("max_train_images") if split == d.get("train_split", "train") else d.get("max_val_images")
    cache_dir = cfg["run"].get("cache_dir")
    cache = None
    if cache_dir:
        cache = Path(cache_dir) / f"seg_{cfg['model']['name']}_{d.get('year', '2012')}_{split}_{size}_{max_images}.pt"
        if cache.exists():
            log.info("loading cached features %s", cache)
            return torch.load(cache)
    ds = VOCSegmentation(d["root"], split=split, image_size=size, year=d.get("year", "2012"), max_images=max_images)
    feats, masks = [], []
    for x, mask, _ in iterate(make_loader(ds, cfg), device, f"extract {split}", cfg["run"].get("amp", True)):
        o = backbone(x)
        gh, gw = o.grid
        feats.append(o.patches.half().cpu().view(x.shape[0], gh, gw, -1))
        masks.append(mask.to(torch.uint8))
    out = {"feats": torch.cat(feats), "masks": torch.cat(masks)}
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(out, cache)
    return out


class LinearHead(nn.Module):
    def __init__(self, dim, n_cls):
        super().__init__()
        self.bn = nn.BatchNorm2d(dim)
        self.conv = nn.Conv2d(dim, n_cls, 1)

    def forward(self, f):  # f [B,gh,gw,D]
        return self.conv(self.bn(f.permute(0, 3, 1, 2).float()))


def run(cfg: dict, backbone, out_dir: Path, device: torch.device) -> dict:
    d, e = cfg["data"], cfg["experiment"]
    tr = extract(cfg, backbone, device, d.get("train_split", "train"))
    va = extract(cfg, backbone, device, d.get("val_split", "val"))
    n_cls = len(VOC_CLASSES)
    torch.manual_seed(cfg["run"].get("seed", 0))
    head = LinearHead(tr["feats"].shape[-1], n_cls).to(device)
    epochs, bs = e.get("epochs", 30), e.get("batch_size", 16)
    opt = torch.optim.AdamW(head.parameters(), lr=e.get("lr", 1e-3), weight_decay=e.get("weight_decay", 1e-4))
    steps = epochs * int(np.ceil(len(tr["feats"]) / bs))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, steps))
    history = []
    n = len(tr["feats"])
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            f = tr["feats"][idx].to(device)
            m = tr["masks"][idx].to(device).long()
            logits = F.interpolate(head(f), size=m.shape[-2:], mode="bilinear", align_corners=False)
            loss = F.cross_entropy(logits, m, ignore_index=IGNORE_INDEX)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(idx)
        history.append(tot / n)
        if (ep + 1) % max(1, epochs // 5) == 0:
            log.info("seg probe epoch %d/%d loss %.4f", ep + 1, epochs, history[-1])

    head.eval()
    cm = ConfusionMatrix(n_cls, IGNORE_INDEX)
    with torch.no_grad():
        for i in range(0, len(va["feats"]), bs):
            f = va["feats"][i:i + bs].to(device)
            m = va["masks"][i:i + bs].long()
            logits = F.interpolate(head(f), size=m.shape[-2:], mode="bilinear", align_corners=False)
            cm.update(logits.argmax(1).cpu(), m)
    res = cm.compute()
    torch.save(head.state_dict(), out_dir / "head.pt")
    return {"mIoU": res["mIoU"], "pixel_acc": res["pixel_acc"], "per_class_IoU": dict(zip(VOC_CLASSES, res["per_class_IoU"])),
            "train_images": int(n), "val_images": int(len(va["feats"])), "train_loss": history}
