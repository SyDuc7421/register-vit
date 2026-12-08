"""Exp 5 (optional): linear classification probe on frozen features (paper Table 2, ImageNet col).
Features: CLS token, and CLS concatenated with the mean patch token (DINOv2 linear-eval style).
Linear head trained with AdamW on cached features; a small lr sweep picks the best on val.
ASSUMPTION: like many linear-probe codebases we select lr on the val split (no held-out split)."""
from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import ImageFolderCls
from .common import iterate, make_loader

log = logging.getLogger("regvit")


def extract(cfg, backbone, device, split):
    d = cfg["data"]
    ds = ImageFolderCls(d["root"], split=split, image_size=d.get("image_size", 224),
                        max_per_class=d.get("max_per_class") if split == d.get("train_split", "train") else d.get("max_val_per_class"))
    cls, avg, ys = [], [], []
    for x, y, _ in iterate(make_loader(ds, cfg), device, f"extract {split}", cfg["run"].get("amp", True)):
        o = backbone(x)
        cls.append(o.cls.float().cpu()); avg.append(o.patches.float().mean(1).cpu()); ys.append(y)
    cls, avg = torch.cat(cls), torch.cat(avg)
    return {"cls": cls, "cls+avg": torch.cat([cls, avg], 1)}, torch.cat(ys), ds.classes


def train_linear(xtr, ytr, xva, yva, n_cls, lr, epochs, bs, wd, device):
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    xtr, xva = ((xtr - mu) / sd).to(device), ((xva - mu) / sd).to(device)
    ytr, yva = ytr.to(device), yva.to(device)
    head = nn.Linear(xtr.shape[1], n_cls).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * ((len(xtr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, steps))
    for _ in range(epochs):
        perm = torch.randperm(len(xtr), device=device)
        for i in range(0, len(xtr), bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(head(xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        return float((head(xva).argmax(1) == yva).float().mean())


def run(cfg: dict, backbone, out_dir: Path, device: torch.device) -> dict:
    d, e = cfg["data"], cfg["experiment"]
    ftr, ytr, classes = extract(cfg, backbone, device, d.get("train_split", "train"))
    fva, yva, _ = extract(cfg, backbone, device, d.get("val_split", "val"))
    torch.manual_seed(cfg["run"].get("seed", 0))
    results = {}
    for name in ftr:
        accs = {lr: train_linear(ftr[name], ytr, fva[name], yva, len(classes), lr, e.get("epochs", 50),
                                 e.get("batch_size", 256), e.get("weight_decay", 1e-4), device)
                for lr in e.get("lrs", [1e-3, 3e-3, 1e-2])}
        best = max(accs, key=accs.get)
        results[name] = {"top1": accs[best], "best_lr": best, "sweep": {str(k): v for k, v in accs.items()}}
        log.info("cls probe %s: top1=%.4f (lr=%g)", name, accs[best], best)
    return {"top1_cls": results["cls"]["top1"], "top1_cls+avg": results["cls+avg"]["top1"],
            "details": results, "num_classes": len(classes), "train_images": len(ytr), "val_images": len(yva)}
