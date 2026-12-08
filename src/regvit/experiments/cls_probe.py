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


def _dataset(cfg, split):
    d = cfg["data"]
    is_train = split == d.get("train_split", "train")
    if d.get("source", "imagefolder") == "hf_stream":
        from ..data.hf_imagenet import HFImageNetStream
        return HFImageNetStream(split=split, image_size=d.get("image_size", 224),
                                max_images=d.get("max_train_images") if is_train else d.get("max_val_images"),
                                seed=cfg["run"].get("seed", 0), repo=d.get("hf_repo", "ILSVRC/imagenet-1k"))
    return ImageFolderCls(d["root"], split=split, image_size=d.get("image_size", 224),
                          max_per_class=d.get("max_per_class") if is_train else d.get("max_val_per_class"))


def extract(cfg, backbone, device, split):
    """Features are cached to <cache_dir>/cls_<...>.pt so the linear-head sweep can be re-run cheaply
    and a finished extraction survives a Colab disconnect."""
    d = cfg["data"]
    cache = None
    if cfg["run"].get("cache_dir"):
        tag = d.get("hf_repo", "imagenet").replace("/", "_") if d.get("source") == "hf_stream" else Path(d["root"]).name
        lim = (d.get("max_train_images"), d.get("max_per_class")) if split == d.get("train_split", "train") else (d.get("max_val_images"), d.get("max_val_per_class"))
        cache = Path(cfg["run"]["cache_dir"]) / f"cls_{tag}_{cfg['model']['name']}_{split}_{d.get('image_size', 224)}_{lim[0]}_{lim[1]}.pt"
        if cache.exists():
            log.info("using cached features %s", cache)
            c = torch.load(cache)
            return c["feats"], c["y"], c["classes"]
    ds = _dataset(cfg, split)
    cls, avg, ys = [], [], []
    for x, y, _ in iterate(make_loader(ds, cfg), device, f"extract {split}", cfg["run"].get("amp", True)):
        o = backbone(x)
        cls.append(o.cls.half().cpu()); avg.append(o.patches.float().mean(1).half().cpu()); ys.append(torch.as_tensor(y))
    cls, avg = torch.cat(cls), torch.cat(avg)
    out = ({"cls": cls, "cls+avg": torch.cat([cls, avg], 1)}, torch.cat(ys), list(ds.classes))
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"feats": out[0], "y": out[1], "classes": out[2]}, cache)
    return out


def train_linear(xtr, ytr, xva, yva, n_cls, lr, epochs, bs, wd, device):
    """Standardised features -> nn.Linear, AdamW + cosine. Features stay on the CPU (fp16) and are
    moved per batch when they are large (full ImageNet with ViT-L CLS+avg is ~5 GB)."""
    xtr, xva = xtr.float() if xtr.numel() < 2e8 else xtr, xva
    mu = xtr.float().mean(0) if xtr.numel() < 2e8 else torch.stack([c.float().mean(0) for c in xtr.split(65536)]).mean(0)
    sd = (xtr.float().std(0) if xtr.numel() < 2e8 else
          torch.stack([((c.float() - mu) ** 2).mean(0) for c in xtr.split(65536)]).mean(0).sqrt()) + 1e-6
    on_gpu = xtr.numel() < 2e8
    mu_d, sd_d = mu.to(device), sd.to(device)
    if on_gpu:
        xtr = xtr.to(device)
    ytr_d = ytr.to(device)
    head = nn.Linear(xtr.shape[1], n_cls).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * ((len(xtr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, steps))
    for _ in range(epochs):
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), bs):
            idx = perm[i:i + bs]
            xb = (xtr[idx.to(xtr.device)].to(device).float() - mu_d) / sd_d
            loss = F.cross_entropy(head(xb), ytr_d[idx.to(device)])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(xva), 8192):
            xb = (xva[i:i + 8192].to(device).float() - mu_d) / sd_d
            correct += int((head(xb).argmax(1).cpu() == yva[i:i + 8192]).sum())
    return correct / len(xva)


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
