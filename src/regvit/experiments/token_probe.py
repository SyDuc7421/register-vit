"""Exp 7: do outlier tokens hold global information? (paper Sec. 2.1, Table 1)

For every image we draw ONE random high-norm patch token and ONE random normal patch token, use each as the
image representation, and train a linear classifier on it; the CLS token is the upper reference.

ASSUMPTIONS: outliers are found in the raw residual stream of the peak block with median + k*MAD (as in
token_norms), with block and threshold calibrated on random train images; the probed features are the final
normed tokens at those positions. Images without an outlier (or without a normal token) are dropped for all
three probes, so they are compared on the same images. lr is picked on a held-out part of train, never on test."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from ..data import ImageFolderCls
from ..metrics.norms import outlier_threshold, per_layer_stats, pick_layer
from .cls_probe import train_linear
from .common import iterate, make_loader

log = logging.getLogger("regvit")


def _dataset(d: dict, split: str):
    if d["source"] == "imagefolder":
        return ImageFolderCls(d["root"], split=split, image_size=d["image_size"])
    from ..data.torchvision_cls import TorchvisionCls
    return TorchvisionCls(d["source"], d["root"], split, d["image_size"])


def pick_tokens(is_out: torch.Tensor, gen: torch.Generator):
    """is_out [B, N] bool -> (random outlier index [B], random normal index [B], both exist [B])."""
    r = torch.rand(is_out.shape, generator=gen)
    return (r.masked_fill(~is_out, -1).argmax(1), r.masked_fill(is_out, -1).argmax(1),
            is_out.any(1) & (~is_out).any(1))


def holdout_split(y: torch.Tensor, frac: float, gen: torch.Generator):
    """Class-stratified split -> (fit indices, held-out indices)."""
    fit, held = [], []
    for c in y.unique():
        idx = torch.nonzero(y == c)[:, 0]
        idx = idx[torch.randperm(len(idx), generator=gen)]
        n = round(len(idx) * frac)
        held.append(idx[:n]); fit.append(idx[n:])
    return torch.cat(fit), torch.cat(held)


def calibrate(cfg, backbone, device, ds) -> tuple[int, float]:
    """Peak block and outlier threshold from a random sample of train images."""
    e = cfg["experiment"]
    idx = np.random.default_rng(cfg["run"].get("seed", 0)).permutation(len(ds))[:e["calib_images"]]
    norms = []
    for x, *_ in iterate(make_loader(Subset(ds, idx.tolist()), cfg), device, "calibrate", cfg["run"].get("amp", True)):
        o = backbone(x, layers="all")
        norms.append(torch.stack([o.layers[i][:, o.n_prefix:].float().norm(dim=-1) for i in sorted(o.layers)], 1).cpu())
    norms = torch.cat(norms).numpy()
    layer = pick_layer("peak", per_layer_stats(norms, e["threshold_k"]))
    return layer, outlier_threshold(norms[:, layer], "mad", e["threshold_k"])


def extract(cfg, backbone, device, ds, layer, thr):
    """-> features {cls [n,D], outlier/normal [draws,n,D]}, labels [n], fraction of images kept."""
    gens = [torch.Generator().manual_seed(s) for s in range(cfg["experiment"]["draws"])]
    cls, out, normal, ys, kept = [], [], [], [], []
    for x, y, _ in iterate(make_loader(ds, cfg), device, "extract", cfg["run"].get("amp", True)):
        o = backbone(x, layers=[layer])
        is_out = (o.layers[layer][:, o.n_prefix:].float().norm(dim=-1) > thr).cpu()
        patches, rows = o.patches.float().cpu(), torch.arange(len(x))
        picks = [pick_tokens(is_out, g) for g in gens]
        ok = picks[0][2]
        cls.append(o.cls.float().cpu()[ok])
        out.append(torch.stack([patches[rows, p[0]][ok] for p in picks]))
        normal.append(torch.stack([patches[rows, p[1]][ok] for p in picks]))
        ys.append(torch.as_tensor(y)[ok]); kept.append(ok)
    feats = {"cls": torch.cat(cls), "outlier": torch.cat(out, 1), "normal": torch.cat(normal, 1)}
    return feats, torch.cat(ys), float(torch.cat(kept).float().mean())


def run(cfg: dict, backbone, out_dir: Path, device: torch.device) -> dict:
    d, e = cfg["data"], cfg["experiment"]
    train, test = _dataset(d, d["train_split"]), _dataset(d, d["test_split"])
    layer, thr = calibrate(cfg, backbone, device, train)
    ftr, ytr, kept_tr = extract(cfg, backbone, device, train, layer, thr)
    fte, yte, kept_te = extract(cfg, backbone, device, test, layer, thr)
    log.info("token probe: block %d, thr %.1f, images with an outlier: train %.1f%%, test %.1f%%",
             layer, thr, 100 * kept_tr, 100 * kept_te)
    if not len(ytr) or not len(yte):
        raise RuntimeError("no image has both an outlier and a normal token; lower experiment.threshold_k")
    n_cls = int(max(ytr.max(), yte.max())) + 1
    metrics = {"peak_layer": layer, "threshold": thr, "kept_train_frac": kept_tr, "kept_test_frac": kept_te,
               "train_images": len(ytr), "test_images": len(yte), "details": {}}
    for name in ("cls", "normal", "outlier"):
        accs, lrs = [], []
        for s in range(e["draws"]):
            torch.manual_seed(s)
            xtr, xte = (ftr[name], fte[name]) if name == "cls" else (ftr[name][s], fte[name][s])
            fit, held = holdout_split(ytr, e["holdout_frac"], torch.Generator().manual_seed(s))

            def probe(xa, ya, xb, yb, lr):
                return train_linear(xa, ya, xb, yb, n_cls, lr, e["epochs"], e["batch_size"], e["weight_decay"], device)

            sweep = {lr: probe(xtr[fit], ytr[fit], xtr[held], ytr[held], lr) for lr in e["lrs"]}
            lrs.append(max(sweep, key=sweep.get))
            accs.append(probe(xtr, ytr, xte, yte, lrs[-1]))
        metrics[f"top1_{name}"] = float(np.mean(accs))
        metrics["details"][name] = {"top1_per_draw": accs, "std": float(np.std(accs)), "best_lr_per_draw": lrs}
        log.info("token probe %s: top1=%.4f +- %.4f (lr %s)", name, np.mean(accs), np.std(accs), lrs)
    return metrics
