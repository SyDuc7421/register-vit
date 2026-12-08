"""Exp 2: last-layer attention maps (paper Fig. 1, 9, 10) + simple quantitative scores.

Scores per image (CLS -> patch attention, averaged over heads, renormalised over patches):
  * entropy (nats) and normalised entropy (/log N): peaky artifact attention -> low entropy
  * top1pct_mass: share of attention on the top 1% patches
  * fg_mass: share of attention on ground-truth foreground patches (VOC mask), vs fg_area
  * outlier_mass: share on high-norm outlier patches, measured in the raw residual stream of the
    'peak' late block like token_norms (threshold = median + k*MAD of this model)
  * register_mass: share of the full CLS attention row that goes to register tokens
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..data import VOCSegmentation
from ..data.transforms import denormalize
from ..metrics.norms import outlier_threshold, per_layer_stats, pick_layer
from .common import downsample_mask, iterate, make_loader


def run(cfg: dict, backbone, out_dir: Path, device: torch.device) -> dict:
    d, e = cfg["data"], cfg["experiment"]
    ds = VOCSegmentation(d["root"], split=d.get("split", "val"), image_size=d.get("image_size", 448),
                         year=d.get("year", "2012"), max_images=d.get("max_images"))
    loader = make_loader(ds, cfg)
    n_vis = e.get("n_vis", 12)

    rows = {k: [] for k in ["entropy", "norm_entropy", "top1pct_mass", "fg_mass", "fg_area",
                            "register_mass", "norms"]}
    vis_maps, vis_heads, vis_imgs, vis_ids = [], [], [], []
    for x, mask, iid in iterate(loader, device, "attention", cfg["run"].get("amp", True)):
        o = backbone(x, layers="all", return_attn=True)
        P = o.n_prefix
        row = o.attn[:, :, 0, :].float()                      # [B,H,T]
        register_mass = row[:, :, 1:P].sum(-1).mean(1)        # [B]
        a = row[:, :, P:]                                     # [B,H,N]
        a_heads = a / a.sum(-1, keepdim=True)
        a_mean = a_heads.mean(1)                              # [B,N]
        N = a_mean.shape[1]
        ent = -(a_mean * (a_mean + 1e-12).log()).sum(-1)
        k = max(1, int(round(0.01 * N)))
        top = a_mean.topk(k, dim=-1).values.sum(-1)
        m = downsample_mask(mask.to(a.device), o.grid).flatten(1)
        fgm = ((m != 0) & (m != 255)).float()
        rows["entropy"].append(ent.cpu()); rows["norm_entropy"].append((ent / np.log(N)).cpu())
        rows["top1pct_mass"].append(top.cpu()); rows["fg_mass"].append((a_mean * fgm).sum(-1).cpu())
        rows["fg_area"].append(fgm.mean(-1).cpu()); rows["register_mass"].append(register_mass.cpu())
        rows["norms"].append(torch.stack([o.layers[i][:, P:].float().norm(dim=-1)
                                          for i in sorted(o.layers)], 1).half().cpu())
        if len(vis_ids) < n_vis:
            take = min(n_vis - len(vis_ids), x.shape[0])
            vis_maps.append(a_mean[:take].view(take, *o.grid).cpu())
            vis_heads.append(a_heads[:take].view(take, -1, *o.grid).cpu())
            vis_imgs += [denormalize(x[j]) for j in range(take)]
            vis_ids += list(iid[:take])
        attn_cpu = a_mean.cpu()
        rows.setdefault("_attn", []).append(attn_cpu)

    cat = {k: torch.cat(v).numpy() for k, v in rows.items()}
    li = pick_layer(e.get("norm_layer", "peak"), per_layer_stats(cat["norms"], e.get("threshold_k", 5.0)))
    norms = cat["norms"][:, li if li is not None else -1].astype("float32")
    thr = outlier_threshold(norms, e.get("threshold", "mad"), e.get("threshold_k", 5.0))
    out = norms > thr
    outlier_mass = (cat["_attn"] * out).sum(-1)
    has_fg = cat["fg_area"] > 0
    metrics = {
        "num_images": int(len(cat["entropy"])),
        "entropy": float(cat["entropy"].mean()),
        "norm_entropy": float(cat["norm_entropy"].mean()),
        "top1pct_mass": float(cat["top1pct_mass"].mean()),
        "fg_mass": float(cat["fg_mass"][has_fg].mean()) if has_fg.any() else None,
        "fg_area": float(cat["fg_area"][has_fg].mean()) if has_fg.any() else None,
        "fg_mass_over_area": float((cat["fg_mass"][has_fg] / cat["fg_area"][has_fg]).mean()) if has_fg.any() else None,
        "outlier_mass": float(outlier_mass.mean()),
        "outlier_threshold": thr, "outlier_norm_source": f"raw_block_{li if li is not None else 'last'}",
        "register_mass": float(cat["register_mass"].mean()),
    }
    if vis_ids:
        maps = torch.cat(vis_maps).numpy()
        heads = torch.cat(vis_heads).numpy()
        np.savez_compressed(out_dir / "attn_vis.npz", maps=maps.astype(np.float16),
                            heads=heads.astype(np.float16), ids=np.array(vis_ids),
                            images=(np.stack(vis_imgs) * 255).astype(np.uint8))
        _figure(vis_imgs, maps, out_dir / "attention.png", cfg["model"]["name"])
    return metrics


def _figure(imgs, maps, path, name):
    n = len(imgs)
    fig, axes = plt.subplots(2, n, figsize=(2 * n, 4.2))
    axes = np.array(axes).reshape(2, n)
    for i in range(n):
        axes[0, i].imshow(imgs[i]); axes[0, i].axis("off")
        axes[1, i].imshow(maps[i], cmap="inferno"); axes[1, i].axis("off")
    fig.suptitle(f"{name}: CLS attention, last layer (mean over heads)")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
