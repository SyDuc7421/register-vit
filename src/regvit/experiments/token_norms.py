"""Exp 1: high-norm outlier tokens (paper Sec. 2.1-2.2, Fig. 3, 4a, 5a).

For every image we record the L2 norm of every patch token in the raw residual stream after
each block, the final (LayerNorm-ed) patch tokens, CLS/register norms, and the 4-neighbour
cosine similarity of the patch embeddings.

IMPORTANT (found while testing on real DINOv2 weights): the final LayerNorm squashes norms, so
outliers are nearly invisible in x_norm_patchtokens of S/B/L (max/median ~1.2-1.9) but very clear
in the raw residual stream of late blocks (ViT-B block 8: ~50x median, gone with registers).
`norm_layer: peak` (default) therefore measures outliers in the late block with the largest
max/median ratio; `null` uses the final normed output; an int picks a block."""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..data import VOCSegmentation
from ..metrics.norms import (bimodality_coefficient, hist_bins, neighbor_cosine, outlier_threshold,
                             per_layer_stats, pick_layer)
from .common import downsample_mask, iterate, make_loader


def run(cfg: dict, backbone, out_dir: Path, device: torch.device) -> dict:
    d, e = cfg["data"], cfg["experiment"]
    ds = VOCSegmentation(d["root"], split=d.get("split", "val"), image_size=d.get("image_size", 448),
                         year=d.get("year", "2012"), max_images=d.get("max_images"))
    loader = make_loader(ds, cfg)
    k = e.get("threshold_k", 5.0)

    final_normed, layers, nbr, fg, cls_n, reg_n, ids = [], [], [], [], [], [], []
    for x, mask, iid in iterate(loader, device, "token_norms", cfg["run"].get("amp", True)):
        o = backbone(x, layers="all", return_patch_embed=True)
        final_normed.append(o.patches.float().norm(dim=-1).cpu())
        layers.append(torch.stack([o.layers[i][:, o.n_prefix:].float().norm(dim=-1)
                                   for i in sorted(o.layers)], 1).half().cpu())
        cls_n.append(o.cls.float().norm(dim=-1).cpu())
        reg_n.append(o.registers.float().norm(dim=-1).cpu())
        nbr.append(neighbor_cosine(o.patch_embed, o.grid).cpu())
        m = downsample_mask(mask, o.grid).flatten(1)
        fg.append(((m != 0) & (m != 255)).cpu())
        ids += list(iid)
        grid = o.grid

    final_normed = torch.cat(final_normed).numpy()
    layers = torch.cat(layers).numpy()                    # [n, L, N] fp16
    nbr, fg = torch.cat(nbr).numpy(), torch.cat(fg).numpy()
    cls_n, reg_n = torch.cat(cls_n).numpy(), torch.cat(reg_n).numpy()

    stats = per_layer_stats(layers, k)
    li = pick_layer(e.get("norm_layer", "peak"), stats, e.get("peak_search_from", 0.5))
    norms = final_normed if li is None else layers[:, li].astype(np.float32)
    thr = outlier_threshold(norms, e.get("threshold", "mad"), k)
    out = norms > thr
    worst = max(stats[len(stats) // 2:], key=lambda r: r["max_over_median"])
    metrics = {
        "num_images": len(ids), "grid": list(grid),
        "norm_source": "final_normed" if li is None else f"raw_block_{li}",
        "threshold": thr,
        "norm_median": float(np.median(norms)), "norm_p99": float(np.percentile(norms, 99)),
        "norm_max": float(norms.max()), "max_over_median": float(norms.max() / np.median(norms)),
        "bimodality_coef": bimodality_coefficient(norms),
        "outlier_frac": float(out.mean()),
        "images_with_outlier_frac": float((out.sum(1) > 0).mean()),
        "outliers_per_image_mean": float(out.sum(1).mean()),
        "nbr_cos_outlier": float(nbr[out].mean()) if out.any() else None,
        "nbr_cos_normal": float(nbr[~out].mean()),
        "outlier_in_background_frac": float((~fg[out]).mean()) if out.any() else None,
        "background_frac_all": float((~fg).mean()),
        "final_normed_max_over_median": float(final_normed.max() / np.median(final_normed)),
        "peak_layer": worst["layer"], "peak_layer_max_over_median": worst["max_over_median"],
        "cls_norm_mean": float(cls_n.mean()),
        "register_norm_mean": reg_n.mean(0).tolist() if reg_n.size else [],
        "per_layer": stats,
    }
    np.savez_compressed(out_dir / "norms.npz", final=norms.astype(np.float16), final_normed=final_normed.astype(np.float16),
                        nbr_cos=nbr.astype(np.float16), fg=fg, cls=cls_n, registers=reg_n,
                        layers=layers[: e.get("save_layer_images", 200)], threshold=thr, grid=np.array(grid),
                        ids=np.array(ids))
    _figures(norms, layers, thr, grid, out_dir, cfg["model"]["name"], metrics["norm_source"], e.get("n_vis", 8))
    return metrics


def _figures(norms, layers, thr, grid, out_dir, name, source, n_vis):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.hist(norms.ravel(), bins=hist_bins(norms), log=True, color="#4C72B0")
    ax.axvline(thr, color="crimson", ls="--", label=f"thr={thr:.1f}")
    ax.set_xlabel(f"patch token L2 norm ({source})"); ax.set_ylabel("count (log)")
    ax.set_title(name); ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "norm_hist.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    sub = layers[:200].astype(np.float32)
    ax.boxplot([sub[:, i].ravel() for i in range(sub.shape[1])], showfliers=True, flierprops={"markersize": 1})
    ax.set_yscale("log"); ax.set_xlabel("block (1-based)"); ax.set_ylabel("patch norm (raw residual)")
    ax.set_title(f"{name}: norms per block")
    fig.tight_layout(); fig.savefig(out_dir / "norm_per_layer.png", dpi=150); plt.close(fig)

    n = min(n_vis, len(norms))
    if n:
        fig, axes = plt.subplots(1, n, figsize=(2 * n, 2.2))
        axes = np.atleast_1d(axes)
        for i in range(n):
            axes[i].imshow(norms[i].reshape(grid), cmap="viridis"); axes[i].axis("off")
        fig.suptitle(f"{name}: patch-norm maps ({source})"); fig.tight_layout()
        fig.savefig(out_dir / "norm_maps.png", dpi=120); plt.close(fig)
