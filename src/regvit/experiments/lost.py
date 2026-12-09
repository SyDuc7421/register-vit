"""Exp 4: unsupervised object discovery with LOST (Simeoni et al., BMVC 2021), metric CorLoc
(paper Table 3). Re-implemented from the LOST paper/code:
  A = F F^T over patch features F (default: last-layer keys, heads concatenated)
  degree = (A > 0).sum(1); seed = argmin degree
  potentials = k lowest-degree patches; similars = potentials with A[seed] > 0
  mask = A[similars].sum(0) > 0; box = bbox of the connected component containing the seed.
ASSUMPTIONS: max_side=null (default) keeps full resolution like LOST (cropped to a multiple of 14); the paper's
exact feature choice for DINOv2 is configurable via experiment.features (k|q|v|tokens)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import scipy.ndimage
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..data import VOCBoxes
from ..data.coco20k import COCO20kBoxes
from ..data.transforms import denormalize
from ..metrics.detection import corloc_hit
from ..metrics.norms import outlier_threshold
from .common import iterate, make_loader


def gram(feats: torch.Tensor, bias="none") -> torch.Tensor:
    """Patch-similarity matrix. The registers paper (Sec. 3.3) uses DINOv2 keys and says it
    'manually add[s] a bias to the gram matrix' without giving the value. Raw DINOv2 keys share a
    large common component, so A > 0 everywhere and plain LOST returns the whole image (verified on
    VOC12 with S/B). Options (ASSUMPTION: none of them is confirmed to be the paper's):
      none       - plain F F^T (original LOST)
      center     - subtract the per-image mean feature first (default)
      mean       - subtract the mean of A
      median     - subtract the median of A
      cos_mean   - cosine similarity minus its mean
      cos_center - cosine similarity of centred features
      q<float>   - subtract the q-quantile of F F^T, e.g. 'q0.3' (default; a per-image bias)
      <float>    - add this constant to F F^T
    Found on VOC12 (150 imgs, CPU check): with q0.3, ViT-L CorLoc 0.21 -> 0.57 with registers
    (paper: 40.2 -> 60.0). Plain F F^T gives a full-image box for every model."""
    f = feats.float()
    if bias in ("center", "cos_center"):
        f = f - f.mean(0, keepdim=True)
    if bias in ("cos_mean", "cos_center"):
        f = F.normalize(f, dim=-1)
    with torch.autocast(f.device.type, enabled=False):  # keep fp32: autocast would make A half
        A = f @ f.t()
    if bias in ("mean", "cos_mean"):
        A = A - A.mean()
    elif bias == "median":
        A = A - A.median()
    elif isinstance(bias, str) and bias.startswith("q"):
        flat = A.flatten()
        if flat.numel() > 1_000_000:  # torch.quantile size limit
            flat = flat[torch.randperm(flat.numel(), device=flat.device)[:1_000_000]]
        A = A - torch.quantile(flat, float(bias[1:]))
    elif isinstance(bias, (int, float)) and not isinstance(bias, bool):
        A = A + float(bias)
    elif bias not in ("none", "center", "cos_center", None) and not (isinstance(bias, str) and bias.startswith("q")):
        raise ValueError(f"unknown gram bias {bias!r}")
    return A


def lost_box(feats: torch.Tensor, grid: tuple[int, int], patch: int, k_patches: int = 100, gram_bias="none"):
    """feats [N, C] for one image -> (box xyxy in pixels, seed index, mask [gh,gw])."""
    h, w = grid
    A = gram(feats, gram_bias)
    degree = (A > 0).sum(-1)
    # a patch that is not even positively correlated with itself (possible once a bias is added)
    # cannot seed a region; push it to the end of the ordering.
    degree = torch.where(A.diag() > 0, degree, torch.full_like(degree, A.shape[0] + 1))
    order = torch.argsort(degree, stable=True)
    seed = int(order[0])
    potentials = order[:k_patches]
    similars = potentials[A[seed, potentials] > 0.0]
    M = A[similars, :].sum(0).view(h, w)
    mask = (M > 0).cpu().numpy()
    labeled, _ = scipy.ndimage.label(mask)
    sy, sx = divmod(seed, w)
    cc = labeled[sy, sx]
    if cc == 0:
        ys, xs = np.array([sy]), np.array([sx])
    else:
        ys, xs = np.where(labeled == cc)
    box = np.array([xs.min() * patch, ys.min() * patch, (xs.max() + 1) * patch, (ys.max() + 1) * patch], dtype=np.float32)
    return box, seed, labeled == cc if cc else mask


def run(cfg: dict, backbone, out_dir: Path, device: torch.device) -> dict:
    d, e = cfg["data"], cfg["experiment"]
    dataset = d.get("dataset", "voc")
    if dataset == "coco20k":
        ds = COCO20kBoxes(d["root"], max_side=d.get("max_side"), patch_size=backbone.patch_size,
                          max_images=d.get("max_images"))
        tag = "COCO20k"
    else:
        ds = VOCBoxes(d["root"], split=d.get("split", "trainval"), max_side=d.get("max_side"),
                      patch_size=backbone.patch_size, year=d.get("year", "2012"), max_images=d.get("max_images"))
        tag = f"VOC{d.get('year', '2012')} {d.get('split', 'trainval')}"
    loader = make_loader(ds, cfg, batch_size=1)
    which = e.get("features", "k")
    biases = e.get("gram_bias", "center")
    biases = biases if isinstance(biases, list) else [biases]
    main_bias = biases[0]
    hits, preds, ids, vis = [], [], [], []
    sweep = {str(b): [] for b in biases}
    seed_out = {str(b): [] for b in biases}
    for x, boxes, iid in iterate(loader, device, "LOST", cfg["run"].get("amp", True)):
        o = backbone(x, layers="all", return_qkv=which in ("k", "q", "v"))
        P = o.n_prefix
        # high-norm outliers of this image: late block with the largest max/median norm ratio
        L = backbone.depth
        norms = torch.stack([o.layers[i][0, P:].float().norm(dim=-1) for i in range(L // 2, L)])
        ratio = norms.max(1).values / norms.median(1).values
        nrm = norms[int(ratio.argmax())].cpu().numpy()
        is_out = nrm > outlier_threshold(nrm, "mad", e.get("threshold_k", 5.0))
        if which == "tokens":
            f = o.patches[0]
        else:
            t = {"k": o.k, "q": o.q, "v": o.v}[which][0]       # [H,T,d]
            f = t[:, P:].permute(1, 0, 2).reshape(t.shape[1] - P, -1)
        gt = boxes[0].numpy()
        for b in biases:
            bx, sd, _ = lost_box(f, o.grid, backbone.patch_size, e.get("k_patches", 100), b)
            sweep[str(b)].append(corloc_hit(bx, gt, e.get("iou_thr", 0.5)))
            seed_out[str(b)].append(bool(is_out[sd]))
            if b == main_bias:
                box, hit = bx, sweep[str(b)][-1]
        hits.append(hit); preds.append(box); ids.append(iid[0])
        if len(vis) < e.get("n_vis", 8):
            vis.append((denormalize(x[0]), box, gt, hit))
    _figure(vis, out_dir / "lost_examples.png", cfg["model"]["name"])
    np.savez_compressed(out_dir / "lost_preds.npz", boxes=np.stack(preds) if preds else np.zeros((0, 4)),
                        hits=np.array(hits), ids=np.array(ids))
    return {"corloc": float(np.mean(hits)) if hits else 0.0, "num_images": len(hits), "features": which, "gram_bias": str(main_bias),
            "corloc_by_gram_bias": {k: float(np.mean(v)) for k, v in sweep.items()},
            "seed_on_outlier": float(np.mean(seed_out[str(main_bias)])) if hits else 0.0,
            "seed_on_outlier_by_gram_bias": {k: float(np.mean(v)) for k, v in seed_out.items()},
            "dataset": tag}


def _figure(vis, path, name):
    if not vis:
        return
    n = len(vis)
    fig, axes = plt.subplots(1, n, figsize=(2.4 * n, 2.6))
    axes = np.atleast_1d(axes)
    for ax, (img, box, gt, hit) in zip(axes, vis):
        ax.imshow(img); ax.axis("off")
        for g in gt:
            ax.add_patch(plt.Rectangle(g[:2], g[2] - g[0], g[3] - g[1], fill=False, ec="lime", lw=1.5))
        ax.add_patch(plt.Rectangle(box[:2], box[2] - box[0], box[3] - box[1], fill=False,
                                   ec="red" if not hit else "yellow", lw=2))
    fig.suptitle(f"{name}: LOST (green GT, yellow hit / red miss)")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
