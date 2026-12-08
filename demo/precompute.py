"""Precompute real DINOv2 outputs for the interactive demo (demo/index.html).

Runs on CPU in a few minutes. For each image and each model it stores, on a 32x32 patch grid (448 px):
  - per-block norm of the raw residual stream, as a ratio to that block's median (log2, uint8)
  - CLS attention of the last block (mean over heads) + attention mass on registers
  - attention of each register token to the patches (models with registers)
  - PCA (3 comps -> RGB) of the final normalised patch tokens
  - LOST box/seed (last-block keys, gram bias q0.3, as in experiments/lost.py)
Writes demo/data.js (window.DEMO_DATA = {...}) so index.html also works from file://.

Usage: python demo/precompute.py IMG1.jpg IMG2.jpg ... [--models dinov2_vitb14,dinov2_vitb14_reg,...]
"""
from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from regvit.data.transforms import normalize
from regvit.experiments.lost import lost_box
from regvit.metrics.norms import neighbor_cosine, outlier_threshold
from regvit.models.backbone import load_backbone

SIZE, PATCH = 448, 14


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode()


def enc_ratio(r: np.ndarray) -> np.ndarray:
    # log2(ratio) in [-1, 6]  ->  [0, 255]   (ratio 0.5x .. 64x the block median)
    return np.round(np.clip((np.log2(np.maximum(r, 1e-6)) + 1) / 7, 0, 1) * 255)


def enc01(a: np.ndarray) -> np.ndarray:
    a = a - a.min()
    return np.round(a / max(a.max(), 1e-12) * 255)


def jpeg(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@torch.no_grad()
def run_model(name, imgs, backend):
    bb = load_backbone(name, backend=backend)
    L, R = bb.depth, bb.num_registers
    per_img, all_peak_norms, layer_ratio = [], [], []
    for img in imgs:
        x = normalize(img).unsqueeze(0)
        o = bb(x, layers="all", return_attn=True, return_qkv=True, return_patch_embed=True)
        P = o.n_prefix
        norms = np.stack([o.layers[i][0, P:].float().norm(dim=-1).numpy() for i in range(L)])  # [L,N]
        med = np.median(norms, axis=1, keepdims=True)
        ratio = norms / med
        layer_ratio.append(ratio.max(1))
        attn = o.attn[0].mean(0)                       # [T,T]
        cls_attn = attn[0, P:].numpy()
        reg_attn = attn[1:P, P:].numpy() if R else np.zeros((0, cls_attn.size))
        cls_on_reg = attn[0, 1:P].numpy().tolist()
        feats = o.patches[0].float()
        f = feats - feats.mean(0)
        _, _, V = torch.pca_lowrank(f, q=3, center=False)
        pc = (f @ V[:, :3]).numpy()
        pc = np.stack([enc01(np.clip(c, *np.percentile(c, [1, 99]))) for c in pc.T], 1)
        k = o.k[0][:, P:].permute(1, 0, 2).reshape(-1, o.k.shape[-1] * o.k.shape[1])
        box, seed, _ = lost_box(k, o.grid, PATCH, 100, "q0.3")
        nc = neighbor_cosine(o.patch_embed, o.grid)[0].numpy()
        per_img.append(dict(norms=norms, ratio=ratio, cls_attn=cls_attn, reg_attn=reg_attn,
                            cls_on_reg=cls_on_reg, cls_on_cls=float(attn[0, 0]), pca=pc,
                            box=(box / PATCH).astype(int).tolist(), seed=int(seed), nbr_cos=nc,
                            reg_norms=[float(v) for v in o.layers[L - 1][0, 1:P].float().norm(dim=-1)],
                            cls_norm=float(o.layers[L - 1][0, 0].float().norm())))
    lr = np.mean(layer_ratio, 0)
    peak = int(L // 2 + np.argmax(lr[L // 2:]))
    return bb, per_img, peak, lr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--models", default="dinov2_vitb14,dinov2_vitb14_reg,dinov2_vitl14,dinov2_vitl14_reg")
    ap.add_argument("--backend", default="local")
    ap.add_argument("--out", default=str(Path(__file__).with_name("data.js")))
    a = ap.parse_args()
    imgs = [Image.open(p).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC) for p in a.images]
    data = {"size": SIZE, "patch": PATCH, "grid": SIZE // PATCH,
            "images": [{"name": Path(p).stem, "src": jpeg(im)} for p, im in zip(a.images, imgs)],
            "models": {}}
    for name in a.models.split(","):
        print("running", name, flush=True)
        bb, per, peak, lr = run_model(name, imgs, a.backend)
        # outliers are defined at the peak block of the model WITHOUT registers (same block index
        # is used for its pair so the two are compared at the same depth)
        pair_peak = data["models"].get(name.replace("_reg", ""), {}).get("peak", peak)
        use = pair_peak if name.endswith("_reg") else peak
        pooled = np.concatenate([p["norms"][use] for p in per])
        thr = outlier_threshold(pooled, "mad", 5.0)
        hist_edges = np.logspace(np.log10(max(pooled.min(), 1e-3)), np.log10(pooled.max() * 1.01), 41)
        hist, _ = np.histogram(pooled, hist_edges)
        nb_out, nb_norm, out_cnt = [], [], 0
        for p in per:
            m = p["norms"][use] > thr
            out_cnt += int(m.sum())
            nb_out += p["nbr_cos"][m].tolist(); nb_norm += p["nbr_cos"][~m].tolist()
        data["models"][name] = {
            "depth": bb.depth, "registers": bb.num_registers, "dim": bb.embed_dim, "peak": use,
            "layer_max_ratio": [round(float(v), 2) for v in lr],
            "threshold": round(float(thr), 2),
            "hist": {"edges": [round(float(e), 3) for e in hist_edges], "counts": hist.tolist()},
            "outlier_frac": round(out_cnt / pooled.size, 4),
            "nbr_cos_outlier": round(float(np.mean(nb_out)), 3) if nb_out else None,
            "nbr_cos_normal": round(float(np.mean(nb_norm)), 3),
            "per_image": [{
                "ratio": b64(enc_ratio(p["ratio"]).ravel()),          # [L*N]
                "outliers": [int(i) for i in np.where(p["norms"][use] > thr)[0]],
                "cls_attn": b64(enc01(p["cls_attn"])), "cls_attn_max": float(p["cls_attn"].max()),
                "reg_attn": [b64(enc01(r)) for r in p["reg_attn"]],
                "cls_on_reg": [round(v, 4) for v in p["cls_on_reg"]], "cls_on_cls": round(p["cls_on_cls"], 4),
                "pca": b64(p["pca"].ravel()), "box": p["box"], "seed": p["seed"],
                "reg_norms": [round(v, 1) for v in p["reg_norms"]], "cls_norm": round(p["cls_norm"], 1),
            } for p in per]}
        print(f"  peak block {use}, thr {thr:.1f}, outliers {out_cnt}/{pooled.size}", flush=True)
        del bb
    Path(a.out).write_text("window.DEMO_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print("wrote", a.out, Path(a.out).stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
