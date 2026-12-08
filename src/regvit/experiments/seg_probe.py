"""Linear semantic-segmentation probe on frozen patch tokens (paper Table 2, ADE20k column).

Datasets: `data.dataset: ade20k` (paper) or `voc`.
Protocol (DINOv2 'lin.', simplified; see README for deviations):
  * train: short side -> crop_size, one random crop_size^2 crop per image, final normed patch tokens
    cached to disk (fp16 memmap), BatchNorm + 1x1 conv head, logits bilinearly upsampled to the crop,
    cross-entropy (ignore 255), AdamW + cosine schedule.
  * eval (`eval_mode: slide`): short side -> crop_size, sliding windows of crop_size with stride
    2/3 crop_size, logits averaged, upsampled to the ORIGINAL image size, mIoU at full resolution.
    `eval_mode: square` is the old fast VOC protocol (square resize, mIoU at that size).
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

from ..data import IGNORE_INDEX
from ..data.segmentation import SegDataset
from ..metrics.segmentation import ConfusionMatrix
from ..utils import autocast
from .common import iterate, make_loader, open_memmap_cache

log = logging.getLogger("regvit")


class LinearHead(nn.Module):
    def __init__(self, dim, n_cls):
        super().__init__()
        self.bn = nn.BatchNorm2d(dim)
        self.conv = nn.Conv2d(dim, n_cls, 1)

    def forward(self, f):  # f [B,gh,gw,D]
        return self.conv(self.bn(f.permute(0, 3, 1, 2).float()))


def _cache_train(cfg, backbone, device, ds, S):
    d = cfg["data"]
    p = backbone.patch_size
    g = S // p
    key = (f"seg_{d['dataset']}_{cfg['model']['name']}_{d.get('train_split', 'train')}_{S}_"
           f"{d.get('max_train_images')}_{cfg['run'].get('seed', 0)}")
    cache_dir = cfg["run"].get("cache_dir") or (Path(cfg["run"]["results_dir"]) / "_cache")
    arr, done = open_memmap_cache(cache_dir, key, {"feats": (len(ds), g, g, backbone.embed_dim), "masks": (len(ds), S, S)},
                                  {"feats": np.float16, "masks": np.uint8})
    if done.exists():
        log.info("using cached train features %s", done.parent)
        return arr
    i = 0
    for x, mask, _ in iterate(make_loader(ds, cfg), device, "extract train", cfg["run"].get("amp", True)):
        o = backbone(x)
        b = x.shape[0]
        arr["feats"][i:i + b] = o.patches.view(b, g, g, -1).half().cpu().numpy()
        arr["masks"][i:i + b] = mask.clamp(0, 255).to(torch.uint8).numpy()
        i += b
    for a in arr.values():
        a.flush()
    done.touch()
    return arr


def _train_head(cfg, arr, n_cls, device):
    e = cfg["experiment"]
    torch.manual_seed(cfg["run"].get("seed", 0))
    n = arr["feats"].shape[0]
    head = LinearHead(arr["feats"].shape[-1], n_cls).to(device)
    bs = e.get("batch_size", 16)
    iters = e.get("iterations") or e.get("epochs", 10) * math.ceil(n / bs)
    opt = torch.optim.AdamW(head.parameters(), lr=e.get("lr", 1e-3), weight_decay=e.get("weight_decay", 1e-4))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, iters))
    rng = np.random.default_rng(cfg["run"].get("seed", 0))
    losses, perm, pos = [], rng.permutation(n), 0
    head.train()
    for it in tqdm(range(iters), desc="train seg head", leave=False, mininterval=10):
        if pos + bs > n:
            perm, pos = rng.permutation(n), 0
        idx = np.sort(perm[pos:pos + bs]); pos += bs
        f = torch.from_numpy(np.asarray(arr["feats"][idx])).to(device)
        m = torch.from_numpy(np.asarray(arr["masks"][idx]).astype(np.int64)).to(device)
        logits = F.interpolate(head(f), size=m.shape[-2:], mode="bilinear", align_corners=False)
        loss = F.cross_entropy(logits, m, ignore_index=IGNORE_INDEX)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        losses.append(loss.item())
        if (it + 1) % max(1, iters // 5) == 0:
            log.info("seg head iter %d/%d loss %.4f", it + 1, iters, float(np.mean(losses[-100:])))
    return head.eval(), losses


@torch.no_grad()
def _slide_logits(backbone, head, img, S, stride, n_cls, amp, device):
    """img [1,3,H,W] (short side == S) -> logits [n_cls,H,W] averaged over sliding windows."""
    _, _, H, W = img.shape
    ys = list(range(0, max(H - S, 0) + 1, stride)) + ([H - S] if (H - S) % stride else [])
    xs = list(range(0, max(W - S, 0) + 1, stride)) + ([W - S] if (W - S) % stride else [])
    crops, pos = [], []
    for y in sorted(set(ys)):
        for x in sorted(set(xs)):
            crops.append(img[:, :, y:y + S, x:x + S]); pos.append((y, x))
    out = torch.zeros(n_cls, H, W, device=device)
    cnt = torch.zeros(1, H, W, device=device)
    for i in range(0, len(crops), 8):
        batch = torch.cat(crops[i:i + 8]).to(device)
        with autocast(device, amp):
            o = backbone(batch)
        g = S // backbone.patch_size
        lg = F.interpolate(head(o.patches.view(batch.shape[0], g, g, -1)), size=(S, S), mode="bilinear", align_corners=False)
        for j, (y, x) in enumerate(pos[i:i + 8]):
            out[:, y:y + S, x:x + S] += lg[j].float(); cnt[:, y:y + S, x:x + S] += 1
    return out / cnt


def run(cfg: dict, backbone, out_dir: Path, device: torch.device) -> dict:
    d, e = cfg["data"], cfg["experiment"]
    name = d.get("dataset", "voc")
    S = d.get("crop_size", d.get("image_size", 448))
    S -= S % backbone.patch_size
    eval_mode = e.get("eval_mode", "slide")
    train_mode = "square" if eval_mode == "square" else "train_crop"
    common = dict(root=d["root"], size=S, seed=cfg["run"].get("seed", 0), year=d.get("year", "2012"))
    tr = SegDataset(name, split=d.get("train_split", "train"), mode=train_mode, max_images=d.get("max_train_images"), **common)
    arr = _cache_train(cfg, backbone, device, tr, S)
    head, losses = _train_head(cfg, arr, tr.num_classes, device)

    va = SegDataset(name, split=d.get("val_split", "val"), mode="eval_full" if eval_mode == "slide" else "square",
                    max_images=d.get("max_val_images"), **common)
    cm = ConfusionMatrix(tr.num_classes, IGNORE_INDEX)
    amp = cfg["run"].get("amp", True)
    with torch.no_grad():
        if eval_mode == "slide":
            stride = int(e.get("slide_stride", S * 2 // 3))
            for x, mask, _ in tqdm(make_loader(va, cfg, batch_size=1), desc="eval slide", leave=False, mininterval=10):
                lg = _slide_logits(backbone, head, x, S, stride, tr.num_classes, amp, device)
                lg = F.interpolate(lg[None], size=mask.shape[-2:], mode="bilinear", align_corners=False)[0]
                cm.update(lg.argmax(0).cpu(), mask[0])
        else:
            for x, mask, _ in iterate(make_loader(va, cfg), device, "eval", amp):
                o = backbone(x)
                g = S // backbone.patch_size
                lg = F.interpolate(head(o.patches.view(x.shape[0], g, g, -1)), size=mask.shape[-2:], mode="bilinear", align_corners=False)
                cm.update(lg.argmax(1).cpu(), mask)
    res = cm.compute()
    torch.save(head.state_dict(), out_dir / "head.pt")
    return {"mIoU": res["mIoU"], "pixel_acc": res["pixel_acc"], "dataset": name, "eval_mode": eval_mode, "crop_size": S,
            "per_class_IoU": dict(zip(tr.class_names, res["per_class_IoU"])),
            "train_images": len(tr), "val_images": len(va),
            "train_loss_last100": float(np.mean(losses[-100:])) if losses else None}
