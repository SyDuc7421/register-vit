"""Generic semantic-segmentation dataset (Pascal VOC 2012 and ADE20k) with three modes.

  square     : resize image+mask to S x S (fast, legacy VOC protocol of this repo)
  train_crop : resize short side to S, then a random S x S crop (fixed per index + seed, so the
               cached features stay consistent). ASSUMPTION: DINOv2's mmseg linear config also uses
               multi-scale (0.5-2.0) + flip augmentation; we cache a single crop instead.
  eval_full  : resize short side to S keeping aspect ratio; return the ORIGINAL-resolution mask so
               mIoU is computed at full resolution (sliding-window inference, like mmseg 'slide').
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .transforms import normalize, resize_square
from .voc import IGNORE_INDEX, VOC_CLASSES, _subsample, read_ids, voc_dir

ADE_NUM_CLASSES = 150


def voc_pairs(root, split, year="2012"):
    base = voc_dir(root, year)
    ids = read_ids(base, "Segmentation", split)
    return [(base / "JPEGImages" / f"{i}.jpg", base / "SegmentationClass" / f"{i}.png", i) for i in ids]


def ade_dir(root) -> Path:
    root = Path(root)
    for cand in [root / "ADEChallengeData2016", root]:
        if (cand / "images").is_dir() and (cand / "annotations").is_dir():
            return cand
    raise FileNotFoundError(f"ADEChallengeData2016 not found under {root} (scripts/download_data.py ade20k)")


def ade_pairs(root, split):
    base = ade_dir(root)
    sub = {"train": "training", "training": "training", "val": "validation", "validation": "validation"}[split]
    imgs = sorted((base / "images" / sub).glob("*.jpg"))
    return [(p, base / "annotations" / sub / f"{p.stem}.png", p.stem) for p in imgs]


DATASETS = {
    # name: (pair-lister, num_classes, class names, label mapping)
    "voc": (voc_pairs, len(VOC_CLASSES), VOC_CLASSES, "identity"),
    "ade20k": (ade_pairs, ADE_NUM_CLASSES, [f"ade_{i}" for i in range(ADE_NUM_CLASSES)], "reduce_zero"),
}


def map_labels(mask: np.ndarray, mode: str) -> np.ndarray:
    if mode == "reduce_zero":  # ADE20k: 0 = 'other' -> ignore, 1..150 -> 0..149 (mmseg reduce_zero_label)
        m = mask.astype(np.int64) - 1
        m[mask == 0] = IGNORE_INDEX
        return m
    return mask.astype(np.int64)


class SegDataset(Dataset):
    def __init__(self, name, root, split, mode="square", size=448, max_images=None, seed=0, year="2012"):
        lister, self.num_classes, self.class_names, self.label_mode = DATASETS[name]
        pairs = lister(root, split, year) if name == "voc" else lister(root, split)
        keep = set(_subsample([p[2] for p in pairs], max_images, seed))
        self.pairs = [p for p in pairs if p[2] in keep]
        self.mode, self.size, self.seed = mode, size, seed

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        ip, mp, iid = self.pairs[i]
        img = Image.open(ip).convert("RGB")
        mask = Image.open(mp)
        S = self.size
        if self.mode == "square":
            img, mask = resize_square(img, S, mask)
        elif self.mode in ("train_crop", "eval_full"):
            w, h = img.size
            s = S / min(w, h)
            nw, nh = max(S, round(w * s)), max(S, round(h * s))
            img = img.resize((nw, nh), Image.BICUBIC)
            if self.mode == "train_crop":
                mask = mask.resize((nw, nh), Image.NEAREST)
                rng = np.random.default_rng(self.seed * 100003 + i)
                x0, y0 = int(rng.integers(0, nw - S + 1)), int(rng.integers(0, nh - S + 1))
                img, mask = img.crop((x0, y0, x0 + S, y0 + S)), mask.crop((x0, y0, x0 + S, y0 + S))
        else:
            raise ValueError(self.mode)
        m = torch.from_numpy(map_labels(np.array(mask), self.label_mode))
        return normalize(img), m, iid
