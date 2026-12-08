"""COCO20k for object discovery: the 19,817 COCO train2014 images listed by LOST
(datasets/coco_20k_filenames.txt in valeoai/LOST), with their instance boxes.
ASSUMPTION: crowd annotations (iscrowd=1) are dropped; every remaining box counts as a GT for CorLoc."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .transforms import normalize, resize_keep_ratio_multiple
from .voc import _subsample


class COCO20kBoxes(Dataset):
    def __init__(self, root, max_side=None, patch_size=14, max_images=None, seed=0):
        root = Path(root)
        names = [l.strip() for l in (root / "coco_20k_filenames.txt").read_text().splitlines() if l.strip()]
        ann = json.loads((root / "annotations" / "instances_train2014.json").read_text())
        by_name = {im["file_name"]: im["id"] for im in ann["images"]}
        boxes: dict[int, list] = {}
        for a in ann["annotations"]:
            if a.get("iscrowd", 0):
                continue
            x, y, w, h = a["bbox"]
            boxes.setdefault(a["image_id"], []).append([x, y, x + w, y + h])
        self.items = []
        for n in names:
            fn = Path(n).name
            iid = by_name[fn]
            if iid in boxes:
                self.items.append((root / "train2014" / fn, np.array(boxes[iid], dtype=np.float32)))
        keep = set(_subsample([str(p) for p, _ in self.items], max_images, seed))
        self.items = [it for it in self.items if str(it[0]) in keep]
        self.max_side, self.patch = max_side, patch_size

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, boxes = self.items[i]
        img, s = resize_keep_ratio_multiple(Image.open(path).convert("RGB"), self.max_side, self.patch)
        return normalize(img), torch.from_numpy(boxes * s), path.stem
