"""Pascal VOC (2007/2012) readers. Expected layout (the official tarball):
    <root>/VOCdevkit/VOC2012/{JPEGImages, SegmentationClass, Annotations, ImageSets/...}
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .transforms import normalize, resize_keep_ratio_multiple, resize_square

VOC_CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
               "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person", "pottedplant",
               "sheep", "sofa", "train", "tvmonitor"]
IGNORE_INDEX = 255


def voc_dir(root: str | Path, year: str = "2012") -> Path:
    root = Path(root)
    for cand in [root / "VOCdevkit" / f"VOC{year}", root / f"VOC{year}", root]:
        if (cand / "JPEGImages").is_dir():
            return cand
    raise FileNotFoundError(f"Could not find VOC{year} under {root} (run scripts/download_data.py)")


def read_ids(base: Path, task: str, split: str) -> list[str]:
    f = base / "ImageSets" / task / f"{split}.txt"
    return [l.split()[0] for l in f.read_text().splitlines() if l.strip()]


def _subsample(ids: list[str], max_images: int | None, seed: int = 0) -> list[str]:
    if max_images and len(ids) > max_images:
        rng = np.random.default_rng(seed)
        ids = sorted(rng.choice(ids, size=max_images, replace=False).tolist())
    return ids


class VOCSegmentation(Dataset):
    """Returns (image [3,S,S] normalized, mask [S,S] long with 255=ignore, id)."""

    def __init__(self, root, split="val", image_size=448, year="2012", max_images=None, seed=0):
        self.base = voc_dir(root, year)
        self.ids = _subsample(read_ids(self.base, "Segmentation", split), max_images, seed)
        self.image_size = image_size

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        iid = self.ids[i]
        img = Image.open(self.base / "JPEGImages" / f"{iid}.jpg").convert("RGB")
        mask = Image.open(self.base / "SegmentationClass" / f"{iid}.png")  # palette PNG -> class ids
        img, mask = resize_square(img, self.image_size, mask)
        return normalize(img), torch.from_numpy(np.array(mask, dtype=np.int64)), iid


def parse_boxes(xml_path: Path, skip_difficult: bool = False, skip_truncated: bool = False):
    root = ET.parse(xml_path).getroot()
    boxes, labels = [], []
    for obj in root.findall("object"):
        if skip_difficult and int(obj.findtext("difficult", "0")) == 1:
            continue
        if skip_truncated and int(obj.findtext("truncated", "0")) == 1:
            continue
        bb = obj.find("bndbox")
        boxes.append([float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")])
        labels.append(obj.findtext("name"))
    return np.array(boxes, dtype=np.float32).reshape(-1, 4), labels


class VOCBoxes(Dataset):
    """For object discovery (LOST/CorLoc). Images keep their aspect ratio (long side = max_side,
    cropped to a patch multiple) so use batch_size=1. Boxes are rescaled to the resized image.
    ASSUMPTION: LOST evaluates on the full trainval split and keeps all GT boxes (incl. difficult)."""

    def __init__(self, root, split="trainval", max_side=448, patch_size=14, year="2012",
                 max_images=None, seed=0):
        self.base = voc_dir(root, year)
        self.ids = _subsample(read_ids(self.base, "Main", split), max_images, seed)
        self.max_side, self.patch = max_side, patch_size

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        iid = self.ids[i]
        img = Image.open(self.base / "JPEGImages" / f"{iid}.jpg").convert("RGB")
        boxes, _ = parse_boxes(self.base / "Annotations" / f"{iid}.xml")
        img, s = resize_keep_ratio_multiple(img, self.max_side, self.patch)
        # VOC boxes are 1-based inclusive pixel coords.
        boxes = (boxes - np.array([1, 1, 0, 0], dtype=np.float32)) * s
        return normalize(img), torch.from_numpy(boxes), iid
