from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from ..models.backbone import IMAGENET_MEAN, IMAGENET_STD


def normalize(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (t - mean) / std


def denormalize(t: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (t.cpu().float() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def resize_square(img: Image.Image, size: int, mask: Image.Image | None = None):
    """Resize (no crop) to size x size. ASSUMPTION: square resize for dense tasks; the paper's
    segmentation protocol (DINOv2 linear head, sliding window, original resolution) is heavier."""
    img = img.resize((size, size), Image.BICUBIC)
    if mask is not None:
        mask = mask.resize((size, size), Image.NEAREST)
    return img, mask


def resize_keep_ratio_multiple(img: Image.Image, max_side: int, patch: int):
    """Scale so that the long side == max_side, then crop right/bottom to a multiple of `patch`
    (LOST also crops to a patch multiple). Returns image and the scale factor applied."""
    w, h = img.size
    if max_side is None:  # full resolution, like LOST
        s, nw, nh = 1.0, w, h
    else:
        s = max_side / max(w, h)
        nw, nh = max(patch, round(w * s)), max(patch, round(h * s))
        img = img.resize((nw, nh), Image.BICUBIC)
    cw, ch = nw - nw % patch, nh - nh % patch
    return img.crop((0, 0, cw, ch)), s


def center_crop_resize(img: Image.Image, size: int, resize: int | None = None) -> Image.Image:
    """Standard eval transform for classification: resize short side then center crop."""
    resize = resize or int(round(size * 256 / 224))
    w, h = img.size
    s = resize / min(w, h)
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))
