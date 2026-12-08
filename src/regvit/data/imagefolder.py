"""Classification data for the linear probe: any torchvision-style ImageFolder
(<root>/<split>/<class>/<img>). Default plan uses Imagenette (10 ImageNet classes, small download);
point it at an ImageNet-100 / ImageNet folder for a closer match to the paper."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .transforms import center_crop_resize, normalize

EXTS = {".jpg", ".jpeg", ".png", ".JPEG", ".bmp", ".webp"}


class ImageFolderCls(Dataset):
    def __init__(self, root, split="train", image_size=224, max_per_class=None, seed=0):
        d = Path(root) / split
        if not d.is_dir():
            raise FileNotFoundError(f"{d} not found")
        self.classes = sorted(p.name for p in d.iterdir() if p.is_dir())
        rng = np.random.default_rng(seed)
        self.samples = []
        for ci, c in enumerate(self.classes):
            files = sorted(p for p in (d / c).iterdir() if p.suffix in EXTS)
            if max_per_class and len(files) > max_per_class:
                files = [files[j] for j in sorted(rng.choice(len(files), max_per_class, replace=False))]
            self.samples += [(f, ci) for f in files]
        self.image_size = image_size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        f, y = self.samples[i]
        img = center_crop_resize(Image.open(f).convert("RGB"), self.image_size)
        return normalize(img), y, str(f.name)
