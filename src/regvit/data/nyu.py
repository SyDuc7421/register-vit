"""NYU Depth v2, labeled subset (nyu_depth_v2_labeled.mat + splits.mat): 795 train / 654 test.
The 654 test images are the standard Eigen test split used by DINOv2 and the registers paper.
ASSUMPTION / DEVIATION: DINOv2 trains its depth heads on the ~24k-image BTS training split;
we train on the 795 labeled train images (the BTS raw-video set is ~30 GB+)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .transforms import normalize


def _find(root: Path, name: str) -> Path:
    for p in [root / name, root / "nyu" / name]:
        if p.exists():
            return p
    raise FileNotFoundError(f"{name} not found under {root} (scripts/download_data.py nyu)")


class NYUDepthLabeled(Dataset):
    """Returns (image [3,h,w] normalized at (h,w)=size, depth [480,640] float metres, index)."""

    def __init__(self, root, split="train", size=(476, 644), max_images=None, seed=0):
        import scipy.io
        root = Path(root)
        self.mat_path = _find(root, "nyu_depth_v2_labeled.mat")
        s = scipy.io.loadmat(_find(root, "splits.mat"))
        idx = (s["trainNdxs"] if split == "train" else s["testNdxs"]).ravel() - 1
        if max_images and len(idx) > max_images:
            idx = np.sort(np.random.default_rng(seed).choice(idx, max_images, replace=False))
        self.idx, self.size = idx.tolist(), tuple(size)
        self._f = None

    def __len__(self):
        return len(self.idx)

    def _file(self):
        if self._f is None:  # open lazily, once per worker
            import h5py
            self._f = h5py.File(self.mat_path, "r")
        return self._f

    def __getitem__(self, i):
        f, j = self._file(), self.idx[i]
        img = np.asarray(f["images"][j]).transpose(2, 1, 0)        # (480,640,3) uint8
        depth = np.asarray(f["depths"][j]).T.astype(np.float32)     # (480,640) metres
        h, w = self.size
        im = Image.fromarray(img).resize((w, h), Image.BICUBIC)
        return normalize(im), torch.from_numpy(depth), j
