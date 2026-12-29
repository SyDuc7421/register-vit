"""Small classification datasets of the paper's Table 1, downloaded by torchvision (no token needed)."""
from __future__ import annotations

import torchvision.datasets as tvd
from torch.utils.data import ConcatDataset, Dataset

from .transforms import center_crop_resize, normalize

DATASETS = {"aircraft": tvd.FGVCAircraft, "dtd": tvd.DTD, "flowers": tvd.Flowers102, "pets": tvd.OxfordIIITPet}


class TorchvisionCls(Dataset):
    def __init__(self, name, root, split, image_size=224):
        """split: a torchvision split name, or several joined with '+', e.g. 'train+val'."""
        self.ds = ConcatDataset([DATASETS[name](root, split=s, download=True) for s in split.split("+")])
        self.image_size = image_size

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        img, y = self.ds[i]
        return normalize(center_crop_resize(img.convert("RGB"), self.image_size)), int(y), i
