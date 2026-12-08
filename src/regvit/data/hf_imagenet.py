"""ImageNet-1k streamed from the Hugging Face Hub (ILSVRC/imagenet-1k, gated: accept the terms on
the dataset page and set HF_TOKEN). Nothing is written to disk except the extracted features, so the
~140 GB train set never has to fit on Colab.

`max_images` takes a random subset of the stream (shard order + a shuffle buffer), e.g. 128k
images = ~10% of train. ASSUMPTION/DEVIATION: the paper (DINOv2 protocol) trains the linear head on
all 1.28M images; with a subset, compare the with/without-register DIFFERENCE, not absolute numbers."""
from __future__ import annotations

import os

import torch
from torch.utils.data import IterableDataset

from .transforms import center_crop_resize, normalize


class HFImageNetStream(IterableDataset):
    def __init__(self, split="train", image_size=224, max_images=None, seed=0, repo="ILSVRC/imagenet-1k",
                 shuffle_buffer=10_000):
        from datasets import load_dataset
        ds = load_dataset(repo, split=split, streaming=True, token=os.environ.get("HF_TOKEN"))
        if split == "train" and shuffle_buffer:
            ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
        if max_images:
            ds = ds.take(max_images)
        self.ds, self.image_size, self.max_images = ds, image_size, max_images
        self.classes = list(range(1000))

    def __len__(self):  # only used for progress bars
        return self.max_images or (1_281_167 if "train" in str(self.ds) else 50_000)

    def __iter__(self):
        for i, ex in enumerate(self.ds):
            img = center_crop_resize(ex["image"].convert("RGB"), self.image_size)
            yield normalize(img), int(ex["label"]), i
