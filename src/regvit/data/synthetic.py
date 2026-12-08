"""Write tiny fake datasets with the exact on-disk layout of the real ones (for smoke tests)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .voc import VOC_CLASSES


def _palette():
    pal = np.zeros((256, 3), dtype=np.uint8)
    rng = np.random.default_rng(0)
    pal[1:21] = rng.integers(0, 255, (20, 3))
    pal[255] = 224
    return pal.flatten().tolist()


def make_fake_voc(root: str | Path, n: int = 8, year: str = "2012", seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    base = Path(root) / "VOCdevkit" / f"VOC{year}"
    for d in ["JPEGImages", "SegmentationClass", "Annotations", "ImageSets/Segmentation", "ImageSets/Main"]:
        (base / d).mkdir(parents=True, exist_ok=True)
    ids = [f"{year}_{i:06d}" for i in range(n)]
    for iid in ids:
        w, h = int(rng.integers(120, 200)), int(rng.integers(100, 180))
        img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        x0, y0 = int(rng.integers(0, w // 2)), int(rng.integers(0, h // 2))
        x1, y1 = int(rng.integers(x0 + 10, w)), int(rng.integers(y0 + 10, h))
        img[y0:y1, x0:x1] = [200, 30, 30]
        Image.fromarray(img).save(base / "JPEGImages" / f"{iid}.jpg")
        cls = int(rng.integers(1, 21))
        m = np.zeros((h, w), dtype=np.uint8)
        m[y0:y1, x0:x1] = cls
        m[y0:y1, x0] = 255
        pm = Image.fromarray(m, mode="P")
        pm.putpalette(_palette())
        pm.save(base / "SegmentationClass" / f"{iid}.png")
        (base / "Annotations" / f"{iid}.xml").write_text(
            f"<annotation><filename>{iid}.jpg</filename><size><width>{w}</width><height>{h}</height>"
            f"<depth>3</depth></size><object><name>{VOC_CLASSES[cls]}</name><truncated>0</truncated>"
            f"<difficult>0</difficult><bndbox><xmin>{x0 + 1}</xmin><ymin>{y0 + 1}</ymin>"
            f"<xmax>{x1}</xmax><ymax>{y1}</ymax></bndbox></object></annotation>")
    half = n // 2
    for task in ["Segmentation", "Main"]:
        (base / "ImageSets" / task / "train.txt").write_text("\n".join(ids[:half]) + "\n")
        (base / "ImageSets" / task / "val.txt").write_text("\n".join(ids[half:]) + "\n")
        (base / "ImageSets" / task / "trainval.txt").write_text("\n".join(ids) + "\n")
    return Path(root)


def make_fake_imagefolder(root: str | Path, n_classes: int = 3, n_per_class: int = 4, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    for split in ["train", "val"]:
        for c in range(n_classes):
            d = Path(root) / split / f"class{c}"
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n_per_class):
                img = rng.integers(0, 60, (64, 80, 3), dtype=np.uint8)
                img[..., c % 3] += 150  # class-dependent colour so the probe can learn something
                Image.fromarray(img).save(d / f"{i}.jpg")
    return Path(root)


def make_fake_ade(root: str | Path, n: int = 6, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    base = Path(root) / "ADEChallengeData2016"
    for split in ["training", "validation"]:
        (base / "images" / split).mkdir(parents=True, exist_ok=True)
        (base / "annotations" / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            w, h = int(rng.integers(90, 160)), int(rng.integers(80, 140))
            stem = f"ADE_{split}_{i:08d}"
            Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(base / "images" / split / f"{stem}.jpg")
            m = rng.integers(0, 151, (h // 10 + 1, w // 10 + 1)).astype(np.uint8)
            Image.fromarray(m).resize((w, h), Image.NEAREST).save(base / "annotations" / split / f"{stem}.png")
    return Path(root)


def make_fake_nyu(root: str | Path, n: int = 10, seed: int = 0) -> Path:
    """Same HDF5 layout as nyu_depth_v2_labeled.mat (MATLAB v7.3 stores arrays transposed)."""
    import h5py
    import scipy.io
    rng = np.random.default_rng(seed)
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    with h5py.File(root / "nyu_depth_v2_labeled.mat", "w") as f:
        f["images"] = rng.integers(0, 255, (n, 3, 640, 480), dtype=np.uint8)
        f["depths"] = rng.uniform(0.5, 9.0, (n, 640, 480)).astype(np.float32)
    half = n // 2
    scipy.io.savemat(root / "splits.mat", {"trainNdxs": np.arange(1, half + 1)[:, None],
                                           "testNdxs": np.arange(half + 1, n + 1)[:, None]})
    return root


def make_fake_coco20k(root: str | Path, n: int = 6, seed: int = 0) -> Path:
    import json
    rng = np.random.default_rng(seed)
    root = Path(root)
    (root / "train2014").mkdir(parents=True, exist_ok=True)
    (root / "annotations").mkdir(parents=True, exist_ok=True)
    images, anns, names = [], [], []
    for i in range(n):
        fn = f"COCO_train2014_{i:012d}.jpg"
        w, h = int(rng.integers(100, 180)), int(rng.integers(90, 160))
        Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(root / "train2014" / fn)
        images.append({"id": i, "file_name": fn, "width": w, "height": h})
        anns.append({"id": 2 * i, "image_id": i, "bbox": [5.0, 5.0, w / 2, h / 2], "iscrowd": 0, "category_id": 1})
        anns.append({"id": 2 * i + 1, "image_id": i, "bbox": [0.0, 0.0, w, h], "iscrowd": 1, "category_id": 1})
        names.append(f"train2014/{fn}")
    (root / "annotations" / "instances_train2014.json").write_text(json.dumps({"images": images, "annotations": anns}))
    (root / "coco_20k_filenames.txt").write_text("\n".join(names) + "\n")
    return root
