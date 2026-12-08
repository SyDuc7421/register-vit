#!/usr/bin/env python
"""Download datasets into data/.
  python scripts/download_data.py voc2012        # ~2 GB tar, VOCdevkit/VOC2012 (seg + boxes)
  python scripts/download_data.py voc2007        # optional, for LOST on VOC07 trainval
  python scripts/download_data.py imagewoof      # ~330 MB, 10 dog breeds (hard ImageNet subset) for cls probe
  python scripts/download_data.py imagenette     # ~340 MB, 10 easy ImageNet classes (saturates at ~99%)
Tries several mirrors because host.robots.ox.ac.uk is often down."""
import argparse
import shutil
import tarfile
import urllib.request
from pathlib import Path

SOURCES = {
    "voc2012": (["http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar",
                 "http://pjreddie.com/media/files/VOCtrainval_11-May-2012.tar"], "voc"),
    "voc2007": (["http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar",
                 "http://pjreddie.com/media/files/VOCtrainval_06-Nov-2007.tar"], "voc"),
    "imagenette": (["https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"], "."),
    "imagewoof": (["https://s3.amazonaws.com/fast-ai-imageclas/imagewoof2-320.tgz"], "."),
}


def fetch(urls, dest: Path) -> Path:
    for u in urls:
        try:
            print("downloading", u)
            with urllib.request.urlopen(u, timeout=60) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 22)
            return dest
        except Exception as e:
            print("  failed:", e)
    raise SystemExit("all mirrors failed")


def safe_extract(tar: tarfile.TarFile, out: Path):
    out = out.resolve()
    for m in tar.getmembers():
        if not (out / m.name).resolve().is_relative_to(out):
            raise SystemExit(f"unsafe path in archive: {m.name}")
    tar.extractall(out, filter="data") if hasattr(tarfile, "data_filter") else tar.extractall(out)


p = argparse.ArgumentParser()
p.add_argument("names", nargs="+", choices=list(SOURCES))
p.add_argument("--root", default="data")
a = p.parse_args()
for n in a.names:
    urls, sub = SOURCES[n]
    out = Path(a.root) / sub
    out.mkdir(parents=True, exist_ok=True)
    arc = Path(a.root) / Path(urls[0]).name
    if not arc.exists():
        fetch(urls, arc)
    print("extracting", arc, "->", out)
    with tarfile.open(arc) as t:
        safe_extract(t, out)
    arc.unlink()
print("done")
