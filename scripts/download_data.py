#!/usr/bin/env python
"""Download datasets into data/.
  python scripts/download_data.py voc2012        # ~2 GB  VOCdevkit/VOC2012 (seg + boxes)      -> data/voc
  python scripts/download_data.py voc2007        # ~450 MB VOC2007 trainval (LOST)           -> data/voc
  python scripts/download_data.py ade20k         # ~920 MB ADEChallengeData2016               -> data/ade
  python scripts/download_data.py nyu            # ~2.8 GB nyu_depth_v2_labeled.mat + splits  -> data/nyu
  python scripts/download_data.py coco20k        # ~240 MB annotations + ~3.3 GB of 19,817 images -> data/coco
  python scripts/download_data.py imagewoof      # ~330 MB 10 dog breeds (cls probe)
  python scripts/download_data.py imagenette     # ~340 MB 10 easy classes (saturates at ~99%)
ImageNet-1k is not downloaded: cls_imagenet streams it from the HF Hub (set HF_TOKEN).
Tries several mirrors where they exist because host.robots.ox.ac.uk is often down."""
import argparse
import shutil
import tarfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ARCHIVES = {
    "voc2012": (["http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar",
                 "http://pjreddie.com/media/files/VOCtrainval_11-May-2012.tar"], "voc"),
    "voc2007": (["http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar",
                 "http://pjreddie.com/media/files/VOCtrainval_06-Nov-2007.tar"], "voc"),
    "ade20k": (["http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip"], "ade"),
    "imagenette": (["https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"], "."),
    "imagewoof": (["https://s3.amazonaws.com/fast-ai-imageclas/imagewoof2-320.tgz"], "."),
}
NYU = {"nyu_depth_v2_labeled.mat": "http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat",
       "splits.mat": "http://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat"}
COCO_LIST = "https://raw.githubusercontent.com/valeoai/LOST/master/datasets/coco_20k_filenames.txt"
COCO_ANN = "http://images.cocodataset.org/annotations/annotations_trainval2014.zip"
COCO_IMG = "http://images.cocodataset.org/train2014/{}"


def fetch(urls, dest: Path, quiet: bool = False) -> Path:
    urls = [urls] if isinstance(urls, str) else urls
    tmp = dest.with_suffix(dest.suffix + ".part")
    for u in urls:
        try:
            if not quiet:
                print("downloading", u)
            with urllib.request.urlopen(u, timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 22)
            tmp.rename(dest)
            return dest
        except Exception as e:
            print("  failed:", e)
    raise SystemExit(f"all mirrors failed for {dest.name}")


def safe_extract(arc: Path, out: Path):
    out = out.resolve()
    if arc.suffix == ".zip":
        with zipfile.ZipFile(arc) as z:
            for n in z.namelist():
                if not (out / n).resolve().is_relative_to(out):
                    raise SystemExit(f"unsafe path in archive: {n}")
            z.extractall(out)
        return
    with tarfile.open(arc) as t:
        for m in t.getmembers():
            if not (out / m.name).resolve().is_relative_to(out):
                raise SystemExit(f"unsafe path in archive: {m.name}")
        t.extractall(out, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(out)


def coco20k(root: Path, workers: int = 32):
    out = root / "coco"
    (out / "train2014").mkdir(parents=True, exist_ok=True)
    lst = out / "coco_20k_filenames.txt"
    if not lst.exists():
        fetch(COCO_LIST, lst)
    if not (out / "annotations" / "instances_train2014.json").exists():
        z = out / "annotations_trainval2014.zip"
        fetch(COCO_ANN, z)
        with zipfile.ZipFile(z) as zf:
            zf.extract("annotations/instances_train2014.json", out)
        z.unlink()
    names = [Path(l.strip()).name for l in lst.read_text().splitlines() if l.strip()]
    todo = [n for n in names if not (out / "train2014" / n).exists()]
    print(f"COCO20k: {len(names) - len(todo)} images present, downloading {len(todo)}")

    def one(n):
        for _ in range(3):
            try:
                fetch(COCO_IMG.format(n), out / "train2014" / n, quiet=True)
                return True
            except SystemExit:
                pass
        return False

    with ThreadPoolExecutor(workers) as ex:
        ok = sum(ex.map(one, todo))
    print(f"COCO20k: downloaded {ok}/{len(todo)}")


p = argparse.ArgumentParser()
p.add_argument("names", nargs="+", choices=list(ARCHIVES) + ["nyu", "coco20k"])
p.add_argument("--root", default="data")
a = p.parse_args()
root = Path(a.root)
for n in a.names:
    if n == "nyu":
        (root / "nyu").mkdir(parents=True, exist_ok=True)
        for fn, u in NYU.items():
            if not (root / "nyu" / fn).exists():
                fetch(u, root / "nyu" / fn)
        continue
    if n == "coco20k":
        coco20k(root)
        continue
    urls, sub = ARCHIVES[n]
    out = root / sub
    out.mkdir(parents=True, exist_ok=True)
    arc = root / Path(urls[0]).name
    if not arc.exists():
        fetch(urls, arc)
    print("extracting", arc, "->", out)
    safe_extract(arc, out)
    arc.unlink()
print("done")
