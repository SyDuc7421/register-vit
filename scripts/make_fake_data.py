#!/usr/bin/env python
"""Create tiny fake datasets under data/fake/ (same on-disk layout as the real ones) for smoke tests."""
from regvit.data.synthetic import make_fake_ade, make_fake_coco20k, make_fake_imagefolder, make_fake_nyu, make_fake_voc

make_fake_voc("data/fake/voc", n=8)
make_fake_voc("data/fake/voc", n=8, year="2007")
make_fake_imagefolder("data/fake/imgs")
make_fake_ade("data/fake/ade")
make_fake_nyu("data/fake/nyu")
make_fake_coco20k("data/fake/coco")
print("fake data in data/fake/")
