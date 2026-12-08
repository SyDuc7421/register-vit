#!/usr/bin/env python
"""Create tiny fake VOC + ImageFolder datasets under data/ for CPU smoke tests."""
from regvit.data.synthetic import make_fake_imagefolder, make_fake_voc

print(make_fake_voc("data/fake_voc", n=8))
print(make_fake_imagefolder("data/fake_imagefolder"))
