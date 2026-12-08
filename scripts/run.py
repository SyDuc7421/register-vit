#!/usr/bin/env python
"""Run one experiment for one or more models.
  python scripts/run.py configs/experiments/token_norms.yaml --models dinov2_vits14 dinov2_vits14_reg \
      --set data.max_images=200 run.results_dir=/content/drive/MyDrive/regvit/results
"""
import argparse

from regvit.config import load_config
from regvit.runner import run_one
from regvit.utils import setup_logging

p = argparse.ArgumentParser()
p.add_argument("config")
p.add_argument("--models", nargs="+", default=None)
p.add_argument("--set", nargs="*", default=[], dest="overrides")
p.add_argument("--force", action="store_true")
a = p.parse_args()
setup_logging()
for m in a.models or [None]:
    ov = a.overrides + ([f"model.name={m}"] if m else [])
    run_one(load_config(a.config, ov), force=a.force)
