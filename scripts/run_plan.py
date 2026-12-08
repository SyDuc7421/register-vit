#!/usr/bin/env python
"""Run a plan (several experiments x models), resumable, then build the report.
  python scripts/run_plan.py configs/plans/t4_main.yaml --set run.results_dir=/content/drive/MyDrive/regvit/results
"""
import argparse

from regvit.config import load_yaml
from regvit.report.build import build_report
from regvit.runner import run_plan
from regvit.utils import setup_logging

p = argparse.ArgumentParser()
p.add_argument("plan")
p.add_argument("--set", nargs="*", default=[], dest="overrides")
p.add_argument("--only", nargs="*", default=None, help="experiment names to run")
p.add_argument("--force", action="store_true")
p.add_argument("--no-report", action="store_true")
a = p.parse_args()
setup_logging()
summary = run_plan(a.plan, a.overrides, force=a.force, only=a.only)
if not a.no_report:
    from regvit.config import apply_overrides
    plan = load_yaml(a.plan)
    rd = apply_overrides({"run": {"results_dir": "results"}}, list(plan.get("overrides", [])) + a.overrides)["run"]["results_dir"]
    print("report:", build_report(rd))
if any(s["status"].startswith("failed") for s in summary):
    raise SystemExit(1)
