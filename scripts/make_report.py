#!/usr/bin/env python
import argparse

from regvit.report.build import build_report

p = argparse.ArgumentParser()
p.add_argument("results_dir", nargs="?", default="results")
print(build_report(p.parse_args().results_dir))
