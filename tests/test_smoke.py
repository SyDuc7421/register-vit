"""End-to-end: every experiment + report on tiny random ViTs and fake data, on CPU."""
import json

import pytest

from regvit.config import load_config
from regvit.report.build import build_report
from regvit.runner import run_one

COMMON = ["run.device=cpu", "run.num_workers=0", "run.batch_size=4", "run.cache_dir=null", "data.image_size=112"]
JOBS = {
    "token_norms": [],
    "attention_maps": ["experiment.n_vis=3"],
    "seg_probe": ["experiment.epochs=2"],
    "lost": ["data.max_side=112", "experiment.k_patches=10", "experiment.n_vis=2"],
    "cls_probe": ["data.image_size=56", "experiment.epochs=3"],
}


@pytest.mark.parametrize("model", ["tiny_vit", "tiny_vit_reg"])
@pytest.mark.parametrize("exp", list(JOBS))
def test_experiment_runs(exp, model, fake_data, tmp_path_factory):
    results = tmp_path_factory.getbasetemp() / "results"
    root = fake_data / ("imgs" if exp == "cls_probe" else "voc")
    cfg = load_config(f"configs/experiments/{exp}.yaml",
                      COMMON + JOBS[exp] + [f"model.name={model}", f"data.root={root}", f"run.results_dir={results}"])
    m = run_one(cfg, force=True)
    assert m["_meta"]["num_registers"] == (4 if model.endswith("_reg") else 0)
    saved = json.loads((results / exp / model / "metrics.json").read_text())
    assert saved["_meta"]["experiment"] == exp
    assert (results / exp / model / "config.yaml").exists()


def test_report(tmp_path_factory):
    results = tmp_path_factory.getbasetemp() / "results"
    if not results.exists():
        pytest.skip("run after test_experiment_runs")
    md = build_report(results).read_text()
    assert "tiny_vit | tiny_vit_reg" in md and "LOST CorLoc" in md


def test_resume_skips(fake_data, tmp_path):
    cfg = load_config("configs/experiments/token_norms.yaml",
                      COMMON + ["model.name=tiny_vit", f"data.root={fake_data / 'voc'}", f"run.results_dir={tmp_path}"])
    assert run_one(cfg) is not None
    assert run_one(cfg) is None
