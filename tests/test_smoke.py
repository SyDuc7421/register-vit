"""End-to-end: every experiment + report on tiny random ViTs and fake data, on CPU."""
import json

import pytest

from regvit.config import load_config
from regvit.report.build import build_report
from regvit.runner import run_one

COMMON = ["run.device=cpu", "run.num_workers=0", "run.batch_size=4", "run.cache_dir=null", "data.image_size=112"]
# experiment config -> (data subfolder, extra overrides)
JOBS = {
    "token_norms": ("voc", []),
    "attention_maps": ("voc", ["experiment.n_vis=3"]),
    "seg_voc": ("voc", ["experiment.epochs=2", "data.crop_size=56"]),
    "seg_ade20k": ("ade", ["experiment.epochs=1", "data.crop_size=56"]),
    "depth_nyu": ("nyu", ["experiment.epochs=1", "data.size=[56,70]", "experiment.batch_size=2"]),
    "lost_voc12": ("voc", ["data.max_side=112", "experiment.k_patches=10", "experiment.n_vis=2"]),
    "lost_voc07": ("voc", ["experiment.k_patches=10", "experiment.n_vis=2"]),
    "lost_coco20k": ("coco", ["experiment.k_patches=10", "experiment.n_vis=2"]),
    "cls_imagewoof": ("imgs", ["data.image_size=56", "experiment.epochs=3"]),
    # threshold_k=0: about half the tokens of the random model count as outliers
    "token_probe_aircraft": ("imgs", ["data.source=imagefolder", "data.train_split=train", "data.test_split=val",
                                      "data.image_size=56", "experiment.epochs=2", "experiment.threshold_k=0"]),
}


@pytest.mark.parametrize("model", ["tiny_vit", "tiny_vit_reg"])
@pytest.mark.parametrize("exp", list(JOBS))
def test_experiment_runs(exp, model, fake_data, tmp_path_factory):
    results = tmp_path_factory.getbasetemp() / "results"
    sub, extra = JOBS[exp]
    cfg = load_config(f"configs/experiments/{exp}.yaml",
                      COMMON + extra + [f"model.name={model}", f"data.root={fake_data / sub}", f"run.results_dir={results}"])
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
    assert "tiny_vit | tiny_vit_reg" in md and "LOST CorLoc VOC12" in md and "Paper và Nhóm" in md


def test_resume_skips(fake_data, tmp_path):
    cfg = load_config("configs/experiments/token_norms.yaml",
                      COMMON + ["model.name=tiny_vit", f"data.root={fake_data / 'voc'}", f"run.results_dir={tmp_path}"])
    assert run_one(cfg) is not None
    assert run_one(cfg) is None
