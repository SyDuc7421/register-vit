"""Run one (experiment, model) pair, or a whole plan, writing a self-describing run folder:
    <results_dir>/<experiment>/<model>/{config.yaml, env.json, metrics.json, run.log, figures...}
A run whose metrics.json exists is skipped unless force=True, so a plan can be resumed after a
Colab disconnect (keep results_dir on Google Drive)."""
from __future__ import annotations

import logging
import time
import traceback
from pathlib import Path

import torch
import yaml

from .config import load_config, load_yaml
from .experiments import EXPERIMENTS
from .models import load_backbone
from .utils import env_info, get_device, peak_gpu_mem_gb, save_json, seed_everything, setup_logging

log = logging.getLogger("regvit")


def run_dir(cfg: dict) -> Path:
    return Path(cfg["run"]["results_dir"]) / cfg["experiment"]["name"] / cfg["model"]["name"]


def run_one(cfg: dict, force: bool = False) -> dict | None:
    out = run_dir(cfg)
    if (out / "metrics.json").exists() and not force:
        log.info("skip %s (metrics.json exists; use --force to rerun)", out)
        return None
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(cfg["run"].get("log_level", "INFO"), out / "run.log")
    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    save_json(env_info(), out / "env.json")
    seed_everything(cfg["run"].get("seed", 0))
    device = get_device(cfg["run"].get("device", "auto"))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    name, exp = cfg["model"]["name"], cfg["experiment"]["name"]
    log.info("=== %s | %s | device=%s ===", exp, name, device)
    t0 = time.time()
    bb = load_backbone(name, backend=cfg["run"].get("backend", "auto"), device=device)
    metrics = EXPERIMENTS[cfg["experiment"].get("type", exp)](cfg, bb, out, device)
    metrics["_meta"] = {"experiment": exp, "model": name, "num_registers": bb.num_registers,
                        "seconds": round(time.time() - t0, 1), "peak_gpu_mem_gb": peak_gpu_mem_gb(),
                        "device": str(device)}
    save_json(metrics, out / "metrics.json")
    log.info("done %s | %s in %.1fs", exp, name, time.time() - t0)
    del bb
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics


def run_plan(plan_path: str | Path, overrides=(), force: bool = False, only: list[str] | None = None,
             keep_going: bool = True) -> list[dict]:
    """Plan YAML:
        overrides: [run.results_dir=..., ...]     # applied to every job
        jobs:
          - experiment: configs/experiments/token_norms.yaml   (relative to repo root)
            models: [dinov2_vits14, dinov2_vits14_reg]
            overrides: [data.max_images=500]
    """
    plan_path = Path(plan_path)
    plan = load_yaml(plan_path)
    root = Path(__file__).resolve().parents[2]
    summary = []
    for job in plan["jobs"]:
        exp_cfg = root / job["experiment"]
        for model in job["models"]:
            ov = list(plan.get("overrides", [])) + list(job.get("overrides", [])) + [f"model.name={model}"] + list(overrides)
            cfg = load_config(exp_cfg, ov)
            tag = f"{cfg['experiment']['name']}/{model}"
            if only and cfg["experiment"]["name"] not in only:
                continue
            try:
                m = run_one(cfg, force=force)
                summary.append({"job": tag, "status": "skipped" if m is None else "ok"})
            except Exception as e:
                log.error("FAILED %s: %s\n%s", tag, e, traceback.format_exc())
                summary.append({"job": tag, "status": f"failed: {e}"})
                if not keep_going:
                    raise
    for s in summary:
        log.info("%-45s %s", s["job"], s["status"])
    return summary
