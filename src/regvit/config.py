"""Small YAML config system: base.yaml <- experiment.yaml <- CLI overrides.

An experiment file may name parent files with `inherit: [path, ...]` (relative to itself).
CLI overrides use dotted keys: `--set data.max_images=100 model.batch_size=8`.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def deep_merge(base: dict, other: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in other.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parents = cfg.pop("inherit", [])
    if isinstance(parents, str):
        parents = [parents]
    merged: dict = {}
    for p in parents:
        merged = deep_merge(merged, load_yaml((path.parent / p).resolve()))
    return deep_merge(merged, cfg)


def set_dotted(cfg: dict, key: str, value: Any) -> None:
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def get_dotted(cfg: dict, key: str, default: Any = None) -> Any:
    node = cfg
    for p in key.split("."):
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node


def apply_overrides(cfg: dict, overrides: Iterable[str]) -> dict:
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        k, v = item.split("=", 1)
        set_dotted(cfg, k.strip(), yaml.safe_load(v))
    return cfg


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> dict:
    return apply_overrides(load_yaml(path), overrides)
