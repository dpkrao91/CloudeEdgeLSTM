"""Configuration loading with run-mode overrides."""
from __future__ import annotations

import copy
import os
from typing import Any, Dict

import yaml


def _deep_update(base: Dict[str, Any], upd: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def load_config(path: str = "configs/default.yaml", mode: str = "paper",
                overrides: Dict[str, Any] | None = None, root: str | None = None) -> Dict[str, Any]:
    """Load the YAML config, apply the chosen mode, then explicit overrides.

    Relative paths in ``paths`` are resolved against ``root`` (default: the
    directory that contains ``configs/``).
    """
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    modes = cfg.pop("modes", {})
    if mode not in modes:
        raise ValueError(f"unknown mode '{mode}'; choose from {list(modes)}")
    _deep_update(cfg, modes[mode] or {})
    _deep_update(cfg, overrides or {})
    cfg["mode"] = mode
    root = root or os.path.dirname(os.path.dirname(os.path.abspath(path)))
    for k, p in cfg["paths"].items():
        if not os.path.isabs(p):
            cfg["paths"][k] = os.path.join(root, p)
    if mode != "paper":
        # keep quick-mode outputs apart so they can never be mistaken for paper results
        cfg["paths"]["results_dir"] = cfg["paths"]["results_dir"] + f"_{mode}"
        cfg["paths"]["data_dir"] = cfg["paths"]["data_dir"] + f"_{mode}"
    for p in cfg["paths"].values():
        os.makedirs(p, exist_ok=True)
    return cfg
