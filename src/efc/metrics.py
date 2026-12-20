"""Metrics in physical units, aggregated consistently (answers R2.2).

Aggregation rule used everywhere (stated in every table caption):
  group metric = unweighted mean over the group's target series
  (e.g. latency RMSE = mean of edge, fog, cloud latency RMSE).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np


def series_metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    e = p - y
    rmse = float(np.sqrt(np.mean(e ** 2)))
    mae = float(np.mean(np.abs(e)))
    ss = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1 - np.sum(e ** 2) / ss) if ss > 0 else float("nan")
    rel = float(mae / max(np.mean(np.abs(y)), 1e-12))
    return {"rmse": rmse, "mae": mae, "r2": r2, "rel_mae": rel}


def evaluate(y: np.ndarray, p: np.ndarray, target_cols: List[str], groups: Dict[str, List[int]],
             mask: Optional[np.ndarray] = None) -> Dict:
    """Per-series and per-group metrics. ``mask`` (N, n_targets) restricts samples per series."""
    per = {}
    for j, c in enumerate(target_cols):
        sel = slice(None) if mask is None else mask[:, j]
        per[c] = series_metrics(y[sel, j], p[sel, j])
    grp = {}
    for g, pos in groups.items():
        grp[g] = {k: float(np.nanmean([per[target_cols[j]][k] for j in pos])) for k in ("rmse", "mae", "r2", "rel_mae")}
    return {"series": per, "groups": grp}


def turning_point_mask(level: np.ndarray, last_level: np.ndarray, frac: float = 0.05) -> np.ndarray:
    """True for the top-``frac`` |y_{t+1} - y_t| samples of each series (same subset for all models)."""
    d = np.abs(level - last_level)
    thr = np.quantile(d, 1 - frac, axis=0)
    return d >= thr[None, :]


def tier_table(metrics: Dict, target_cols: List[str], groups: Dict[str, List[int]], key: str = "rmse") -> Dict:
    """{group: {tier: value}} where availability is averaged over cpu/mem/bw of the tier."""
    out = {}
    for g, pos in groups.items():
        tiers = {}
        for j in pos:
            t = target_cols[j].split("_")[0]
            tiers.setdefault(t, []).append(metrics["series"][target_cols[j]][key])
        out[g] = {t: float(np.mean(v)) for t, v in tiers.items()}
    return out
