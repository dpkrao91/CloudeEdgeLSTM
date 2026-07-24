"""Regression metrics: RMSE, MAE and R^2 (paper Eqs. 21-23)."""
from __future__ import annotations

from typing import Dict

import numpy as np


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"rmse": rmse, "mae": mae, "r2": r2}


def per_tier_rmse(y_true: np.ndarray, y_pred: np.ndarray, n_tiers: int = 3) -> Dict[str, float]:
    """Availability targets are ordered [t0m0, t0m1, t0m2, t1m0, ...].

    We reshape to (N, n_tiers, metrics_per_tier) and report RMSE per tier.
    """
    N = y_true.shape[0]
    per = y_true.shape[1] // n_tiers
    yt = y_true.reshape(N, n_tiers, per)
    yp = y_pred.reshape(N, n_tiers, per)
    names = ["edge", "fog", "cloud"][:n_tiers]
    out = {}
    for i, name in enumerate(names):
        out[name] = float(np.sqrt(np.mean((yp[:, i] - yt[:, i]) ** 2)))
    return out
