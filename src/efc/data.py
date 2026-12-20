"""Windowing, chronological splits, scaling and differencing.

Protocol (answers R1.4 / R3.8 / R3.12)
--------------------------------------
* The final TEST period is fixed: the last ``test_fraction`` of the timeline, the
  same for every model and every experiment.
* Before it, ``val_folds`` rolling-origin (expanding-window) validation folds of
  ``val_fold_fraction`` each. Fold k trains on [0, v_k) and validates on
  [v_k, v_k + w). The last fold ends where the test period starts.
* Model selection (HPO, window length, heads, ablation choices, early stopping)
  uses validation folds only. The final model ("final" split) trains on
  [0, test_start - w), early-stops on the last fold, and is evaluated once on test.
* Min-max scaling, ADF and Ljung-Box are fitted on the TRAINING rows of the split.
* If a target is differenced, the network predicts y_{t+1} - y_t (normalised);
  predictions are re-integrated as y_t + dy_hat and all metrics are computed on
  levels in physical units.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .emulator import DEMAND_COLS, TIER_METRICS, TIERS

AVAIL = ("free_cpu", "free_mem", "free_bw")


def efc_problem(df: pd.DataFrame, use_demand: bool = True) -> dict:
    """Column roles for the edge-fog-cloud dataset."""
    tier_cols = [f"{t}_{m}" for t in TIERS for m in TIER_METRICS]
    inputs = tier_cols + (list(DEMAND_COLS) if use_demand else [])
    groups = {
        "avail": [f"{t}_{m}" for t in TIERS for m in AVAIL],
        "latency": [f"{t}_latency_ms" for t in TIERS],
        "energy": [f"{t}_energy_j" for t in TIERS],
    }
    target_tier = {c: c.split("_")[0] for g in groups.values() for c in g}
    tier_inputs = {t: [f"{t}_{m}" for m in TIER_METRICS] for t in TIERS}
    return {"inputs": inputs, "groups": groups, "target_tier": target_tier,
            "tier_inputs": tier_inputs, "shared_inputs": list(DEMAND_COLS) if use_demand else [],
            "tiers": list(TIERS)}


def alibaba_problem(df: pd.DataFrame) -> dict:
    cols = ["cpu_util_percent", "mem_util_percent", "net_in", "net_out"]
    return {"inputs": cols, "groups": {"util": cols}, "target_tier": {c: "dc" for c in cols},
            "tier_inputs": {"dc": cols}, "shared_inputs": [], "tiers": ["dc"]}


def split_points(T: int, dcfg: dict, L: int) -> dict:
    test_start = int(round(T * (1 - dcfg["test_fraction"])))
    w = int(round(T * dcfg["val_fold_fraction"]))
    k = dcfg["val_folds"]
    folds = []
    for i in range(k):
        v0 = test_start - (k - i) * w
        folds.append({"train": (0, v0), "val": (v0, v0 + w)})
    final = {"train": (0, test_start - w), "val": (test_start - w, test_start), "test": (test_start, T)}
    return {"test_start": test_start, "w": w, "folds": folds, "final": final}


@dataclass
class Split:
    X: Dict[str, np.ndarray]
    Y: Dict[str, np.ndarray]          # network targets (normalised, possibly differenced)
    last: Dict[str, np.ndarray]       # y_t (normalised) for re-integration
    level: Dict[str, np.ndarray]      # y_{t+1} physical
    t_idx: Dict[str, np.ndarray]      # index t of the last input step
    diff_mask: np.ndarray
    x_min: np.ndarray
    x_span: np.ndarray
    target_cols: List[str]
    input_cols: List[str]
    groups: Dict[str, List[int]]      # group -> positions in target vector
    target_in_idx: List[int]          # position of each target column in the input vector
    diagnostics: pd.DataFrame = field(default=None)

    def to_physical(self, Ynet: np.ndarray, part: str) -> np.ndarray:
        """Network output (normalised / differenced) -> physical level."""
        lvl_norm = np.where(self.diff_mask[None, :], self.last[part] + Ynet, Ynet)
        idx = self.target_in_idx
        return lvl_norm * self.x_span[idx][None, :] + self.x_min[idx][None, :]


class WindowedData:
    def __init__(self, df: pd.DataFrame, problem: dict, cfg: dict, window: Optional[int] = None,
                 differencing: Optional[str] = None):
        self.df = df
        self.p = problem
        self.cfg = cfg
        self.L = int(window or cfg["data"]["window"])
        self.diff_mode = differencing or cfg["data"]["differencing"]
        self.input_cols = list(problem["inputs"])
        self.target_cols = [c for g in problem["groups"].values() for c in g]
        self.values = df[self.input_cols].values.astype(np.float64)
        tcols_missing = [c for c in self.target_cols if c not in self.input_cols]
        if tcols_missing:
            raise ValueError(f"targets must be input columns: {tcols_missing}")
        self.target_in_idx = [self.input_cols.index(c) for c in self.target_cols]
        g, pos = {}, 0
        for name, cols in problem["groups"].items():
            g[name] = list(range(pos, pos + len(cols)))
            pos += len(cols)
        self.groups = g
        self.T = len(df)
        self.sp = split_points(self.T, cfg["data"], self.L)

    # ------------------------------------------------------------------
    def _diagnostics(self, rows: np.ndarray) -> pd.DataFrame:
        from statsmodels.stats.diagnostic import acorr_ljungbox
        from statsmodels.tsa.stattools import adfuller
        warnings.filterwarnings("ignore", category=FutureWarning)
        out = []
        for j, c in zip(self.target_in_idx, self.target_cols):
            s = rows[:, j]
            s = s[-4000:]                                    # cap cost; still training rows only
            if np.std(s) < 1e-12:
                out.append({"series": c, "adf_p": 0.0, "ljungbox_p": 1.0})
                continue
            adf_p = adfuller(s, autolag="AIC", maxlag=48)[1]
            lb = acorr_ljungbox(s, lags=[self.cfg["data"]["ljungbox_lag"]], return_df=True)["lb_pvalue"].iloc[0]
            out.append({"series": c, "adf_p": float(adf_p), "ljungbox_p": float(lb)})
        return pd.DataFrame(out)

    def _windows(self, norm: np.ndarray, t0: int, t1: int):
        """Windows whose TARGET index t+1 lies in [t0, t1)."""
        L = self.L
        ts = np.arange(max(t0 - 1, L - 1), t1 - 1)
        if len(ts) == 0:
            return np.zeros((0, L, norm.shape[1]), np.float32), ts
        idx = ts[:, None] + np.arange(-L + 1, 1)[None, :]
        return norm[idx].astype(np.float32), ts

    def get(self, which: str = "final", fold: Optional[int] = None) -> Split:
        sp = self.sp["final"] if which == "final" else self.sp["folds"][fold]
        tr0, tr1 = sp["train"]
        rows = self.values[tr0:tr1]
        x_min = rows.min(0)
        x_span = np.where(rows.max(0) - x_min > 0, rows.max(0) - x_min, 1.0)
        norm = (self.values - x_min) / x_span
        diag = self._diagnostics(rows)
        if self.diff_mode == "all":
            dmask = np.ones(len(self.target_cols), bool)
        elif self.diff_mode == "none":
            dmask = np.zeros(len(self.target_cols), bool)
        else:
            dmask = (diag["adf_p"].values > self.cfg["data"]["adf_alpha"])
        parts = {"train": sp["train"], "val": sp["val"]}
        if "test" in sp:
            parts["test"] = sp["test"]
        X, Y, last, level, tix = {}, {}, {}, {}, {}
        ti = np.asarray(self.target_in_idx)
        for name, (a, b) in parts.items():
            xw, ts = self._windows(norm, a, b)
            y_next = norm[ts + 1][:, ti]
            y_now = norm[ts][:, ti]
            X[name] = xw
            Y[name] = np.where(dmask[None, :], y_next - y_now, y_next).astype(np.float32)
            last[name] = y_now.astype(np.float32)
            level[name] = self.values[ts + 1][:, ti]
            tix[name] = ts
        return Split(X, Y, last, level, tix, dmask, x_min, x_span, self.target_cols, self.input_cols,
                     self.groups, self.target_in_idx, diag)
