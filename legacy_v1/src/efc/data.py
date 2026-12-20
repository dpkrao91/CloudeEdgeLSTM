"""Data loading, preprocessing, windowing and splitting for the EFC dataset.

The dataset has one row per 5-minute scheduling interval and 15 metric columns:
    <tier>_free_cpu, <tier>_free_mem, <tier>_free_bw, <tier>_latency, <tier>_power
for tier in {edge, fog, cloud}.

Given a sliding window X_{t-L+1:t} of length L, the model predicts the next
interval t+1, grouped into three heads:
    availability (9) = [free_cpu, free_mem, free_bw] x {edge, fog, cloud}
    latency      (3) = [latency] x {edge, fog, cloud}
    energy       (3) = [power]   x {edge, fog, cloud}

Preprocessing follows the paper: min-max normalisation using training-set
statistics, plus Augmented Dickey-Fuller (stationarity) and Ljung-Box
(white-noise) diagnostics.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml


def load_config(path: str = "configs/default.yaml") -> dict:
    with open(path, "r") as fh:
        return yaml.safe_load(fh)


def _feature_columns(cfg: dict) -> Tuple[List[str], Dict[str, List[int]]]:
    """Return the ordered list of 15 feature columns and the target-index map."""
    tiers = cfg["data"]["tiers"]
    avail = cfg["data"]["avail_metrics"]
    lat = cfg["data"]["latency_metric"]
    pwr = cfg["data"]["power_metric"]

    cols: List[str] = []
    for tier in tiers:                       # column order matches the CSV
        for m in avail:
            cols.append(f"{tier}_{m}")
        cols.append(f"{tier}_{lat}")
        cols.append(f"{tier}_{pwr}")

    # indices (into the 15-dim feature vector) that belong to each head
    avail_idx, lat_idx, pwr_idx = [], [], []
    for t, tier in enumerate(tiers):
        base = t * (len(avail) + 2)
        avail_idx.extend([base + k for k in range(len(avail))])
        lat_idx.append(base + len(avail))
        pwr_idx.append(base + len(avail) + 1)
    target_idx = {"avail": avail_idx, "latency": lat_idx, "energy": pwr_idx}
    return cols, target_idx


@dataclass
class EFCData:
    """Container for windowed, normalised train/val/test tensors (as numpy)."""

    cfg: dict
    feature_cols: List[str] = field(default_factory=list)
    target_idx: Dict[str, List[int]] = field(default_factory=dict)
    x_min: np.ndarray = None
    x_max: np.ndarray = None
    splits: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)
    timestamps: np.ndarray = None

    # ---- construction -------------------------------------------------
    @classmethod
    def from_config(cls, cfg: dict) -> "EFCData":
        obj = cls(cfg=cfg)
        obj._build()
        return obj

    def _build(self) -> None:
        cfg = self.cfg
        csv_path = cfg["data"]["csv_path"]
        df = pd.read_csv(csv_path)
        self.timestamps = df["timestamp"].values
        self.feature_cols, self.target_idx = _feature_columns(cfg)
        values = df[self.feature_cols].values.astype(np.float32)  # (T, 15)

        L = cfg["data"]["window"]
        H = cfg["data"]["horizon"]
        ratio = cfg["data"]["train_test_ratio"]
        val_frac = cfg["data"]["val_fraction"]

        T = values.shape[0]
        n_train_raw = int(T * ratio)  # chronological split point

        # fit min-max on the *training* rows only (no leakage)
        train_block = values[:n_train_raw]
        self.x_min = train_block.min(axis=0)
        self.x_max = train_block.max(axis=0)
        denom = np.where(self.x_max - self.x_min == 0, 1.0, self.x_max - self.x_min)
        norm = (values - self.x_min) / denom

        # build sliding windows over the whole series, then split by index
        X, Y, idx = [], [], []
        for t in range(L - 1, T - H):
            X.append(norm[t - L + 1: t + 1])       # (L, 15)
            Y.append(norm[t + H])                  # (15,) next interval
            idx.append(t)
        X = np.asarray(X, dtype=np.float32)
        Y = np.asarray(Y, dtype=np.float32)
        idx = np.asarray(idx)

        # split windows so that a test window never contains training targets
        train_mask = idx < (n_train_raw - H)
        Xtr_all, Ytr_all = X[train_mask], Y[train_mask]
        Xte, Yte = X[~train_mask], Y[~train_mask]

        n_val = int(len(Xtr_all) * val_frac)
        Xtr, Ytr = Xtr_all[:-n_val], Ytr_all[:-n_val]
        Xval, Yval = Xtr_all[-n_val:], Ytr_all[-n_val:]

        self.splits = {
            "train": {"X": Xtr, "Y": Ytr},
            "val": {"X": Xval, "Y": Yval},
            "test": {"X": Xte, "Y": Yte},
        }

    # ---- helpers ------------------------------------------------------
    @property
    def n_features(self) -> int:
        return len(self.feature_cols)

    def head_targets(self, Y: np.ndarray) -> Dict[str, np.ndarray]:
        """Slice a (N, 15) target block into the three head targets."""
        return {
            "avail": Y[:, self.target_idx["avail"]],
            "latency": Y[:, self.target_idx["latency"]],
            "energy": Y[:, self.target_idx["energy"]],
        }

    def denormalise(self, arr: np.ndarray, idx: List[int]) -> np.ndarray:
        """Map normalised values in columns `idx` back to physical units."""
        span = (self.x_max - self.x_min)[idx]
        return arr * span + self.x_min[idx]


def diagnostics(cfg: dict) -> pd.DataFrame:
    """Run ADF (stationarity) and Ljung-Box (white-noise) tests per tier CPU.

    Returned as a tidy DataFrame; used by scripts/run_experiments.py and cited
    in the paper's Section 5.1 stationarity discussion.
    """
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.stats.diagnostic import acorr_ljungbox

    df = pd.read_csv(cfg["data"]["csv_path"])
    rows = []
    for tier in cfg["data"]["tiers"]:
        col = f"{tier}_free_cpu"
        s = df[col].values
        adf_raw = adfuller(s, autolag="AIC")[1]
        adf_diff = adfuller(np.diff(s), autolag="AIC")[1]
        lb = acorr_ljungbox(s, lags=[10], return_df=True)["lb_pvalue"].iloc[0]
        rows.append({
            "tier": tier,
            "adf_p_raw": adf_raw,
            "adf_p_diff": adf_diff,
            "ljungbox_p_raw": lb,
        })
    return pd.DataFrame(rows)
