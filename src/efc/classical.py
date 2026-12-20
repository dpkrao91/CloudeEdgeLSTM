"""Classical baselines: persistence, seasonal-naive, ARIMA, LightGBM (lag features).

All return one-step-ahead predictions of the target series in PHYSICAL units for
the target indices t+1 given in ``split.t_idx[part]``.
"""
from __future__ import annotations

import warnings
from typing import Dict

import numpy as np

from .data import Split, WindowedData


def persistence(wd: WindowedData, split: Split, part: str) -> np.ndarray:
    t = split.t_idx[part]
    return wd.values[t][:, split.target_in_idx]


def seasonal_naive(wd: WindowedData, split: Split, part: str, lag: int) -> np.ndarray:
    t = split.t_idx[part]
    src = np.maximum(t + 1 - lag, 0)
    out = wd.values[src][:, split.target_in_idx]
    early = (t + 1 - lag) < 0
    out[early] = wd.values[t[early]][:, split.target_in_idx]    # fall back to persistence
    return out


def arima(wd: WindowedData, split: Split, parts, acfg: dict, train_end: int) -> Dict[str, np.ndarray]:
    """Order (p,d,q) chosen by AIC on training rows (d from the ADF rule); parameters are
    then FIXED and the Kalman filter produces one-step-ahead predictions on the full series."""
    from statsmodels.tsa.arima.model import ARIMA
    res = {p: np.zeros((len(split.t_idx[p]), len(split.target_cols))) for p in parts}
    fit_rows = slice(max(0, train_end - 3000), train_end)        # cap fitting cost
    for j, col_i in enumerate(split.target_in_idx):
        s = wd.values[:, col_i]
        d = int(split.diff_mask[j]) if acfg.get("d_from_adf", True) else 0
        best = np.inf
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for p in range(0, acfg["max_p"] + 1):
                for q in range(0, acfg["max_q"] + 1):
                    if p == q == 0:
                        continue
                    try:
                        r = ARIMA(s[fit_rows], order=(p, d, q), trend="n" if d else "c").fit()
                        if r.aic < best:
                            best, best_res = r.aic, r
                    except Exception:
                        continue
            full = best_res.apply(s, refit=False)
            pred = full.predict(start=0, end=len(s) - 1)               # one-step-ahead, in-sample
        for p in parts:
            res[p][:, j] = pred[split.t_idx[p] + 1]
    return res


def _lag_features(values: np.ndarray, col: int, lags, t: np.ndarray, period: int) -> np.ndarray:
    feats = [values[t]]                                            # current value of every channel
    for l in lags:
        feats.append(values[np.maximum(t - l + 1, 0), col][:, None])
    tod = (t % period) / period
    feats.append(np.stack([np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod)], 1))
    return np.concatenate(feats, 1)


def lightgbm(wd: WindowedData, split: Split, parts, lcfg: dict, period: int, seed: int = 0) -> Dict[str, np.ndarray]:
    """One LightGBM regressor per target, predicting y_{t+1} - y_t from lag features."""
    import lightgbm as lgb
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", message=".*eval_set.*")
    lags = [l for l in lcfg["lags"] if l < len(wd.values) // 4] or [1]
    if period not in lags and period < len(wd.values) // 4:
        lags = sorted(set(lags) | {period})
    res = {p: np.zeros((len(split.t_idx[p]), len(split.target_cols))) for p in parts}
    for j, col in enumerate(split.target_in_idx):
        Xtr = _lag_features(wd.values, col, lags, split.t_idx["train"], period)
        ytr = wd.values[split.t_idx["train"] + 1, col] - wd.values[split.t_idx["train"], col]
        Xva = _lag_features(wd.values, col, lags, split.t_idx["val"], period)
        yva = wd.values[split.t_idx["val"] + 1, col] - wd.values[split.t_idx["val"], col]
        m = lgb.LGBMRegressor(n_estimators=lcfg["n_estimators"], learning_rate=lcfg["learning_rate"],
                              num_leaves=lcfg["num_leaves"], random_state=seed, verbose=-1)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(30, verbose=False)])
        for p in parts:
            t = split.t_idx[p]
            res[p][:, j] = wd.values[t, col] + m.predict(_lag_features(wd.values, col, lags, t, period))
    return res
