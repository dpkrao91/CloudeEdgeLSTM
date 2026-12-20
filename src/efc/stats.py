"""Significance tests (answers R3.6)."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy import stats


def wilcoxon_paired(a: List[float], b: List[float]) -> Dict:
    """Two-sided Wilcoxon signed-rank on paired runs (same train/workload seeds)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or np.allclose(a, b):
        return {"n": int(len(a)), "stat": float("nan"), "p": float("nan")}
    r = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {"n": int(len(a)), "stat": float(r.statistic), "p": float(r.pvalue)}


def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(((p, k) for k, p in pvals.items() if np.isfinite(p)))
    m, out, running = len(items), {}, 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    for k, p in pvals.items():
        out.setdefault(k, float("nan"))
    return out


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int = 1, power: int = 2) -> Dict:
    """DM test with Harvey-Leybourne-Newbold small-sample correction.
    e1, e2: forecast errors (same timestamps). Negative statistic => model 1 better."""
    d = np.abs(e1) ** power - np.abs(e2) ** power
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10 or np.allclose(d, 0):
        return {"dm": float("nan"), "p": float("nan")}
    dbar = d.mean()
    gamma = [np.mean((d[k:] - dbar) * (d[: n - k] - dbar)) for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    dm = dbar / np.sqrt(max(var, 1e-18))
    corr = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm *= corr
    p = 2 * stats.t.sf(np.abs(dm), df=n - 1)
    return {"dm": float(dm), "p": float(p)}
