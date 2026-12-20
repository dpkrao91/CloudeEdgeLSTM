"""Download and load the public data-centre traces used by the emulator.

Source: Fernández-Montes & Fernández Cerero, "DataCenter-Traces-Datasets",
Zenodo record 14564935 (v2, 28 Dec 2024), CC-BY 4.0. The record contains
data-centre-wide averages of three public traces, already aggregated to
300-s steps:

* Google cluster trace 2019 (Borg, May 2019): avg_cpu, avg_mem, avg_assigned_mem,
  avg_cycles_per_instruction (fractions of capacity).
* Azure public VM trace v2 (2019): timestamp, cpu_usage, assigned_mem (totals).
* Alibaba cluster trace v2018 (8 days): cpu_util_percent, mem_util_percent,
  net_in, net_out, disk_io_percent (percent).

Every file is md5-checked so the exact bytes used in the paper are pinned.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
from typing import Dict

import numpy as np
import pandas as pd

ZENODO_URL = "https://zenodo.org/records/{rec}/files/{name}?download=1"


class TraceUnavailable(RuntimeError):
    pass


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(cfg: dict, key: str) -> str:
    """Return the local path of trace ``key``, downloading it if needed."""
    tcfg = cfg["traces"]
    meta = tcfg["files"][key]
    path = os.path.join(cfg["paths"]["cache_dir"], meta["name"])
    if not os.path.exists(path):
        url = ZENODO_URL.format(rec=tcfg["zenodo_record"], name=meta["name"])
        try:
            urllib.request.urlretrieve(url, path + ".part")
            os.replace(path + ".part", path)
        except Exception as exc:  # network blocked, offline, ...
            if os.path.exists(path + ".part"):
                os.remove(path + ".part")
            raise TraceUnavailable(f"could not download {url}: {exc}") from exc
    got = _md5(path)
    if got != meta["md5"]:
        raise TraceUnavailable(f"md5 mismatch for {path}: {got} != {meta['md5']}")
    return path


def _synthetic_standin(n: int, seed: int, kind: str) -> pd.DataFrame:
    """Software-test stand-in. Clearly NOT a real trace."""
    rng = np.random.default_rng(1000 + seed + {"google2019": 1, "azure2019": 2}.get(kind, 3))
    t = np.arange(n)
    day = 288
    ph = rng.uniform(0, 2 * np.pi)
    base = 0.5 + 0.2 * np.sin(2 * np.pi * t / day + ph) + 0.05 * np.sin(2 * np.pi * t / (7 * day))
    ar = np.zeros(n)
    for i in range(1, n):
        ar[i] = 0.97 * ar[i - 1] + 0.02 * rng.standard_normal()
    x = np.clip(base + ar, 0.02, 0.98)
    if kind == "google2019":
        return pd.DataFrame({"avg_cpu": x, "avg_mem": np.clip(0.6 * x + 0.1 + 0.05 * np.cumsum(rng.standard_normal(n)) / np.sqrt(n), 0, 1),
                             "avg_assigned_mem": 0.6, "avg_cycles_per_instruction": 150.0})
    if kind == "azure2019":
        return pd.DataFrame({"timestamp": t * 300, "cpu_usage": 6e6 * x,
                             "assigned_mem": 2e6 * (0.9 + 0.1 * x)})
    return pd.DataFrame({"cpu_util_percent": 100 * x, "mem_util_percent": 80 + 10 * x,
                         "net_in": 30 + 10 * x, "net_out": 25 + 8 * x,
                         "disk_io_percent": 5 + 3 * x})


def load_trace(cfg: dict, key: str) -> pd.DataFrame:
    """Load one trace as a DataFrame (300-s rows, original columns).

    Adds ``source`` attribute: 'zenodo' or 'SYNTHETIC_STANDIN'.
    """
    try:
        df = pd.read_csv(fetch(cfg, key))
        df.attrs["source"] = "zenodo:" + cfg["traces"]["files"][key]["md5"]
    except TraceUnavailable:
        if not cfg["traces"].get("allow_synthetic_standin", False):
            raise
        n = {"google2019": 8640, "azure2019": 8640, "alibaba2018": 2304}[key]
        df = _synthetic_standin(n, 0, key)
        df.attrs["source"] = "SYNTHETIC_STANDIN"
    df = df.replace([np.inf, -np.inf], np.nan).interpolate(limit_direction="both")
    return df


def background_series(df: pd.DataFrame, key: str, n_train_rows: int) -> Dict[str, np.ndarray]:
    """Map a trace to normalised background signals z in [0, 1].

    Normalisation uses the 0.5 / 99.5 % quantiles of the *training* rows only,
    so no information from the test period leaks into the emulator scaling.
    Returns dict with 'cpu' and 'mem'.
    """
    if key == "google2019":
        cpu, mem = df["avg_cpu"].values, df["avg_mem"].values
    elif key == "azure2019":
        cpu, mem = df["cpu_usage"].values, df["assigned_mem"].values
    elif key == "alibaba2018":
        cpu, mem = df["cpu_util_percent"].values, df["mem_util_percent"].values
    else:
        raise KeyError(key)
    out = {}
    for name, s in (("cpu", cpu), ("mem", mem)):
        s = s.astype(float)
        lo, hi = np.quantile(s[:n_train_rows], [0.005, 0.995])
        out[name] = np.clip((s - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    return out
