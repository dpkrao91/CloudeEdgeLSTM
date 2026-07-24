"""Synthesise an edge-fog-cloud workload dataset with the repository schema.

The paper's dataset combines public cluster traces (Google, Alibaba) with an
EdgeCloudSim-emulated three-tier topology. Those traces cannot be redistributed
here, so this script generates a *schema-compatible* substitute: a 60-day,
5-minute-resolution series with the same 15 columns, daily/weekly seasonality,
bursts, and cross-tier coupling (edge offloads show up later as fog load). Use
it to run the full pipeline end-to-end when the original CSV is unavailable.

    python scripts/generate_dataset.py --out data/efc_dataset.csv --days 60 --seed 0
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def _seasonal(t, day, week, phase=0.0):
    return (0.6
            + 0.15 * np.sin(2 * np.pi * (t / day) + phase)      # daily
            + 0.06 * np.sin(2 * np.pi * (t / week) + phase))     # weekly


def generate(days=60, step_min=5, seed=0):
    rng = np.random.default_rng(seed)
    n = days * 24 * 60 // step_min
    t = np.arange(n)
    day = 24 * 60 // step_min
    week = 7 * day

    # edge: noisy, sharp bursts
    edge_load = _seasonal(t, day, week) + 0.08 * rng.standard_normal(n)
    bursts = (rng.random(n) < 0.01) * rng.uniform(0.1, 0.3, n)
    edge_load = np.clip(edge_load + bursts, 0.05, 0.98)

    # fog: smoother + delayed coupling to edge (offloads arrive later)
    delay = 3
    coupled = np.concatenate([np.zeros(delay), edge_load[:-delay]])
    fog_load = np.clip(0.55 * _seasonal(t, day, week, 0.3) + 0.3 * coupled
                       + 0.04 * rng.standard_normal(n), 0.05, 0.98)

    # cloud: very smooth, slow drift
    cloud_load = np.clip(_seasonal(t, day, week, 0.6) * 0.5 + 0.35
                         + 0.02 * rng.standard_normal(n), 0.05, 0.98)

    def tier(load, lat_base, lat_span, pw_base, pw_span, noise):
        free_cpu = np.clip(1 - load + noise * rng.standard_normal(n), 0.02, 0.99)
        free_mem = np.clip(1 - 0.8 * load + noise * rng.standard_normal(n), 0.02, 0.99)
        free_bw = np.clip(1 - 0.9 * load + noise * rng.standard_normal(n), 0.02, 0.99)
        latency = lat_base + lat_span * load + 0.5 * rng.standard_normal(n)
        power = pw_base + pw_span * load + pw_span * 0.03 * rng.standard_normal(n)
        return free_cpu, free_mem, free_bw, latency, power

    e = tier(edge_load, 8, 6, 1.5, 1.0, 0.04)
    f = tier(fog_load, 30, 10, 70, 20, 0.03)
    c = tier(cloud_load, 125, 15, 700, 120, 0.02)

    start = pd.Timestamp("2024-01-01")
    ts = start + pd.to_timedelta(t * step_min, unit="m")
    cols = {"timestamp": ts}
    for name, vals in zip(["edge", "fog", "cloud"], [e, f, c]):
        for k, arr in zip(["free_cpu", "free_mem", "free_bw", "latency", "power"], vals):
            cols[f"{name}_{k}"] = np.round(arr, 5)
    return pd.DataFrame(cols)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/efc_dataset.csv")
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    df = generate(days=args.days, seed=args.seed)
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df)} rows x {df.shape[1]} cols -> {args.out}")


if __name__ == "__main__":
    main()
