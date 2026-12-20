#!/usr/bin/env python
"""Measure latency and peak memory of the compressed models ON THE TARGET DEVICE
(e.g. Raspberry Pi 4). The manuscript may only quote device numbers produced by
this script on that device.

    python scripts/bench_device.py --models-dir results/models/compressed --out rpi_bench.json

Each model file is benchmarked in a fresh Python process (same code as the
`compression` stage): batch-1 median / p95 latency and the increase of peak
resident memory caused by loading the model and running inference.
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from efc.compress import bench_isolated, host_info  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--out", default="device_bench.json")
    ap.add_argument("--window", type=int, default=24)
    ap.add_argument("--features", type=int, default=21)
    ap.add_argument("--threads", type=int, nargs="*", default=[1, 4])
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args()
    res = {"host": host_info(), "results": {}}
    for f in sorted(glob.glob(os.path.join(a.models_dir, "*.pt"))):
        name = os.path.basename(f)[:-3]
        res["results"][name] = {f"t{t}": bench_isolated(f, a.window, a.features, t, a.reps) for t in a.threads}
        print(name, json.dumps(res["results"][name]))
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
