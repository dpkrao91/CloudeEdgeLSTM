"""Sensitivity analysis over window length L and attention heads h.

Trains the hybrid at each setting and records availability R2. This simply
drives train_job.py + eval_job.py programmatically so every point is produced
by the exact same code path as the main comparison.

    python scripts/run_sensitivity.py --windows 6 12 24 36 --heads 1 2 4 8 \
        --epochs 22 --train-cap 3000
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import os

HERE = os.path.dirname(__file__)


def run(cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, nargs="*", default=[6, 12, 24, 36, 48])
    ap.add_argument("--heads", type=int, nargs="*", default=[1, 2, 4, 6, 8])
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--train-cap", type=int, default=3000)
    args = ap.parse_args()
    py = sys.executable

    for L in args.windows:
        tag = f"win{L}"
        run([py, f"{HERE}/train_job.py", "--model", "lstm_transformer", "--tag", tag,
             "--window", str(L), "--epochs", str(args.epochs), "--batch", str(args.batch),
             "--train-cap", str(args.train_cap), "--wall", "999", "--no-eval"])
        run([py, f"{HERE}/eval_job.py", "--tags", tag, "--window", str(L),
             "--model-map", f'{{"{tag}": "lstm_transformer"}}',
             "--results", "results/tables/sensitivity_window.json"])

    for h in args.heads:
        tag = f"heads{h}"
        run([py, f"{HERE}/train_job.py", "--model", "lstm_transformer", "--tag", tag,
             "--heads", str(h), "--epochs", str(args.epochs), "--batch", str(args.batch),
             "--train-cap", str(args.train_cap), "--wall", "999", "--no-eval"])
        run([py, f"{HERE}/eval_job.py", "--tags", tag, "--heads", str(h),
             "--model-map", f'{{"{tag}": "lstm_transformer"}}',
             "--results", "results/tables/sensitivity_heads.json"])


if __name__ == "__main__":
    main()
