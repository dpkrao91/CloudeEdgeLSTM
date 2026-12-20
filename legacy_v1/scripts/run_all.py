"""One-command driver for the full experiment suite.

On a normal workstation (CPU is fine) this reproduces the whole pipeline:
train all six models, evaluate them, run compression, ablation, sensitivity and
build every figure/table. On very constrained machines, pass --train-cap and a
smaller --epochs (this is how the shipped results/ artifacts were produced:
--epochs 22 --train-cap 3000).

    python scripts/run_all.py                       # full paper-scale run
    python scripts/run_all.py --epochs 22 --train-cap 3000   # reduced-scale
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(__file__)
MODELS = ["cnn", "lstm", "transformer", "gnn", "cnn_lstm", "lstm_transformer"]


def sh(cmd):
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--train-cap", type=int, default=None)
    ap.add_argument("--skip", nargs="*", default=[],
                    help="stages to skip: ablation sensitivity compression")
    args = ap.parse_args()
    py = sys.executable
    cap = ["--train-cap", str(args.train_cap)] if args.train_cap else []

    for model in MODELS:
        extras = ["--save-extras"] if model == "lstm_transformer" else []
        sh([py, f"{HERE}/train_job.py", "--model", model, "--epochs", str(args.epochs),
            "--batch", str(args.batch), "--wall", "1e9", "--no-eval"] + cap + extras)
    sh([py, f"{HERE}/eval_job.py", "--tags", *MODELS, "--extras-tag", "lstm_transformer"])

    if "compression" not in args.skip:
        sh([py, f"{HERE}/run_compression.py"] + cap)
    if "ablation" not in args.skip:
        sh([py, f"{HERE}/run_ablation.py", "--epochs", str(args.epochs)] + cap)
    if "sensitivity" not in args.skip:
        sh([py, f"{HERE}/run_sensitivity.py", "--epochs", str(args.epochs)] + cap)

    sh([py, f"{HERE}/make_figures.py"])
    print("\nDone. See results/tables/*.csv and results/figures/*.png")


if __name__ == "__main__":
    main()
