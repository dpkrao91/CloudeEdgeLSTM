"""Ablation study on the availability head.

Each variant is trained with the same code path as the main comparison. The two
architectural ablations map onto the plain-Transformer and plain-LSTM baselines
(i.e. removing one half of the hybrid); the recipe ablations toggle L2 and the
multi-task heads.

    python scripts/run_ablation.py --epochs 22 --train-cap 3000

Variants:
    full                LSTM-Transformer, full recipe
    transformer_only    remove LSTM front-end   (== transformer baseline)
    lstm_only           remove Transformer back-end (== lstm baseline)
    no_l2               hybrid, weight_decay = 0
    single_task         hybrid, availability head only (loss weights 1,0,0)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(__file__)
RES = "results/tables/ablation.json"


def sh(cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--train-cap", type=int, default=3000)
    args = ap.parse_args()
    py = sys.executable
    common = ["--epochs", str(args.epochs), "--batch", str(args.batch),
              "--train-cap", str(args.train_cap), "--wall", "999", "--no-eval"]

    jobs = [
        ("full", "lstm_transformer", []),
        ("transformer_only", "transformer", []),
        ("lstm_only", "lstm", []),
        ("no_l2", "lstm_transformer", ["--weight-decay", "0.0"]),
        ("single_task", "lstm_transformer", ["--avail-only"]),
    ]
    for tag, model, extra in jobs:
        sh([py, f"{HERE}/train_job.py", "--model", model, "--tag", tag] + common + extra)
        sh([py, f"{HERE}/eval_job.py", "--tags", tag,
            "--model-map", f'{{"{tag}": "{model}"}}', "--results", RES])

    print("ablation results in", RES)


if __name__ == "__main__":
    main()
