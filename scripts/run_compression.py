"""Run the lightweight-deployment pipeline (prune + INT8) on a trained model.

    python scripts/run_compression.py --tag lstm_transformer --train-cap 3000
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import jax
jax.config.update("jax_compilation_cache_dir", os.environ.get("JAX_CACHE", "/tmp/jaxcache"))
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)

import numpy as np
from jax import random
import equinox as eqx

from efc.data import EFCData, load_config
from efc import models
from efc.compress import run_compression


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="lstm_transformer")
    ap.add_argument("--model", default="lstm_transformer")
    ap.add_argument("--train-cap", type=int, default=3000)
    ap.add_argument("--finetune-epochs", type=int, default=5)
    ap.add_argument("--results", default="results/tables/compression.json")
    args = ap.parse_args()

    cfg = load_config(os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml"))
    cfg["data"]["csv_path"] = os.path.join(os.path.dirname(__file__), "..", cfg["data"]["csv_path"])
    cfg["train"]["batch_size"] = 256
    cfg["compress"]["prune_finetune_epochs"] = args.finetune_epochs
    cfg["compress"]["latency_reps"] = 25
    data = EFCData.from_config(cfg)
    if args.train_cap and data.splits["train"]["X"].shape[0] > args.train_cap:
        rng = np.random.default_rng(0)
        sel = np.sort(rng.choice(data.splits["train"]["X"].shape[0], args.train_cap, replace=False))
        data.splits["train"]["X"] = data.splits["train"]["X"][sel]
        data.splits["train"]["Y"] = data.splits["train"]["Y"][sel]
    # cap the test split used for the compression R2 readouts (speed); the main
    # comparison table uses the full test set via eval_job.py.
    data.splits["test"]["X"] = data.splits["test"]["X"][:1200]
    data.splits["test"]["Y"] = data.splits["test"]["Y"][:1200]

    template = models.build_model(args.model, data.n_features, cfg["model"], random.PRNGKey(0))
    model = eqx.tree_deserialise_leaves(f"results/checkpoints/{args.tag}.eqx", template)

    out = run_compression(model, data, cfg)
    os.makedirs(os.path.dirname(args.results), exist_ok=True)
    with open(args.results, "w") as fh:
        json.dump(out["table"], fh, indent=2)
    for row in out["table"]:
        print(row, flush=True)


if __name__ == "__main__":
    main()
