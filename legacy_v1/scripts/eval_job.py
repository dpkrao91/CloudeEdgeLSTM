"""Evaluate one or more trained checkpoints and write metrics to JSON.

Kept separate from training so that training runs can use their whole time
window for optimisation. Reads results/checkpoints/<tag>.eqx (+ .state.pkl for
epoch/val bookkeeping) and appends metrics to the results JSON.

    python scripts/eval_job.py --tags cnn lstm transformer gnn cnn_lstm lstm_transformer
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import jax
jax.config.update("jax_compilation_cache_dir", os.environ.get("JAX_CACHE", "/tmp/jaxcache"))
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)

from jax import random
import equinox as eqx

from efc.data import EFCData, load_config
from efc import models
from train_job import evaluate_and_record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--model-map", default=None,
                    help="optional json mapping tag->model when tag != model name")
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--heads", type=int, default=None)
    ap.add_argument("--results", default="results/tables/comparison.json")
    ap.add_argument("--extras-tag", default=None, help="tag to also dump fog-CPU extras for")
    args = ap.parse_args()

    mmap = json.loads(args.model_map) if args.model_map else {}
    cfg = load_config(os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml"))
    cfg["data"]["csv_path"] = os.path.join(os.path.dirname(__file__), "..", cfg["data"]["csv_path"])
    if args.window:
        cfg["data"]["window"] = args.window
    if args.heads:
        cfg["model"]["attention_heads"] = args.heads
    data = EFCData.from_config(cfg)

    for tag in args.tags:
        model_name = mmap.get(tag, tag)
        template = models.build_model(model_name, data.n_features, cfg["model"], random.PRNGKey(0))
        model = eqx.tree_deserialise_leaves(f"results/checkpoints/{tag}.eqx", template)
        with open(f"results/checkpoints/{tag}.state.pkl", "rb") as fh:
            state = pickle.load(fh)
        n_params = models.count_parameters(model)
        rec = evaluate_and_record(model_name, tag, n_params, state, model, data,
                                  args.results, save_extras=(tag == args.extras_tag))
        print(f"{tag:18s} availR2={rec['avail']['r2']:.4f} "
              f"latR2={rec['latency']['r2']:.4f} enR2={rec['energy']['r2']:.4f}", flush=True)


if __name__ == "__main__":
    main()
