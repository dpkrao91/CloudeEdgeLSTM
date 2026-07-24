"""Train a single model configuration and record its test metrics.

Designed to run one job per invocation so each run is self-contained. Results
accumulate in a JSON file; checkpoints go to results/checkpoints/.

Examples
--------
    python scripts/train_job.py --model lstm_transformer --epochs 40 --save-extras
    python scripts/train_job.py --model cnn --epochs 40
    python scripts/train_job.py --model lstm_transformer --window 12 --tag L12 \
        --results results/tables/sensitivity_window.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import jax
jax.config.update("jax_compilation_cache_dir", os.environ.get("JAX_CACHE", "/tmp/jaxcache"))
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)

import pickle

import numpy as np
from jax import random
import equinox as eqx

from efc.data import EFCData, load_config
from efc import models
from efc.train import train_continue, evaluate
from efc.metrics import regression_metrics, per_tier_rmse


def denorm_metrics(data, preds, targets, head):
    """Metrics in physical units for latency/energy; normalised for availability."""
    if head == "avail":
        return regression_metrics(targets[head], preds[head])
    idx = data.target_idx["latency" if head == "latency" else "energy"]
    yp = data.denormalise(preds[head], idx)
    yt = data.denormalise(targets[head], idx)
    return regression_metrics(yt, yp)


def update_json(path, key, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    blob = {}
    if os.path.exists(path):
        with open(path) as fh:
            blob = json.load(fh)
    blob[key] = value
    with open(path, "w") as fh:
        json.dump(blob, fh, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=models.MODEL_REGISTRY)
    ap.add_argument("--tag", default=None, help="result key (defaults to model name)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--wall", type=float, default=30.0, help="wall-clock budget (s)")
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--heads", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--results", default="results/tables/comparison.json")
    ap.add_argument("--save-extras", action="store_true")
    ap.add_argument("--no-eval", action="store_true", help="train/checkpoint only; evaluate separately")
    ap.add_argument("--train-cap", type=int, default=None,
                    help="subsample the training windows to this many (reduced-scale runs)")
    ap.add_argument("--weight-decay", type=float, default=None, help="override L2 coefficient (ablation)")
    ap.add_argument("--avail-only", action="store_true", help="single-task: train availability head only")
    args = ap.parse_args()

    tag = args.tag or args.model
    cfg = load_config(os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml"))
    cfg["data"]["csv_path"] = os.path.join(os.path.dirname(__file__), "..", cfg["data"]["csv_path"])
    cfg["train"]["batch_size"] = args.batch
    cfg["train"]["seed"] = args.seed
    if args.window:
        cfg["data"]["window"] = args.window
    if args.heads:
        cfg["model"]["attention_heads"] = args.heads
    if args.weight_decay is not None:
        cfg["train"]["weight_decay"] = args.weight_decay
    if args.avail_only:
        cfg["train"]["loss_weights"] = [1.0, 0.0, 0.0]

    data = EFCData.from_config(cfg)
    if args.train_cap and data.splits["train"]["X"].shape[0] > args.train_cap:
        rng = np.random.default_rng(0)
        sel = np.sort(rng.choice(data.splits["train"]["X"].shape[0], args.train_cap, replace=False))
        data.splits["train"]["X"] = data.splits["train"]["X"][sel]
        data.splits["train"]["Y"] = data.splits["train"]["Y"][sel]
    key = random.PRNGKey(args.seed)
    model = models.build_model(args.model, data.n_features, cfg["model"], key)
    n_params = models.count_parameters(model)

    os.makedirs("results/checkpoints", exist_ok=True)
    state_path = f"results/checkpoints/{tag}.state.pkl"
    state = None
    if os.path.exists(state_path):
        with open(state_path, "rb") as fh:
            state = pickle.load(fh)

    t0 = time.time()
    model, state = train_continue(model, data, cfg, target_epochs=args.epochs,
                                  wall_budget_s=args.wall, state=state, verbose=True)
    train_time = time.time() - t0

    with open(state_path, "wb") as fh:
        pickle.dump(state, fh)

    eqx.tree_serialise_leaves(f"results/checkpoints/{tag}.eqx", model)
    if not state["done"]:
        print(f"[PARTIAL] {tag}: {state['epoch']}/{args.epochs} epochs "
              f"(best_val={state['best_val']:.5f}); re-run to continue.", flush=True)
        return
    # persist the loss history for the training-curve figure
    np.savez(f"results/checkpoints/{tag}.hist.npz",
             train=np.array(state["history"]["train"]),
             val=np.array(state["history"]["val"]))
    if args.no_eval:
        print(f"[TRAINED] {tag}: {state['epoch']} epochs done "
              f"(best_val={state['best_val']:.5f}); evaluate with eval_job.py.", flush=True)
        return

    record = evaluate_and_record(args.model, tag, n_params, state, model, data,
                                 args.results, args.save_extras)
    print(json.dumps(record, indent=2), flush=True)


def evaluate_and_record(model_name, tag, n_params, state, model, data, results_path, save_extras):
    ev = evaluate(model, data)
    preds, targets = ev["preds"], ev["targets"]
    heads = {h: denorm_metrics(data, preds, targets, h) for h in ("avail", "latency", "energy")}
    ptier = per_tier_rmse(targets["avail"], preds["avail"])
    record = {
        "model": model_name, "params": int(n_params),
        "epochs_ran": state["epoch"], "best_val": state["best_val"],
        "avail": heads["avail"], "latency": heads["latency"], "energy": heads["energy"],
        "per_tier_avail_rmse": ptier,
    }
    update_json(results_path, tag, record)
    if save_extras:
        fog_cpu = 3  # edge cpu/mem/bw (0-2) then fog cpu (3)
        err = preds["avail"][:, fog_cpu] - targets["avail"][:, fog_cpu]
        np.savez("results/hybrid_extras.npz",
                 hist_train=np.array(state["history"]["train"]),
                 hist_val=np.array(state["history"]["val"]),
                 fog_cpu_pred=preds["avail"][:, fog_cpu],
                 fog_cpu_true=targets["avail"][:, fog_cpu],
                 fog_cpu_err=err)
    return record


if __name__ == "__main__":
    main()
