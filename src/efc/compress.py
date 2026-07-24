"""Lightweight-deployment pipeline: magnitude pruning + INT8 quantisation.

Mirrors Section 4.3 of the paper.

* Magnitude pruning: global unstructured L1 pruning -- the smallest-magnitude
  weights (by absolute value, across the whole model) are zeroed to reach the
  target sparsity, then the surviving weights are fine-tuned for a few epochs.
* INT8 quantisation: weights are quantised to 8-bit integers with a per-tensor
  scale/zero-point (Eq. 20). We report the effect on accuracy and the resulting
  on-disk footprint (non-zero weights at 1 byte each after INT8).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .data import EFCData
from .train import train_model, evaluate, inference_latency_ms


def _weight_leaves(model):
    params = eqx.filter(model, eqx.is_inexact_array)
    leaves, treedef = jax.tree_util.tree_flatten(params)
    return leaves, treedef, params


def global_prune(model, sparsity: float):
    """Zero the smallest-magnitude weights globally to reach `sparsity`."""
    leaves, treedef, _ = _weight_leaves(model)
    flat = jnp.concatenate([jnp.abs(x).ravel() for x in leaves])
    k = int(sparsity * flat.size)
    if k <= 0:
        return model
    thresh = jnp.sort(flat)[k]
    new_leaves = [jnp.where(jnp.abs(x) >= thresh, x, 0.0) for x in leaves]
    new_params = jax.tree_util.tree_unflatten(treedef, new_leaves)
    return eqx.combine(new_params, model)


def nonzero_params(model) -> int:
    leaves, _, _ = _weight_leaves(model)
    return int(sum(int((x != 0).sum()) for x in leaves))


def total_params(model) -> int:
    leaves, _, _ = _weight_leaves(model)
    return int(sum(x.size for x in leaves))


def fake_quantize_int8(model):
    """Per-tensor symmetric INT8 fake-quantisation of the weights (Eq. 20)."""
    leaves, treedef, _ = _weight_leaves(model)
    q_leaves = []
    for x in leaves:
        max_abs = jnp.max(jnp.abs(x))
        scale = jnp.where(max_abs > 0, max_abs / 127.0, 1.0)
        xq = jnp.clip(jnp.round(x / scale), -127, 127) * scale
        q_leaves.append(xq)
    new_params = jax.tree_util.tree_unflatten(treedef, q_leaves)
    return eqx.combine(new_params, model)


def run_compression(model, data: EFCData, cfg: dict) -> Dict:
    ccfg = cfg["compress"]
    rows = []
    lat_reps = int(ccfg.get("latency_reps", 100))

    def avail_r2(m):
        return evaluate(m, data)["metrics"]["avail"]["r2"]

    n_params = total_params(model)
    rows.append({
        "variant": "Full FP32",
        "params_M": round(n_params / 1e6, 3),
        "size_MB": round(n_params * 4 / (1024 ** 2), 2),
        "avail_r2": round(avail_r2(model), 4),
        "latency_ms": round(inference_latency_ms(model, data, lat_reps), 2),
    })

    # prune + fine-tune
    pruned = global_prune(model, ccfg["prune_sparsity"])
    pruned, _ = train_model(pruned, data, cfg, epochs=ccfg["prune_finetune_epochs"], verbose=False)
    pruned = global_prune(pruned, ccfg["prune_sparsity"])   # re-apply mask after fine-tune
    nz = nonzero_params(pruned)
    rows.append({
        "variant": f"+ Pruning ({int(ccfg['prune_sparsity']*100)}% sparsity)",
        "params_M": round(nz / 1e6, 3),
        "size_MB": round(nz * 4 / (1024 ** 2), 2),
        "avail_r2": round(avail_r2(pruned), 4),
        "latency_ms": round(inference_latency_ms(pruned, data, lat_reps), 2),
    })

    if ccfg.get("quantize", True):
        q = fake_quantize_int8(pruned)
        rows.append({
            "variant": "+ INT8 quantisation",
            "params_M": round(nz / 1e6, 3),
            "size_MB": round(nz * 1 / (1024 ** 2), 2),   # ~1 byte per non-zero weight
            "avail_r2": round(avail_r2(q), 4),
            "latency_ms": round(inference_latency_ms(q, data, lat_reps), 2),
        })
    return {"table": rows, "pruned": pruned}
