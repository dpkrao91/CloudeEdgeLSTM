"""Training and evaluation with the multi-task weighted-MSE loss (JAX / Optax).

The per-epoch minibatch loop is compiled into a single ``lax.scan`` so that an
entire epoch runs as one XLA program (no Python-level per-step dispatch). This
keeps CPU training fast enough to reproduce the full experiment suite.
"""
from __future__ import annotations

import time
from functools import partial
from typing import Dict, Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import lax, random

from .data import EFCData
from .metrics import regression_metrics


def _split_targets_arr(Y, ti):
    return {"avail": Y[:, ti["avail"]], "latency": Y[:, ti["latency"]], "energy": Y[:, ti["energy"]]}


def _batch_apply(model, X, key, inference):
    if key is None:
        return jax.vmap(lambda x: model(x, key=None, inference=inference))(X)
    keys = random.split(key, X.shape[0])
    return jax.vmap(lambda x, k: model(x, key=k, inference=inference))(X, keys)


def _loss(params, static, X, tgt, weights, key):
    model = eqx.combine(params, static)
    pred = _batch_apply(model, X, key, inference=False)
    wa, wl, we = weights
    return (wa * jnp.mean((pred["avail"] - tgt["avail"]) ** 2)
            + wl * jnp.mean((pred["latency"] - tgt["latency"]) ** 2)
            + we * jnp.mean((pred["energy"] - tgt["energy"]) ** 2))


def train_model(model, data: EFCData, cfg: dict,
                epochs: Optional[int] = None, verbose: bool = True, seed: Optional[int] = None,
                wall_budget_s: Optional[float] = None):
    """Train with a per-step jitted update (fast compile) and the multi-task loss.

    A single update step is compiled once (cheap), then epochs run as a Python
    loop. Supports early stopping and an optional wall-clock budget so the run
    fits inside a constrained execution window while still converging.
    """
    tr = cfg["train"]
    epochs = epochs or tr["epochs"]
    seed = tr["seed"] if seed is None else seed
    key = random.PRNGKey(seed)
    weights = tuple(tr["loss_weights"])
    ti = {k: jnp.array(v) for k, v in data.target_idx.items()}

    Xtr = jnp.asarray(data.splits["train"]["X"])
    Ytr = jnp.asarray(data.splits["train"]["Y"])
    Xval = jnp.asarray(data.splits["val"]["X"])
    tgt_val = _split_targets_arr(jnp.asarray(data.splits["val"]["Y"]), ti)

    n = Xtr.shape[0]
    bs = tr["batch_size"]
    steps = n // bs

    sched = optax.cosine_decay_schedule(tr["lr"], epochs * steps, tr["lr_min"] / tr["lr"])
    opt = optax.chain(optax.clip_by_global_norm(5.0),
                      optax.adamw(sched, b1=0.9, b2=0.999, weight_decay=tr["weight_decay"]))
    params, static = eqx.partition(model, eqx.is_inexact_array)
    opt_state = opt.init(params)

    @eqx.filter_jit
    def step(params, opt_state, xb, yb, k):
        tgt = _split_targets_arr(yb, ti)
        loss, grads = jax.value_and_grad(_loss)(params, static, xb, tgt, weights, k)
        updates, opt_state = opt.update(grads, opt_state, params)
        params = eqx.apply_updates(params, updates)
        return params, opt_state, loss

    @eqx.filter_jit
    def val_loss(params):
        model = eqx.combine(params, static)
        pred = _batch_apply(model, Xval, None, inference=True)
        wa, wl, we = weights
        return (wa * jnp.mean((pred["avail"] - tgt_val["avail"]) ** 2)
                + wl * jnp.mean((pred["latency"] - tgt_val["latency"]) ** 2)
                + we * jnp.mean((pred["energy"] - tgt_val["energy"]) ** 2))

    best_val, best_params, bad = float("inf"), params, 0
    patience = tr["early_stopping_patience"]
    history = {"train": [], "val": []}
    t0 = time.time()
    ep = 0
    for ep in range(epochs):
        key, sh = random.split(key)
        perm = random.permutation(sh, n)[:steps * bs].reshape(steps, bs)
        tl = 0.0
        for s in range(steps):
            key, dk = random.split(key)
            params, opt_state, loss = step(params, opt_state, Xtr[perm[s]], Ytr[perm[s]], dk)
            tl += float(loss)
        tl /= steps
        vl = float(val_loss(params))
        history["train"].append(tl); history["val"].append(vl)
        if vl < best_val - 1e-6:
            best_val, best_params, bad = vl, params, 0
        else:
            bad += 1
        if verbose and (ep % 5 == 0 or ep == epochs - 1):
            print(f"  epoch {ep:3d}  train {tl:.5f}  val {vl:.5f}  best {best_val:.5f}", flush=True)
        if bad >= patience:
            if verbose:
                print(f"  early stop at epoch {ep} (best val {best_val:.5f})")
            break
        if wall_budget_s is not None and (time.time() - t0) > wall_budget_s:
            if verbose:
                print(f"  wall budget reached at epoch {ep}")
            break

    return eqx.combine(best_params, static), {"history": history, "best_val": best_val,
                                              "stopped_epoch": ep, "epochs_ran": ep + 1}


def _make_optimizer(cfg, steps, target_epochs):
    tr = cfg["train"]
    sched = optax.cosine_decay_schedule(tr["lr"], target_epochs * steps, tr["lr_min"] / tr["lr"])
    return optax.chain(optax.clip_by_global_norm(5.0),
                       optax.adamw(sched, b1=0.9, b2=0.999, weight_decay=tr["weight_decay"]))


def train_continue(model, data: EFCData, cfg: dict, target_epochs: int,
                   wall_budget_s: float, state: Optional[dict] = None, verbose: bool = True):
    """Resumable training: runs epochs until `target_epochs` or the wall budget,
    returning the best model and a picklable state dict so the run can continue
    in a later process. Used by scripts/train_job.py to fit within short windows.
    """
    tr = cfg["train"]
    weights = tuple(tr["loss_weights"])
    ti = {k: jnp.array(v) for k, v in data.target_idx.items()}
    Xtr = jnp.asarray(data.splits["train"]["X"]); Ytr = jnp.asarray(data.splits["train"]["Y"])
    # subsample the validation set for the in-loop early-stopping signal (speed);
    # final reported metrics always use the full held-out test set (evaluate()).
    vcap = 1024
    Xval = jnp.asarray(data.splits["val"]["X"][:vcap])
    tgt_val = _split_targets_arr(jnp.asarray(data.splits["val"]["Y"][:vcap]), ti)
    n = Xtr.shape[0]; bs = tr["batch_size"]; steps = n // bs
    opt = _make_optimizer(cfg, steps, target_epochs)
    params, static = eqx.partition(model, eqx.is_inexact_array)

    if state is None:
        opt_state = opt.init(params)
        state = {"params": params, "opt_state": opt_state, "key": random.PRNGKey(tr["seed"]),
                 "epoch": 0, "best_val": float("inf"), "best_params": params,
                 "history": {"train": [], "val": []}, "done": False}
    params = state["params"]; opt_state = state["opt_state"]; key = state["key"]
    state["done"] = False  # recomputed below; allows extending target_epochs on resume

    @eqx.filter_jit
    def step(params, opt_state, xb, yb, k):
        tgt = _split_targets_arr(yb, ti)
        loss, grads = jax.value_and_grad(_loss)(params, static, xb, tgt, weights, k)
        updates, opt_state = opt.update(grads, opt_state, params)
        return eqx.apply_updates(params, updates), opt_state, loss

    @eqx.filter_jit
    def val_loss(params):
        pred = _batch_apply(eqx.combine(params, static), Xval, None, inference=True)
        wa, wl, we = weights
        return (wa * jnp.mean((pred["avail"] - tgt_val["avail"]) ** 2)
                + wl * jnp.mean((pred["latency"] - tgt_val["latency"]) ** 2)
                + we * jnp.mean((pred["energy"] - tgt_val["energy"]) ** 2))

    patience = tr["early_stopping_patience"]
    bad = 0
    t0 = time.time()
    while state["epoch"] < target_epochs:
        ep = state["epoch"]
        key, sh = random.split(key)
        perm = random.permutation(sh, n)[:steps * bs].reshape(steps, bs)
        tl = 0.0
        for s in range(steps):
            key, dk = random.split(key)
            params, opt_state, loss = step(params, opt_state, Xtr[perm[s]], Ytr[perm[s]], dk)
            tl += float(loss)
        tl /= steps
        vl = float(val_loss(params))
        state["history"]["train"].append(tl); state["history"]["val"].append(vl)
        if vl < state["best_val"] - 1e-6:
            state["best_val"], state["best_params"], bad = vl, params, 0
        else:
            bad += 1
        state["epoch"] = ep + 1
        if verbose and (ep % 5 == 0):
            print(f"  epoch {ep:3d}  train {tl:.5f}  val {vl:.5f}  best {state['best_val']:.5f}", flush=True)
        if bad >= patience:
            state["done"] = True
            break
        if (time.time() - t0) > wall_budget_s:
            break
    if state["epoch"] >= target_epochs:
        state["done"] = True
    state["params"], state["opt_state"], state["key"] = params, opt_state, key
    best_model = eqx.combine(state["best_params"], static)
    return best_model, state


def predict(model, data: EFCData, split: str = "test") -> Dict[str, np.ndarray]:
    X = jnp.asarray(data.splits[split]["X"])
    out = {"avail": [], "latency": [], "energy": []}
    bs = 512
    for i in range(0, X.shape[0], bs):
        p = _batch_apply(model, X[i:i + bs], None, inference=True)
        for k in out:
            out[k].append(np.asarray(p[k]))
    return {k: np.concatenate(v) for k, v in out.items()}


def evaluate(model, data: EFCData, split: str = "test") -> Dict:
    preds = predict(model, data, split)
    targets = data.head_targets(data.splits[split]["Y"])
    metrics = {h: regression_metrics(targets[h], preds[h]) for h in ("avail", "latency", "energy")}
    return {"metrics": metrics, "preds": preds, "targets": targets}


def inference_latency_ms(model, data: EFCData, n: int = 200) -> float:
    x = jnp.asarray(data.splits["test"]["X"][:1])
    fn = eqx.filter_jit(lambda xx: model(xx[0], key=None, inference=True)["avail"])
    fn(x).block_until_ready()
    t0 = time.perf_counter()
    for _ in range(n):
        fn(x).block_until_ready()
    return (time.perf_counter() - t0) / n * 1000.0
