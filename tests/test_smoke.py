"""Smoke tests: every model builds, runs a forward pass, and produces the
three correctly-shaped heads; a couple of training steps reduce the loss.

Run with:  PYTHONPATH=src python -m pytest tests/ -q
       or:  PYTHONPATH=src python tests/test_smoke.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import jax.numpy as jnp
from jax import random

from efc.data import EFCData, load_config
from efc import models
from efc.train import train_continue, evaluate


def _cfg():
    cfg = load_config(os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml"))
    cfg["data"]["csv_path"] = os.path.join(os.path.dirname(__file__), "..", cfg["data"]["csv_path"])
    return cfg


def test_shapes_all_models():
    cfg = _cfg()
    data = EFCData.from_config(cfg)
    x = jnp.asarray(data.splits["train"]["X"][0])
    for name in models.MODEL_REGISTRY:
        m = models.build_model(name, data.n_features, cfg["model"], random.PRNGKey(0))
        out = m(x, key=random.PRNGKey(1), inference=True)
        assert out["avail"].shape == (9,), name
        assert out["latency"].shape == (3,), name
        assert out["energy"].shape == (3,), name


def test_training_reduces_loss():
    cfg = _cfg()
    cfg["train"]["batch_size"] = 256
    data = EFCData.from_config(cfg)
    data.splits["train"]["X"] = data.splits["train"]["X"][:1500]
    data.splits["train"]["Y"] = data.splits["train"]["Y"][:1500]
    m = models.build_model("lstm_transformer", data.n_features, cfg["model"], random.PRNGKey(0))
    _, s0 = train_continue(m, data, cfg, target_epochs=1, wall_budget_s=999, verbose=False)
    m2, s1 = train_continue(m, data, cfg, target_epochs=4, wall_budget_s=999,
                            state=s0, verbose=False)
    assert s1["best_val"] <= s0["best_val"] + 1e-6
    r2 = evaluate(m2, data)["metrics"]["avail"]["r2"]
    assert r2 > 0.3  # learns something quickly


if __name__ == "__main__":
    test_shapes_all_models()
    print("shapes OK")
    test_training_reduces_loss()
    print("training OK")
    print("ALL SMOKE TESTS PASSED")
