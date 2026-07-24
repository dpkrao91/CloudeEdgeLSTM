"""Model architectures for EFC prediction (JAX / Equinox).

Every model consumes an input window of shape (L, F) for a single example and
emits a shared representation of size ``d_model``; three task-specific MLP heads
turn it into availability (9), latency (3) and energy (3) predictions. Batching
is handled by ``jax.vmap`` in the training loop, following the Equinox idiom.

This is a pure-CPU implementation (JAX) so it runs on any machine, including a
fog node, without CUDA. Encoders:

    cnn               1-D convolutional encoder
    lstm              2-layer LSTM
    transformer       positional encoding + Transformer encoder
    gnn               tier-graph message passing + temporal pooling
    cnn_lstm          conv front-end + LSTM
    lstm_transformer  LSTM front-end + Transformer back-end  (proposed)
"""
from __future__ import annotations

from typing import Dict, List

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import lax, random


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def sinusoidal_pe(length: int, d_model: int) -> jnp.ndarray:
    pos = jnp.arange(length)[:, None]
    div = jnp.exp(jnp.arange(0, d_model, 2) * (-jnp.log(10000.0) / d_model))
    pe = jnp.zeros((length, d_model))
    pe = pe.at[:, 0::2].set(jnp.sin(pos * div))
    pe = pe.at[:, 1::2].set(jnp.cos(pos * div))
    return pe


def dropout(x, p, key, inference):
    if inference or p == 0.0 or key is None:
        return x
    mask = random.bernoulli(key, 1.0 - p, x.shape)
    return jnp.where(mask, x / (1.0 - p), 0.0)


# --------------------------------------------------------------------------
# shared heads and wrapper
# --------------------------------------------------------------------------
class MultiTaskHeads(eqx.Module):
    avail1: eqx.nn.Linear
    avail2: eqx.nn.Linear
    lat1: eqx.nn.Linear
    lat2: eqx.nn.Linear
    en1: eqx.nn.Linear
    en2: eqx.nn.Linear

    def __init__(self, d_model, key, n_avail=9, n_lat=3, n_en=3):
        k = random.split(key, 6)
        self.avail1 = eqx.nn.Linear(d_model, d_model, key=k[0])
        self.avail2 = eqx.nn.Linear(d_model, n_avail, key=k[1])
        self.lat1 = eqx.nn.Linear(d_model, d_model, key=k[2])
        self.lat2 = eqx.nn.Linear(d_model, n_lat, key=k[3])
        self.en1 = eqx.nn.Linear(d_model, d_model, key=k[4])
        self.en2 = eqx.nn.Linear(d_model, n_en, key=k[5])

    def __call__(self, z) -> Dict[str, jnp.ndarray]:
        return {
            "avail": self.avail2(jax.nn.relu(self.avail1(z))),
            "latency": self.lat2(jax.nn.relu(self.lat1(z))),
            "energy": self.en2(jax.nn.relu(self.en1(z))),
        }


class EFCModel(eqx.Module):
    encoder: eqx.Module
    heads: MultiTaskHeads

    def __call__(self, x, key=None, inference: bool = False):
        z = self.encoder(x, key=key, inference=inference)
        return self.heads(z)


# --------------------------------------------------------------------------
# encoders  (all operate on a single sequence x: (L, F) -> z: (d_model,))
# --------------------------------------------------------------------------
class CNNEncoder(eqx.Module):
    conv1: eqx.nn.Conv1d
    conv2: eqx.nn.Conv1d
    d_model: int = eqx.field(static=True)
    p: float = eqx.field(static=True)

    def __init__(self, n_features, channels, kernel, dropout_p, key):
        k = random.split(key, 2)
        pad = kernel // 2
        self.conv1 = eqx.nn.Conv1d(n_features, channels, kernel, padding=pad, key=k[0])
        self.conv2 = eqx.nn.Conv1d(channels, channels, kernel, padding=pad, key=k[1])
        self.d_model = channels
        self.p = dropout_p

    def __call__(self, x, key=None, inference=False):
        h = x.T                                  # (F, L)
        h = jax.nn.relu(self.conv1(h))
        h = jax.nn.relu(self.conv2(h))
        h = dropout(h, self.p, key, inference)
        return h.mean(axis=1)                    # global average pool -> (C,)


class _LSTMStack(eqx.Module):
    cells: List[eqx.nn.LSTMCell]
    hidden: int = eqx.field(static=True)

    def __init__(self, in_size, hidden, layers, key):
        ks = random.split(key, layers)
        cells = []
        for i in range(layers):
            cells.append(eqx.nn.LSTMCell(in_size if i == 0 else hidden, hidden, key=ks[i]))
        self.cells = cells
        self.hidden = hidden

    def __call__(self, x):
        """x: (L, in) -> full output sequence (L, hidden)."""
        seq = x
        for cell in self.cells:
            L = seq.shape[0]
            h0 = jnp.zeros(self.hidden)
            c0 = jnp.zeros(self.hidden)

            def step(state, inp):
                h, c = cell(inp, state)
                return (h, c), h

            _, hs = lax.scan(step, (h0, c0), seq)
            seq = hs                              # feed to next layer
        return seq


class LSTMEncoder(eqx.Module):
    stack: _LSTMStack
    d_model: int = eqx.field(static=True)

    def __init__(self, n_features, hidden, layers, dropout_p, key):
        self.stack = _LSTMStack(n_features, hidden, layers, key)
        self.d_model = hidden

    def __call__(self, x, key=None, inference=False):
        return self.stack(x)[-1]                  # last token


class _EncoderLayer(eqx.Module):
    attn: eqx.nn.MultiheadAttention
    norm1: eqx.nn.LayerNorm
    norm2: eqx.nn.LayerNorm
    lin1: eqx.nn.Linear
    lin2: eqx.nn.Linear
    p: float = eqx.field(static=True)

    def __init__(self, d_model, heads, ff, dropout_p, key):
        k = random.split(key, 3)
        self.attn = eqx.nn.MultiheadAttention(heads, d_model, key=k[0])
        self.norm1 = eqx.nn.LayerNorm(d_model)
        self.norm2 = eqx.nn.LayerNorm(d_model)
        self.lin1 = eqx.nn.Linear(d_model, ff, key=k[1])
        self.lin2 = eqx.nn.Linear(ff, d_model, key=k[2])
        self.p = dropout_p

    def __call__(self, x, key, inference):
        a = self.attn(x, x, x)                    # (L, d)
        x = jax.vmap(self.norm1)(x + a)
        h = jax.vmap(self.lin1)(x)
        h = jax.nn.relu(h)
        h = jax.vmap(self.lin2)(h)
        h = dropout(h, self.p, key, inference)
        x = jax.vmap(self.norm2)(x + h)
        return x


class TransformerEncoder(eqx.Module):
    proj: eqx.nn.Linear
    layers: List[_EncoderLayer]
    d_model: int = eqx.field(static=True)

    def __init__(self, n_features, d_model, heads, enc_layers, ff, dropout_p, key):
        ks = random.split(key, enc_layers + 1)
        self.proj = eqx.nn.Linear(n_features, d_model, key=ks[0])
        self.layers = [_EncoderLayer(d_model, heads, ff, dropout_p, ks[i + 1])
                       for i in range(enc_layers)]
        self.d_model = d_model

    def __call__(self, x, key=None, inference=False):
        h = jax.vmap(self.proj)(x)
        h = h + sinusoidal_pe(h.shape[0], self.d_model)
        for i, layer in enumerate(self.layers):
            lk = None if key is None else random.fold_in(key, i)
            h = layer(h, lk, inference)
        return h[-1]


class GNNEncoder(eqx.Module):
    gc1: eqx.nn.Linear
    gc2: eqx.nn.Linear
    A_hat: jnp.ndarray
    tiers: int = eqx.field(static=True)
    per_tier: int = eqx.field(static=True)
    d_model: int = eqx.field(static=True)
    p: float = eqx.field(static=True)

    def __init__(self, n_features, hidden, dropout_p, key, tiers=3, per_tier=5):
        k = random.split(key, 2)
        self.gc1 = eqx.nn.Linear(per_tier, hidden, key=k[0])
        self.gc2 = eqx.nn.Linear(hidden, hidden, key=k[1])
        A = jnp.array([[1., 1., 0.], [1., 1., 1.], [0., 1., 1.]])
        self.A_hat = A / A.sum(1, keepdims=True)
        self.tiers, self.per_tier = tiers, per_tier
        self.d_model = hidden
        self.p = dropout_p

    def __call__(self, x, key=None, inference=False):
        L = x.shape[0]
        h = x.reshape(L, self.tiers, self.per_tier)          # (L, 3, 5)
        h = jnp.einsum("ij,ljf->lif", self.A_hat, h)
        h = jax.nn.relu(jax.vmap(jax.vmap(self.gc1))(h))     # (L, 3, H)
        h = jnp.einsum("ij,ljf->lif", self.A_hat, h)
        h = jax.nn.relu(jax.vmap(jax.vmap(self.gc2))(h))
        h = dropout(h, self.p, key, inference)
        h = h.mean(axis=1)                                    # pool tiers -> (L, H)
        return h.mean(axis=0)                                 # pool time  -> (H,)


class CNNLSTMEncoder(eqx.Module):
    conv: eqx.nn.Conv1d
    stack: _LSTMStack
    d_model: int = eqx.field(static=True)

    def __init__(self, n_features, channels, kernel, hidden, layers, dropout_p, key):
        k = random.split(key, 2)
        pad = kernel // 2
        self.conv = eqx.nn.Conv1d(n_features, channels, kernel, padding=pad, key=k[0])
        self.stack = _LSTMStack(channels, hidden, layers, k[1])
        self.d_model = hidden

    def __call__(self, x, key=None, inference=False):
        h = jax.nn.relu(self.conv(x.T))          # (C, L)
        h = h.T                                  # (L, C)
        return self.stack(h)[-1]


class LSTMTransformerEncoder(eqx.Module):
    """Proposed hybrid: LSTM front-end -> positional encoding -> Transformer."""
    stack: _LSTMStack
    layers: List[_EncoderLayer]
    d_model: int = eqx.field(static=True)

    def __init__(self, n_features, hidden, lstm_layers, heads, enc_layers, ff, dropout_p, key):
        ks = random.split(key, enc_layers + 1)
        self.stack = _LSTMStack(n_features, hidden, lstm_layers, ks[0])
        self.layers = [_EncoderLayer(hidden, heads, ff, dropout_p, ks[i + 1])
                       for i in range(enc_layers)]
        self.d_model = hidden

    def __call__(self, x, key=None, inference=False):
        h = self.stack(x)                        # (L, H) local dynamics
        h = h + sinusoidal_pe(h.shape[0], self.d_model)
        for i, layer in enumerate(self.layers):
            lk = None if key is None else random.fold_in(key, i)
            h = layer(h, lk, inference)          # long-range & cross-tier
        return h[-1]


# --------------------------------------------------------------------------
# factory
# --------------------------------------------------------------------------
MODEL_REGISTRY = ["cnn", "lstm", "transformer", "gnn", "cnn_lstm", "lstm_transformer"]


def build_model(name: str, n_features: int, mcfg: dict, key) -> EFCModel:
    name = name.lower()
    ek, hk = random.split(key, 2)
    if name == "cnn":
        enc = CNNEncoder(n_features, mcfg["cnn_channels"], mcfg["cnn_kernel"], mcfg["dropout"], ek)
    elif name == "lstm":
        enc = LSTMEncoder(n_features, mcfg["lstm_hidden"], mcfg["lstm_layers"], mcfg["dropout"], ek)
    elif name == "transformer":
        enc = TransformerEncoder(n_features, mcfg["lstm_hidden"], mcfg["attention_heads"],
                                 mcfg["encoder_layers"], mcfg["ff_dim"], mcfg["dropout"], ek)
    elif name == "gnn":
        enc = GNNEncoder(n_features, mcfg["lstm_hidden"], mcfg["dropout"], ek)
    elif name == "cnn_lstm":
        enc = CNNLSTMEncoder(n_features, mcfg["cnn_channels"], mcfg["cnn_kernel"],
                             mcfg["lstm_hidden"], mcfg["lstm_layers"], mcfg["dropout"], ek)
    elif name == "lstm_transformer":
        enc = LSTMTransformerEncoder(n_features, mcfg["lstm_hidden"], mcfg["lstm_layers"],
                                     mcfg["attention_heads"], mcfg["encoder_layers"],
                                     mcfg["ff_dim"], mcfg["dropout"], ek)
    else:
        raise ValueError(f"unknown model '{name}'. choices: {MODEL_REGISTRY}")
    heads = MultiTaskHeads(enc.d_model, hk)
    return EFCModel(enc, heads)


def count_parameters(model: eqx.Module) -> int:
    params = eqx.filter(model, eqx.is_inexact_array)
    leaves = jax.tree_util.tree_leaves(params)
    return int(sum(x.size for x in leaves))
