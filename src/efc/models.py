"""Forecasting models (PyTorch).

All models map an input window x: (B, L, F) to a target vector (B, n_targets)
ordered as the concatenation of the target groups (avail, latency, energy).

Encoder-style models (cnn, lstm, transformer, gnn, cnn_lstm, lstm_transformer)
produce a shared representation z and use one small MLP head per target group
(multi-task). Channel-style models (dlinear, patchtst, itransformer) forecast
each target channel directly, as in their original papers.

Self-attention is implemented with plain nn.Linear projections (not
nn.MultiheadAttention) so that PyTorch dynamic INT8 quantisation covers every
projection of every model.

GNN baseline (specified for R3.7): T-GCN style. The three tiers are graph nodes
on the chain edge - fog - cloud (with self-loops, symmetric normalisation).
At each time step a 2-layer GCN mixes node features (the tier's 6 metrics plus
the 3 shared demand features); a GRU shared across nodes then runs over time;
the final node states are concatenated.
"""
from __future__ import annotations

import math
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_pe(L: int, d: int, device=None) -> torch.Tensor:
    pos = torch.arange(L, device=device).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d, 2, device=device).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(L, d, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)[:, : d // 2]
    return pe


class MHA(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        assert d % heads == 0, "d_model must be divisible by heads"
        self.h, self.dk = heads, d // heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x):
        B, L, d = x.shape
        q = self.q(x).view(B, L, self.h, self.dk).transpose(1, 2)
        k = self.k(x).view(B, L, self.h, self.dk).transpose(1, 2)
        v = self.v(x).view(B, L, self.h, self.dk).transpose(1, 2)
        att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.dk), dim=-1)
        return self.o((att @ v).transpose(1, 2).reshape(B, L, d))


class EncoderLayer(nn.Module):
    """Post-norm Transformer encoder layer (as in the manuscript, Eq. 13)."""
    def __init__(self, d, heads, ff, p):
        super().__init__()
        self.att = MHA(d, heads)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.f1, self.f2 = nn.Linear(d, ff), nn.Linear(ff, d)
        self.drop = nn.Dropout(p)

    def forward(self, x):
        x = self.n1(x + self.drop(self.att(x)))
        return self.n2(x + self.drop(self.f2(F.relu(self.f1(x)))))


class Heads(nn.Module):
    def __init__(self, d: int, groups: Dict[str, List[int]]):
        super().__init__()
        self.names = list(groups)
        self.sizes = [len(groups[g]) for g in self.names]
        self.mlps = nn.ModuleList(nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, n)) for n in self.sizes)

    def forward(self, z):
        return torch.cat([m(z) for m in self.mlps], dim=-1)


# ----------------------------------------------------------------------------
# encoders  x:(B,L,F) -> z:(B,d)
# ----------------------------------------------------------------------------
class CNNEnc(nn.Module):
    def __init__(self, F_in, hp):
        super().__init__()
        c, k = hp["cnn_channels"], hp["kernel"]
        layers, ch = [], F_in
        for _ in range(max(1, hp.get("layers", 2))):
            layers += [nn.Conv1d(ch, c, k, padding=k // 2), nn.ReLU()]
            ch = c
        self.net, self.drop, self.d = nn.Sequential(*layers), nn.Dropout(hp["dropout"]), c

    def forward(self, x):
        return self.drop(self.net(x.transpose(1, 2))).mean(-1)


class LSTMEnc(nn.Module):
    def __init__(self, F_in, hp):
        super().__init__()
        self.lstm = nn.LSTM(F_in, hp["hidden"], num_layers=hp["lstm_layers"], batch_first=True,
                            dropout=hp["dropout"] if hp["lstm_layers"] > 1 else 0.0)
        self.d = hp["hidden"]

    def forward(self, x):
        return self.lstm(x)[0][:, -1]


class TransformerEnc(nn.Module):
    def __init__(self, F_in, hp, use_pe=True):
        super().__init__()
        d = hp["hidden"]
        self.proj = nn.Linear(F_in, d)
        self.layers = nn.ModuleList(EncoderLayer(d, hp["heads"], hp["ff"], hp["dropout"]) for _ in range(hp["enc_layers"]))
        self.use_pe, self.d = use_pe, d

    def forward(self, x):
        h = self.proj(x)
        if self.use_pe:
            h = h + sinusoidal_pe(h.shape[1], self.d, h.device)
        for l in self.layers:
            h = l(h)
        return h[:, -1]


class CNNLSTMEnc(nn.Module):
    def __init__(self, F_in, hp):
        super().__init__()
        c, k = hp["cnn_channels"], hp["kernel"]
        self.conv = nn.Conv1d(F_in, c, k, padding=k // 2)
        self.lstm = nn.LSTM(c, hp["hidden"], num_layers=hp["lstm_layers"], batch_first=True)
        self.d = hp["hidden"]

    def forward(self, x):
        h = F.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        return self.lstm(h)[0][:, -1]


class LSTMTransformerEnc(nn.Module):
    """Proposed hybrid. order='lt': LSTM -> (+PE) -> Transformer (paper);
    order='tl': Transformer -> LSTM (ablation)."""
    def __init__(self, F_in, hp, order="lt", use_pe=True):
        super().__init__()
        d = hp["hidden"]
        self.order, self.use_pe, self.d = order, use_pe, d
        if order == "lt":
            self.lstm = nn.LSTM(F_in, d, num_layers=hp["lstm_layers"], batch_first=True)
        else:
            self.proj = nn.Linear(F_in, d)
            self.lstm = nn.LSTM(d, d, num_layers=hp["lstm_layers"], batch_first=True)
        self.layers = nn.ModuleList(EncoderLayer(d, hp["heads"], hp["ff"], hp["dropout"]) for _ in range(hp["enc_layers"]))

    def _tr(self, h):
        if self.use_pe:
            h = h + sinusoidal_pe(h.shape[1], self.d, h.device)
        for l in self.layers:
            h = l(h)
        return h

    def forward(self, x):
        if self.order == "lt":
            return self._tr(self.lstm(x)[0])[:, -1]
        return self.lstm(self._tr(self.proj(x)))[0][:, -1]


class GNNEnc(nn.Module):
    def __init__(self, F_in, hp, tier_idx: List[List[int]], shared_idx: List[int]):
        super().__init__()
        self.tier_idx = [torch.tensor(t) for t in tier_idx]
        self.shared_idx = torch.tensor(shared_idx, dtype=torch.long)
        n = len(tier_idx)
        A = torch.eye(n)
        for i in range(n - 1):
            A[i, i + 1] = A[i + 1, i] = 1.0
        dinv = torch.diag(A.sum(1).pow(-0.5))
        self.register_buffer("A", dinv @ A @ dinv)
        f_node = len(tier_idx[0]) + len(shared_idx)
        h = hp["hidden"]
        self.g1, self.g2 = nn.Linear(f_node, h), nn.Linear(h, h)
        self.gru = nn.GRU(h, h, batch_first=True)
        self.out = nn.Linear(n * h, h)
        self.n, self.d = n, h

    def forward(self, x):
        B, L, _ = x.shape
        feats = []
        for ti in self.tier_idx:
            parts = [x[..., ti.to(x.device)]]
            if len(self.shared_idx):
                parts.append(x[..., self.shared_idx.to(x.device)])
            feats.append(torch.cat(parts, -1))
        h = torch.stack(feats, 2)                                     # (B, L, n, f)
        h = F.relu(self.g1(torch.einsum("ij,bljf->blif", self.A, h)))
        h = F.relu(self.g2(torch.einsum("ij,bljf->blif", self.A, h)))
        h = h.permute(0, 2, 1, 3).reshape(B * self.n, L, self.d)     # GRU over time per node
        last = self.gru(h)[0][:, -1].reshape(B, self.n * self.d)
        return F.relu(self.out(last))


# ----------------------------------------------------------------------------
# wrappers
# ----------------------------------------------------------------------------
class EncoderModel(nn.Module):
    def __init__(self, enc, groups):
        super().__init__()
        self.enc, self.heads = enc, Heads(enc.d, groups)

    def forward(self, x):
        return self.heads(self.enc(x))


class LevelToTarget(nn.Module):
    """Channel-style models (DLinear, PatchTST, iTransformer) share one output map across
    channels, so they cannot emit a level for some targets and a difference for others.
    They therefore forecast the CHANGE from the last observed value of every target
    channel (an output anchored on persistence) and convert it to the network target:
    level targets get y_t + change, differenced targets get the change itself. Anchoring
    on y_t also lets them follow series that drift outside the training range
    (e.g. the trending memory series of the Alibaba trace)."""
    def _init_level(self, target_in_idx, diff_mask):
        self.register_buffer("_tin", torch.tensor(target_in_idx, dtype=torch.long))
        m = torch.zeros(len(target_in_idx)) if diff_mask is None else torch.tensor(list(diff_mask), dtype=torch.float32)
        self.register_buffer("_dmask", m)

    def _to_target(self, change, x):
        return change + (1.0 - self._dmask) * x[:, -1, self._tin.to(x.device)]


class DLinear(LevelToTarget):
    """Zeng et al. (AAAI 2023): moving-average decomposition + linear maps
    (shared across channels, the paper's default 'individual=False')."""
    def __init__(self, L, target_in_idx, hp, diff_mask=None):
        super().__init__()
        self._init_level(target_in_idx, diff_mask)
        self.k = hp["dlinear_kernel"]
        self.idx = torch.tensor(target_in_idx)
        self.lin_s, self.lin_t = nn.Linear(L, 1), nn.Linear(L, 1)

    def forward(self, x):
        s = x[..., self.idx.to(x.device)].transpose(1, 2)            # (B, n, L)
        k = min(self.k, s.shape[-1] if s.shape[-1] % 2 == 1 else s.shape[-1] - 1)
        pad = (k - 1) // 2
        sp = torch.cat([s[..., :1].expand(-1, -1, pad), s, s[..., -1:].expand(-1, -1, pad)], -1)
        trend = F.avg_pool1d(sp, k, stride=1)
        return self._to_target((self.lin_s(s - trend) + self.lin_t(trend)).squeeze(-1), x)


class PatchTST(LevelToTarget):
    """Nie et al. (ICLR 2023): channel-independent patch Transformer (per target channel)."""
    def __init__(self, L, target_in_idx, hp, diff_mask=None):
        super().__init__()
        self._init_level(target_in_idx, diff_mask)
        self.idx = torch.tensor(target_in_idx)
        self.pl, self.st = hp["patch_len"], hp["patch_stride"]
        self.np = (L - self.pl) // self.st + 1
        d = hp["hidden"]
        self.emb = nn.Linear(self.pl, d)
        self.pos = nn.Parameter(torch.randn(self.np, d) * 0.02)
        self.layers = nn.ModuleList(EncoderLayer(d, hp["heads"], hp["ff"], hp["dropout"]) for _ in range(hp["enc_layers"]))
        self.head = nn.Linear(self.np * d, 1)

    def forward(self, x):
        s = x[..., self.idx.to(x.device)].transpose(1, 2)            # (B, n, L)
        B, n, L = s.shape
        p = s.unfold(-1, self.pl, self.st).reshape(B * n, self.np, self.pl)
        h = self.emb(p) + self.pos
        for l in self.layers:
            h = l(h)
        return self._to_target(self.head(h.reshape(B * n, -1)).view(B, n), x)


class ITransformer(LevelToTarget):
    """Liu et al. (ICLR 2024): variates as tokens -> attention across channels (incl. tiers)."""
    def __init__(self, L, F_in, target_in_idx, hp, diff_mask=None):
        super().__init__()
        self._init_level(target_in_idx, diff_mask)
        d = hp["hidden"]
        self.idx = torch.tensor(target_in_idx)
        self.emb = nn.Linear(L, d)
        self.layers = nn.ModuleList(EncoderLayer(d, hp["heads"], hp["ff"], hp["dropout"]) for _ in range(hp["enc_layers"]))
        self.proj = nn.Linear(d, 1)

    def forward(self, x):
        h = self.emb(x.transpose(1, 2))                               # (B, F, d)
        for l in self.layers:
            h = l(h)
        return self._to_target(self.proj(h[:, self.idx.to(x.device)]).squeeze(-1), x)


class TierIndependent(nn.Module):
    """Ablation (R1.8 / R3.9): one encoder per tier that sees ONLY its own tier's
    channels (+ shared demand features); it predicts only that tier's targets."""
    def __init__(self, builder, tier_in_idx: Dict[str, List[int]], tier_target_pos: Dict[str, Dict[str, List[int]]],
                 n_targets: int):
        super().__init__()
        self.tiers = list(tier_in_idx)
        self.in_idx = {t: torch.tensor(v) for t, v in tier_in_idx.items()}
        self.models = nn.ModuleDict({t: builder(len(tier_in_idx[t]), tier_target_pos[t]["groups"]) for t in self.tiers})
        self.pos = {t: torch.tensor(tier_target_pos[t]["global"]) for t in self.tiers}
        self.n_targets = n_targets

    def forward(self, x):
        out = x.new_zeros(x.shape[0], self.n_targets)
        for t in self.tiers:
            out[:, self.pos[t].to(x.device)] = self.models[t](x[..., self.in_idx[t].to(x.device)])
        return out


# ----------------------------------------------------------------------------
DEFAULT_HP = {"hidden": 64, "lstm_layers": 2, "enc_layers": 2, "heads": 4, "ff": 128, "dropout": 0.1,
              "cnn_channels": 64, "kernel": 3, "patch_len": 4, "patch_stride": 2, "dlinear_kernel": 25, "layers": 2}


def merge_hp(defaults: dict, hp: dict | None) -> dict:
    out = dict(DEFAULT_HP)
    out.update(defaults or {})
    out.update(hp or {})
    if "layers" in (hp or {}):
        out["lstm_layers"] = out["enc_layers"] = hp["layers"]
    if out["hidden"] % out["heads"]:
        out["heads"] = max(h for h in (1, 2, 4, 8) if out["hidden"] % h == 0 and h <= out["heads"])
    if "hidden" in (hp or {}):
        out["cnn_channels"] = hp["hidden"]
    return out


def build_model(name: str, L: int, input_cols: List[str], groups: Dict[str, List[int]],
                target_in_idx: List[int], hp: dict, problem: dict | None = None,
                variant: str = "full", diff_mask=None) -> nn.Module:
    F_in = len(input_cols)
    name = name.lower()

    def encoder_model(f_in, grp, nm=name, var=variant):
        if nm == "cnn":
            enc = CNNEnc(f_in, hp)
        elif nm == "lstm":
            enc = LSTMEnc(f_in, hp)
        elif nm == "transformer":
            enc = TransformerEnc(f_in, hp)
        elif nm == "cnn_lstm":
            enc = CNNLSTMEnc(f_in, hp)
        elif nm == "lstm_transformer":
            enc = LSTMTransformerEnc(f_in, hp, order="tl" if var == "reverse_order" else "lt",
                                     use_pe=(var != "no_pe"))
        else:
            raise ValueError(nm)
        return EncoderModel(enc, grp)

    if variant == "tier_independent":
        assert problem is not None
        tier_in, tier_pos = {}, {}
        tcols = [input_cols[i] for i in target_in_idx]
        for t in problem["tiers"]:
            cols = problem["tier_inputs"][t] + problem["shared_inputs"]
            tier_in[t] = [input_cols.index(c) for c in cols if c in input_cols]
            glob, grp = [], {}
            for g, pos in groups.items():
                mine = [p for p in pos if problem["target_tier"][tcols[p]] == t]
                if mine:
                    grp[g] = list(range(len(glob), len(glob) + len(mine)))
                    glob += mine
            tier_pos[t] = {"global": glob, "groups": grp}
        return TierIndependent(lambda f, g: encoder_model(f, g), tier_in, tier_pos, len(target_in_idx))

    if name in ("cnn", "lstm", "transformer", "cnn_lstm", "lstm_transformer"):
        if name == "transformer" and variant == "no_pe":
            return EncoderModel(TransformerEnc(F_in, hp, use_pe=False), groups)
        return encoder_model(F_in, groups)
    if name == "gnn":
        assert problem is not None
        tier_idx = [[input_cols.index(c) for c in problem["tier_inputs"][t]] for t in problem["tiers"]]
        shared = [input_cols.index(c) for c in problem["shared_inputs"] if c in input_cols]
        return EncoderModel(GNNEnc(F_in, hp, tier_idx, shared), groups)
    if name == "dlinear":
        return DLinear(L, target_in_idx, hp, diff_mask)
    if name == "patchtst":
        return PatchTST(L, target_in_idx, hp, diff_mask)
    if name == "itransformer":
        return ITransformer(L, F_in, target_in_idx, hp, diff_mask)
    raise ValueError(f"unknown model {name}")


def count_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))
