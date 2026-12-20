"""Training loop: weighted multi-task MSE, cosine LR, early stopping on validation."""
from __future__ import annotations

import copy
import random
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from .data import Split


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(pref: str = "auto") -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def _weights_vec(split: Split, loss_weights) -> torch.Tensor:
    w = np.zeros(len(split.target_cols), np.float32)
    names = list(split.groups)
    for gi, g in enumerate(names):
        lw = loss_weights[gi] if gi < len(loss_weights) else 1.0
        w[split.groups[g]] = lw / max(len(split.groups[g]), 1)
    return torch.tensor(w / max(w.sum(), 1e-9))


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, device=None, bs: int = 1024) -> np.ndarray:
    if device is None:
        p = next(model.parameters(), None)
        device = p.device if p is not None else torch.device("cpu")
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(model(torch.from_numpy(X[i:i + bs]).to(device)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0,))


def train_model(model: nn.Module, split: Split, tcfg: dict, hp: Optional[dict] = None, seed: int = 0,
                epochs: Optional[int] = None, loss_weights=None, weight_decay=None,
                verbose: bool = False, post_step=None) -> Dict:
    """Train with early stopping on the split's validation part. Returns dict with
    the best model (restored), history and timing."""
    hp = hp or {}
    set_seed(seed)
    device = get_device(tcfg.get("device", "auto"))
    model = model.to(device)
    lr = hp.get("lr", tcfg["lr"])
    wd = tcfg["weight_decay"] if weight_decay is None else weight_decay
    wd = hp.get("weight_decay", wd) if weight_decay is None else wd
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    E = int(epochs or tcfg["epochs"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(E, 1), eta_min=tcfg["lr_min"])
    w = _weights_vec(split, loss_weights or tcfg["loss_weights"]).to(device)
    Xtr = torch.from_numpy(split.X["train"])
    Ytr = torch.from_numpy(split.Y["train"])
    Xva = torch.from_numpy(split.X["val"]).to(device)
    Yva = torch.from_numpy(split.Y["val"]).to(device)
    bs = tcfg["batch_size"]
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad, hist = float("inf"), None, 0, {"train": [], "val": []}
    t0 = time.time()
    for ep in range(E):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        tot, nb = 0.0, 0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            xb, yb = Xtr[b].to(device, non_blocking=True), Ytr[b].to(device, non_blocking=True)
            loss = (((model(xb) - yb) ** 2) * w).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if post_step is not None:
                post_step(model)
            tot += loss.item()
            nb += 1
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = 0.0
            for i in range(0, len(Xva), 2048):
                vl += ((((model(Xva[i:i + 2048]) - Yva[i:i + 2048]) ** 2) * w).sum(-1)).sum().item()
            vl /= max(len(Xva), 1)
        hist["train"].append(tot / max(nb, 1))
        hist["val"].append(vl)
        if verbose:
            print(f"  ep {ep+1:3d} train {hist['train'][-1]:.5f} val {vl:.5f}")
        if vl < best - 1e-7:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= tcfg["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"model": model, "history": hist, "best_val": best, "epochs_run": len(hist["val"]),
            "best_epoch": int(np.argmin(hist["val"])) + 1, "train_seconds": time.time() - t0}
