#!/usr/bin/env python
"""Run every experiment of the revised paper.

    python scripts/run_experiments.py --mode paper            # all stages
    python scripts/run_experiments.py --mode quick            # fast software check
    python scripts/run_experiments.py --mode paper --stages main compression report

Stages (in order): data hpo main crosstier ablation sensitivity compression placement fast alibaba report
Every run writes one JSON under <results_dir>/runs/<stage>/, and finished runs are
skipped, so the script can be re-started after a disconnect.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
warnings.filterwarnings("ignore")

from efc import classical  # noqa: E402
from efc.compress import (apply_masks, bench_isolated, count_nonzero, file_sizes, global_prune,  # noqa: E402
                          host_info, quantize_int8)
from efc.config import load_config  # noqa: E402
from efc.data import WindowedData, alibaba_problem, efc_problem  # noqa: E402
from efc.emulator import EFCEmulator, Scenario, build_dataset  # noqa: E402
from efc.metrics import evaluate, turning_point_mask  # noqa: E402
from efc.models import build_model, count_params, merge_hp  # noqa: E402
from efc.placement import PolicyRunner, run_policy  # noqa: E402
from efc.traces import load_trace  # noqa: E402
from efc.train import predict, train_model  # noqa: E402

STAGES = ["data", "hpo", "main", "crosstier", "ablation", "sensitivity", "compression",
          "placement", "fast", "alibaba", "anchored", "report"]
ANCHORED_MODELS = ["cnn", "lstm", "transformer", "gnn", "cnn_lstm", "lstm_transformer"]
# Channel-style models changed formulation twice during the revision. Their results carry this tag;
# results without it are recomputed and OVERWRITTEN (no deletions needed, which are unreliable on Drive).
CHANNEL_MODELS = ("dlinear", "patchtst", "itransformer")
CHANNEL_VERSION = "change-from-last-v2"


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
class Ctx:
    def __init__(self, cfg):
        self.cfg = cfg
        self.R = cfg["paths"]["results_dir"]
        for d in ("runs", "preds", "models", "tables", "figures", "hpo"):
            os.makedirs(os.path.join(self.R, d), exist_ok=True)
        self._wd = {}

    def path(self, *p):
        out = os.path.join(self.R, *p)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        return out

    def done(self, *p, model=None):
        f = self.path(*p)
        if not os.path.exists(f):
            return False
        if model is None:
            return True
        if model not in CHANNEL_MODELS and model != "*":
            return True
        try:
            with open(f, encoding="utf-8") as fh:
                return json.load(fh).get("channel_formulation") == CHANNEL_VERSION
        except Exception:  # noqa: BLE001
            return False

    def save(self, obj, *p):
        if isinstance(obj, dict):
            obj = {**obj, "channel_formulation": CHANNEL_VERSION}
        with open(self.path(*p), "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=1, default=float)

    def load(self, *p):
        with open(self.path(*p), encoding="utf-8") as fh:
            return json.load(fh)

    def wd(self, ws: int, window=None, differencing=None, use_demand=True, dt=None, days=None):
        key = (ws, window, differencing, use_demand, dt, days)
        if key not in self._wd:
            df = pd.read_csv(build_dataset(self.cfg, ws, interval_s=dt, days=days))
            prob = efc_problem(df, use_demand=use_demand)
            self._wd[key] = (WindowedData(df, prob, self.cfg, window=window, differencing=differencing), prob)
        return self._wd[key]

    def hpo_file(self, name):
        return f"{name}__{CHANNEL_VERSION}.json" if name in CHANNEL_MODELS else f"{name}.json"

    def hp(self, name):
        base = merge_hp(self.cfg["models"]["defaults"], None)
        f = self.path("hpo", self.hpo_file(name))
        if self.cfg["hpo"]["enabled"] and os.path.exists(f):
            best = self.load("hpo", self.hpo_file(name))["best_params"]
            return merge_hp(self.cfg["models"]["defaults"], best), best
        return base, {}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def metrics_block(split, P, part="test"):
    lvl = split.level[part]
    idx = split.target_in_idx
    last_lvl = split.last[part] * split.x_span[idx][None, :] + split.x_min[idx][None, :]
    tp = turning_point_mask(lvl, last_lvl, 0.05)
    return {"all": evaluate(lvl, P, split.target_cols, split.groups),
            "turning": evaluate(lvl, P, split.target_cols, split.groups, mask=tp)}


def fit_deep(ctx, name, split, wd, prob, seed, hp, hp_opt, variant="full", epochs=None, loss_weights=None,
             weight_decay=None):
    m = build_model(name, wd.L, split.input_cols, split.groups, split.target_in_idx, hp, prob, variant,
                    diff_mask=split.diff_mask)
    r = train_model(m, split, ctx.cfg["train"], hp=hp_opt, seed=seed, epochs=epochs,
                    loss_weights=loss_weights, weight_decay=weight_decay)
    return r


def classical_preds(ctx, name, wd, split, parts, seasonal_lag, seed=0):
    if name == "persistence":
        return {p: classical.persistence(wd, split, p) for p in parts}
    if name == "seasonal_naive":
        return {p: classical.seasonal_naive(wd, split, p, seasonal_lag) for p in parts}
    if name == "arima":
        return classical.arima(wd, split, parts, ctx.cfg["models"]["arima"], wd.sp["final"]["train"][1])
    if name == "lightgbm":
        return classical.lightgbm(wd, split, parts, ctx.cfg["models"]["lightgbm"], seasonal_lag, seed)
    raise ValueError(name)


def seasonal_lag_for(dt):
    return int(86400 // dt)


# ----------------------------------------------------------------------------
# stages
# ----------------------------------------------------------------------------
def stage_data(ctx):
    cfg = ctx.cfg
    for ws in cfg["emulator"]["workload_seeds"]:
        wd, prob = ctx.wd(ws)
        if not ctx.done("runs", "data", f"diag_ws{ws}.json"):
            sp = wd.get("final")
            ctx.save({"seed": ws, "rows": wd.T, "test_start": wd.sp["test_start"], "fold_width": wd.sp["w"],
                      "folds": wd.sp["folds"], "final": wd.sp["final"],
                      "diagnostics": sp.diagnostics.to_dict("records"),
                      "differenced": [c for c, d in zip(sp.target_cols, sp.diff_mask) if d],
                      "describe": wd.df.drop(columns="timestamp").describe().T.round(5).to_dict("index")},
                     "runs", "data", f"diag_ws{ws}.json")
        log(f"data ws={ws}: {wd.T} rows, test starts at {wd.sp['test_start']}")
    src = {}
    for k in cfg["traces"]["files"]:
        try:
            src[k] = load_trace(cfg, k).attrs["source"]
        except Exception as e:  # noqa: BLE001
            src[k] = f"UNAVAILABLE: {e}"
    ctx.save(src, "runs", "data", "trace_sources.json")
    log(f"trace sources: {src}")


def stage_hpo(ctx):
    from efc.hpo import search
    cfg = ctx.cfg
    if not cfg["hpo"]["enabled"]:
        log("hpo disabled in this mode -> default hyper-parameters")
        return
    wd, prob = ctx.wd(cfg["emulator"]["workload_seeds"][0])
    for name in cfg["hpo"]["models"]:
        t = time.time()
        r = search(name, wd, prob, cfg, ctx.path("hpo", ctx.hpo_file(name)))
        log(f"hpo {name}: best val {r['best_value']:.5f} {r['best_params']} ({time.time()-t:.0f}s)")


def stage_main(ctx):
    cfg = ctx.cfg
    lag = seasonal_lag_for(cfg["emulator"]["interval_s"])
    for ws in cfg["emulator"]["workload_seeds"]:
        wd, prob = ctx.wd(ws)
        split = wd.get("final")
        for name in cfg["models"]["classical"]:
            key = ("runs", "main", f"{name}_ws{ws}_s0.json")
            if ctx.done(*key):
                continue
            t = time.time()
            P = classical_preds(ctx, name, wd, split, ["test"], lag)["test"]
            res = {"model": name, "ws": ws, "seed": 0, "kind": "classical", **metrics_block(split, P),
                   "fit_seconds": time.time() - t}
            ctx.save(res, *key)
            np.savez_compressed(ctx.path("preds", f"{name}_ws{ws}_s0.npz"), P=P.astype(np.float32))
            log(f"main {name} ws={ws}: avail R2 {res['all']['groups']['avail']['r2']:.3f}")
        for name in cfg["models"]["deep"]:
            hp, hp_opt = ctx.hp(name)
            for seed in cfg["train"]["train_seeds"]:
                key = ("runs", "main", f"{name}_ws{ws}_s{seed}.json")
                if ctx.done(*key, model=name):
                    continue
                r = fit_deep(ctx, name, split, wd, prob, seed, hp, hp_opt)
                P = split.to_physical(predict(r["model"], split.X["test"]), "test")
                res = {"model": name, "ws": ws, "seed": seed, "kind": "deep", "params": count_params(r["model"]),
                       "hp": hp, **metrics_block(split, P), "history": r["history"], "best_epoch": r["best_epoch"],
                       "epochs_run": r["epochs_run"], "train_seconds": r["train_seconds"]}
                ctx.save(res, *key)
                np.savez_compressed(ctx.path("preds", f"{name}_ws{ws}_s{seed}.npz"), P=P.astype(np.float32))
                if seed == cfg["train"]["train_seeds"][0]:
                    torch.save(r["model"].cpu(), ctx.path("models", f"{name}_ws{ws}.pt"))
                log(f"main {name} ws={ws} seed={seed}: avail R2 {res['all']['groups']['avail']['r2']:.3f} "
                    f"lat R2 {res['all']['groups']['latency']['r2']:.3f} ({r['train_seconds']:.0f}s, {r['epochs_run']} ep)")
        # truth for this workload seed (for figures / DM tests)
        np.savez_compressed(ctx.path("preds", f"truth_ws{ws}.npz"), Y=split.level["test"].astype(np.float32),
                            t=split.t_idx["test"], cols=np.array(split.target_cols))


def _perturb(X, cols_idx, mode, rng, block, fill):
    X = X.copy()
    if mode == "zero":
        X[:, :, cols_idx] = fill[cols_idx][None, None, :]
    else:  # block shuffle across samples: keep within-window structure, break alignment
        n = len(X)
        nb = int(np.ceil(n / block))
        order = rng.permutation(nb)
        perm = np.concatenate([np.arange(b * block, min((b + 1) * block, n)) for b in order])[:n]
        X[:, :, cols_idx] = X[perm][:, :, cols_idx]
    return X


def stage_crosstier(ctx):
    """Inference-time test of cross-tier information use (R1.8, R3.9)."""
    cfg = ctx.cfg
    ws = cfg["emulator"]["workload_seeds"][0]
    wd, prob = ctx.wd(ws)
    split = wd.get("final")
    rng = np.random.default_rng(0)
    train_mean = split.X["train"].reshape(-1, split.X["train"].shape[-1]).mean(0)
    for name in cfg["models"]["deep"]:
        key = ("runs", "crosstier", f"{name}_ws{ws}.json")
        f = ctx.path("models", f"{name}_ws{ws}.pt")
        if ctx.done(*key, model=name) or not os.path.exists(f):
            continue
        m = torch.load(f, weights_only=False)
        base_P = split.to_physical(predict(m, split.X["test"]), "test")
        base = evaluate(split.level["test"], base_P, split.target_cols, split.groups)
        out = {"model": name, "base": base, "perturbed": {}}
        for tier in prob["tiers"]:
            others = [split.input_cols.index(c) for t2 in prob["tiers"] if t2 != tier for c in prob["tier_inputs"][t2]]
            for mode in ("zero", "shuffle"):
                reps = 1 if mode == "zero" else cfg["crosstier"]["repeats"]
                vals = []
                for _ in range(reps):
                    Xp = _perturb(split.X["test"], others, mode, rng, cfg["crosstier"]["shuffle_block"], train_mean)
                    P = split.to_physical(predict(m, Xp), "test")
                    ev = evaluate(split.level["test"], P, split.target_cols, split.groups)
                    vals.append({c: ev["series"][c]["rmse"] for c in split.target_cols if c.startswith(tier + "_")})
                agg = {c: float(np.mean([v[c] for v in vals])) for c in vals[0]}
                out["perturbed"][f"{tier}|{mode}"] = agg
        ctx.save(out, *key)
        log(f"crosstier {name} done")


def stage_ablation(ctx):
    cfg = ctx.cfg
    name = cfg["models"]["proposed"]
    ws = cfg["emulator"]["workload_seeds"][0]
    hp, hp_opt = ctx.hp(name)
    for var in cfg["ablation"]["variants"]:
        for seed in cfg["ablation"]["seeds"]:
            key = ("runs", "ablation", f"{var}_s{seed}.json")
            if ctx.done(*key):
                continue
            model_name, variant, lw, wdec, diff, demand = name, "full", None, None, None, True
            if var == "transformer_only":
                model_name = "transformer"
            elif var == "lstm_only":
                model_name = "lstm"
            elif var in ("reverse_order", "no_pe", "tier_independent"):
                variant = var
            elif var == "single_task":
                lw = [1.0, 0.0, 0.0]
            elif var == "no_weight_decay":
                wdec = 0.0
            elif var == "diff_all":
                diff = "all"
            elif var == "diff_none":
                diff = "none"
            elif var == "no_demand_features":
                demand = False
            wd, prob = ctx.wd(ws, differencing=diff, use_demand=demand)
            res = {"variant": var, "seed": seed, "val": [], "test": None}
            for k in range(cfg["data"]["val_folds"]):          # validation folds (selection evidence)
                s = wd.get("fold", fold=k)
                r = fit_deep(ctx, model_name, s, wd, prob, seed, hp, hp_opt, variant, loss_weights=lw, weight_decay=wdec)
                P = s.to_physical(predict(r["model"], s.X["val"]), "val")
                res["val"].append(evaluate(s.level["val"], P, s.target_cols, s.groups)["groups"])
            s = wd.get("final")
            r = fit_deep(ctx, model_name, s, wd, prob, seed, hp, hp_opt, variant, loss_weights=lw, weight_decay=wdec)
            P = s.to_physical(predict(r["model"], s.X["test"]), "test")
            res["test"] = evaluate(s.level["test"], P, s.target_cols, s.groups)["groups"]
            res["params"] = count_params(r["model"])
            ctx.save(res, *key)
            log(f"ablation {var} seed={seed}: val avail R2 {np.mean([v['avail']['r2'] for v in res['val']]):.3f}")


def stage_sensitivity(ctx):
    cfg = ctx.cfg
    name = cfg["models"]["proposed"]
    ws = cfg["emulator"]["workload_seeds"][0]
    hp0, hp_opt = ctx.hp(name)
    grid = [("window", L) for L in cfg["sensitivity"]["windows"]] + [("heads", h) for h in cfg["sensitivity"]["heads"]]
    for kind, v in grid:
        for seed in cfg["sensitivity"]["seeds"]:
            key = ("runs", "sensitivity", f"{kind}{v}_s{seed}.json")
            if ctx.done(*key):
                continue
            hp = dict(hp0)
            L = None
            if kind == "window":
                L = v
            else:
                hp["heads"] = v
                if hp["hidden"] % v:
                    continue
            wd, prob = ctx.wd(ws, window=L)
            vals = []
            for k in range(cfg["data"]["val_folds"]):
                s = wd.get("fold", fold=k)
                r = fit_deep(ctx, name, s, wd, prob, seed, hp, hp_opt)
                P = s.to_physical(predict(r["model"], s.X["val"]), "val")
                vals.append(evaluate(s.level["val"], P, s.target_cols, s.groups)["groups"])
            ctx.save({"kind": kind, "value": v, "seed": seed, "val": vals}, *key)
            log(f"sensitivity {kind}={v} seed={seed}: val avail R2 {np.mean([x['avail']['r2'] for x in vals]):.3f}")


def stage_compression(ctx):
    cfg = ctx.cfg
    ccfg = cfg["compression"]
    ws = cfg["emulator"]["workload_seeds"][0]
    wd, prob = ctx.wd(ws)
    split = wd.get("final")
    F = split.X["test"].shape[-1]
    ctx.save(host_info(), "runs", "compression", "host.json")
    for name in cfg["models"]["deep"]:
        key = ("runs", "compression", f"{name}.json")
        f = ctx.path("models", f"{name}_ws{ws}.pt")
        if ctx.done(*key, model=name) or not os.path.exists(f):
            continue
        hp, hp_opt = ctx.hp(name)
        rows = []
        fp32 = torch.load(f, weights_only=False).cpu().eval()

        def acc(m):
            P = split.to_physical(predict(m, split.X["test"], device=torch.device("cpu")), "test")
            return evaluate(split.level["test"], P, split.target_cols, split.groups)["groups"]

        def record(tag, m):
            p = ctx.path("models", "compressed", f"{name}_{tag}.pt")
            sizes = file_sizes(m, p)
            nz = count_nonzero(m) if tag in ("fp32", "pruned") else {"params": None, "nonzero": None}
            bench = {f"t{th}": bench_isolated(p, wd.L, F, th, ccfg["latency_reps"]) for th in ccfg["threads"]}
            rows.append({"variant": tag, **sizes, **nz, "metrics": acc(m), "bench": bench})

        record("fp32", fp32)
        record("int8", quantize_int8(fp32))
        pruned = torch.load(f, weights_only=False)
        masks = global_prune(pruned, ccfg["sparsity"])
        if ccfg["finetune_epochs"] > 0:
            r = train_model(pruned, split, cfg["train"], hp=hp_opt, seed=0, epochs=ccfg["finetune_epochs"],
                            post_step=lambda mm: apply_masks(mm, masks))
            pruned = r["model"]
        apply_masks(pruned, masks)
        pruned = pruned.cpu().eval()
        record("pruned", pruned)
        record("pruned_int8", quantize_int8(pruned))
        ctx.save({"model": name, "params": count_params(fp32), "rows": rows}, *key)
        log(f"compression {name}: " + ", ".join(f"{r['variant']} {r['state_dict_mb']:.3f}MB "
                                                f"{r['bench']['t1'].get('median_ms', float('nan')):.2f}ms" for r in rows))


def _rescale_to(split_nom, split_sc):
    """Express scenario windows in the nominal model's normalisation."""
    X = split_sc.X["test"] * split_sc.x_span[None, None, :] + split_sc.x_min[None, None, :]
    X = (X - split_nom.x_min[None, None, :]) / split_nom.x_span[None, None, :]
    idx = split_nom.target_in_idx
    last_raw = split_sc.last["test"] * split_sc.x_span[idx][None, :] + split_sc.x_min[idx][None, :]
    last = (last_raw - split_nom.x_min[idx][None, :]) / split_nom.x_span[idx][None, :]
    return X.astype(np.float32), last.astype(np.float32)


def stage_placement(ctx):
    cfg = ctx.cfg
    pc = cfg["placement"]
    ws = cfg["emulator"]["workload_seeds"][0]
    wd_n, prob = ctx.wd(ws)
    split_n = wd_n.get("final")
    tc = split_n.target_cols
    for sc_name, sc in pc["scenarios"].items():
        key = ("runs", "placement", f"{sc_name}.json")
        if ctx.done(*key, model="*") and ctx.load(*key).get("channel_formulation") == CHANNEL_VERSION:
            continue
        emu = EFCEmulator(cfg, ws, scenario=Scenario(sc.get("arrival_mult", 1.0), sc.get("fog_cores")))
        logged = emu.generate()
        wd_s = WindowedData(logged, efc_problem(logged), cfg)
        split_s = wd_s.get("final")
        Xn, last_n = _rescale_to(split_n, split_s)
        tl = split_s.t_idx["test"]
        runner = PolicyRunner(emu, logged, pc)
        results = []
        for pol in ["edge_only", "cloud_only", "local_first", "load_aware_fog", "local_first_load_aware"]:
            results.append(run_policy(runner, pol, tl, k_tasks=pc["tasks_sampled_per_tier"]))
        infos = {"persistence": logged[tc].values[tl],
                 "oracle": logged[tc].values[np.minimum(tl + 1, len(logged) - 1)]}
        for name in cfg["models"]["deep"]:
            f = ctx.path("models", f"{name}_ws{ws}.pt")
            if os.path.exists(f):
                m = torch.load(f, weights_only=False)
                Ynet = predict(m, Xn)
                lvl = np.where(split_n.diff_mask[None, :], last_n + Ynet, Ynet)
                idx = split_n.target_in_idx
                infos[name] = lvl * split_n.x_span[idx][None, :] + split_n.x_min[idx][None, :]
        for info, P in infos.items():
            r = run_policy(runner, f"proactive[{info}]", tl, P, tc, k_tasks=pc["tasks_sampled_per_tier"])
            r["forecast_avail_rmse"] = float(np.sqrt(np.mean((P[:, :9] - logged[tc].values[np.minimum(tl + 1, len(logged) - 1)][:, :9]) ** 2)))
            results.append(r)
        ctx.save({"scenario": sc_name, "config": sc, "results": results}, *key)
        log(f"placement {sc_name}: " + "; ".join(f"{r['policy']} viol {r['violation_rate']:.3f}" for r in results))


def stage_fast(ctx):
    cfg = ctx.cfg
    fc = cfg["fast_interval"]
    dt, days = fc["interval_s"], fc["days"]
    lag = fc.get("seasonal_lag", seasonal_lag_for(dt))
    seeds = cfg["train"]["train_seeds"][:3]
    ws = cfg["emulator"]["workload_seeds"][0]
    wd, prob = ctx.wd(ws, window=fc["window"], dt=dt, days=days)
    split = wd.get("final")
    for name in fc["models"]:
        deep = name not in cfg["models"]["classical"]
        for seed in (seeds if deep else [0]):
            key = ("runs", "fast", f"{name}_s{seed}.json")
            if ctx.done(*key, model=name):
                continue
            if deep:
                hp, hp_opt = ctx.hp(name)
                r = fit_deep(ctx, name, split, wd, prob, seed, hp, hp_opt)
                P = split.to_physical(predict(r["model"], split.X["test"]), "test")
            else:
                P = classical_preds(ctx, name, wd, split, ["test"], lag)["test"]
            ctx.save({"model": name, "seed": seed, "interval_s": dt, **metrics_block(split, P)}, *key)
            log(f"fast {name} seed={seed}")


def stage_alibaba(ctx):
    cfg = ctx.cfg
    ac = cfg["alibaba"]
    try:
        df = load_trace(cfg, "alibaba2018")
    except Exception as e:  # noqa: BLE001
        log(f"alibaba skipped: {e}")
        return
    prob = alibaba_problem(df)
    wd = WindowedData(df.reset_index(drop=True), prob, cfg, window=ac["window"])
    split = wd.get("final")
    for name in ac["models"]:
        deep = name not in cfg["models"]["classical"]
        for seed in (cfg["train"]["train_seeds"] if deep else [0]):
            key = ("runs", "alibaba", f"{name}_s{seed}.json")
            if ctx.done(*key, model=name):
                continue
            if deep:
                hp = merge_hp(cfg["models"]["defaults"], None)
                r = fit_deep(ctx, name, split, wd, prob, seed, hp, {})
                P = split.to_physical(predict(r["model"], split.X["test"]), "test")
            else:
                P = classical_preds(ctx, name, wd, split, ["test"], 288)["test"]
            ctx.save({"model": name, "seed": seed, "source": df.attrs.get("source"), **metrics_block(split, P)}, *key)
            log(f"alibaba {name} seed={seed}: R2 {evaluate(split.level['test'], P, split.target_cols, split.groups)['groups']['util']['r2']:.3f}")


def stage_anchored(ctx):
    """Residual (persistence-anchored) variant, adopted from VALIDATION evidence (ablation 'diff_all').
    Every target is forecast as the change from its last observed value and re-integrated
    (differencing='all'). Applied to the proposed model AND every encoder-style deep baseline,
    with the same tuned hyper-parameters, seeds and fixed test period, so the comparison stays fair.
    Channel-style models (DLinear, PatchTST, iTransformer) are already anchored in `main`;
    LightGBM already predicts the change; ARIMA differences via d."""
    cfg = ctx.cfg
    for ws in cfg["emulator"]["workload_seeds"]:
        wd, prob = ctx.wd(ws, differencing="all")
        split = wd.get("final")
        for name in ANCHORED_MODELS:
            hp, hp_opt = ctx.hp(name)
            for seed in cfg["train"]["train_seeds"]:
                key = ("runs", "anchored", f"{name}_ws{ws}_s{seed}.json")
                if ctx.done(*key):
                    continue
                r = fit_deep(ctx, name, split, wd, prob, seed, hp, hp_opt)
                P = split.to_physical(predict(r["model"], split.X["test"]), "test")
                res = {"model": name, "ws": ws, "seed": seed, "kind": "deep-anchored", "params": count_params(r["model"]),
                       **metrics_block(split, P), "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"]}
                ctx.save(res, *key)
                np.savez_compressed(ctx.path("preds", f"anchored_{name}_ws{ws}_s{seed}.npz"), P=P.astype(np.float32))
                log(f"anchored {name} ws={ws} seed={seed}: avail R2 {res['all']['groups']['avail']['r2']:.3f} "
                    f"lat R2 {res['all']['groups']['latency']['r2']:.3f}")


def stage_report(ctx):
    from efc.report import build_report
    build_report(ctx.cfg)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="paper", choices=["paper", "quick"])
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "default.yaml"))
    ap.add_argument("--stages", nargs="*", default=STAGES)
    ap.add_argument("--results-dir", default=None, help="override results dir (e.g. on Google Drive)")
    ap.add_argument("--redo-models", nargs="*", default=[],
                    help="delete saved results of these models (all stages) and of the placement stage, so they are recomputed")
    ap.add_argument("--redo-once", default=None,
                    help="tag: perform --redo-models/--redo-stages only the first time this tag is seen (resume-safe)")
    ap.add_argument("--redo-stages", nargs="*", default=[],
                    help="delete saved results of whole stages (e.g. compression) so they are recomputed")
    ap.add_argument("--allow-synthetic-standin", action="store_true",
                    help="software testing only: use synthetic traces if Zenodo is unreachable")
    a = ap.parse_args()
    ov = {"traces": {"allow_synthetic_standin": a.allow_synthetic_standin}}
    if a.results_dir:
        ov["paths"] = {"results_dir": a.results_dir}
    cfg = load_config(a.config, a.mode, ov, root=ROOT)
    log(f"mode={a.mode} results={cfg['paths']['results_dir']} device="
        f"{'cuda' if torch.cuda.is_available() else 'cpu'}")
    ctx = Ctx(cfg)
    if a.redo_once:
        marker = os.path.join(ctx.R, "runs", f".redo_{a.redo_once}")
        if os.path.exists(marker):
            log(f"redo '{a.redo_once}' already performed earlier -> resuming without deleting anything")
            a.redo_models, a.redo_stages = [], []
        else:
            os.makedirs(os.path.dirname(marker), exist_ok=True)
            with open(marker, "w", encoding="utf-8") as fh:
                fh.write(time.strftime("%Y-%m-%d %H:%M:%S"))
    if a.redo_models:
        import glob as _g
        gone = []
        for m in a.redo_models:
            for pat in (f"runs/main/{m}_ws*.json", f"preds/{m}_ws*.npz", f"models/{m}_ws*.pt",
                        f"models/compressed/{m}_*.pt", f"hpo/{m}.json", f"runs/crosstier/{m}_ws*.json",
                        f"runs/compression/{m}.json", f"runs/fast/{m}_s*.json", f"runs/alibaba/{m}_s*.json"):
                for f in _g.glob(os.path.join(ctx.R, pat)):
                    os.remove(f)
                    gone.append(f)
        for f in _g.glob(os.path.join(ctx.R, "runs", "placement", "*.json")):
            os.remove(f)
            gone.append(f)
        log(f"--redo-models {a.redo_models}: removed {len(gone)} saved files")
    for st in a.redo_stages:
        import glob as _gs
        files = _gs.glob(os.path.join(ctx.R, "runs", st, "*.json"))
        for f in files:
            os.remove(f)
        log(f"--redo-stages {st}: removed {len(files)} saved files")
    with open(os.path.join(ctx.R, "config_used.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=1)
    for st in STAGES:
        if st in a.stages:
            t = time.time()
            log(f"===== stage {st} =====")
            globals()[f"stage_{st}"](ctx)
            log(f"===== stage {st} finished in {time.time()-t:.0f}s =====")


if __name__ == "__main__":
    main()
