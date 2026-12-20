"""Paper figures, generated only from saved results (no hand-typed coordinates).

Colour: proposed model = blue, the comparator singled out in each figure = orange,
everything else = neutral gray; every bar is named on its axis, so identity never
depends on colour alone. Tick labels are horizontal and model names are on the
y-axis of horizontal bar charts (fixes the crowded ticks of v1 Figs. 7 and 10).
"""
from __future__ import annotations

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
GRAY, INK, INK2, GRID = "#b4b4b4", "#1f1f1f", "#5c5c5c", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150,
    "savefig.bbox": "tight", "font.family": "DejaVu Sans",
})


def _save(fig, rep, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(rep.Fd, f"{name}.{ext}"))
    plt.close(fig)


def _colors(names, proposed, highlight=None):
    return [BLUE if n == proposed else (ORANGE if n == highlight else GRAY) for n in names]


def comparison(rep):
    if not hasattr(rep, "raw_main"):
        return
    from .report import PRETTY
    raw = rep.raw_main
    keys = [("avail_rmse", "Availability RMSE (fraction)"), ("latency_mae", "Latency MAE (ms)"),
            ("energy_mae", "Energy MAE (J)")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.2), sharey=True)
    order = sorted(raw, key=lambda m: np.mean(raw[m]["avail_rmse"]), reverse=True)
    names = [PRETTY.get(m, m) for m in order]
    for ax, (k, title) in zip(axes, keys):
        mu = [np.mean(raw[m][k]) for m in order]
        sd = [np.std(raw[m][k], ddof=1) if len(raw[m][k]) > 1 else 0 for m in order]
        others = [m for m in order if m != rep.proposed]
        best = min(others, key=lambda m: np.mean(raw[m][k])) if others else None
        y = np.arange(len(order))
        ax.barh(y, mu, xerr=sd, height=0.62, color=_colors(order, rep.proposed, best),
                error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": INK2})
        ax.set_yticks(y, names)
        ax.set_title(title, loc="left", color=INK)
        ax.grid(axis="y", visible=False)
    axes[0].text(0, -0.13, "Blue: proposed. Orange: best other model for that metric. Bars: mean ± s.d. over runs.",
                 transform=axes[0].transAxes, color=INK2, fontsize=8)
    fig.tight_layout()
    _save(fig, rep, "comparison")


def per_tier(rep):
    f = os.path.join(rep.T, "per_tier.csv")
    if not os.path.exists(f):
        return
    from .report import PRETTY
    df = pd.read_csv(f)
    piv = df.pivot(index="Model", columns="Tier", values="Availability RMSE")[["edge", "fog", "cloud"]]
    piv = piv.sort_values("edge", ascending=False)
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.2), sharey=True)
    for ax, tier in zip(axes, ["edge", "fog", "cloud"]):
        vals = piv[tier]
        others = vals.drop(PRETTY[rep.proposed], errors="ignore")
        best = others.idxmin() if len(others) else None
        c = [BLUE if n == PRETTY[rep.proposed] else (ORANGE if n == best else GRAY) for n in vals.index]
        y = np.arange(len(vals))
        ax.barh(y, vals.values, height=0.62, color=c)
        ax.set_yticks(y, vals.index)
        ax.set_title(f"{tier.capitalize()} tier — availability RMSE", loc="left", color=INK)
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, rep, "per_tier")


def fit_and_errors(rep):
    ws = rep.cfg["emulator"]["workload_seeds"][0]
    s0 = rep.cfg["train"]["train_seeds"][0]
    P = os.path.join(rep.R, "preds")
    try:
        Y = np.load(os.path.join(P, f"truth_ws{ws}.npz"), allow_pickle=True)
        ours = np.load(os.path.join(P, f"{rep.proposed}_ws{ws}_s{s0}.npz"))["P"]
        pers = np.load(os.path.join(P, f"persistence_ws{ws}_s0.npz"))["P"]
    except FileNotFoundError:
        return
    cols = list(Y["cols"])
    j = cols.index("fog_free_cpu")
    dt = rep.cfg["emulator"]["interval_s"]
    n = min(len(Y["Y"]), int(7 * 86400 / dt))
    h = np.arange(n) * dt / 3600
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(h, Y["Y"][:n, j], color=INK, lw=1.4, label="Observed")
    ax.plot(h, pers[:n, j], color=ORANGE, lw=1.0, alpha=0.9, label="Persistence")
    ax.plot(h, ours[:n, j], color=BLUE, lw=1.2, label="LSTM-Transformer")
    ax.set_xlabel("Hours into the test period")
    ax.set_ylabel("Fog free CPU (fraction)")
    ax.legend(loc="upper right", ncol=3)
    ax.set_xlim(0, h[-1])
    _save(fig, rep, "fit_fog_cpu")
    # signed error histogram, same subset for both models
    e1 = ours[:, j] - Y["Y"][:, j]
    e2 = pers[:, j] - Y["Y"][:, j]
    lim = np.quantile(np.abs(np.concatenate([e1, e2])), 0.995)
    bins = np.linspace(-lim, lim, 41)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, e, nm, c in [(axes[0], e1, "LSTM-Transformer", BLUE), (axes[1], e2, "Persistence", ORANGE)]:
        ax.hist(e, bins=bins, color=c, edgecolor="white", linewidth=0.5)
        q = np.quantile(np.abs(e), 0.95)
        ax.set_title(f"{nm}: bias {e.mean():+.4f}, |e| p95 {q:.4f}", loc="left", color=INK)
        ax.set_xlabel("Signed error, fog free CPU (fraction)")
    axes[0].set_ylabel("Test intervals")
    fig.tight_layout()
    _save(fig, rep, "error_hist")


def training_curve(rep):
    ws = rep.cfg["emulator"]["workload_seeds"][0]
    s0 = rep.cfg["train"]["train_seeds"][0]
    f = os.path.join(rep.R, "runs", "main", f"{rep.proposed}_ws{ws}_s{s0}.json")
    if not os.path.exists(f):
        return
    with open(f, encoding="utf-8") as fh:
        r = json.load(fh)
    h = r["history"]
    ep = np.arange(1, len(h["train"]) + 1)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(ep, h["train"], color=BLUE, lw=2, label="Training")
    ax.plot(ep, h["val"], color=ORANGE, lw=2, label="Validation")
    b = r["best_epoch"]
    ax.plot([b], [h["val"][b - 1]], "o", ms=7, color=ORANGE, mec="white", mew=2)
    ax.annotate(f"best epoch {b}", (b, h["val"][b - 1]), xytext=(6, 8), textcoords="offset points", color=INK2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted MSE (normalised)")
    ax.set_yscale("log")
    ax.legend()
    _save(fig, rep, "training_curve")


def sensitivity(rep):
    f = os.path.join(rep.T, "sensitivity_raw.csv")
    if not os.path.exists(f):
        return
    df = pd.read_csv(f)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for ax, kind, xl in [(axes[0], "window", "Window length L (intervals)"), (axes[1], "heads", "Attention heads h")]:
        sub = df[df.kind == kind].groupby("value")["avail_r2"].agg(["mean", "std"]).reset_index()
        if sub.empty:
            continue
        ax.errorbar(sub["value"], sub["mean"], yerr=sub["std"].fillna(0), color=BLUE, lw=2, marker="o", ms=6,
                    mec="white", mew=1.5, capsize=3)
        ax.set_xticks(sub["value"])
        ax.set_xlabel(xl)
        ax.set_ylabel("Validation availability R²")
    fig.tight_layout()
    _save(fig, rep, "sensitivity")


def ablation(rep):
    f = os.path.join(rep.T, "ablation.csv")
    if not os.path.exists(f):
        return
    runs = []
    for p in glob.glob(os.path.join(rep.R, "runs", "ablation", "*.json")):
        with open(p, encoding="utf-8") as fh:
            r = json.load(fh)
        runs.append({"variant": r["variant"], "r2": np.mean([v["avail"]["r2"] for v in r["val"]])})
    df = pd.DataFrame(runs).groupby("variant")["r2"].agg(["mean", "std"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(df) + 1.2))
    y = np.arange(len(df))
    c = [BLUE if v == "full" else GRAY for v in df.index]
    ax.barh(y, df["mean"], xerr=df["std"].fillna(0), color=c, height=0.62, error_kw={"elinewidth": 0.8, "capsize": 2})
    ax.set_yticks(y, [v.replace("_", " ") for v in df.index])
    lo = df["mean"].min() - 3 * (df["std"].fillna(0).max() + 1e-3)
    ax.set_xlim(max(lo, 0), min(1, df["mean"].max() + 0.02))
    ax.set_xlabel("Validation availability R² (mean over folds and seeds)")
    ax.grid(axis="y", visible=False)
    _save(fig, rep, "ablation")


def compression(rep):
    f = os.path.join(rep.T, "compression.csv")
    if not os.path.exists(f):
        return
    from .report import PRETTY
    df = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(7, 4))
    for _, r in df.iterrows():
        mine = r["Model"] == PRETTY[rep.proposed]
        c = BLUE if mine else GRAY
        ax.annotate("", xy=(r["Pruned+INT8 MB"], r["Avail R2 Pruned+INT8"]), xytext=(r["FP32 MB"], r["Avail R2 FP32"]),
                    arrowprops={"arrowstyle": "->", "color": c, "lw": 1.2 if mine else 0.8})
        ax.plot(r["FP32 MB"], r["Avail R2 FP32"], "o", color=c, ms=7, mec="white", mew=1.5)
        ax.plot(r["Pruned+INT8 MB"], r["Avail R2 Pruned+INT8"], "s", color=c, ms=7, mec="white", mew=1.5)
        ax.annotate(r["Model"], (r["FP32 MB"], r["Avail R2 FP32"]), xytext=(5, 3), textcoords="offset points",
                    fontsize=7.5, color=INK if mine else INK2)
    ax.set_xscale("log")
    ax.set_xlabel("Serialized model size (MB, log scale)")
    ax.set_ylabel("Test availability R²")
    ax.text(0.01, 0.02, "circle = FP32, square = pruned 40% + INT8", transform=ax.transAxes, color=INK2, fontsize=8)
    _save(fig, rep, "compression_tradeoff")


def placement(rep):
    f = os.path.join(rep.T, "placement.csv")
    if not os.path.exists(f):
        return
    df = pd.read_csv(f)
    df = df[~df.Policy.isin(["edge_only", "cloud_only"])]
    scen = list(df.Scenario.unique())
    fig, axes = plt.subplots(1, len(scen), figsize=(4 * len(scen), 0.32 * df.Policy.nunique() + 1.6), sharey=True)
    axes = np.atleast_1d(axes)
    pols = sorted(df.Policy.unique(), key=lambda p: (p.startswith("proactive"), p))
    for ax, sc in zip(axes, scen):
        sub = df[df.Scenario == sc].set_index("Policy").reindex(pols)
        y = np.arange(len(pols))
        c = [BLUE if p == f"proactive[{rep.proposed}]" else (ORANGE if p == "proactive[persistence]" else
             (AQUA if p == "proactive[oracle]" else GRAY)) for p in pols]
        ax.barh(y, sub["Deadline viol. %"], color=c, height=0.62)
        ax.set_yticks(y, [p.replace("_", " ") for p in pols])
        ax.set_title(f"{sc}: deadline violations (%)", loc="left", color=INK)
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, rep, "placement")


def make_all(rep):
    for fn in (comparison, per_tier, fit_and_errors, training_curve, sensitivity, ablation, compression, placement):
        try:
            fn(rep)
        except Exception as e:  # noqa: BLE001
            rep.findings.append(f"- figure {fn.__name__} failed: {e!r}")
