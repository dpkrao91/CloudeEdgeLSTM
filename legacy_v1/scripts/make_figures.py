"""Build result figures (PNG) and tables (CSV) from the results/ JSON artifacts.

Reads:
    results/tables/comparison.json
    results/tables/compression.json          (optional)
    results/tables/diagnostics.json          (optional)
    results/hybrid_extras.npz                (optional; training curve, fog-CPU fit, errors)

Writes PNGs to results/figures/ and CSVs to results/tables/.
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ORDER = ["cnn", "lstm", "transformer", "gnn", "cnn_lstm", "lstm_transformer"]
LABELS = {"cnn": "CNN", "lstm": "LSTM", "transformer": "Transformer", "gnn": "GNN",
          "cnn_lstm": "CNN-LSTM", "lstm_transformer": "LSTM-Transformer"}
FIG = "results/figures"
TAB = "results/tables"


def load(path):
    with open(path) as fh:
        return json.load(fh)


def comparison_table(cmp):
    rows = [t for t in ORDER if t in cmp]
    lines = ["model,params,epochs,"
             "avail_rmse,avail_mae,avail_r2,"
             "latency_rmse,latency_mae,latency_r2,"
             "energy_rmse,energy_mae,energy_r2"]
    for t in rows:
        r = cmp[t]
        lines.append(",".join(str(x) for x in [
            LABELS[t], r["params"], r["epochs_ran"],
            round(r["avail"]["rmse"], 4), round(r["avail"]["mae"], 4), round(r["avail"]["r2"], 4),
            round(r["latency"]["rmse"], 4), round(r["latency"]["mae"], 4), round(r["latency"]["r2"], 4),
            round(r["energy"]["rmse"], 4), round(r["energy"]["mae"], 4), round(r["energy"]["r2"], 4),
        ]))
    with open(f"{TAB}/comparison.csv", "w") as fh:
        fh.write("\n".join(lines) + "\n")

    # per-tier availability RMSE table
    tl = ["tier," + ",".join(LABELS[t] for t in rows)]
    for tier in ("edge", "fog", "cloud"):
        tl.append(tier + "," + ",".join(str(round(cmp[t]["per_tier_avail_rmse"][tier], 4)) for t in rows))
    with open(f"{TAB}/per_tier_rmse.csv", "w") as fh:
        fh.write("\n".join(tl) + "\n")
    return rows


def bar_comparison(cmp, rows):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    heads = [("avail", "Availability RMSE (norm.)"),
             ("latency", "Latency RMSE"),
             ("energy", "Energy RMSE")]
    x = np.arange(len(rows))
    for ax, (h, title) in zip(axes, heads):
        rmse = [cmp[t][h]["rmse"] for t in rows]
        mae = [cmp[t][h]["mae"] for t in rows]
        ax.bar(x - 0.2, rmse, 0.4, label="RMSE", color="#3b6fb0")
        ax.bar(x + 0.2, mae, 0.4, label="MAE", color="#e08a2b")
        ax.set_xticks(x); ax.set_xticklabels([LABELS[t] for t in rows], rotation=40, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10); ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{FIG}/comparison_bars.png", dpi=140); plt.close(fig)


def bar_per_tier(cmp, rows):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    tiers = ["edge", "fog", "cloud"]
    x = np.arange(len(tiers)); w = 0.13
    for i, t in enumerate(rows):
        vals = [cmp[t]["per_tier_avail_rmse"][tier] for tier in tiers]
        ax.bar(x + (i - 2.5) * w, vals, w, label=LABELS[t])
    ax.set_xticks(x); ax.set_xticklabels([s.capitalize() for s in tiers])
    ax.set_ylabel("Availability RMSE (per tier)"); ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout(); fig.savefig(f"{FIG}/per_tier_rmse.png", dpi=140); plt.close(fig)


def extras_figures():
    path = "results/hybrid_extras.npz"
    if not os.path.exists(path):
        return
    z = np.load(path)
    # training curve
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(z["hist_train"], label="Training", color="#3b6fb0")
    ax.plot(z["hist_val"], label="Validation", color="#c0392b", ls="--")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss (multi-task MSE)")
    ax.set_title("LSTM-Transformer training curve"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(f"{FIG}/training_curve.png", dpi=140); plt.close(fig)

    # predicted vs observed fog free-CPU over a window
    n = min(336, len(z["fog_cpu_true"]))  # ~ up to one week of 5-min steps
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(z["fog_cpu_true"][:n], label="Observed", color="#3b6fb0")
    ax.plot(z["fog_cpu_pred"][:n], label="Predicted (LSTM-Tr.)", color="#c0392b", ls="--")
    ax.set_xlabel("Test-set time step (5-min)"); ax.set_ylabel("Fog free CPU (normalised)")
    ax.set_title("Predicted vs observed fog-tier free CPU"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(f"{FIG}/pred_vs_obs_fog_cpu.png", dpi=140); plt.close(fig)

    # error histogram
    err = z["fog_cpu_err"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(err, bins=41, color="#c0392b", alpha=0.7, edgecolor="white")
    p2, p97 = np.percentile(err, [2.5, 97.5])
    for p in (p2, p97):
        ax.axvline(p, color="#2c3e50", ls="--", lw=1)
    ax.set_xlabel("Signed prediction error on fog free CPU (normalised)")
    ax.set_ylabel("Frequency")
    ax.set_title(f"Error distribution (mean={err.mean():+.4f}, 95%% |e|<={max(abs(p2),abs(p97)):.3f})")
    fig.tight_layout(); fig.savefig(f"{FIG}/error_hist.png", dpi=140); plt.close(fig)


def compression_outputs():
    path = f"{TAB}/compression.json"
    if not os.path.exists(path):
        return
    table = load(path)
    with open(f"{TAB}/compression.csv", "w") as fh:
        fh.write("variant,params_M,size_MB,avail_r2,latency_ms\n")
        for r in table:
            fh.write(f"{r['variant']},{r['params_M']},{r['size_MB']},{r['avail_r2']},{r['latency_ms']}\n")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    sizes = [r["size_MB"] for r in table]; r2 = [r["avail_r2"] for r in table]
    ax.plot(sizes, r2, "o-", color="#c0392b")
    for r in table:
        ax.annotate(r["variant"].replace("+ ", ""), (r["size_MB"], r["avail_r2"]),
                    fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Model size on disk (MB)"); ax.set_ylabel("Availability R2")
    ax.set_title("Compression accuracy-size trade-off"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{FIG}/compression_tradeoff.png", dpi=140); plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    cmp = load(f"{TAB}/comparison.json")
    rows = comparison_table(cmp)
    bar_comparison(cmp, rows)
    bar_per_tier(cmp, rows)
    extras_figures()
    compression_outputs()
    print("figures ->", os.listdir(FIG))
    print("tables ->", [f for f in os.listdir(TAB) if f.endswith('.csv')])


if __name__ == "__main__":
    main()
