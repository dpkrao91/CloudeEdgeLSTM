"""Aggregate run JSONs into tables (CSV + LaTeX), figures, LaTeX macros and FINDINGS.md.

Every number that appears in the revised manuscript should come from the files
written here (tables/*.tex are \\input, macros.tex provides in-text numbers).
"""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict
from typing import Dict, List

import numpy as np
import pandas as pd

from .stats import diebold_mariano, holm, wilcoxon_paired

PRETTY = {"persistence": "Persistence", "seasonal_naive": "Seasonal-naive", "arima": "ARIMA",
          "lightgbm": "LightGBM (lags)", "cnn": "CNN", "lstm": "LSTM", "transformer": "Transformer",
          "gnn": "GNN (T-GCN)", "cnn_lstm": "CNN--LSTM", "dlinear": "DLinear", "patchtst": "PatchTST",
          "itransformer": "iTransformer", "lstm_transformer": "LSTM-Transformer"}
HEADS = [("avail", "Availability", ""), ("latency", "Latency", "ms"), ("energy", "Energy", "J")]


def _load(pattern):
    out = []
    for f in sorted(glob.glob(pattern)):
        with open(f, encoding="utf-8") as fh:
            out.append(json.load(fh))
    return out


def _ms(vals, nd=3):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return "--"
    if len(vals) == 1:
        return f"{vals[0]:.{nd}f}"
    return f"{np.mean(vals):.{nd}f} $\\pm$ {np.std(vals, ddof=1):.{nd}f}"


def _esc(x) -> str:
    """Escape LaTeX specials outside math ($...$) segments."""
    s = str(x)
    parts = s.split("$")
    for i in range(0, len(parts), 2):                      # even parts are outside math
        p = parts[i].replace("\\%", "\x00").replace("%", "\\%").replace("\x00", "\\%")
        p = p.replace("&", "\\&").replace("#", "\\#")
        p = "".join("\\_" if (c == "_" and (j == 0 or p[j - 1] != "\\")) else c for j, c in enumerate(p))
        parts[i] = p
    return "$".join(parts)


def _tex_table(df: pd.DataFrame, path: str, caption: str, label: str, colfmt: str | None = None):
    """Booktabs table. Tables with >= 7 columns use smaller type and tighter column spacing.

    No \\resizebox: the Springer Nature class wraps every table in a threeparttable, which
    cannot contain a resized tabular."""
    colfmt = colfmt or "l" + "c" * (df.shape[1] - 1)
    wide = df.shape[1] >= 7
    head = " & ".join(_esc(c) for c in df.columns) + " \\\\"
    body = [" & ".join(_esc(x) for x in r.values) + " \\\\" for _, r in df.iterrows()]
    lines = ["\\begin{table}[h]", f"\\caption{{{caption}}}\\label{{{label}}}"]
    lines += ["\\scriptsize\\setlength{\\tabcolsep}{2.5pt}"] if wide else ["\\footnotesize"]
    lines += [f"\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep\\fill}}{colfmt}}}"]
    lines += ["\\toprule", head, "\\midrule", *body, "\\botrule"]
    lines += ["\\end{tabular*}"]
    lines += ["\\end{table}"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


class Report:
    def __init__(self, cfg):
        self.cfg = cfg
        self.R = cfg["paths"]["results_dir"]
        self.T = os.path.join(self.R, "tables")
        self.Fd = os.path.join(self.R, "figures")
        os.makedirs(self.T, exist_ok=True)
        os.makedirs(self.Fd, exist_ok=True)
        self.macros: Dict[str, str] = {}
        self.findings: List[str] = []
        self.proposed = cfg["models"]["proposed"]

    def macro(self, name, value, nd=3):
        self.macros[name] = f"{value:.{nd}f}" if isinstance(value, (float, np.floating)) else str(value)

    # ------------------------------------------------------------------
    def main_table(self):
        runs = _load(os.path.join(self.R, "runs", "main", "*.json"))
        if not runs:
            return
        by = defaultdict(list)
        for r in runs:
            by[r["model"]].append(r)
        order = [m for m in self.cfg["models"]["classical"] + self.cfg["models"]["deep"] if m in by]
        rows, raw = [], {}
        for m in order:
            row = {"Model": PRETTY.get(m, m), "Runs": len(by[m])}
            raw[m] = {}
            for g, _, _ in HEADS:
                for k in ("rmse", "mae", "r2"):
                    vals = [r["all"]["groups"][g][k] for r in by[m]]
                    raw[m][f"{g}_{k}"] = vals
                    nd = 4 if g == "avail" and k != "r2" else 3
                    row[f"{g} {k.upper() if k != 'r2' else '$R^2$'}"] = _ms(vals, nd)
            row["Lat. rel. MAE"] = _ms([r["all"]["groups"]["latency"]["rel_mae"] * 100 for r in by[m]], 1) + "\\%"
            rows.append(row)
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(self.T, "main_comparison.csv"), index=False)
        cols = ["Model", "avail RMSE", "avail $R^2$", "latency MAE", "latency $R^2$", "Lat. rel. MAE", "energy MAE", "energy $R^2$"]
        _tex_table(df[cols].rename(columns={"avail RMSE": "Avail. RMSE", "avail $R^2$": "Avail. $R^2$",
                                            "latency MAE": "Lat. MAE (ms)", "latency $R^2$": "Lat. $R^2$",
                                            "energy MAE": "En. MAE (J)", "energy $R^2$": "En. $R^2$"}),
                   os.path.join(self.T, "main_comparison.tex"),
                   "Test-period forecasting error, mean $\\pm$ s.d. over training seeds $\\times$ workload seeds "
                   "(deterministic baselines: over workload seeds). Head metrics are the unweighted mean of the "
                   "head's series (availability: 9 series; latency, energy: 3 tiers). Uncompressed FP32 models.",
                   "tab:cmp")
        self.raw_main, self.by_main = raw, by
        # ranking + gains
        means = {m: {k: float(np.mean(v)) for k, v in raw[m].items()} for m in raw}
        lines = []
        for g, gname, unit in HEADS:
            for k in ("rmse", "mae"):
                key = f"{g}_{k}"
                ranked = sorted(means, key=lambda m: means[m][key])
                best_other = next(m for m in ranked if m != self.proposed)
                if self.proposed in means:
                    ours, ref = means[self.proposed][key], means[best_other][key]
                    gain = 100 * (ref - ours) / ref
                    self.macro(f"Gain{g.capitalize()}{k.upper()}", gain, 1)
                    self.macro(f"BestBase{g.capitalize()}{k.upper()}", PRETTY.get(best_other, best_other))
                    self.macro(f"Ours{g.capitalize()}{k.upper()}", ours, 4)
                    rank = ranked.index(self.proposed) + 1
                    lines.append(f"- {gname} {k.upper()}: proposed ranks {rank}/{len(ranked)}; best other = "
                                 f"{PRETTY.get(best_other)} ({ref:.4g}); proposed {ours:.4g} -> "
                                 f"{'reduction' if gain > 0 else 'INCREASE'} of {abs(gain):.1f}% vs best other.")
        self.findings += ["## Main comparison (test period)"] + lines
        # significance: proposed vs each deep model paired over (ws, seed); vs classical: DM on ws0 seed0
        sig, pv = [], {}
        for m in order:
            if m == self.proposed:
                continue
            for g, _, _ in HEADS:
                if m in self.cfg["models"]["deep"]:
                    a = {(r["ws"], r["seed"]): r["all"]["groups"][g]["rmse"] for r in by[self.proposed]}
                    b = {(r["ws"], r["seed"]): r["all"]["groups"][g]["rmse"] for r in by[m]}
                    keys = sorted(set(a) & set(b))
                    w = wilcoxon_paired([a[k] for k in keys], [b[k] for k in keys])
                    test, p, n = "Wilcoxon", w["p"], w["n"]
                else:
                    test, p, n = "DM", self._dm(m, g), None
                pv[f"{m}|{g}"] = p
                sig.append({"key": f"{m}|{g}", "Baseline": PRETTY.get(m, m), "Head": g, "Test": test, "n": n, "p": p})
        adj = holm(pv)
        for s in sig:
            s["p_holm"] = adj.get(s.pop("key"), np.nan)
        pd.DataFrame(sig).to_csv(os.path.join(self.T, "significance.csv"), index=False)

    def _dm(self, other, g):
        ws = self.cfg["emulator"]["workload_seeds"][0]
        s0 = self.cfg["train"]["train_seeds"][0]
        try:
            Y = np.load(os.path.join(self.R, "preds", f"truth_ws{ws}.npz"))
            P1 = np.load(os.path.join(self.R, "preds", f"{self.proposed}_ws{ws}_s{s0}.npz"))["P"]
            P2 = np.load(os.path.join(self.R, "preds", f"{other}_ws{ws}_s0.npz"))["P"]
        except FileNotFoundError:
            return np.nan
        runs = self.by_main[self.proposed][0]
        gi = list(runs["all"]["groups"]).index(g)
        sizes = [9, 3, 3]
        start = sum(sizes[:gi])
        sl = slice(start, start + sizes[gi])
        sd = Y["Y"][:, sl].std(0) + 1e-12
        e1 = ((P1[:, sl] - Y["Y"][:, sl]) / sd).mean(1)
        e2 = ((P2[:, sl] - Y["Y"][:, sl]) / sd).mean(1)
        return diebold_mariano(e1, e2)["p"]

    def per_tier(self):
        if not hasattr(self, "by_main"):
            return
        rows = []
        for m, runs in self.by_main.items():
            for tier in ("edge", "fog", "cloud"):
                row = {"Model": PRETTY.get(m, m), "Tier": tier}
                for g, gname, unit in HEADS:
                    k = "rmse" if g == "avail" else "mae"
                    vals = [np.mean([r["all"]["series"][c][k] for c in r["all"]["series"] if c.startswith(tier + "_")
                                     and (("free" in c) if g == "avail" else (("latency" in c) if g == "latency" else ("energy" in c)))])
                            for r in runs]
                    row[f"{gname} {k.upper()}"] = float(np.mean(vals))
                    row[f"{gname} {k.upper()} sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                lat_rel = [np.mean([r["all"]["series"][f"{tier}_latency_ms"]["rel_mae"]]) for r in runs]
                row["Latency rel. MAE %"] = 100 * float(np.mean(lat_rel))
                rows.append(row)
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(self.T, "per_tier.csv"), index=False)
        # gain of proposed vs best other model per tier (availability RMSE)
        lines = ["## Per-tier availability RMSE: proposed vs best other model"]
        gains = []
        for tier in ("edge", "fog", "cloud"):
            sub = df[df.Tier == tier].set_index("Model")["Availability RMSE"]
            ours = sub.get(PRETTY[self.proposed])
            other = sub.drop(PRETTY[self.proposed], errors="ignore")
            if ours is None or other.empty:
                continue
            g = 100 * (other.min() - ours) / other.min()
            gains.append({"Tier": tier, "Proposed": ours, "Best other": other.idxmin(), "Best other RMSE": other.min(), "Gain %": g})
            self.macro(f"TierGain{tier.capitalize()}", g, 1)
            lines.append(f"- {tier}: proposed {ours:.4f} vs {other.idxmin()} {other.min():.4f} -> gain {g:+.1f}%")
        if gains:
            gdf = pd.DataFrame(gains)
            gdf.to_csv(os.path.join(self.T, "per_tier_gain.csv"), index=False)
            largest = gdf.loc[gdf["Gain %"].idxmax(), "Tier"]
            if (gdf["Gain %"] > 0).any():
                lines.append(f"- Largest relative gain at: **{largest}** (use this, not a pre-written claim).")
            else:
                lines.append(f"- The proposed model is NOT best at any tier; smallest deficit at **{largest}**.")
            self.macro("TierLargestGain", largest)
        self.findings += lines
        piv = df.pivot(index="Model", columns="Tier", values="Availability RMSE")[["edge", "fog", "cloud"]]
        order = [PRETTY.get(m, m) for m in self.cfg["models"]["classical"] + self.cfg["models"]["deep"]]
        piv = piv.reindex([m for m in order if m in piv.index])
        piv = piv.map(lambda x: f"{x:.4f}").reset_index()
        _tex_table(piv, os.path.join(self.T, "per_tier.tex"),
                   "Per-tier availability RMSE on the test period (mean over runs; each tier averages its CPU, "
                   "memory and bandwidth series).", "tab:pertier")

    def turning(self):
        if not hasattr(self, "by_main"):
            return
        rows = []
        for m, runs in self.by_main.items():
            rows.append({"Model": PRETTY.get(m, m),
                         "All avail. RMSE": np.mean([r["all"]["groups"]["avail"]["rmse"] for r in runs]),
                         "Turning-point avail. RMSE": np.mean([r["turning"]["groups"]["avail"]["rmse"] for r in runs])})
        df = pd.DataFrame(rows)
        df["Degradation %"] = 100 * (df["Turning-point avail. RMSE"] / df["All avail. RMSE"] - 1)
        df.to_csv(os.path.join(self.T, "turning_points.csv"), index=False)
        ours = df[df.Model == PRETTY[self.proposed]]
        if len(ours):
            tp = float(ours["Turning-point avail. RMSE"].iloc[0])
            n_better = int((df["Turning-point avail. RMSE"] < tp).sum())
            self.findings += ["## Turning points (top-5% |Δy|, same subset for every model)",
                              f"- Proposed turning-point RMSE {tp:.4f}; {n_better} model(s) are better on the SAME subset."]
        _tex_table(df.round(4), os.path.join(self.T, "turning_points.tex"),
                   "Availability RMSE on all test samples and on the turning-point subset (top 5\\% of "
                   "$|y_{t+1}-y_t|$ per series; identical subset for every model).", "tab:turning")

    def crosstier(self):
        runs = _load(os.path.join(self.R, "runs", "crosstier", "*.json"))
        rows = []
        for r in runs:
            base = r["base"]["series"]
            for key, vals in r["perturbed"].items():
                tier, mode = key.split("|")
                d = [100 * (vals[c] / base[c]["rmse"] - 1) for c in vals]
                rows.append({"Model": PRETTY.get(r["model"], r["model"]), "Target tier": tier, "Perturbation": mode,
                             "Mean RMSE change %": float(np.mean(d)), "Max RMSE change %": float(np.max(d))})
        if not rows:
            return
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(self.T, "crosstier.csv"), index=False)
        sub = df[df.Model == PRETTY[self.proposed]]
        if len(sub):
            self.findings += ["## Cross-tier test (other tiers' inputs zeroed / block-shuffled at inference)"] + [
                f"- {r['Target tier']} / {r['Perturbation']}: mean RMSE change {r['Mean RMSE change %']:+.1f}%"
                for _, r in sub.iterrows()]
            self.macro("CrossTierShuffleMean", float(sub[sub.Perturbation == "shuffle"]["Mean RMSE change %"].mean()), 1)
        piv = df.pivot_table(index="Model", columns=["Target tier", "Perturbation"], values="Mean RMSE change %")
        piv.columns = [f"{a}/{b}" for a, b in piv.columns]
        piv = piv.map(lambda x: f"{x:+.1f}").reset_index()
        _tex_table(piv, os.path.join(self.T, "crosstier.tex"),
                   "Change in test RMSE (\\%) of each tier's targets when the OTHER tiers' input channels are "
                   "replaced by their training mean (zero) or block-shuffled in time (shuffle), at inference.",
                   "tab:crosstier")

    def ablation(self):
        runs = _load(os.path.join(self.R, "runs", "ablation", "*.json"))
        if not runs:
            return
        by = defaultdict(list)
        for r in runs:
            by[r["variant"]].append(r)
        rows = []
        for v in self.cfg["ablation"]["variants"]:
            if v not in by:
                continue
            val = [np.mean([f["avail"]["r2"] for f in r["val"]]) for r in by[v]]
            vl = [np.mean([f["latency"]["mae"] for f in r["val"]]) for r in by[v]]
            te = [r["test"]["avail"]["r2"] for r in by[v]]
            rows.append({"Variant": v.replace("_", " "), "Val. avail. $R^2$": _ms(val), "Val. lat. MAE (ms)": _ms(vl, 2),
                         "Test avail. $R^2$": _ms(te), "Params": by[v][0].get("params", "")})
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(self.T, "ablation.csv"), index=False)
        _tex_table(df, os.path.join(self.T, "ablation.tex"),
                   "Ablation of the LSTM-Transformer. Selection evidence is the mean over the rolling-origin "
                   "VALIDATION folds; the test column is reported for completeness only.", "tab:ablation")
        full = [np.mean([f["avail"]["r2"] for f in r["val"]]) for r in by.get("full", [])]
        if full:
            self.findings.append("## Ablation (validation avail R2, mean over seeds)")
            for v, rs in by.items():
                m = np.mean([np.mean([f["avail"]["r2"] for f in r["val"]]) for r in rs])
                self.findings.append(f"- {v}: {m:.4f} (Δ vs full {m - np.mean(full):+.4f})")

    def sensitivity(self):
        runs = _load(os.path.join(self.R, "runs", "sensitivity", "*.json"))
        if not runs:
            return
        rows = []
        for r in runs:
            for k, f in enumerate(r["val"]):
                rows.append({"kind": r["kind"], "value": r["value"], "seed": r["seed"], "fold": k,
                             "avail_r2": f["avail"]["r2"], "latency_mae": f["latency"]["mae"]})
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(self.T, "sensitivity_raw.csv"), index=False)
        out = []
        for kind in ("window", "heads"):
            sub = df[df.kind == kind]
            if sub.empty:
                continue
            agg = sub.groupby("value")["avail_r2"].agg(["mean", "std"]).reset_index()
            best = agg.loc[agg["mean"].idxmax(), "value"]
            for _, r in agg.iterrows():
                a = sub[sub.value == best].sort_values(["seed", "fold"])["avail_r2"].values
                b = sub[sub.value == r["value"]].sort_values(["seed", "fold"])["avail_r2"].values
                p = wilcoxon_paired(list(a), list(b))["p"] if r["value"] != best and len(a) == len(b) else np.nan
                out.append({"Knob": kind, "Value": int(r["value"]), "Val. avail. $R^2$": f"{r['mean']:.4f} $\\pm$ {0 if np.isnan(r['std']) else r['std']:.4f}",
                            "p vs best (Wilcoxon)": "--" if np.isnan(p) else f"{p:.3f}"})
            self.findings.append(f"- sensitivity {kind}: best on validation = {best}")
        o = pd.DataFrame(out)
        o.to_csv(os.path.join(self.T, "sensitivity.csv"), index=False)
        _tex_table(o, os.path.join(self.T, "sensitivity.tex"),
                   "Sensitivity of validation availability $R^2$ to window length $L$ and attention heads $h$ "
                   "(mean $\\pm$ s.d. over seeds $\\times$ folds; paired Wilcoxon test against the best value).",
                   "tab:sens")

    def compression(self):
        runs = _load(os.path.join(self.R, "runs", "compression", "*.json"))
        runs = [r for r in runs if "rows" in r]
        if not runs:
            return
        rows = []
        for r in runs:
            v = {x["variant"]: x for x in r["rows"]}
            def lat(tag, th="t1"):
                b = v.get(tag, {}).get("bench", {}).get(th, {})
                return b.get("median_ms", np.nan)
            def peak(tag):
                return v.get(tag, {}).get("bench", {}).get("t1", {}).get("peak_increment_mb", np.nan)
            rows.append({"Model": PRETTY.get(r["model"], r["model"]), "Params": r["params"],
                         "FP32 MB": v["fp32"]["state_dict_mb"], "INT8 MB": v["int8"]["state_dict_mb"],
                         "Pruned zip MB": v["pruned"]["state_dict_zip_mb"], "Pruned+INT8 MB": v["pruned_int8"]["state_dict_mb"],
                         "Peak +MB FP32": peak("fp32"), "Peak +MB INT8": peak("int8"),
                         "Lat. ms FP32": lat("fp32"), "Lat. ms INT8": lat("int8"), "Lat. ms Pruned": lat("pruned"),
                         "Avail R2 FP32": v["fp32"]["metrics"]["avail"]["r2"], "Avail R2 INT8": v["int8"]["metrics"]["avail"]["r2"],
                         "Avail R2 Pruned+INT8": v["pruned_int8"]["metrics"]["avail"]["r2"]})
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(self.T, "compression.csv"), index=False)
        t = df.copy()
        for c in t.columns[2:]:
            t[c] = t[c].map(lambda x: f"{x:.3f}" if isinstance(x, float) else x)
        _tex_table(t[["Model", "Params", "FP32 MB", "INT8 MB", "Pruned+INT8 MB", "Peak +MB FP32", "Peak +MB INT8",
                      "Lat. ms FP32", "Lat. ms INT8", "Avail R2 FP32", "Avail R2 Pruned+INT8"]],
                   os.path.join(self.T, "compression.tex"),
                   "Deployment measurements for every deep model (same pipeline for all). Sizes are serialized "
                   "state dicts; ``Peak +MB'' is the increase of the process's peak resident memory caused by "
                   "loading the model and running inference (the PyTorch runtime itself is excluded); latency is "
                   "the median batch-1 CPU time with one thread on the host given in the text.", "tab:size",
                   colfmt="l" + "c" * 10)
        host = os.path.join(self.R, "runs", "compression", "host.json")
        if os.path.exists(host):
            with open(host, encoding="utf-8") as fh:
                h = json.load(fh)
            self.macro("HostCPU", h.get("cpu_model", h.get("processor", "unknown")).replace("_", "\\_"))
            self.macro("TorchVersion", h.get("torch", "?").split("+")[0])
        ours = df[df.Model == PRETTY[self.proposed]]
        if len(ours):
            o = ours.iloc[0]
            for k, n in [("FP32 MB", "OursFPMB"), ("Pruned+INT8 MB", "OursQMB"), ("Lat. ms FP32", "OursFPms"),
                         ("Lat. ms INT8", "OursQms"), ("Peak +MB INT8", "OursPeakMB"), ("Params", "OursParams")]:
                self.macro(n, float(o[k]), 3 if "MB" in k else 2)
            self.findings += ["## Compression (proposed)",
                              f"- FP32 {o['FP32 MB']:.3f} MB -> pruned+INT8 {o['Pruned+INT8 MB']:.3f} MB; latency FP32 "
                              f"{o['Lat. ms FP32']:.2f} ms vs INT8 {o['Lat. ms INT8']:.2f} ms "
                              f"({'INT8 FASTER' if o['Lat. ms INT8'] < o['Lat. ms FP32'] else 'INT8 SLOWER on this host'})"]

    def placement(self):
        runs = _load(os.path.join(self.R, "runs", "placement", "*.json"))
        rows = []
        for r in runs:
            for p in r["results"]:
                rows.append({"Scenario": r["scenario"], "Policy": p["policy"],
                             "Deadline viol. %": 100 * p["violation_rate"], "Median lat. ms": p["median_latency_ms"],
                             "p95 lat. ms": p["p95_latency_ms"], "Energy J/task": p["energy_j_per_task"],
                             "Edge %": 100 * p["share_edge"], "Fog %": 100 * p["share_fog"], "Cloud %": 100 * p["share_cloud"]})
        if not rows:
            return
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(self.T, "placement.csv"), index=False)
        keep = df[~df.Policy.isin(["edge_only", "cloud_only"])].copy()
        keep["Policy"] = keep["Policy"].str.replace("_", " ")
        _tex_table(keep.round(2), os.path.join(self.T, "placement.tex"),
                   "Trace-driven placement on the test period (open-loop, one-step decisions). "
                   "proactive[$x$] uses forecasts from $x$; persistence and oracle bracket the value of forecasting.",
                   "tab:placement", colfmt="ll" + "c" * 7)
        self.findings.append("## Placement")
        for sc, sub in df.groupby("Scenario"):
            s = sub.set_index("Policy")["Deadline viol. %"]
            per = s.get("proactive[persistence]")
            ora = s.get("proactive[oracle]")
            ours = s.get(f"proactive[{self.proposed}]")
            lf = s.get("local_first")
            self.findings.append(f"- {sc}: local-first {lf:.2f}% | proactive persistence {per:.2f}% | proposed "
                                 f"{ours if ours is None else round(ours, 2)}% | oracle {ora:.2f}% (violation rate)")

    def anchored(self):
        """v2 comparison: anchored encoders vs classical and channel models from `main`."""
        anc = _load(os.path.join(self.R, "runs", "anchored", "*.json"))
        if not anc or not hasattr(self, "by_main"):
            return
        by = defaultdict(list)
        for r in anc:
            by["anch:" + r["model"]].append(r)
        for m in self.cfg["models"]["classical"] + ["dlinear", "patchtst", "itransformer"]:
            if m in self.by_main:
                by[m] = self.by_main[m]
        ours = "anch:" + self.proposed
        if ours not in by:
            return
        def name(k):
            return (PRETTY.get(k[5:], k[5:]) + " (anchored)") if k.startswith("anch:") else PRETTY.get(k, k)
        rows, means = [], {}
        for k, rs in by.items():
            row = {"Model": name(k), "Runs": len(rs)}
            means[k] = {}
            for g, _, _ in HEADS:
                for met in ("rmse", "mae", "r2"):
                    vals = [r["all"]["groups"][g][met] for r in rs]
                    means[k][f"{g}_{met}"] = float(np.mean(vals))
                    row[f"{g} {met}"] = _ms(vals, 4 if (g == "avail" and met != "r2") else 3)
            rows.append(row)
        df = pd.DataFrame(rows).sort_values("Model")
        df.to_csv(os.path.join(self.T, "anchored_comparison.csv"), index=False)
        cols = ["Model", "avail rmse", "avail r2", "latency mae", "latency r2", "energy mae", "energy r2"]
        _tex_table(df[cols].rename(columns={"avail rmse": "Avail. RMSE", "avail r2": "Avail. $R^2$",
                                            "latency mae": "Lat. MAE (ms)", "latency r2": "Lat. $R^2$",
                                            "energy mae": "En. MAE (J)", "energy r2": "En. $R^2$"}),
                   os.path.join(self.T, "anchored_comparison.tex"),
                   "Persistence-anchored (residual) variants: every encoder model forecasts the change from the last "
                   "observed value. Adopted from validation evidence; same tuned settings, seeds and test period as "
                   "Table~\\ref{tab:cmp}. Channel models and classical baselines repeated for reference.", "tab:anchored")
        lines = ["## Anchored (residual) variants — test period"]
        sig = []
        for g, gname, _ in HEADS:
            ranked = sorted(means, key=lambda k: means[k][f"{g}_rmse"])
            best_other = next(k for k in ranked if k != ours)
            o, b = means[ours][f"{g}_rmse"], means[best_other][f"{g}_rmse"]
            gain = 100 * (b - o) / b
            self.macro(f"AnchGain{g.capitalize()}RMSE", gain, 1)
            self.macro(f"AnchBestBase{g.capitalize()}", name(best_other))
            lines.append(f"- {gname} RMSE: anchored hybrid ranks {ranked.index(ours)+1}/{len(ranked)}; best other = "
                         f"{name(best_other)} ({b:.4g}); hybrid {o:.4g} -> {'reduction' if gain > 0 else 'INCREASE'} {abs(gain):.1f}%")
            for k in by:
                if k == ours:
                    continue
                a = {(r["ws"], r["seed"]): r["all"]["groups"][g]["rmse"] for r in by[ours]}
                bb = {(r["ws"], r.get("seed", 0)): r["all"]["groups"][g]["rmse"] for r in by[k]}
                keys = sorted(set(a) & set(bb))
                if len(keys) >= 6:
                    w = wilcoxon_paired([a[x] for x in keys], [bb[x] for x in keys])
                    sig.append({"key": f"{k}|{g}", "Baseline": name(k), "Head": g, "Test": "Wilcoxon", "n": w["n"], "p": w["p"]})
                else:   # deterministic baselines: one run per workload seed -> compare against seed-averaged hybrid
                    am = {}
                    for (wsd, sd), v in a.items():
                        am.setdefault(wsd, []).append(v)
                    sig.append({"key": f"{k}|{g}", "Baseline": name(k), "Head": g, "Test": "mean over seeds",
                                "n": len(bb), "p": np.nan,
                                "diff": float(np.mean([np.mean(am[w0]) - bb[(w0, s0)] for (w0, s0) in bb if w0 in am]))})
        adj = holm({s["key"]: s["p"] for s in sig})
        for s in sig:
            s["p_holm"] = adj.get(s.pop("key"), np.nan)
        pd.DataFrame(sig).to_csv(os.path.join(self.T, "anchored_significance.csv"), index=False)
        self.findings += lines

    def simple(self, stage, title, label, group):
        runs = _load(os.path.join(self.R, "runs", stage, "*.json"))
        if not runs:
            return
        by = defaultdict(list)
        for r in runs:
            by[r["model"]].append(r)
        rows = []
        for m, rs in by.items():
            row = {"Model": PRETTY.get(m, m)}
            for g in rs[0]["all"]["groups"]:
                row[f"{g} RMSE"] = _ms([r["all"]["groups"][g]["rmse"] for r in rs], 4)
                row[f"{g} $R^2$"] = _ms([r["all"]["groups"][g]["r2"] for r in rs], 3)
            rows.append(row)
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(self.T, f"{stage}.csv"), index=False)
        _tex_table(df, os.path.join(self.T, f"{stage}.tex"), title, label)
        best = min(by, key=lambda m: np.mean([r["all"]["groups"][group]["rmse"] for r in by[m]]))
        self.findings.append(f"## {stage}: best {group} RMSE = {PRETTY.get(best, best)}")

    def hpo_table(self):
        sp = self.cfg["hpo"]["space"]
        rows = [{"Hyper-parameter": k, "Search range": (f"[{v[0]}, {v[1]}]" + (" (log)" if k in ("lr", "weight_decay") else ""))
                 if k in ("dropout", "lr", "weight_decay") else "{" + ", ".join(map(str, v)) + "}"} for k, v in sp.items()]
        chosen = {}
        for f in glob.glob(os.path.join(self.R, "hpo", "*.json")):
            with open(f, encoding="utf-8") as fh:
                h = json.load(fh)
            chosen[h["model"]] = h["best_params"]
        if self.proposed in chosen:
            for r in rows:
                v = chosen[self.proposed].get(r["Hyper-parameter"])
                r["Selected (LSTM-Tr.)"] = f"{v:.3g}" if isinstance(v, float) else v
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(self.T, "hpo.csv"), index=False)
        pd.DataFrame([{"model": m, **p} for m, p in chosen.items()]).to_csv(os.path.join(self.T, "hpo_selected_all.csv"), index=False)
        h = self.cfg["hpo"]
        _tex_table(df, os.path.join(self.T, "hpo.tex"),
                   f"Search space shared by all deep models: {h['n_random']} random-search trials followed by "
                   f"{h['n_bayes']} TPE (Bayesian) trials, {h['epochs']} epochs each, objective = validation loss.",
                   "tab:hpo")

    def diagnostics(self):
        f = os.path.join(self.R, "runs", "data", f"diag_ws{self.cfg['emulator']['workload_seeds'][0]}.json")
        if not os.path.exists(f):
            return
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        df = pd.DataFrame(d["diagnostics"])
        df.to_csv(os.path.join(self.T, "diagnostics.csv"), index=False)
        self.findings.append(f"## Diagnostics: differenced series = {d['differenced'] or 'none'}; "
                             f"Ljung-Box rejects white noise for {(df.ljungbox_p < 0.05).sum()}/{len(df)} series")
        src = os.path.join(self.R, "runs", "data", "trace_sources.json")
        if os.path.exists(src):
            with open(src, encoding="utf-8") as fh:
                s = json.load(fh)
            bad = [k for k, v in s.items() if k in self.cfg["traces"]["files"] and not str(v).startswith("zenodo")]
            self.findings.insert(0, "# FINDINGS (auto-generated)\n\n" + (
                "**WARNING: NOT REAL TRACES for " + ", ".join(bad) + " — do not use these numbers in the paper.**"
                if bad else "All traces loaded from Zenodo with matching md5."))

    # ------------------------------------------------------------------
    def figures(self):
        from . import figures
        figures.make_all(self)

    def write(self):
        with open(os.path.join(self.T, "macros.tex"), "w", encoding="utf-8") as fh:
            fh.write("% auto-generated by efc.report -- do not edit\n")
            for k, v in sorted(self.macros.items()):
                fh.write(f"\\newcommand{{\\R{k}}}{{{v}}}\n")
        with open(os.path.join(self.R, "FINDINGS.md"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(self.findings) + "\n")


def build_report(cfg):
    r = Report(cfg)
    n_runs = len(glob.glob(os.path.join(cfg["paths"]["results_dir"], "runs", "main", "*.json")))
    if n_runs == 0:
        r.findings.append("# NO RESULTS\n\nNo runs were found in runs/main/. An earlier stage (usually `data`) "
                          "failed: re-run the notebook cells from the `data` stage and read its error message. "
                          "Nothing in this folder may be used in the paper.")
    for step in (r.diagnostics, r.main_table, r.per_tier, r.turning, r.crosstier, r.ablation, r.sensitivity,
                 r.compression, r.placement, r.hpo_table, r.anchored):
        try:
            step()
        except Exception as e:  # noqa: BLE001  keep going; report what failed
            r.findings.append(f"- report step {step.__name__} failed: {e!r}")
    for stage, title, label, g in [("fast", "Forecasting at a 60-s scheduling interval (test period).", "tab:fast", "avail"),
                                   ("alibaba", "Real-trace benchmark without emulation: Alibaba cluster trace v2018 "
                                    "(data-centre mean CPU, memory, network in/out), 300-s steps.", "tab:alibaba", "util")]:
        try:
            r.simple(stage, title, label, g)
        except Exception as e:  # noqa: BLE001
            r.findings.append(f"- report {stage} failed: {e!r}")
    try:
        r.figures()
    except Exception as e:  # noqa: BLE001
        r.findings.append(f"- figures failed: {e!r}")
    r.write()
    print(open(os.path.join(cfg["paths"]["results_dir"], "FINDINGS.md"), encoding="utf-8").read())
