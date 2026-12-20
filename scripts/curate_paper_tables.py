#!/usr/bin/env python
"""Build the curated LaTeX tables used in the manuscript from the generated CSVs.

    python scripts/curate_paper_tables.py --results results
Writes paper/tables/*.tex (generated tables are copied too) and paper/figures/*.pdf.
Every number comes from results/tables/*.csv produced by `run_experiments.py --stages report`.
"""
import argparse
import glob
import os
import shutil
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from efc.report import _tex_table  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=os.path.join(ROOT, "results"))
a = ap.parse_args()
T = os.path.join(a.results, "tables")
P = os.path.join(ROOT, "paper", "tables")
F = os.path.join(ROOT, "paper", "figures")
os.makedirs(P, exist_ok=True)
os.makedirs(F, exist_ok=True)
if "NOT REAL TRACES" in open(os.path.join(a.results, "FINDINGS.md"), encoding="utf-8").read():
    raise SystemExit("stand-in results: refusing")
for f in glob.glob(os.path.join(T, "*.tex")):
    shutil.copy(f, P)
# tables generated before the threeparttable fix: \resizebox{tabular} -> tabular* (Springer class)
import re  # noqa: E402
for f in glob.glob(os.path.join(P, "*.tex")):
    t = open(f, encoding="utf-8").read()
    if "\\resizebox{\\textwidth}{!}{%" in t:
        t = t.replace("\\footnotesize\n\\resizebox{\\textwidth}{!}{%\n", "\\scriptsize\\setlength{\\tabcolsep}{2.5pt}\n")
        t = re.sub(r"\\begin\{tabular\}\{([^}]*)\}", lambda m: "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}" + m.group(1) + "}", t)
        t = t.replace("\\end{tabular}}", "\\end{tabular*}")
        open(f, "w", encoding="utf-8").write(t)
for f in glob.glob(os.path.join(a.results, "figures", "*.pdf")):
    shutil.copy(f, F)


def first(s):
    return float(str(s).split(" ")[0])


# 1. anchored comparison, sorted by availability RMSE
d = pd.read_csv(os.path.join(T, "anchored_comparison.csv"))
d["_k"] = d["avail rmse"].map(first)
d = d.sort_values("_k")
_tex_table(d[["Model", "avail rmse", "avail r2", "latency rmse", "latency mae", "energy rmse", "energy r2"]].rename(columns={
    "avail rmse": "Avail. RMSE", "avail r2": "Avail. $R^2$", "latency rmse": "Lat. RMSE (ms)",
    "latency mae": "Lat. MAE (ms)", "energy rmse": "En. RMSE (J)", "energy r2": "En. $R^2$"}),
    os.path.join(P, "anchored_comparison.tex"),
    "Persistence-anchored (residual) variants on the test period, sorted by availability RMSE. Every encoder model "
    "forecasts the change from the last observed value (the variant selected by the validation ablation, "
    "Table~\\ref{tab:ablation}); same tuned settings, 15 runs and test period as Table~\\ref{tab:cmp}. "
    "DLinear, PatchTST and iTransformer are anchored by construction; LightGBM predicts the change; ARIMA differences "
    "via $d$.", "tab:anchored")

# 2. significance of the anchored hybrid (Holm-corrected Wilcoxon over 15 paired runs)
s = pd.read_csv(os.path.join(T, "anchored_significance.csv"))
w = s[s.Test == "Wilcoxon"].pivot(index="Baseline", columns="Head", values="p_holm")[["avail", "latency", "energy"]]
w = w.map(lambda x: "$<$0.001" if x < 0.001 else f"{x:.3f}").reset_index()
w.columns = ["Compared with", "Availability", "Latency", "Energy"]
_tex_table(w, os.path.join(P, "anchored_significance.tex"),
           "Holm-corrected $p$-values of paired Wilcoxon signed-rank tests (15 paired runs) between the anchored "
           "LSTM-Transformer and each deep model, on head RMSE. Deterministic baselines (one run per workload seed) are "
           "compared through Diebold--Mariano tests in Table~\\ref{tab:sig}.", "tab:anchsig")

# 3. significance of the original hybrid vs all baselines
s = pd.read_csv(os.path.join(T, "significance.csv"))
w = s.pivot(index="Baseline", columns="Head", values="p_holm")[["avail", "latency", "energy"]]
test = s.drop_duplicates("Baseline").set_index("Baseline")["Test"]
w = w.map(lambda x: "$<$0.001" if x < 0.001 else f"{x:.3f}")
w.insert(0, "Test", test.reindex(w.index).map({"DM": "DM", "Wilcoxon": "Wilcoxon"}))
w = w.reset_index()
w.columns = ["Compared with", "Test", "Availability", "Latency", "Energy"]
_tex_table(w, os.path.join(P, "significance.tex"),
           "Holm-corrected $p$-values comparing the (non-anchored) LSTM-Transformer with each baseline on the test "
           "period: paired Wilcoxon over 15 runs for deep models, Diebold--Mariano (DM) on the errors of workload "
           "seed 0 for deterministic baselines. Direction is given by Table~\\ref{tab:cmp}.", "tab:sig")

# 4. placement: the policies discussed in the text
p = pd.read_csv(os.path.join(T, "placement.csv"))
keep = ["local_first", "load_aware_fog", "local_first_load_aware", "proactive[persistence]", "proactive[oracle]",
        "proactive[lstm]", "proactive[transformer]", "proactive[lstm_transformer]"]
pretty = {"local_first": "Local-first", "load_aware_fog": "Load-aware fog", "local_first_load_aware": "Local-first + load-aware",
          "proactive[persistence]": "Proactive (persistence)", "proactive[oracle]": "Proactive (oracle)",
          "proactive[lstm]": "Proactive (LSTM)", "proactive[transformer]": "Proactive (Transformer)",
          "proactive[lstm_transformer]": "Proactive (LSTM-Transformer)"}
p = p[p.Policy.isin(keep)].copy()
p["Policy"] = pd.Categorical(p.Policy, keep)
p["Scenario"] = pd.Categorical(p.Scenario, ["nominal", "overload", "hetero"])
p = p.sort_values(["Scenario", "Policy"])
p["Policy"] = p.Policy.map(pretty)
p["Scenario"] = p.Scenario.astype(str).map({"nominal": "Nominal", "overload": "Overload", "hetero": "Hetero. fog"})
out = p[["Scenario", "Policy", "Deadline viol. %", "Median lat. ms", "p95 lat. ms", "Energy J/task", "Fog %", "Cloud %"]].copy()
for c, nd in [("Deadline viol. %", 2), ("Median lat. ms", 1), ("p95 lat. ms", 0), ("Energy J/task", 3), ("Fog %", 1), ("Cloud %", 1)]:
    out[c] = out[c].map(lambda x, nd=nd: f"{x:.{nd}f}")
_tex_table(out, os.path.join(P, "placement.tex"),
           "Trace-driven placement on the test period (open loop). Proactive policies use next-interval forecasts from "
           "the source in brackets (oracle: the true next-interval values). The oracle shows the ceiling of this "
           "proactive rule, not of forecasting in general. Deadline violations, latencies and energy are per task; "
           "Fog/Cloud: share of tasks placed there.", "tab:placement", colfmt="ll" + "c" * 6)
# 5. turning points, sorted by turning-point RMSE, uniform rounding
t = pd.read_csv(os.path.join(T, "turning_points.csv")).sort_values("Turning-point avail. RMSE")
t = t[t.Model != "Seasonal-naive"].copy()
for c in ["All avail. RMSE", "Turning-point avail. RMSE"]:
    t[c] = t[c].map(lambda x: f"{x:.4f}")
t["Degradation %"] = t["Degradation %"].map(lambda x: f"+{x:.0f}")
t.columns = ["Model", "All test samples", "Turning points", "Increase %"]
_tex_table(t, os.path.join(P, "turning_points.tex"),
           "Availability RMSE on all test samples and on the turning-point subset (top 5\\% of $|y_{t+1}-y_t|$ per "
           "series; identical subset for every model), sorted by turning-point RMSE. Seasonal-naive (0.0965 / 0.1115) "
           "is omitted.", "tab:turning")
# 6. cross-tier test: tiers in edge -> fog -> cloud order
c = pd.read_csv(os.path.join(T, "crosstier.csv"))
w = c.pivot(index="Model", columns=["Target tier", "Perturbation"], values="Mean RMSE change %")
cols = [(t, q) for t in ["edge", "fog", "cloud"] for q in ["zero", "shuffle"]]
w = w[cols].map(lambda x: f"{x:+.1f}".replace("-0.0", "+0.0"))
w.columns = [f"{t.capitalize()} {q}" for t, q in cols]
_tex_table(w.reset_index(), os.path.join(P, "crosstier.tex"),
           "Change in test RMSE (\\%) of each tier's targets when the \\emph{other} tiers' input channels are replaced "
           "by their training mean (zero) or block-shuffled in one-day blocks (shuffle), at inference only; mean over "
           "runs. Positive values mean the model uses the other tiers' inputs.", "tab:crosstier")

# 7. compression: readable rounding, the columns discussed in the text
k = pd.read_csv(os.path.join(T, "compression.csv"))
out = pd.DataFrame({"Model": k["Model"], "Params": k["Params"].map(lambda x: f"{int(x):,}".replace(",", "{,}")),
                    "FP32 MB": k["FP32 MB"].map(lambda x: f"{x:.3f}"),
                    "Pruned (zip) MB": k["Pruned zip MB"].map(lambda x: f"{x:.3f}"),
                    "Pruned+INT8 MB": k["Pruned+INT8 MB"].map(lambda x: f"{x:.3f}"),
                    "Peak +MB FP32/INT8": [f"{a:.1f} / {b:.1f}" for a, b in zip(k["Peak +MB FP32"], k["Peak +MB INT8"])],
                    "ms FP32/pruned/INT8": [f"{a:.2f} / {b:.2f} / {c:.2f}" for a, b, c in
                                            zip(k["Lat. ms FP32"], k["Lat. ms Pruned"], k["Lat. ms INT8"])],
                    "$R^2$ FP32 / P+INT8": [f"{a:.3f} / {b:.3f}" for a, b in zip(k["Avail R2 FP32"], k["Avail R2 Pruned+INT8"])]})
_tex_table(out, os.path.join(P, "compression.tex"),
           "Deployment measurements for every deep model (same pipeline for all): 40\\% global magnitude pruning with "
           "fine-tuning, then dynamic INT8 quantisation. Sizes are serialized state dicts (``zip'': compressed file of "
           "the pruned FP32 weights); ``Peak +MB'' is the increase of the process's peak resident memory caused by "
           "loading the model and running inference (the PyTorch runtime itself is excluded); latency is the median "
           "batch-1 CPU time with one thread; $R^2$ is test availability $R^2$ of the FP32 and the pruned+INT8 model.",
           "tab:size")

# 8. HPO search space: escape set braces
h = open(os.path.join(P, "hpo.tex"), encoding="utf-8").read()
import re
h = re.sub(r"& \{([^}]*)\} &", r"& \\{\1\\} &", h).replace("weight\\_decay", "weight decay").replace("9.89e-05", "$9.9\\times10^{-5}$")
h = h.replace("[1e-05, 0.1]", "[$10^{-5}$, 0.1]")
open(os.path.join(P, "hpo.tex"), "w", encoding="utf-8").write(h)
# 9. main comparison with RMSE and MAE for every head
m = pd.read_csv(os.path.join(T, "main_comparison.csv"))
cols = {"avail RMSE": "Avail. RMSE", "avail $R^2$": "Avail. $R^2$", "latency RMSE": "Lat. RMSE (ms)",
        "latency MAE": "Lat. MAE (ms)", "Lat. rel. MAE": "Lat. rel. MAE", "energy RMSE": "En. RMSE (J)",
        "energy MAE": "En. MAE (J)", "energy $R^2$": "En. $R^2$"}
out = m[["Model"] + list(cols)].rename(columns=cols)
for c in ["Lat. RMSE (ms)", "Lat. MAE (ms)"]:
    out[c] = out[c].map(lambda v: " $\\pm$ ".join(f"{float(x):.2f}" for x in str(v).split(" $\\pm$ ")))
_tex_table(out, os.path.join(P, "main_comparison.tex"),
           "Test-period forecasting error, mean $\\pm$ s.d. over runs (deep models: 5 training seeds $\\times$ 3 "
           "workload seeds; deterministic baselines: 3 workload seeds). Head metrics are the unweighted mean of the "
           "head's series (availability: 9 series; latency, energy: 3 tiers). Lat. rel. MAE: latency MAE divided by "
           "the mean latency. Uncompressed FP32 models.", "tab:cmp")

# 10. ablation with readable names
a_ = pd.read_csv(os.path.join(T, "ablation.csv"))
names = {"full": "Full model", "transformer only": "Transformer only", "lstm only": "LSTM only",
         "reverse order": "Reverse order", "single task": "Single task$^a$",
         "no pe": "No positional enc.", "no weight decay": "No weight decay", "diff all": "Difference all",
         "diff none": "Difference none", "no demand features": "No demand features",
         "tier independent": "Tier-independent$^b$"}
a_["Variant"] = a_["Variant"].map(lambda v: names.get(v, v))
lat = a_.columns[2]
a_.loc[a_["Variant"].str.startswith("Single task"), lat] = "--"
a_["Params"] = a_["Params"].map(lambda x: f"{int(x):,}".replace(",", "{,}"))
_tex_table(a_, os.path.join(P, "ablation.tex"),
           "Ablation of the LSTM-Transformer. Selection evidence is the mean $\\pm$ s.d. over the rolling-origin "
           "validation folds and seeds; the test column is reported for completeness only. $^a$The single-task "
           "variant has no trained latency head, so no latency error is reported. $^b$Each tier uses only its own "
           "inputs plus the demand features (one network per tier).", "tab:ablation")
# 11. layout for the Springer Nature class (text width 372 pt): landscape for the widest tables,
#     tighter spacing elsewhere
SIDEWAYS = {"main_comparison", "anchored_comparison", "compression", "placement", "fast"}
for f in glob.glob(os.path.join(P, "*.tex")):
    name = os.path.splitext(os.path.basename(f))[0]
    t = open(f, encoding="utf-8").read()
    t = t.replace("\\scriptsize\\setlength{\\tabcolsep}{2.5pt}", "\\scriptsize\\setlength{\\tabcolsep}{2pt}")
    if name in SIDEWAYS and "\\begin{table}[h]" in t:
        t = t.replace("\\begin{table}[h]", "\\begin{sidewaystable}[p]").replace("\\end{table}", "\\end{sidewaystable}")
        t = t.replace("\\scriptsize\\setlength{\\tabcolsep}{2pt}", "\\footnotesize\\setlength{\\tabcolsep}{3pt}")
    open(f, "w", encoding="utf-8").write(t)
print("curated tables ->", P)
