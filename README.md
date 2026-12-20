# Trace Driven Benchmark of a Lightweight LSTM Transformer for Forecasting in Edge Fog Cloud Computing — code and benchmark

Code, data generation and experiments for the manuscript *Trace Driven Benchmark of a Lightweight LSTM Transformer for Forecasting in Edge Fog Cloud Computing*
(D. Yadav, S. Sheoran; Discover Artificial Intelligence).

**Everything in the revised paper is produced by one notebook:**
[`notebooks/EFC_revision_all_experiments.ipynb`](notebooks/EFC_revision_all_experiments.ipynb)
(open it in Google Colab, GPU runtime). The point-by-point mapping from reviewer
comments to code and experiments is in [`REVISION_PLAN.md`](REVISION_PLAN.md).

> The v1 code, data and results are kept unchanged in [`legacy_v1/`](legacy_v1) for
> traceability. They are **not** used by the revision; the v1 manuscript's numbers are withdrawn.

## What the module predicts

For the next 5-minute interval, from a window of 24 past intervals of 21 inputs
(6 metrics × 3 tiers + 3 demand features):

| Head | Targets | Unit |
|---|---|---|
| availability | free CPU / memory / uplink bandwidth at edge, fog, cloud (9) | fraction |
| latency | latency of a **unit task** if placed at each tier (3) | ms |
| energy | energy of that unit task at each tier (3) | J |

Unit task: 0.1 G cycles, 200 KB in, 10 KB out, 100 ms deadline. Latency/energy are
**simulated counterfactual probe labels** (queueing + transfer + linear power models),
defined for every tier in every interval. Tier power (W) is an input, never a target.

## Data

* Public traces (Zenodo [10.5281/zenodo.14564935](https://doi.org/10.5281/zenodo.14564935), CC-BY 4.0, md5-pinned in `configs/default.yaml`):
  Google cluster trace 2019 → cloud background load; Azure VM trace v2 2019 → fog background load;
  Alibaba v2018 → separate real-trace benchmark without emulation.
* `src/efc/emulator.py`: 20 edge nodes (RPi-4 class), 4 heterogeneous fog nodes, 1 cloud DC;
  non-homogeneous Poisson IoT arrivals with bursts; local-first offloading; all equations in the
  module docstring and all constants in the config. Three workload seeds.
* Generated CSVs are written to `data/generated/` by the `data` stage.

## Protocol

Fixed final test period (last 20 %), three rolling-origin validation folds before it for every
selection decision, 5 training seeds × 3 workload seeds per deep model, Wilcoxon / Diebold–Mariano
tests with Holm correction. Scaling and ADF/Ljung–Box on training rows only; differenced targets
are re-integrated before metrics.

## Models

Persistence, seasonal-naive, ARIMA, LightGBM (lags), CNN, LSTM, Transformer, GNN (T-GCN style),
CNN-LSTM, DLinear, PatchTST, iTransformer, **LSTM-Transformer** (proposed). Same windows, loss,
heads and HPO budget for all deep models.

## Running

```bash
pip install -r requirements.txt
python scripts/run_experiments.py --mode quick          # ~15-30 min CPU, software check
python scripts/run_experiments.py --mode paper          # all paper experiments (GPU recommended)
python scripts/run_experiments.py --mode paper --stages main report   # selected stages
PYTHONPATH=src python tests/test_smoke.py               # offline smoke test
```

Stages: `data hpo main crosstier ablation sensitivity compression placement fast alibaba report`.
Each run writes one JSON under `results/runs/<stage>/`; finished runs are skipped, so the script
can be restarted. `report` writes `results/tables/*.csv|*.tex`, `results/figures/*.pdf|png`,
`results/tables/macros.tex` and `results/FINDINGS.md`.

Then, for the manuscript:

```bash
python scripts/sync_paper_assets.py --results results   # copies tables + figures into paper/
python scripts/curate_paper_tables.py --results results # builds the curated tables used in the manuscript
python scripts/build_submission.py --out submission      # flat LaTeX folder for the journal (add sn-jnl.cls)
cd paper && latexmk -pdf sn-article-revised.tex         # needs Springer's sn-jnl.cls
```

Raspberry Pi numbers (only if measured on a Pi): `python scripts/bench_device.py --models-dir results/models/compressed`.

## Layout

```
configs/default.yaml        every constant (emulator, protocol, models, HPO space, analyses, modes)
src/efc/traces.py           Zenodo download + md5 check
src/efc/emulator.py         trace-driven EFC emulator (dataset + placement evaluation)
src/efc/data.py             splits, scaling, ADF/Ljung-Box, differencing + re-integration
src/efc/models.py           13 models (9 deep), quantisation-friendly attention
src/efc/classical.py        persistence, seasonal-naive, ARIMA, LightGBM
src/efc/train.py            multi-task training, early stopping
src/efc/compress.py         pruning, INT8, sizes, isolated latency / peak-memory benchmark
src/efc/placement.py        placement policies incl. load-aware fog allocation
src/efc/hpo.py              random search -> TPE, equal budget
src/efc/stats.py            Wilcoxon, Diebold-Mariano, Holm
src/efc/report.py, figures.py   tables, macros, findings, figures
scripts/run_experiments.py  single entry point
notebooks/                  the Colab notebook
paper/                      revised manuscript + response letter (filled from run 4; only the author-contribution line is still red)
results/                    run-4 FINDINGS.md, tables and figures (small; models and raw runs are on Drive)
legacy_v1/                  original v1 code/data/results (not used)
```

## Data availability

The public cluster traces are openly available from Zenodo
([10.5281/zenodo.14564935](https://doi.org/10.5281/zenodo.14564935), CC BY 4.0) and
are md5-pinned in `configs/default.yaml`; `src/efc/traces.py` downloads and verifies
them. The emulated datasets and the scripts that generate them are in this repository
(`src/efc/emulator.py`, `scripts/run_experiments.py --stages data`). All data required
to reproduce the reported results are therefore publicly available.

## License

MIT — see `LICENSE`.
