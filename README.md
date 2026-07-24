# Lightweight LSTM-Transformer for Edge-Fog-Cloud Resource Prediction

Reference implementation and experiments for the paper *A Lightweight
LSTM-Transformer Prediction Module for Resource Availability in Edge-Fog-Cloud
Computing* (D. Yadav, S. Sheoran).

A hybrid **LSTM front-end + Transformer back-end** with a shared encoder and
three task heads predicts, for the next scheduling interval, per-tier

- **resource availability** (free CPU / memory / bandwidth at edge, fog, cloud),
- **latency**, and
- **energy**

from a short window of tier metrics. The module is compressed (magnitude
pruning + INT8) for fog-class hardware. Five baselines (CNN, LSTM, Transformer,
GNN, CNN-LSTM) are implemented behind the identical interface for a fair
comparison.

The models are written in **JAX + Equinox** and run on **CPU** (no GPU/CUDA
required), matching the paper's fog-deployment theme.

---

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Quickstart

```bash
# smoke test: builds every model, checks shapes, trains a few steps
PYTHONPATH=src python tests/test_smoke.py

# full paper-scale run (train 6 models + compression + ablation + sensitivity + figures)
python scripts/run_all.py                         # epochs=100, full data

# reduced-scale run (how the shipped results/ were produced on a small machine)
python scripts/run_all.py --epochs 22 --train-cap 3000
```

Individual stages:

```bash
python scripts/train_job.py --model lstm_transformer --epochs 100 --save-extras
python scripts/eval_job.py  --tags cnn lstm transformer gnn cnn_lstm lstm_transformer
python scripts/run_compression.py --tag lstm_transformer
python scripts/make_figures.py
```

## Repository layout

```
src/efc/
  data.py        loading, min-max norm, windowing, chronological split, ADF/Ljung-Box
  models.py      CNN, LSTM, Transformer, GNN, CNN-LSTM, LSTM-Transformer (+ shared heads)
  train.py       multi-task weighted-MSE loss, resumable trainer, evaluation, latency timing
  compress.py    global magnitude pruning + INT8 fake-quantisation
  metrics.py     RMSE / MAE / R^2, per-tier RMSE
scripts/         train_job, eval_job, run_compression, run_ablation, run_sensitivity,
                 make_figures, generate_dataset, run_all
configs/default.yaml   all hyperparameters (Table 4 of the paper)
data/            efc_dataset.csv (+ schema docs)
results/         checkpoints (*.eqx), tables (*.csv/json), figures (*.png)
paper/           original manuscript + a revised copy with reference fixes
tests/           smoke tests
PAPER_REVIEW.md  reference & consistency recheck of the manuscript
```

## Model

`configs/default.yaml` holds the paper's settings: window `L=24` (2 h), 2 LSTM
layers × 64 units, 2 Transformer encoder layers, 4 attention heads, FFN-128,
dropout 0.1, Adam (lr 1e-3, cosine decay), L2 = 0.01, loss weights
`(w_a, w_ℓ, w_e) = (1, 1, 0.5)`. The three heads share one encoder representation
`z_L`, so latency/energy act as auxiliary supervision for availability.

---

## Results

> **Scope of the shipped numbers.** The `results/` artifacts were produced on a
> CPU-only machine at **reduced scale**: 22 epochs and a 3,000-window training
> subset (`--epochs 22 --train-cap 3000`), 7:3 chronological split, evaluated on
> the **full** held-out test set. They are genuine (no hand-tuning) but are not
> the paper's full 100-epoch / full-data protocol. Re-run `scripts/run_all.py`
> without caps to reproduce at paper scale.

### Model comparison (test set)

Availability RMSE/MAE are on normalised [0,1] signals; latency in ms, energy in W.

| Model | Params | Avail R² | Avail RMSE | Latency R² | Latency RMSE (ms) | Energy R² | Energy RMSE (W) |
|---|--:|--:|--:|--:|--:|--:|--:|
| CNN | 28.8k | 0.810 | 0.084 | 0.996 | 3.77 | 0.993 | 32.8 |
| GNN | 18.0k | 0.807 | 0.084 | 0.996 | 3.78 | 0.993 | 33.4 |
| LSTM | 67.0k | 0.876 | 0.068 | 0.996 | 3.45 | 0.996 | 25.5 |
| **LSTM-Transformer** | 133.4k | 0.879 | 0.067 | 0.996 | 3.40 | 0.996 | 24.4 |
| CNN-LSTM | 82.4k | 0.880 | 0.066 | 0.996 | 3.39 | 0.996 | 24.3 |
| Transformer | 80.9k | **0.890** | **0.064** | 0.997 | 3.34 | 0.996 | 23.1 |

![Comparison](results/figures/comparison_bars.png)

**Honest reading.** The deep sequence models form a tight top cluster
(availability R² 0.876–0.890). At this reduced scale the **plain Transformer is
best** and the proposed LSTM-Transformer is competitive but does **not**
dominate — it does not reproduce the paper's claimed 13–29% RMSE margin over the
baselines. Two effects likely contribute: (i) 22 epochs / 3k samples is far
short of the paper's 100-epoch / full-data regime (the larger hybrid was still
improving when training stopped, while the Transformer had plateaued); and (ii)
the provided CSV is smooth and strongly autocorrelated, so latency/energy are
near-deterministic (R² ≈ 0.996) and the LSTM front-end's inductive bias buys
little. See `PAPER_REVIEW.md`.

### What *does* reproduce

Per-tier availability error falls monotonically **edge → fog → cloud** for every
model — the paper's central "signal smoothness drives difficulty" observation:

| Tier | CNN | LSTM | Transformer | GNN | CNN-LSTM | LSTM-Transformer |
|---|--:|--:|--:|--:|--:|--:|
| edge | 0.102 | 0.087 | 0.081 | 0.103 | 0.085 | 0.085 |
| fog | 0.073 | 0.057 | 0.054 | 0.074 | 0.056 | 0.057 |
| cloud | 0.072 | 0.054 | 0.053 | 0.073 | 0.053 | 0.054 |

![Per-tier RMSE](results/figures/per_tier_rmse.png)

The hybrid tracks fog free-CPU well, smoothing the sharpest bursts (the residual
weakness the paper notes at turning points):

![Fit](results/figures/pred_vs_obs_fog_cpu.png)
![Training curve](results/figures/training_curve.png)
![Error histogram](results/figures/error_hist.png)

### Lightweight deployment (LSTM-Transformer)

| Variant | Params | Size (MB) | Avail R² | Inference (ms) |
|---|--:|--:|--:|--:|
| Full FP32 | 133k | 0.51 | 0.887 | 1.3 |
| + Pruning (40%) | 80k | 0.31 | 0.850 | 1.6 |
| + INT8 | 80k | 0.08 | 0.851 | 1.3 |

![Compression](results/figures/compression_tradeoff.png)

Pruning to 40% sparsity plus INT8 shrinks the model ~6× (0.51 → 0.08 MB) for a
~3.6-point availability-R² cost; INT8 on top of pruning is essentially free.
(Inference times are on this CPU sandbox, not a Raspberry Pi; absolute numbers
will differ on fog hardware.)

### Data diagnostics

ADF p-values < 1e-24 (stationary) and Ljung-Box p ≈ 0 (strongly autocorrelated)
for edge/fog/cloud CPU — the series carry exploitable temporal structure rather
than being random walks. See `results/tables/diagnostics.json`.

---

## Reproducing at paper scale

```bash
python scripts/run_all.py                       # epochs=100, no cap
```

This trains all six models to 100 epochs on the full 60-day series, then runs
compression, the ablation (`full / transformer-only / lstm-only / no-L2 /
single-task`), the window/head sensitivity sweep, and rebuilds every figure and
CSV. On CPU expect a couple of hours; a GPU (install a CUDA `jaxlib`) is much
faster.

## Notes

- **Resumable training.** `train_job.py` checkpoints to
  `results/checkpoints/<tag>.state.pkl` and can be re-run to continue — useful in
  time-boxed environments. Set `JAX_CACHE` to a persistent dir to reuse XLA
  compilations across runs.
- **Manuscript recheck.** `PAPER_REVIEW.md` documents the reference/link audit
  and internal-consistency findings; `paper/sn-article-revised.tex` applies the
  approved reference and grammar fixes (original preserved).

## License

MIT — see `LICENSE`.
