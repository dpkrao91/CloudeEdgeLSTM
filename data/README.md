# Dataset

`efc_dataset.csv` — a 60-day edge-fog-cloud workload trace at 5-minute
resolution (17,280 rows). One row per scheduling interval; 15 metric columns =
3 tiers × 5 metrics.

| Column | Meaning |
|---|---|
| `timestamp` | interval start (5-min steps from 2024-01-01) |
| `<tier>_free_cpu` | free CPU fraction at the tier (0–1) |
| `<tier>_free_mem` | free memory fraction (0–1) |
| `<tier>_free_bw` | free uplink bandwidth fraction (0–1) |
| `<tier>_latency` | observed task latency at the tier (ms) |
| `<tier>_power` | measured power draw at the tier (W) |

for `<tier>` in `edge`, `fog`, `cloud`.

## Prediction targets (next interval, t+1)

- **availability** (9): `free_cpu, free_mem, free_bw` × {edge, fog, cloud}
- **latency** (3): `latency` × {edge, fog, cloud}
- **energy** (3): `power` × {edge, fog, cloud}

## Provenance

Per the paper, the workload is derived by combining public cluster traces
(Google, Alibaba) with an EdgeCloudSim-emulated three-tier topology (20 edge / 4
fog / 1 cloud). Those upstream traces are not redistributable here. If you do not
have the original CSV, `scripts/generate_dataset.py` produces a
**schema-compatible** synthetic substitute (same columns, daily/weekly
seasonality, bursts, cross-tier coupling) so the full pipeline runs end-to-end:

```bash
python scripts/generate_dataset.py --out data/efc_dataset.csv --days 60 --seed 0
```
