# FINDINGS (auto-generated)

All traces loaded from Zenodo with matching md5 (google2019 08d31b15…, azure2019 b14d5002…, alibaba2018 6c2312c0…; see run-4 log).
## Diagnostics: differenced series = ['fog_free_mem']; Ljung-Box rejects white noise for 14/15 series
## Main comparison (test period)
- Availability RMSE: proposed ranks 9/13; best other = LightGBM (lags) (0.02676); proposed 0.02971 -> INCREASE of 11.0% vs best other.
- Availability MAE: proposed ranks 9/13; best other = LightGBM (lags) (0.02021); proposed 0.02279 -> INCREASE of 12.8% vs best other.
- Latency RMSE: proposed ranks 5/13; best other = LSTM (28.03); proposed 28.28 -> INCREASE of 0.9% vs best other.
- Latency MAE: proposed ranks 8/13; best other = LightGBM (lags) (16.91); proposed 17.4 -> INCREASE of 2.9% vs best other.
- Energy RMSE: proposed ranks 5/13; best other = LSTM (0.0339); proposed 0.0342 -> INCREASE of 0.9% vs best other.
- Energy MAE: proposed ranks 7/13; best other = LightGBM (lags) (0.02114); proposed 0.0218 -> INCREASE of 3.1% vs best other.
## Per-tier availability RMSE: proposed vs best other model
- edge: proposed 0.0233 vs LightGBM (lags) 0.0213 -> gain -9.3%
- fog: proposed 0.0260 vs LightGBM (lags) 0.0232 -> gain -12.2%
- cloud: proposed 0.0398 vs LightGBM (lags) 0.0358 -> gain -11.3%
- The proposed model is NOT best at any tier; smallest deficit at **edge**.
## Turning points (top-5% |Δy|, same subset for every model)
- Proposed turning-point RMSE 0.0680; 4 model(s) are better on the SAME subset.
## Cross-tier test (other tiers' inputs zeroed / block-shuffled at inference)
- edge / zero: mean RMSE change +4.3%
- edge / shuffle: mean RMSE change +9.6%
- fog / zero: mean RMSE change +6.3%
- fog / shuffle: mean RMSE change +18.7%
- cloud / zero: mean RMSE change +7.1%
- cloud / shuffle: mean RMSE change +21.0%
## Ablation (validation avail R2, mean over seeds)
- diff_all: 0.8662 (Δ vs full +0.0361)
- diff_none: 0.8326 (Δ vs full +0.0025)
- full: 0.8301 (Δ vs full +0.0000)
- lstm_only: 0.8574 (Δ vs full +0.0273)
- no_demand_features: 0.8398 (Δ vs full +0.0097)
- no_pe: 0.8470 (Δ vs full +0.0169)
- no_weight_decay: 0.8420 (Δ vs full +0.0119)
- reverse_order: 0.8228 (Δ vs full -0.0073)
- single_task: 0.8567 (Δ vs full +0.0266)
- tier_independent: 0.8472 (Δ vs full +0.0171)
- transformer_only: 0.8409 (Δ vs full +0.0108)
- sensitivity window: best on validation = 12
- sensitivity heads: best on validation = 8
## Compression (proposed)
- FP32 0.274 MB -> pruned+INT8 0.089 MB; latency FP32 0.81 ms vs INT8 1.41 ms (INT8 SLOWER on this host)
## Placement
- hetero: local-first 23.61% | proactive persistence 23.67% | proposed 23.57% | oracle 23.67% (violation rate)
- nominal: local-first 20.35% | proactive persistence 20.39% | proposed 20.35% | oracle 20.39% (violation rate)
- overload: local-first 30.03% | proactive persistence 30.30% | proposed 30.03% | oracle 30.29% (violation rate)
## Anchored (residual) variants — test period
- Availability RMSE: anchored hybrid ranks 8/13; best other = LightGBM (lags) (0.02676); hybrid 0.0282 -> INCREASE 5.4%
- Latency RMSE: anchored hybrid ranks 3/13; best other = Transformer (anchored) (28.3); hybrid 28.33 -> INCREASE 0.1%
- Energy RMSE: anchored hybrid ranks 4/13; best other = LightGBM (lags) (0.03432); hybrid 0.0346 -> INCREASE 0.8%
## fast: best avail RMSE = LightGBM (lags)
## alibaba: best util RMSE = ARIMA
