# Feature rules for Task 1 + 2

How we may build and change model inputs, split into two kinds:

- **Strict rules.** Breaking one makes results invalid: future information leaks in, or models
  can't be compared fairly. They are never relaxed. Each one should become an assertion in
  `test_data.py` (a check beats a rule).
- **Soft rules.** Defaults chosen for model quality. They may change, but only through an
  experiment on validation, and every change is reported.

Each rule cites a related project where it is followed, or broken. All sources were opened on
24/11/2026:

| Key | Source | What it is |
|---|---|---|
| **TF** | [TensorFlow tutorial "Time series forecasting"](https://www.tensorflow.org/tutorials/structured_data/time_series) | Official tutorial, Jena weather data, LSTM |
| **KE** | [Keras example "Timeseries forecasting for weather prediction"](https://keras.io/examples/timeseries/timeseries_weather_forecasting/) | Official example, same data |
| **WT** | [Arturus/kaggle-web-traffic](https://github.com/Arturus/kaggle-web-traffic) + [how_it_works.md](https://github.com/Arturus/kaggle-web-traffic/blob/master/how_it_works.md) | **Kaggle 1st place**, Web Traffic forecasting: GRU seq2seq with attention |
| **MLM** | [Brownlee, "Multivariate Time Series Forecasting with LSTMs in Keras"](https://machinelearningmastery.com/multivariate-time-series-forecasting-lstms-keras/) on the [UCI Beijing PM2.5 data](https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data) | The most-copied PM2.5 LSTM tutorial |
| **BAQ** | [chogerlate/baq](https://github.com/chogerlate/bqa) (`src/baq/data/processing.py`) | Bangkok PM2.5 forecasting, Open-Meteo-style data |
| **BIH** | [malayp717/pm2.5](https://github.com/malayp717/pm2.5) (`dataset.py`, `configs/bihar.yaml`) | Code for arXiv 2412.13935, ERA5 + PM2.5, seq2seq-style |

---

## Strict rules

| # | Rule | Evidence from related projects | Our status / enforcement |
|---|---|---|---|
| **S1** | **Split by time, never shuffle across splits.** Train < val < test in time. Shuffling *windows inside train* is fine. | Followed: TF ("being evaluated on the data collected after the model was trained"), KE, BAQ, BIH. TF shuffles windows only after the time split. | Fixed boundaries in `data.py` (D5). Test: max train time < min val time < min test time. |
| **S2** | **Every fitted statistic comes from train only**: mean/std, scalers, encoders, imputation values, anything that is *fit*. | Followed: TF ("should only be computed using the training data"), KE, BAQ scalers. **Broken:** MLM fits `MinMaxScaler` on all rows before splitting (the author admits it in the comments: "ideally you would develop a scaling procedure on the training data"); BIH z-scores with means over the whole array, test included; BAQ fills gaps with medians from all years. | D6. Test: recompute stats on train rows and compare; the stats file is saved once and only loaded afterwards. |
| **S3** | **Inputs end at the origin t.** Every input value must be known at time t: window rows t−L+1 … t only. No feature derived from a target-period value. | **Broken:** BAQ's rolling means include the current row while the target is the *same* row, and its `pm2_5_tier` feature is computed from the target itself. MLM drops current-hour weather so inputs end at t−1 (correct for its setup). | `make_windows` (D7). Test: the proposal's example window (origin 13:00 10/1 → last input 13:00 10/1, labels from 16:00). |
| **S4** | **No future weather or pollutants in the decoder (Task 2).** At decoder step h, the only allowed inputs are: the previous step's PM2.5 (truth with teacher forcing, own prediction at inference), calendar features of the target stamp (known in advance), the attention context, and values that are already in the past (S5). | WT's decoder receives `prev_output`, day-of-week, lagged values and the attention vector, nothing from the future. In the MLM thread, readers point out that forecasting t+2 would need features at t+1. | Proposal 4.1 already says this. Test: decoder tensors contain only calendar features + PM2.5. |
| **S5** | **A lag k may feed horizon h only if k > h** (the lagged value must exist at origin t). Example: "same time yesterday" PM(t+h−8) is allowed for h ≤ 5 because 8 > 5. | WT feeds lags of 3–12 months into a 60-day forecast window, so every lag is in the past. | Assert `lag > max(horizons)` wherever a lag feature is built. |
| **S6** | **Imputation and cleaning only look backwards.** Forward-fill (≤ 2 steps, proposal 3.1), never interpolation between a past and a future value, never fills from other years. | **Broken:** BAQ uses `interpolate(method='linear')` across the whole series before splitting, plus seasonal medians from all years. | Our data has 0 gaps today. Keep the rule in `data.py` for re-downloads; assert no NaN after cleaning. |
| **S7** | **Every cleaning step is followed by an assertion that it worked.** | **Broken in TF:** the `-9999` wind-speed fix uses a chained assignment, and the page's own output still shows `min = -9999.0` after the "fix". | `download_data.py` already reports gaps/NaN; `data.py` asserts ranges after each step. |
| **S8** | **Metrics in original units, after the inverse transform**, and the same inverse for every model and baseline. | WT trains in log1p space but computes its SMAPE loss after `expm1`. | `metrics.py` takes µg/m³; `to_ugm3()` is the only inverse (D4). |
| **S9** | **Test is never used to choose anything**: not early stopping, not features, not hyperparameters, not EDA-driven feature picks. | **Broken:** MLM passes the test set as `validation_data`, so training curves are watched on test. WT used validation only for tuning. | Early stopping on val; feature-relationship EDA was train-only. Test is evaluated once per final config. |
| **S10** | **One feature pipeline for train, val, test and demo.** Encoders and scalers are fit once and only *applied* afterwards. | **Broken:** BAQ calls `fit_transform` on the weather-code encoder again inside `transform()`, so new data gets a different mapping. | `data.py` has a `fit` part (train only) and an `apply` part; the demo loads the saved stats. |
| **S11** | **Fair comparison: within one experiment, every model sees the same inputs, windows and samples**, except the single factor under test. | Not discussed in the sources; this is required by the proposal's comparison tables (E1–E5). | `make_windows` output is shared by baselines and models; window edges drop the same samples for all. |

## Soft rules (defaults; change only through an experiment)

| # | Default | Evidence | Our data says (EDA) | How to change it |
|---|---|---|---|---|
| **F1** | **Target = log1p(PM2.5)**, standardized | WT: log1p "to get more-or-less normal intra-series values distribution". MLM, BAQ and BIH use no log. | Skew 1.58 → −0.20 after log | Ablation: raw target with MAE loss (WT mentions MAE on log1p as an alternative) |
| **F2** | **Wind as a vector (u, v)**; drop raw speed and direction | TF: "Angles do not make good model inputs" → vector. MLM label-encodes direction as integers (its author suggests one-hot later); BIH uses ERA5 u10/v10 directly. | Wind speed is the strongest weather signal (ρ = −0.40); direction matters (SW/W higher) | Use the meteorological "from" convention: u = −s·sin θ, v = −s·cos θ. TF's formula has no sign convention, so don't copy it blindly. |
| **F3** | **Cyclic sin/cos only for periods that exist**: hour of day (strong), day of year, day of week | TF uses day + year sin/cos and checks with an FFT; WT uses day-of-week sin/cos; BAQ feeds raw integer hour/day/month next to sin/cos of hour | Daily swing ≈ 23 µg/m³; weekly only 2.5; seasonal weak | Drop dow/doy if an ablation shows no loss (E3 extension) |
| **F4** | **Keep all 23 proposal features**; remove redundant ones only if an ablation agrees | KE drops features because "Relative Humidity and Specific Humidity are redundant" (but its code drops a different one than the text says) | `pm10` ρ = 0.99 with PM2.5; `dust` is zero in 80 % of steps; temp/dew/pressure \|ρ\| 0.80–0.87 | **Decided 25/11: dropped.** E3 on val: LSTM+Att NSE 0.44 → 0.50, linear 0.46 → 0.50. Default inputs = 21 (`data.FEATURES`) |
| **F5** | **Give the model "same time yesterday" explicitly**: in Task 2, add PM(t+h−8) to the decoder input at step h (allowed by S5) | WT: "My best public score was achieved using only lagged datapoints, without attention." | ACF rises again to 0.55 at lag 8; same-time-yesterday beats persistence at 6 h on test (MAE 19.2 vs 21.5) but not on val (21.6 vs 21.0) | Experiment in E4: Seq2Seq(+Att) with and without the lag input. Report it honestly: it may shrink attention's gain. |
| **F6** | **Global z-score with train stats** | TF / KE: global train mean/std. WT normalizes **each window by its own encoder mean/std**, which is robust to level shifts. | Val/test levels are higher than train (means 53.5 / 48.7 vs 41.6) | Optional experiment: per-window normalization of the PM2.5 channels if models under-predict on val |
| **F7** | **Leave other skewed inputs as they are** | TF notes "Some features do have long tails" and leaves them; WT logs everything | Skews: CO 3.26, precipitation 8.69, dust 11.4 | Try log1p on CO / precipitation only if training is unstable |
| **F8** | **Window = 16 steps (48 h)**, tuned in E2 (8/16/24) | WT: with lag features, a shorter encoder (60–90 days instead of 300–400) worked better. KE uses 5 days, BIH 48 h. | ACF peaks at 8 and 16 | E2 |
| **F9** | **3-hour stamps: take instant variables at the stamp, aggregate flux variables** (precipitation = 3 h sum) | TF / KE decimate 10-min data to hourly (`df[5::6]`, `sampling_rate=6`), taking point values rather than averages | Radiation at the stamp is a 1 h mean | Optional: radiation as a 3 h mean, to match precipitation |
| **F10** | **No hand-made rolling or lag features for the RNNs** (the window already contains them); explicit lags only where F5 applies | BAQ builds lags of 1–24 h and rolling mean/std for tree-style models | – | Only for the linear baseline if it needs help. If built, windows must end at t (S3). |
| **F12** | **Smearing correction on the way back from log space**: multiply exp(prediction) by mean(exp(train residual)), per horizon, for every model trained in log space (linear included) | Duan's smearing estimator; the log1p target (F1, WT) otherwise predicts low after `expm1` | Bias experiment of 24/11 (val, 3 h grid, 6 h ahead; script removed 01/12, in git history): LSTM MAE 16.76 → 15.94, NSE 0.37 → 0.43, R² unchanged; linear MAE 15.75 → 15.66. Per-window level (F6) cut average bias more (−10.9 → −2.7) but lowered R² (0.51 → 0.46) | Built into `data.to_ugm3(…, smear)`; recheck F6 vs F12 on tuned models in E1 |
| **F11** | **No differencing or seasonal adjustment** | MLM lists it as a possible extension; nobody else uses it | No visible trend inside train (EDA fig. 1); the 2025–26 level shift is handled under F6, not by differencing | Not planned |

## Mistakes seen in related projects (what not to copy)

| Mistake | Where | Which rule prevents it |
|---|---|---|
| Scaler fit on all data before the split | MLM, BIH | S2 |
| Rolling feature includes the target row; feature computed from the target | BAQ | S3 |
| Interpolation or seasonal fills using future data | BAQ | S6 |
| Cleaning step silently not applied (`-9999` remains) | TF | S7 |
| Test set used as validation during training | MLM | S9 |
| Encoder refit on new data | BAQ | S10 |
| Wind direction label-encoded as integers | MLM | F2 |
| Docs and code disagree (dropped column, lag offsets, "[0, 1]" scaling) | KE, WT | Write rules as tests, not prose |

## Next step

Turn S1–S11 into assertions in `test_data.py` while writing `data.py` (PLAN items D3–D8).
