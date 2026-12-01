# Part 2 – 2. Task 2: forecasting PM2.5 for the next 5 hours

> Final draft, 01/12/2026. Layout follows `Final Major Assignment Report 2026.docx` (Part 2 → 2. Task 2:
> 2.1 problem, 2.2 architecture, 2.3 results). Every number comes from a file listed under "Sources" at the
> end. ↑ = higher is better, ↓ = lower is better. "± x" is the standard deviation over 3 training seeds
> (0, 1, 2). NSE, R², MAE and RMSE are in µg/m³ space; "pooled" means computed once over all N × 5
> (observation, forecast) pairs.

---

## 2.1. Problem description

**Title.** Forecasting PM2.5 in Hanoi for the next 5 hours with an encoder–decoder (sequence-to-sequence)
network with attention.

**Objectives.**
1. Build an encoder–decoder that forecasts PM2.5 at five consecutive hours t+1, …, t+5 from the last 24 hours.
2. Test whether it beats simple baselines (persistence, same hour yesterday, linear regression) and a network
   that outputs the five values at once, especially at the far steps.
3. Measure what attention contributes, and try improvements on the main model.
4. Define and report R², NSE, MAE and RMSE for a multi-step forecast, both per step and pooled.

**Why the task is worth doing.** Persistence ("PM2.5 stays as it is now") is excellent one hour ahead but decays
fast: on the test period its NSE falls from 0.925 at t+1 to 0.148 at t+5 (Table 4). A useful model has to stay
accurate as the horizon grows.

**Input.** At every hour t (the forecast origin), a 24 × 18 matrix: hours t−23 … t, each with 18 features:
- PM2.5 (as log(1 + x), the same scale as the target), ozone and aerosol optical depth (CAMS);
- 9 weather variables (ERA5): temperature, dew point, relative humidity, cloud cover, precipitation, surface
  pressure, shortwave radiation, and the wind as east/north components u, v;
- 6 calendar features: sin and cos of hour of day, day of week and day of year (Hanoi time).

The decoder also receives the 6 calendar features of each hour it forecasts. These are known in advance; no
future weather is used.

**Output.** Five numbers: PM2.5 (µg/m³) at t+1, …, t+5. Example: at 10:00 the model forecasts 11:00 … 15:00.

**Data.** Open-Meteo: CAMS Global (air quality, a ≈ 45 km grid cell) and ERA5 (weather), hourly, 04/08/2022 07:00
to 31/10/2026 23:00 Hanoi time, 37,200 hours with no missing hour. The series is split by time, never shuffled;
a window belongs to the split of its origin, and all five target hours must lie in the same split.

| Split | Period (Hanoi time) | Windows | Used for |
|---|---|---|---|
| Train | 08/2022 – 12/2024 | 21,021 | weights, normalization, bias correction |
| Validation | 01/2025 – 06/2025 | 4,339 | early stopping and every choice |
| Test | 07/2025 – 12/2025 | 4,411 | main evaluation, report only |
| Extra test | 01/2026 – 10/2026 | 7,291 | a full unseen winter, report only |

**Three data problems found and handled before modelling.**
1. **Gases filled in from future values (removed).** Open-Meteo downloads CAMS CO, NO2, SO2 and dust only every
   3 hours and fills the hours between with a Catmull-Rom (Hermite) curve that uses values up to 5 hours later.
   - Source: open-meteo/open-meteo @ 7e8b503, `CamsDownload.swift:145-146`, `CamsDomain.swift:164-169`,
     `Interpolation.swift:155-164`.
   - In our file, NO2, SO2 and CO equal that curve on 100 % of days from 2024 at 11, 12, 23 and 00 h Hanoi
     (`python tools/check_interpolation.py`).
   - A window containing such an hour sees the future, which is leakage [1], so the four variables are not used.
     Ozone is not interpolated in our file and is kept.
2. **A 60-hour CAMS fault (blanked).** From 19:00 on 13/12 to 06:00 on 16/12/2022 every CAMS variable collapses
   (PM2.5 0.3–2 µg/m³, NO2 = 0, AOD 0.04) while ERA5 stays normal. PM2.5 is below 3 µg/m³ at no other hour.
   The hours are set to missing and every window touching them is dropped (88 training windows).
3. **A product change (cannot be fixed, reported).** At the first run of CAMS cycle 49r1 (12/11/2024, 19:00
   Hanoi) the PM2.5/PM10 ratio jumps from 0.690 to 0.998. About 94 % of training origins lie before it and all
   evaluation origins after it (section 2.3.8).

**Steps.**
1. Download, check and clean the data; build calendar features; log(1 + x) for PM2.5.
2. Normalize with training statistics only; cut sliding windows (24 h in, 5 h out).
3. Screen the input set and the window/size on validation (2.3.1).
4. Compare the encoder–decoder with baselines and variants (E4, 3 seeds); pick the main model on validation.
5. Try improvements on the main model (E5, 3 seeds); pick the final model on validation.
6. Evaluate once on test and 2026: per step and pooled; day-block bootstrap; error, attention and feedback analyses.

---

## 2.2. Architecture and design

### 2.2.1. Final model: Seq2Seq GRU + additive attention, trained with scheduled sampling, 3 runs averaged

Implemented in `models_task2.py`. One network has 191,745 parameters.

| Block | Structure | Parameters |
|---|---|---|
| Encoder | GRU, 128 units, reads 24 hours × 18 features → states h₁ … h₂₄ and final state h₂₄ | 56,832 |
| Attention (Bahdanau) | at decoder step k: e_ki = vᵀ tanh(W hᵢ + U s_{k−1}), α_k = softmax(e_k), context c_k = Σᵢ α_ki hᵢ | W 16,384 · U 16,384 · v 128 |
| Decoder | GRUCell, 128 units, 5 steps, starts from h₂₄. Input at step k: [previous PM2.5; 6 calendar features of hour t+k; c_k] (135 numbers) | 101,760 |
| Output | Dropout 0.2 → Dense(1) on [s_k; c_k] → normalized log PM2.5 at t+k | 257 |

The forecast for step k becomes the "previous PM2.5" of step k+1 (Figure 3 shows an example).

**Training: teacher forcing with scheduled sampling.**
- **Teacher forcing:** in standard training the decoder receives the true previous value; at forecast time it
  must use its own output. Scheduled sampling closes that gap [2].
- **Scheduled sampling:** at each training step the decoder receives its own previous output (gradient stopped)
  with probability p, otherwise the true value. p rises linearly from 0 at epoch 0 to 1 at epoch 20.
- **Early stopping** watches the validation loss computed in forecast mode (always its own output), so it
  stops on the error that matters in use.

**Averaging three runs.** The final forecast is the mean, on the log scale, of three networks trained with
seeds 0, 1 and 2. They stopped after 20, 20 and 24 epochs, so their best weights are from epochs 10, 10 and 14.

**Back to µg/m³.** PM2.5 = S_k · exp(z) − 1, where z is the averaged log forecast and S_k is Duan's smearing
factor for step k, estimated on train [3]. For the final model S_k is 0.998–1.002, so the correction is
negligible.

### 2.2.2. Models compared

| Model | Description | Parameters |
|---|---|---|
| Persistence | PM2.5(t+k) = PM2.5(t) for all 5 steps | 0 |
| Same hour yesterday | PM2.5(t+k) = PM2.5(t+k−24) | 0 |
| Linear regression | 5 least-squares models, one per step, on the flattened 24 × 18 window (also run on all 45 inputs, its best set on validation) | 5 × 433 = 2,165 (45 inputs: 5,405) |
| Vector GRU + attention | GRU encoder + attention, Dense(5) output: all five values at once, no decoder | 91,013 |
| Seq2Seq GRU | as the main model without attention: the decoder only gets the final encoder state | 109,569 |
| **Seq2Seq GRU + attention** | main model of E4 | 191,745 |
| Seq2Seq GRU + att, change since t | PM2.5(t) added to every output: the network learns the change since t | 191,745 |
| Seq2Seq GRU + att, change per step | the previous decoder input added to each output: one hour of change per step | 191,745 |

### 2.2.3. Training settings (shared by every network, `train.py`)

| Item | Value |
|---|---|
| Window, units, layers | 24 h, 128 units, 1 layer (screened on validation, 2.3.1) |
| Loss | MSE on normalized log(1 + PM2.5), averaged over the 5 steps |
| Optimizer | Adam, learning rate 0.001, batch 64, at most 100 epochs |
| Regularization | Dropout 0.2 before the output layer; early stopping after 10 epochs without validation improvement, best weights restored |
| Seeds | 0, 1, 2; mean ± standard deviation reported |
| Environment | Python 3.14.7, TensorFlow 2.22.0-rc0, Keras 3.16.0.dev2026092504, CPU |

### 2.2.4. Metrics for a five-step forecast

Each window gives 5 forecasts, so every metric is reported in two ways:
- **per step:** over all windows at one step k, which shows how accuracy decays with the horizon;
- **pooled:** once over all N × 5 pairs, which gives one number for choosing models. Pooled MAE equals the mean
  of the per-step MAEs, and pooled RMSE is the root of the mean per-step MSE. Pooled NSE and R² are not the mean
  of the per-step values, because their denominator is the variance over all five steps together.

**Definitions.**
- **R²** is the squared Pearson correlation (course slides, chapter 2.1): whether the forecast moves with the
  observations.
- **NSE** = 1 − Σ(o − p)² / Σ(o − ō)² [4]; this is what scikit-learn calls `r2_score`. NSE also penalizes level
  and scale errors that R² ignores [5].

Models are chosen by pooled validation NSE. On a fixed set of windows this ranks models exactly as pooled RMSE
does, because the denominator is the same for all of them.

### 2.2.5. Why these choices

| Choice | Usual practice (source) | Why it fits here |
|---|---|---|
| Encoder–decoder | Seq2seq for sequence outputs [6, 7]; used for multi-hour air-quality forecasting with attention in Beijing [8], and with an LSTM encoder–decoder on Hanoi and Taiwan data [9] | Required by the assignment, and the output is a sequence in which each hour depends on the previous one |
| Compare with direct and vector models | The three strategies for multi-step forecasts are recursive, direct (one model per step) and multiple-output [10, 11] | Linear regression is direct, the vector model is multiple-output, Seq2Seq feeds its forecasts back, so E4 covers all three |
| GRU | GRU performs comparably to LSTM with fewer parameters [7, 12] | In the one-step screening model, GRU + attention also scored above LSTM + attention on validation (0.920 vs 0.916) |
| Additive attention | Removes the fixed-vector bottleneck between encoder and decoder [13] | Required by the assignment; with only 24 input steps the bottleneck is small, so a modest effect was expected |
| Calendar features in the decoder | Separate "known future inputs" from inputs observed only in the past [14] | The calendar is the only future input truly known at forecast time; future ERA5 would be leakage |
| log(1 + x), Duan smearing | Pollutant concentrations are close to log-normal [15]; a back-transformed log forecast is a median and needs a bias correction to be a mean [16 §5.6, 3] | On train, PM2.5 skewness falls from 1.50 to −0.01 after log(1 + x) |
| Train-only normalization; chronological split | Statistics learned from future data are leakage [1]; forecasts are evaluated on data after the training period [16 §5.8] | Checked by `test_data.py` |
| MSE loss | The training loss should match the scoring rule [17]; MSE is minimized by the mean | RMSE and NSE are squared-error metrics |
| Adam 0.001, dropout only before the output, early stopping | Adam's default rate [18]; dropout [19] on recurrent connections needs a special variant [20]; early stopping on validation [21] | Dropout only on the output layer avoids the recurrent-dropout issue |
| 3 seeds, mean ± sd | One seed can decide a comparison between recurrent networks [22] | Gaps smaller than the seed spread are reported as "not separated" |
| Day-block bootstrap | Dependent observations need a block bootstrap [23] | Windows overlap; one hour appears in up to 5 windows |
| Choices fixed on validation | Selecting on the test set biases the reported score [24] | The test periods were used only for this report |
| Attention read with care | Attention weights are not automatically explanations [25]; test against uniform weights [26] | Done in 2.3.6 |
| Scheduled sampling | Feeding the model its own outputs during training reduces the train/forecast mismatch [2], which makes errors accumulate [8, 27] | Our main model's early errors were amplified in later steps (2.3.7) |

---

## 2.3. Results

### 2.3.1. Screening the inputs and the window (validation)

The inputs, window length and size were screened before the main comparison. The screening model was a GRU +
attention network with one output (PM2.5 at t+2), 3 seeds, scored by validation NSE.

**Input sets.** None includes the removed gases.

| Set | Contents | Val NSE ↑ |
|---|---|---|
| 14 | PM2.5, PM10, temperature, humidity, pressure, wind speed 10 m and 100 m, precipitation, calendar | 0.911 ± 0.005 |
| **18** | PM2.5, ozone, AOD, 9 weather variables with wind u/v, calendar | **0.920 ± 0.002** |
| 45 | every complete variable | 0.898 ± 0.007 |

The 18 set won by more than the seed spread. More inputs did not help; the 45 set did worst.

Removing the gases did not cost accuracy. In a run on 30/11, before the fault was blanked, the encoder–decoder's
validation NSE was 0.841 with the gases and 0.840 without for the 14-input set, and 0.808 with versus 0.843
without for the 45-input set.

**Window and units** (18 inputs, 1 layer):

| Window | Units | Val NSE ↑ |
|---|---|---|
| 24 h | 64 | 0.9195 ± 0.0021 |
| **24 h** | **128** | **0.9198 ± 0.0008** |
| 48 h | 64 | 0.9165 (1 seed) |
| 48 h | 128 | 0.9129 (1 seed) |

24 hours beat 48. 64 and 128 units tie (a difference of 0.0003); the rule picked 128.

### 2.3.2. Model comparison (E4, 18 inputs, 3 seeds, pooled over 5 steps)

| Model | Val NSE ↑ | Test R² ↑ | Test NSE ↑ | Test MAE ↓ | Test RMSE ↓ | 2026 NSE ↑ | 2026 RMSE ↓ |
|---|---|---|---|---|---|---|---|
| Persistence | 0.650 | 0.603 | 0.553 | 13.58 | 21.49 | 0.541 | 20.35 |
| Same hour yesterday | 0.045 | 0.286 | 0.069 | 21.16 | 30.99 | 0.214 | 26.62 |
| Linear regression (18) | 0.807 | 0.784 | 0.775 | 9.52 | 15.23 | 0.759 | 14.76 |
| Linear regression (45, its best set) | 0.826 | 0.808 | 0.794 | 9.17 | 14.59 | 0.770 | 14.41 |
| Vector GRU + attention | **0.835 ± 0.002** | 0.800 ± 0.003 | 0.788 ± 0.005 | 9.34 | 14.80 | 0.781 ± 0.006 | 14.06 |
| Seq2Seq GRU | 0.831 ± 0.006 | 0.797 ± 0.002 | 0.785 ± 0.005 | 9.25 | 14.89 | 0.770 ± 0.001 | 14.40 |
| **Seq2Seq GRU + attention** | 0.832 ± 0.006 | **0.813 ± 0.005** | **0.806 ± 0.007** | **8.88** | **14.16** | **0.787 ± 0.003** | **13.85** |
| Seq2Seq GRU + att, change since t | 0.793 ± 0.003 | 0.774 | 0.764 ± 0.007 | 9.55 | 15.60 | 0.741 ± 0.012 | 15.29 |
| Seq2Seq GRU + att, change per step | 0.820 ± 0.008 | 0.803 | 0.797 ± 0.006 | 9.19 | 14.49 | 0.773 ± 0.005 | 14.31 |

The main model is the encoder–decoder variant with the best validation NSE: **Seq2Seq GRU + attention**.
- The vector model scores slightly higher on validation (0.835 vs 0.832). The assignment asks for an
  encoder–decoder, so the choice was made among those. The vector model is worse on both test periods.
- Both "learn the change" variants are worse everywhere (see 2.3.9, point 5).

### 2.3.3. Improvements on the main model (E5, 3 seeds)

| Variant | Val NSE ↑ | Test NSE ↑ | Test RMSE ↓ | 2026 NSE ↑ | 2026 RMSE ↓ |
|---|---|---|---|---|---|
| Base (main model of E4) | 0.832 ± 0.006 | 0.806 ± 0.007 | 14.16 | 0.787 ± 0.003 | 13.85 |
| + scheduled sampling | 0.840 ± 0.004 | 0.803 ± 0.010 | 14.26 | 0.788 ± 0.005 | 13.84 |
| + more weight on high-PM windows (√ of mean target PM2.5) | 0.828 ± 0.009 | 0.800 ± 0.001 | 14.37 | 0.784 ± 0.007 | 13.96 |
| Base, average of 3 runs | 0.838 | **0.811** | **13.97** | 0.794 | 13.61 |
| **Scheduled sampling, average of 3 runs (final)** | **0.846** | 0.808 | 14.06 | **0.795** | **13.61** |

The rule, fixed before the runs, was:
1. keep a change if it beats the base on validation;
2. combine the changes that survive;
3. pick the final model by validation NSE, among single runs and 3-run averages.

Scheduled sampling survived and peak weighting did not, so no combination was run. The final model is
**scheduled sampling with 3 runs averaged** (validation 0.846).

On the held-out periods the picture is more modest:
- **Averaging the runs** improves every split: +0.006 validation, +0.005 test and +0.007 on 2026, versus the
  3-seed mean of single runs.
- **Scheduled sampling** improves validation (+0.008) but not the held-out periods. Against the averaged base
  model its gain is −0.002 [−0.007, 0.002] on test and 0.000 [−0.005, 0.005] on 2026 (day-block bootstrap, 95 %).
  It is kept because the rule was fixed in advance, not because the test data favour it.
- **Section 2.3.7** shows what scheduled sampling does change: how errors propagate.

**Final model:** pooled NSE 0.846 (validation), **0.808** (test, RMSE 14.06, MAE 8.81, R² 0.823) and **0.795**
(2026, RMSE 13.61, MAE 8.35, R² 0.802).

### 2.3.4. Accuracy by forecast step

**Table 4. NSE ↑ and RMSE ↓ (µg/m³) by step.** "Linear" is linear regression on all 45 inputs, its best set on
validation.

| Split | Step | Persistence NSE | Linear NSE | Final NSE | Persistence RMSE | Linear RMSE | Final RMSE |
|---|---|---|---|---|---|---|---|
| Test | t+1 | 0.925 | 0.961 | **0.965** | 8.81 | 6.34 | **6.02** |
| | t+2 | 0.765 | 0.884 | **0.899** | 15.56 | 10.92 | **10.22** |
| | t+3 | 0.568 | 0.795 | **0.817** | 21.11 | 14.55 | **13.76** |
| | t+4 | 0.358 | 0.705 | **0.726** | 25.75 | 17.44 | **16.82** |
| | t+5 | 0.148 | 0.623 | **0.636** | 29.65 | 19.73 | **19.39** |
| 2026 | t+1 | 0.920 | 0.956 | **0.959** | 8.49 | 6.33 | **6.06** |
| | t+2 | 0.755 | 0.870 | **0.886** | 14.88 | 10.84 | **10.16** |
| | t+3 | 0.551 | 0.767 | **0.796** | 20.12 | 14.50 | **13.56** |
| | t+4 | 0.341 | 0.669 | **0.707** | 24.39 | 17.27 | **16.26** |
| | t+5 | 0.138 | 0.587 | **0.625** | 27.88 | 19.31 | **18.39** |

![NSE and RMSE by step, test](../figures/task2/01_metric_by_step.png)

**Figure 1.** NSE and RMSE by forecast step on the test period.

All models lose accuracy with the horizon. Persistence collapses (NSE 0.15 at t+5), while the final model still
reaches 0.64 (test) and 0.63 (2026) at t+5.

### 2.3.5. Is the gain real? (day-block bootstrap)

Forecasts from overlapping windows are not independent, so 95 % intervals come from resampling whole Hanoi days
with replacement (2,000 draws, the 5 steps of each origin kept together). Blocks of 14 days are a stricter check.

**Final model minus linear regression (45 inputs).**

| | Test 07–12/2025 | Extra test 01–10/2026 |
|---|---|---|
| ΔNSE pooled, 1-day blocks | **+0.015 [0.001, 0.028]** | **+0.025 [0.015, 0.036]** |
| ΔNSE pooled, 14-day blocks | +0.015 [−0.002, 0.031] | **+0.025 [0.012, 0.040]** |
| ΔRMSE pooled (µg/m³), 1-day blocks | −0.53 [−1.00, −0.05] | −0.80 [−1.13, −0.50] |
| ΔNSE t+1 … t+5, 1-day blocks | +0.004, +0.014, +0.022, +0.021, +0.013; t+5 interval includes 0 | +0.004, +0.016, +0.029, +0.037, +0.039; all exclude 0 |

Against the same linear model on the 18 inputs the gain is larger: +0.033 (test) and +0.036 (2026), both
significant with 1- and 14-day blocks. Against persistence it is +0.256 and +0.254.

**Reading.**
- The final model beats a strong, well-tuned linear baseline on both held-out periods. The gain is clear on 2026
  under both block sizes; on test it is significant with day blocks and borderline with 14-day blocks.
- **The advantage grows with the horizon:** close to zero at t+1 (+0.004), largest at t+3 to t+5. That is where
  persistence fails and a sequence model should help.

### 2.3.6. Does attention help, and what does it look at?

- **Attention versus no attention** (3-seed means, E4): validation +0.001, test +0.021, 2026 +0.017. On validation
  the two are not separated; on both held-out periods attention is better by about 0.02.
- **The weights are almost uniform.** The entropy of the weights is 0.97–0.98 of the uniform maximum at every
  step. The profile (Figure 2) is:
  - highest on the oldest hour of the window, 23 hours back (0.062 at t+1, rising to 0.074 at t+5, against 0.042
    for uniform weights);
  - lowest around 10–13 hours back;
  - about uniform on the current hour (0.041–0.043).

  The oldest-hour peak is most likely a window-edge effect. In a check on the 30/11 model, a 30-hour window
  moved the peak to the new oldest hour; this was not repeated for the final model.
- **Ablation** (final model, decoder re-run with the weights replaced):

  | Attention weights | Test NSE | 2026 NSE |
  |---|---|---|
  | learned | 0.808 | 0.795 |
  | uniform 1/24 | 0.807 | 0.797 |
  | all on the current hour | 0.703 | 0.685 |

  Replacing the learned weights by uniform ones changes almost nothing; removing the past 23 hours costs about
  0.10.

![Average attention weights on test](../figures/task2/02_attention.png)

**Figure 2.** Average attention weight on each past hour, by forecast step (test).

**Reading.** What helps is giving the decoder, at every step, a summary of the whole past day (all encoder
states), not the fine choice of which hour to weight. The learned weights should not be read as "the model
focuses on hour X" [25, 26]. When PM2.5(t) > 75 µg/m³ the weights shift slightly towards the oldest hour
(0.067–0.091 instead of 0.060–0.070) and away from the last 3 hours (0.10–0.11 instead of 0.13), but the effect
is small.

### 2.3.7. What scheduled sampling changes: error propagation

A step-1 forecast error is fed back into step 2. We measured how much a later forecast moves when the value fed
back at step 1 is shifted (test, seed 0, average change in the log forecast per unit shift):

| Model | t+2 | t+3 | t+4 | t+5 |
|---|---|---|---|---|
| Without scheduled sampling | 1.48–1.52 | 1.65–1.71 | 1.65–1.70 | 1.55–1.60 |
| With scheduled sampling | 1.08–1.12 | 1.09–1.15 | 1.03–1.09 | 0.95–1.00 |

The ranges cover shifts of +0.1, +0.5 and −0.5.

- **Without scheduled sampling**, an error at step 1 is amplified 1.5–1.7 times in later steps. With it, the
  amplification falls to about 1.0: errors are passed on but no longer grow.
- **What the decoder relies on (test, seed 0):**
  - *No feedback* (always feeding PM2.5(t)): NSE falls from 0.812 to 0.625 without scheduled sampling, but only
    from 0.806 to 0.657 with it, so the decoder leans less on its own feedback.
  - *True previous values* (possible only in analysis): NSE would be 0.965 vs 0.961.
- **Net effect:** the mechanism works as intended, yet the pooled accuracy did not change on the held-out
  periods. The model trades a little accuracy at t+1 (−0.001, significant) for slightly more stable far steps
  (t+4 and t+5 on 2026: +0.002, not significant).

### 2.3.8. Error analysis (final model)

- **Two hours carry a large share of the 1-hour error.** Target hours 07:00 and 19:00 Hanoi are when the archive
  switches between CAMS forecast runs (00 and 12 UTC). They are 8.3 % of t+1 cases but 37.6 % (test) and 44.0 %
  (2026) of the t+1 squared error. The linear model shows the same (36.0 % and 39.8 %), so this is a property of
  the data, not of the network.
- **Peaks are under-forecast.**
  - When the observed PM2.5 is above 75 µg/m³ (19 % of test pairs), the forecast is on average 16.4 µg/m³ too
    low on test and 16.1 µg/m³ too low on 2026. Linear regression: 17.1 and 17.6.
  - The slope of forecast on observation falls from 0.94 at t+1 to 0.59 at t+5. An MSE-trained forecast shrinks
    towards the mean as uncertainty grows.
  - Weighting high-PM windows (E5) did not fix this on validation.
- **Fast rises are missed.**
  - At t+5, rises of more than 30 µg/m³ in 5 hours are 12.6 % of test windows but 55 % of the t+5 squared error.
  - The model captures 33 % of their size, against 77 % for falls of the same size (2026: 32 % and 70 %).
  - Rises are driven by emissions and stagnant weather that the past 24 hours do not announce.
- **Bias.** The forecast is low on average by 3.2 µg/m³ (test) and 2.2 µg/m³ (2026).

![Forecast example around a test-period peak](../figures/task2/03_forecast_example.png)

**Figure 3.** Five-hour forecasts around the highest PM2.5 peak of the test period.

### 2.3.9. Data limitations

1. **Hindcast, not a live forecast.**
   - Inputs use ERA5 for the same hours; ERA5's first release arrives about 5 days late.
   - The archived CAMS series may contain runs issued after the forecast origin.
   - The target is CAMS model output for a ≈ 45 km cell, not station measurements. The results measure agreement
     with the archived CAMS series.
2. **CAMS product change on 12/11/2024.** The PM2.5/PM10 ratio jumps from 0.690 to 0.998 at the first run of
   CAMS cycle 49r1, which revised the aerosol diagnostics
   ([ECMWF notice](https://forum.ecmwf.int/t/cams-model-cy49r1-successfully-upgraded-on-12-november-2024/7622)).
   Training is mostly before it and evaluation entirely after it. 28-day mean PM2.5 does not jump at the break
   (42.9 → 41.3); PM10 does.
3. **The 60-hour fault and the interpolated gases** were handled (2.1).
   - Blanking the fault changes linear-regression test RMSE by −0.16 to +0.05 µg/m³ across input sets, so it
     mattered little to the scores, but the data were wrong.
4. **Design screening used a one-step proxy model.** The input set and window/size were chosen with a t+2 model,
   not with the five-step model itself.
5. **One time split and 3 seeds.**
   - No rolling-origin evaluation [16 §5.10].
   - Gaps smaller than the seed spread are reported as not separated.

### 2.3.10. Discussion

1. **The encoder–decoder with attention is the best forecaster here, and its advantage grows with the horizon.**
   Final pooled NSE is 0.808 (test) and 0.795 (2026), against 0.794 and 0.770 for the best linear regression and
   0.553 and 0.541 for persistence. The gain over linear regression is about 0.004 at t+1 and 0.013–0.039 at
   t+3–t+5.
2. **Skill against persistence is stable across periods.**
   - Skill = 1 − MSE(model) / MSE(persistence) [28]: 0.559 (validation), 0.572 (test), 0.553 (2026).
   - The NSE drop from validation to test is therefore mostly because the test period changes faster
     (persistence NSE 0.650 → 0.553), not overfitting. Some optimism from choosing on validation cannot be
     excluded [24].
3. **Attention helps on held-out data by giving the decoder the whole past day at every step.** The learned
   weights are close to uniform, and uniform weights do as well.
4. **Scheduled sampling fixes error amplification but not accuracy.** It removes the 1.5–1.7× growth of early
   errors, and validation improves, but the held-out scores do not change. Averaging three runs gives a small,
   consistent gain.
5. **"Learning the change" failed for five steps.**
   - Adding PM2.5(t) to every output is worse than the plain decoder everywhere (test 0.764).
   - Adding the previous step's value is close but still worse (0.797).
   - With feedback, a residual connection makes each step depend even more on an error-prone previous value.
     This is a plausible explanation, not a proven one.
6. **The vector model is a strong alternative** (best validation NSE, 0.835), but it generalizes worse: on test
   its R² is 0.800 while its NSE is only 0.788, a level/scale error.
7. **Next steps:**
   - test against station data;
   - add weather forecasts as known future inputs, available in a live setting;
   - a loss or target that is better at rapid rises, which drive most of the far-step error.

**Summary.** A Seq2Seq GRU with additive attention, trained with scheduled sampling and averaged over three runs,
forecasts Hanoi PM2.5 for the next 5 hours with pooled NSE 0.808 on 07–12/2025 and 0.795 on an unseen 2026,
significantly better than a well-tuned linear regression and far better than persistence. The advantage is
largest at 3–5 hours. Limits: peaks and fast rises are under-forecast, and the evaluation is a hindcast against
CAMS model data.

---

## References

Every entry was checked against Crossref, OpenAlex, Semantic Scholar or the original page on 30/11/2026.
Statements attributed to a source come from its abstract, except [16] (the sections read) and [18] (read in the
paper).

1. Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection,
   and avoidance. *ACM TKDD*, 6(4), 1–21. https://doi.org/10.1145/2382577.2382579
2. Bengio, S., Vinyals, O., Jaitly, N., & Shazeer, N. (2015). Scheduled sampling for sequence prediction with
   recurrent neural networks. *NeurIPS*. https://doi.org/10.48550/arXiv.1506.03099
3. Duan, N. (1983). Smearing estimate: A nonparametric retransformation method. *JASA*, 78(383), 605–610.
   https://doi.org/10.1080/01621459.1983.10478017
4. Nash, J. E., & Sutcliffe, J. V. (1970). River flow forecasting through conceptual models part I – A discussion
   of principles. *J. Hydrology*, 10(3), 282–290. https://doi.org/10.1016/0022-1694(70)90255-6
5. Legates, D. R., & McCabe, G. J. (1999). Evaluating the use of "goodness-of-fit" measures in hydrologic and
   hydroclimatic model validation. *Water Resources Research*, 35(1), 233–241. https://doi.org/10.1029/1998WR900018
6. Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to sequence learning with neural networks.
   *NeurIPS*. https://doi.org/10.48550/arXiv.1409.3215
7. Cho, K., et al. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine
   translation. *EMNLP*, 1724–1734. https://doi.org/10.3115/v1/D14-1179
8. Liu, B., Yan, S., Li, J., Qu, G., et al. (2019). A sequence-to-sequence air quality predictor based on the
   n-step recurrent prediction. *IEEE Access*. https://doi.org/10.1109/ACCESS.2019.2908081
9. Nguyen, M. H., Nguyen, P. L., Nguyen, K. T., Le, V. A., et al. (2021). PM2.5 prediction using genetic
   algorithm-based feature selection and encoder-decoder model. *IEEE Access*.
   https://doi.org/10.1109/ACCESS.2021.3072280
10. Ben Taieb, S., Bontempi, G., Atiya, A. F., & Sorjamaa, A. (2012). A review and comparison of strategies for
   multi-step ahead time series forecasting based on the NN5 forecasting competition. *Expert Systems with
   Applications*, 39(8), 7067–7083. https://doi.org/10.1016/j.eswa.2012.01.039
11. Ben Taieb, S., Sorjamaa, A., & Bontempi, G. (2010). Multiple-output modeling for multi-step-ahead time series
    forecasting. *Neurocomputing*, 73(10–12), 1950–1957. https://doi.org/10.1016/j.neucom.2009.11.030
12. Chung, J., Gülçehre, Ç., Cho, K., & Bengio, Y. (2014). Empirical evaluation of gated recurrent neural networks
    on sequence modeling. arXiv:1412.3555. https://doi.org/10.48550/arXiv.1412.3555
13. Bahdanau, D., Cho, K., & Bengio, Y. (2014). Neural machine translation by jointly learning to align and
    translate. arXiv:1409.0473. https://doi.org/10.48550/arXiv.1409.0473
14. Lim, B., Arık, S. Ö., Loeff, N., & Pfister, T. (2021). Temporal Fusion Transformers for interpretable
   multi-horizon time series forecasting. *Int. J. Forecasting*, 37(4), 1748–1764.
   https://doi.org/10.1016/j.ijforecast.2021.03.012
15. Ott, W. R. (1990). A physical explanation of the lognormality of pollutant concentrations. *J. Air & Waste
   Management Association*, 40(10), 1378–1383. https://doi.org/10.1080/10473289.1990.10466789
16. Hyndman, R. J., & Athanasopoulos, G. *Forecasting: Principles and Practice* (3rd ed., online). OTexts.
   https://otexts.com/fpp3/ (accessed 30/11/2026). Ch. 5: §5.6, §5.8, §5.10.
17. Gneiting, T. (2011). Making and evaluating point forecasts. *JASA*, 106(494), 746–762.
    https://doi.org/10.1198/jasa.2011.r10138
18. Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.
    https://doi.org/10.48550/arXiv.1412.6980
19. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way
    to prevent neural networks from overfitting. *JMLR*, 15, 1929–1958.
20. Gal, Y., & Ghahramani, Z. (2016). A theoretically grounded application of dropout in recurrent neural
    networks. *NeurIPS*. https://doi.org/10.48550/arXiv.1512.05287
21. Prechelt, L. (1998). Early stopping – but when? In *Neural Networks: Tricks of the Trade* (LNCS 1524,
    pp. 55–69). Springer. https://doi.org/10.1007/3-540-49430-8_3
22. Reimers, N., & Gurevych, I. (2017). Reporting score distributions makes a difference: Performance study of
    LSTM-networks for sequence tagging. *EMNLP*, 338–348. https://doi.org/10.18653/v1/D17-1035
23. Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of
    Statistics*, 17(3), 1217–1241. https://doi.org/10.1214/aos/1176347265
24. Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in
   performance evaluation. *JMLR*, 11, 2079–2107.
25. Jain, S., & Wallace, B. C. (2019). Attention is not explanation. *NAACL-HLT*, 3543–3556.
    https://doi.org/10.18653/v1/N19-1357
26. Wiegreffe, S., & Pinter, Y. (2019). Attention is not not explanation. *EMNLP-IJCNLP*, 11–20.
    https://doi.org/10.18653/v1/D19-1002

27. Ranzato, M., Chopra, S., Auli, M., & Zaremba, W. (2016). Sequence level training with recurrent neural
    networks. *ICLR*. https://doi.org/10.48550/arXiv.1511.06732
28. Murphy, A. H. (1988). Skill scores based on the mean square error and their relationships to the correlation
    coefficient. *Monthly Weather Review*, 116(12), 2417–2424.
    https://doi.org/10.1175/1520-0493(1988)116<2417:SSBOTM>2.0.CO;2

---

## Sources

| Content | File / command |
|---|---|
| Data | `data/hanoi_1h.csv` (`python download_data.py`, downloaded 29/11/2026), cleaning in `data.py` (`INTERPOLATED`, `CAMS_FAULT`) |
| Screening (2.3.1) | `results/task1_1h_e3.csv`, `results/task1_1h_e2.csv` (`python exp_task1.py --grid 1h jobs e3 / e2 / e2c`, `run`, `collect`) |
| E4, E5 | `results/task2_e4.csv`, `results/task2_e5.csv` (`python exp_task2.py jobs e4 / e5`, `run`, `collect`) |
| Final model | `results/task2/final_seed{0,1,2}.weights.h5`, `results/task2/final_test.npz` (`python exp_task2.py run main`) |
| Bootstrap, errors, attention, feedback | scratch `agents/final/analysis.py` → `a1_scores.csv`, `a2_bootstrap.csv`, `a3_errors.csv`, `a4_attention_feedback.csv` |
| Interpolation check | `python tools/check_interpolation.py` |
| Tests | `python test_data.py` (12 checks incl. the CAMS fault), `python test_metrics.py`, `python models_task2.py` |
