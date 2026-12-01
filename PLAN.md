# Work plan: Task 1 + Task 2 (PM2.5 Hanoi)

Scope (updated 01/12/2026): **hourly** steps for both tasks, one dataset and one rule set (the requirements:
Task 2 uses Task 1's dataset). Task 1 = PM2.5 2 h ahead, rebuilt by Lam on the hourly pipeline (the mate
agreed); it picks the input set, window and units on validation, and Task 2 (PM2.5 1–5 h ahead) inherits
them. The mate's hourly model and our 3 h Task 1 (t+2 = 6 h, sections T1) are superseded; the 3 h work
stays as a short appendix.
Original 3 h scope: `Proposal_PM2.5_Ha_Noi_va_chuoi_so_viet_tay.pdf`, sections 2.1, 3, 4, 6, 7.
Task 3 is done by the other pair.

People:
- **Lam**: data, baselines, Task 1 (hourly, from 01/12; 3 h version done), Task 2 (from 29/11) and demo
  tab 1 (items D, B, T1, T2, G)
- **mate**: Task 1 hourly (own repo, superseded 01/12 by Lam's rebuild; agreed)
- Both: admin, final runs, report, slides (items A, R)

Weeks count from the teacher's approval of the proposal (7 weeks in total, section 7).
Status: ✅ done · ⬜ todo · ❓ waiting on someone else.

---

## A. Admin and setup

| ID | Task | Owner | Week | Done when | Status |
|---|---|---|---|---|---|
| A1 | Send 8.2 questions 1–3 to the teacher: own Open-Meteo data OK? 3 h step OK? Task 2 = t+1..t+5 or t..t+4? | Lam | 1 | Answers written into the decision log below | ⬜ |
| A2 | Ask the teacher: does each pair keep the full scope of its tasks (all of E1–E5)? | Lam | 1 | Answer logged | ⬜ |
| A3 | `git init`, GitHub repo shared with the whole group of 4, `.gitignore` (keep `data/hanoi_3h.csv` and `meta.json`, ignore `data/raw/`) | Lam | 1 | Partner can clone and run `python download_data.py` | ✅ repo created; Lam adds collaborators |
| A4 | `requirements.txt` pinned to the versions on Colab (local TF is a pre-release, 2.22.0-rc0, don't pin that) | Lam | 1 | `pip install -r requirements.txt` works in a fresh Colab | ⬜ unpinned file written; pin after a Colab run |
| A5 | Agree with the Task 3 pair: we own `metrics.py`; one shared Gradio `app.py`; one shared report template | Lam | 1 | Agreed in the group chat | ⬜ |
| A6 | Correct the proposal: (0) section 2.1's reason for 3 h steps (interpolated hours would leak) is not supported, see D2; (0b) the 3.3 Keras sketch (`AdditiveAttention()([query, H])`) learns only v, not W and U, so it doesn't match the 3.3 formula; `models_task1.py` adds W and U as Dense projections; (a) 3.2 says persistence is the hardest baseline, but at 6 h linear regression beats both naive baselines, and "same time yesterday" beats persistence on test (not on val); (b) CAMS and ERA5 use different grid cells; (c) section 7 split | Lam | 1 | Revised text ready for the report | ⬜ |

## D. Data (P1)

| ID | Task | Depends | Done when | Status |
|---|---|---|---|---|
| D1 | `download_data.py`: CAMS + ERA5 → `data/hanoi_3h.csv`, `data/meta.json` | – | 12,400 rows, 0 missing stamps, 0 NaN | ✅ |
| D2 | Find which UTC hours are original CAMS records. **Conclusion:** all hours look genuine: Open-Meteo's source code treats `cams_global` as hourly (`dtSeconds = 3600` in `Sources/App/Cams/CamsDomain.swift`; the downloader fetches every forecast hour 0–120 from ECMWF's `CAMS_GLOBAL` feed), and only 4–6 % of off-stamp hours match a linear fill in every year 2022–2026. The proposal's leakage argument for 3 h steps (2.1) is wrong; keeping 3 h is still valid. Decision for Lam: keep 3 h (default) or move to 1 h | D1 | Written conclusion with evidence | ✅ |
| D3 | `data.py` features: sin/cos of hour, day of week, day of year (6); wind speed + direction → u, v (drop speed and direction); 8 pollution + 9 weather + 6 time = **23 features** | D1 | `features(df).shape[1] == 23` | ✅ |
| D4 | Target transform `log1p(pm2_5)` and its inverse | D3 | Round trip gives back µg/m³ | ✅ |
| D5 | Time split: train ≤ 12/2024, val 01–09/2025, test 10/2025–10/2026. A window belongs to the split of its origin t; drop windows whose targets cross into the next split | D3 | Sizes ≈ 7,048 / 2,184 / 3,168 steps | ✅ |
| D6 | Normalization: mean/std from train rows only, applied to val and test; saved so the demo can reuse it | D5 | Stats computed from train only (asserted in code) | ✅ |
| D7 | `make_windows(df, lookback=16, horizons=range(1, 6))` → `X (N, L, 23)`, `y (N, H)`, `pm_now (N,)`, `time_future (N, H, 6)`, `t_origin (N,)`. `horizons` is the one-line t+1 vs t switch (A1) | D4–D6 | Test passes using the proposal's example (below) | ✅ |
| D8 | `test_data.py`: origin 13:00 10/1 → inputs 16:00 8/1 .. 13:00 10/1 (16 steps); Task 1 label 19:00 10/1; Task 2 labels 16:00, 19:00, 22:00 10/1, 01:00, 04:00 11/1; no future weather in X | D7 | `python test_data.py` passes | ✅ |
| D9 | `eda.ipynb` (11 figures in `figures/eda/`, findings in section 7) + `DATA_DICTIONARY.md` (Open-Meteo definitions, units, derived features, glossary, licence) | D1 | Runs top to bottom, 0 errors | ✅ |

## B. Baselines (P1, both tasks)

| ID | Task | Depends | Done when | Status |
|---|---|---|---|---|
| B1 | `baselines.py` persistence: ŷ(t+h) = PM2.5(t) | D7 | Matches the numbers in the decision log | ✅ |
| B2 | Same time yesterday: ŷ(t+h) = PM2.5(t+h−8), all in the past since h ≤ 5 | D7 | Task 1 and Task 2 versions | ✅ |
| B3 | Linear regression on the flattened window (16 × 23 = 368 inputs); Task 1: one model; Task 2: 5 models, one per step. Trained on log + normalized data, scored in µg/m³ | D7 | Val and test metrics | ✅ |
| B4 | Baseline table (val + test, 4 metrics), Task 2 per step + pooled | B1–B3 | Table in `results/baselines.csv` | ✅ |

## H. Shared training harness (P1, before the split if possible)

| ID | Task | Depends | Done when | Status |
|---|---|---|---|---|
| H1 | `train.py`: `fit(model, data, seed)`. Adam 1e-3, batch 64, MSE, at most 100 epochs, EarlyStopping (patience 10, restore best). Sets the Python/NumPy/TF seeds. Returns the history and the metrics in µg/m³ | D7, `metrics.py` | One LSTM trains end to end | ✅ |
| H2 | `run_seeds(build_fn, seeds=(0, 1, 2))` → mean ± std of each metric; appends a row to `results/*.csv` (model, config, seed, split, metrics) | H1 | Re-running the same seed gives the same numbers (or the tolerance is noted) | ✅ |

## T1. Task 1: one step, 6 h ahead (P1) → experiments E1, E2, E3

| ID | Task | Depends | Done when | Status |
|---|---|---|---|---|
| T1.1 | Models: SimpleRNN, GRU, LSTM, 2-layer LSTM (dropout 0.2), `models_task1.py` | H1 | All 4 train | ✅ |
| T1.2 | LSTM + Attention (Keras `AdditiveAttention` + Dense W, U projections; query = h16, concat [c, h16] → Dense). `attention_weights()` reads α | H1 | α has shape (N, 16) and sums to 1 | ✅ |
| T1.3 | **E2**: lookback 8/16/24 × units 32/64/128 × layers 1/2 on LSTM+Att only, 1 seed, select on val; top 3 re-run with 2 more seeds (E2c) and chosen by the 3-seed mean. The other variants use the chosen config | T1.2 | Best config logged | ✅ L = 16, 128 units, 1 layer |
| T1.4 | **E3**: 21 (default) / all 23 / no weather, 3 seeds, on LSTM+Att and on the main model GRU+Att (+ linear) | T1.3 | Δ metrics with ± std | ✅ |
| T1.5 | **E1**: 3 baselines + 6 variants (GRU+Att added 25/11), 21 features, 3 seeds, val + test | T1.1–T1.3, B4 | Results table | ✅ |
| T1.6 | Attention figures: mean α over the test set; α for clean vs high-pollution windows (PM2.5 > 75 µg/m³); 2–3 example windows | T1.2 | Figures in `figures/` | ✅ `figures/task1/02`, `03` |
| T1.7 | Error analysis: MAE by hour of day, by month, and on high-pollution episodes | T1.5 | One figure + 2–3 sentences | ✅ `figures/task1/04`, `05` |
| T1.8 | `02_task1.ipynb` runs top to bottom | all T1 | Restart & Run All works | ✅ built and executed by `python tools/build_task1.py` (0 errors, ~2 min; needs `results/`) |

## T2. Task 2: five steps, 1–5 h ahead, hourly (Lam, from 29/11) → input sets, E4, E5

Rewritten 29/11/2026 for the group's hourly proposal (Lam's decisions: hourly; Lam builds Task 2; inputs
chosen among 15 / 21 / all). Window 24 h, 64 units, 1 layer (hourly Task 1 E2/E2c); split train
08/2022–12/2024, val 01–06/2025, test 07–12/2025, extra test 01–10/2026. Code: `models_task2.py`,
`exp_task2.py`.

| ID | Task | Depends | Done when | Status |
|---|---|---|---|---|
| T2.0 | Download every hourly variable the API has for Hanoi; check it covers the group's file; define the pool | D | `data/hanoi_1h.csv` 50 columns; group's 19 columns all present; pool = 49 inputs | ✅ 29/11 |
| T2.1 | Decoder inputs: previous PM2.5 (true value in training, own output otherwise) + 6 calendar features of each target hour. No future weather | D7 | `task2_inputs()`; `check_task2_hourly` passes | ✅ |
| T2.2 | Vector GRU + Attention: the Task 1 model with Dense(5) | H1 | Trains | ✅ code |
| T2.3 | `Seq2Seq(keras.Model)`: GRU encoder; GRUCell decoder started from the encoder's last state; 5-step loop; teacher forcing only with `training=True`, so Keras' val loss is free-running | T2.1 | Self-check: prediction never reads `y_teacher` | ✅ code |
| T2.4 | Seq2Seq + Bahdanau attention per decoder step (query = previous decoder state, keys = 24 encoder states); `attention_weights()` → (N, 5, 24) | T2.3 | α rows sum to 1 | ✅ code |
| T2.4b | Seq2Seq + Att learning the change: since t (`_change`) or per step (`_step`) | T2.4 | Trains | ✅ both worse than plain (val 0.570 / 0.834 vs 0.843, 30/11 run) |
| T2.F | **Input sets**: Seq2Seq GRU+Att (+ linear) on 15 / 21 / all 49, 3 seeds; pick the best pooled val NSE. From 30/11 without the interpolated gases: 14 / 18 / 45 | T2.0–T2.4 | `results/task2_f.csv` | ✅ 45 (val 0.840 / 0.835 / 0.843; 29/11 with gases: 15 won) |
| T2.5 | Check for error build-up: Seq2Seq (feeds its output back) vs vector model (no feedback) per step | T2.F | Table + decision on E5 | ✅ vector comparison is confounded; feedback perturbation: later steps move 1.1–1.4× (review 29–30/11) → E5 worth trying |
| T2.6 | **E4** on the chosen set: persistence, same time yesterday, linear ×5, vector GRU+Att, Seq2Seq GRU, Seq2Seq GRU+Att, + learning the change; 3 seeds; per step + pooled | T2.F, B4 | `results/task2_e4.csv` + metric-vs-step plot | ✅ main = Seq2Seq GRU+Att; `figures/task2/01` |
| T2.7 | 5 × 24 attention map: mean over the test set | T2.6 | Figure + 2–3 sentences | ✅ `figures/task2/02` (near uniform) |
| T2.8 | **E5 (optional, cut first)**: scheduled sampling, only if T2.5 shows build-up | T2.5 | Table row or "skipped: no build-up" | ⬜ worth trying (T2.5), not run |
| T2.9 | `03_task2.ipynb` runs top to bottom | all T2 | Restart & Run All works | ✅ built by `python tools/build_task2.py` (0 errors) |

## G. Demo (P2, together with the Task 3 pair)

| ID | Task | Depends | Done when | Status |
|---|---|---|---|---|
| G1 | Save the final Task 2 model + normalization stats + test windows | T2.6, D6 | Loads in a fresh Colab | ⬜ |
| G2 | Gradio tab 1: pick a test timestamp → forecast for the 5 steps vs actual + 5 × 16 attention heatmap | G1, A5 | Works inside the shared `app.py` on Colab | ⬜ |

## R. Report, slides, repo (both)

| ID | Task | Owner | Week | Status |
|---|---|---|---|---|
| R1 | Report section 2.1 data + honest notes (CAMS is model data at about 45 km; grid cells; native hours D2) | P1 | 6–7 | ⬜ |
| R2 | Report section 3 (preprocessing, Task 1, E1–E3) | P1 | 6–7 | ⬜ |
| R3 | Report section 4 (Task 2, E4, E5) | P2 | 6–7 | ⬜ |
| R4 | Report section 6 for Tasks 1–2: 4 metrics, per-step vs pooled, why sklearn `r2_score` ≠ R² | P1 | 6–7 | ⬜ |
| R5 | README: how to reproduce (download → 01 → 02 → 03), seeds, data download date | both | 7 | ⬜ |
| R6 | Slides for Tasks 1–2 + rehearsal | both | 7 | ⬜ |

---

## Timeline

| Week | P1 (Lam) | P2 (mate) |
|---|---|---|
| now → Thu 26/11 (Lam alone) | A1, A3–A5, D2–D8, B1–B4, start H1 | – |
| 1 (after Thu) | D9, finish H1–H2 | Read `data.py`/`train.py`; T2.1; T2.3 on real data |
| 2 | T1.1 | T2.2, T2.3 |
| 3 ✅ milestone | E1 without attention running | Vector LSTM + Seq2Seq running, T2.5 first look |
| 4–5 | T1.2, T1.3 (E2), T1.4 (E3), T1.6 | T2.4, T2.6 (E4), T2.7, T2.8 if needed |
| 6 | T1.5 (E1, 3 seeds), T1.7, T1.8 | T2.6 final seeds, T2.9, G1–G2 |
| 7 | R1, R2, R4 | R3; together: R5, R6 |

If late, cut in this order: T2.8 (E5) → T1.7 → E2 grid reduced to lookback only.

## Interfaces (fixed on day 1 so P2 never waits on P1)

```python
# data.py (as built)
load_dataset(lookback=16, horizons=(2,), features=FEATURES) -> {"train"|"val"|"test": Windows, "stats": Stats}
#   Windows: X (N, L, F)  y (N, H) normalized log1p  y_ugm3 (N, H)  pm_now (N,)  lag_day (N, H)
#            time_future (N, H, 6)  origin (N,)  features  horizons
to_ugm3(y_norm, stats, smear=1.0) -> µg/m³           # the only inverse; smear from smearing_factor()

# metrics.py
all_metrics(o, p)   per_step_metrics(O, P)   pooled_metrics(O, P)   # always in µg/m³

# train.py
fit(build_fn, ds, seed, inputs_fn=default_inputs) -> (model, history)   # inputs_fn: Windows -> model inputs
run_seeds(name, build_fn, ds, task, seeds=(0, 1, 2), inputs_fn=..., config="") -> per-seed DataFrame
summarize(table) -> mean ± std;  train_smearing(model, ds, inputs_fn);  predict_ugm3(model, w, stats, inputs_fn, smear)
```

## Decision log

| Date | Decision / fact | Evidence |
|---|---|---|
| 24/11 | CAMS Global for Hanoi starts 2022-08-04 00:00 UTC; snapped cell 21.0, 105.9. ERA5 cell 21.0, 105.75 | `data/meta.json` |
| 24/11 | Keep 3 h UTC stamps only (proposal choice). The hourly values between stamps are not interpolations; later found to be genuine CAMS output (see D2), so 3 h is a valid subset, not a leakage fix | Jan 2025 check; D2 |
| 24/11 | Precipitation = sum of the 3 hourly values ending at the stamp (each is the sum over its preceding hour) | Open-Meteo docs |
| 24/11 | Dataset: 12,400 rows, 0 missing stamps, 0 NaN; PM2.5 mean 45.5, max 232.8 µg/m³ | `python download_data.py` output |
| 24/11 | Test-period baselines. Persistence: MAE 13.2 / 21.5 / 26.8 / 28.6 / 29.0 for steps 1–5; NSE 0.54 at 3 h, −0.06 at 6 h. Same time yesterday at 6 h: MAE 19.2, NSE 0.19 → stronger than persistence at 6 h on test; on val persistence is slightly better (MAE 21.0 vs 21.6) | Reproduced in `results/baselines.csv` (B4) |
| 24/11 | `metrics.R2` = squared Pearson correlation (slides), not sklearn `r2_score` (= NSE) | `python test_metrics.py` |
| 24/11 | Pipeline: `data.py` + `test_data.py` (9 checks, S1–S10). PM2.5 *input* channel uses the same log1p transform as the target, so the Task 2 decoder feeds back values on the encoder's scale. Windows: Task 1 7,031/2,182/3,166, Task 2 7,028/2,179/3,163 (train/val/test) | `python test_data.py` |
| 24/11 | Baselines (test, 6 h): persistence MAE 21.5, same time yesterday 19.2, linear regression 15.1 (NSE 0.47). Linear regression is the baseline to beat | `results/baselines.csv` |
| 24/11 | Harness: same seed → identical predictions (max diff 0.0). Smoke LSTM (64 units, 1 seed) on val, 6 h: MAE 17.2, NSE 0.34, R² 0.50, worse than linear on MAE/NSE. **Both under-predict on val**: bias −5.2 (linear), −11.5 (LSTM); −31 / −45 when obs > 75 µg/m³ | `train.py` + one-off bias check |
| 24/11 | **Bias fix (val, Task 1, LSTM 64 × 3 seeds):** smearing MAE 16.76 → 15.94, NSE 0.37 → 0.43, R² 0.51 unchanged; window level MAE 16.21, NSE 0.44, R² 0.46, bias −10.9 → −2.7; both together: bias +0.6 but MAE 16.59. **Adopted: smearing for all log-space models** (`data.to_ugm3(…, smear)`, FEATURE_RULES F12). Untuned LSTMs still trail linear regression on val (MAE 15.94 vs 15.66) | `exp_bias.py`, `results/bias_fixes.csv` |
| 24/11 | Keras `AdditiveAttention` scores vᵀ tanh(q + k) (only v learned): with 32 units, LSTM+Att had just +64 params over LSTM. Added bias-free Dense W (keys) and U (query) → +2,048 params, matching vᵀ tanh(W h_i + U h_L) | `models_task1.py`, param count 9,313 |
| 24/11 | Reviewer agent (read-only) checked the Task 1 code: no leakage or numerical bugs; attention formula verified numerically (max diff 1.9e-8). Fixed: NSE axis hid negative bars; config choice now requires all 18 E2 runs and val rows only; E1 label includes layers; `collect` refuses mixed configs | review 25/11 |
| 25/11 | **E2** (val, 23 features): best seed-0 config L16/u128/l1 (NSE 0.470); top 3 within seed noise, so re-run with 3 seeds → L16/u128/l1 still best (mean 0.444) | `results/task1_e2.csv` |
| 25/11 | **Lam: drop `dust` and `pm10` → 21 features** (first E3, val NSE LSTM+Att 0.44 → 0.50, linear 0.46 → 0.50). Gap fill fixed to match proposal 3.1 (gaps > 2 steps not filled at all; no effect on current data) | `data.py`, `test_data.py` |
| 25/11 | **Lam: add GRU + Attention; main model = attention variant with the best val NSE.** E1 (21 features, 3 seeds) val NSE: GRU+Att 0.561, GRU 0.553, LSTM 0.512, LSTM+Att 0.502, linear 0.496. **Main model: GRU + Attention.** Test: NSE 0.524 ± 0.007, MAE 14.30 vs linear 0.495 / 14.95 | `results/task1_e1.csv` |
| 25/11 | **E3 on the main model** (GRU+Att, 3 seeds): test NSE 21 features 0.524, all 23 0.503, no weather 0.475 (MAE 14.30 → 15.42). Dropping dust/pm10 confirmed on test; weather helps | `results/task1_e3.csv` |
| 25/11 | **Attention / errors** (main model, seed 0, test): α near uniform (0.057–0.076); for targets > 75 µg/m³ peaks at lag 0 (0.097) and lags 6–7 (≈ same time yesterday). Bias −32.8 µg/m³ when obs > 75, +8.4 when ≤ 25; MAE 17–20 for 19:00–01:00 vs 8–12 midday | `02_task1.ipynb`, `tools/task1_findings.md` |
| 25/11 | Report draft `report/task1_sections.md` filled with E1–E3 tables, figures and findings (Vietnamese) | `report/` |
| 24/11 | Repo: private GitHub `Malnoad/pm25-hanoi-forecasting`, branch `data-pipeline` (no `main` yet) | `git log` |
| 24/11 | EDA: strong daily cycle (evening peak), weak seasonal and weekly cycles; ACF rises again at lag 8 (24 h); `dust` zero in 80 % of steps; `pm10` ρ = 0.99 with `pm2_5`; val/test levels higher than train (level shift, not season mix) | `eda.ipynb` §7 |
| 29/11 | **Requirements** (`Final Project Requirements 2026.pdf`): Task 1 = 2 steps ahead with attention; Task 2 = Encoder–Decoder, 5 consecutive steps, same dataset as Task 1, metrics explained for seq2seq; report template `Final Major Assignment Report 2026.docx` adds Part 1 theory + conclusion | the two files |
| 29/11 | **Lam: Task 2 is hourly (1–5 h ahead), Lam builds it, inputs chosen among 15 / 21 / all.** The group's updated proposal (26/11, Hồng Minh) already uses 1 h steps | group repo `Proposal_..._1h.pdf` |
| 29/11 | **Lam: re-download everything, then select.** Every hourly variable the API returns for Hanoi added to `hanoi_1h.csv` (50 columns); `hanoi_3h.csv` byte-identical, old hourly columns unchanged, the group's 19 columns all present (only pressure/humidity differ, elevation). Empty here: snow depth, ammonia, pollen. CO₂/methane empty before 26/10/2024; boundary-layer height and column water vapour empty 01–06/2024 → left out of the pool. Docs mark gusts as not ERA5, yet the API returns them (source unverified) | `python download_data.py`, probe 29/11 |
| 29/11 | Hourly baselines, Task 2 test (L24, 21 inputs): linear pooled NSE 0.782 (step 1: 0.959 … step 5: 0.602), persistence 0.553 | scratch run, to be reproduced by E4 |
| 29/11 | **Task 2 inputs**: Seq2Seq GRU+Att pooled val NSE 15 → 0.841, 21 → 0.822, all 49 → 0.808 (3 seeds). **Chosen: the group's 15-input set** | `results/task2_f.csv` |
| 29/11 | **Task 2 E4** (15 inputs, 3 seeds, pooled): main = **Seq2Seq GRU + Attention**, val 0.841; test NSE 0.813 ± 0.012 / RMSE 13.91 vs linear 0.795 / 14.54; 01–10/2026 0.794 / 13.64 vs 0.757 / 14.79. No attention: same within seed noise. Vector GRU+Att below linear on test (0.776). Learning the change since t collapses at t+5 (val 0.146); per step 0.823. Attention near uniform. No bootstrap yet | `results/task2_e4.csv`, `03_task2.ipynb` |
| 29/11 | **Task 2 multi-agent review** (round 1: Claude tester + analyst, GPT auditor, Gemini analyst; round 2: GPT + Gemini rebuttals). No code leakage. Gain over linear: clear on 2026 (+0.036 NSE vs linear-15, CI excludes 0), small and uncertain on test 2025 (vs val-selected linear-49: +0.011, one seed loses). Attention: no accuracy gain. Errors propagate through the decoder (×1.5–1.7) | `report/task2_sections.md` 2.3.5–2.3.8 |
| 29/11 | **Data finding: CAMS product break 2024-11-12 12 UTC** (PM2.5/PM10 0.690 → 0.998, first CAMS cy49r1 run; local cause unverified). ~94 % of train before, all val/test after. Affects Task 1 and Task 2 | `data/hanoi_1h.csv`, ECMWF notice |
| 29/11 | **Data finding: NO2, SO2, CO at 04/05/16/17 UTC are Catmull-Rom interpolated from 3-hourly values** (uses values up to 5 h later). Hourly sets 15/21/49 and the mate's hourly Task 1 (uses NO2) are affected; the 3 h Task 1 is not. Main model without NO2 (14 inputs, 3 seeds): val 0.840 / test 0.815 / 2026 0.799 vs 0.841 / 0.813 / 0.794 → result does not depend on it | lead check; scratch `no2_check.csv` |
| 30/11 | **Source for the interpolation found.** Open-Meteo downloads CAMS-global model-level variables (CO, NO2, SO2, O3, dust) only every 3 h and fills hourly with a 4-point Hermite (Catmull-Rom) curve: open-meteo/open-meteo @ 7e8b503, `Sources/App/Cams/CamsDownload.swift:145-146`, `CamsDomain.swift:164-169`, `Helper/Interpolation.swift:155-164`. Docs list CAMS global as 3-hourly (open-meteo.com/en/docs/air-quality-api). In our file: NO2/SO2/CO 100 % at 04/05/16/17 UTC from 2024 (~50 % in 2023), CO at every off-3h hour from 2024-11-13; ozone not interpolated despite the code (unexplained). Same pattern in the mate's file (Hanoi time: 11, 12, 23, 00 h). Windows ending at 11–15 h or 23–03 h Hanoi hold such a value | `python tools/check_interpolation.py` |
| 30/11 | **Lam: re-run Task 2 without NO2.** Lead extended it to every interpolated input (`data.INTERPOLATED` = CO, NO2, SO2, dust): sets 15/21/49 → 14/18/45; step f, E4 and the main model re-run; old runs kept in `results/task2_with_gases/` | `exp_task2.py` |
| 30/11 | **Task 2 re-run without interpolated gases** (3 seeds, pooled NSE): inputs val 14 → 0.840, 18 → 0.835, 45 → 0.843 → **45 chosen** (gap to 14 below seed spread; 14 better on test/2026: 0.815/0.798 vs 0.805/0.788, reported as sensitivity). Main = Seq2Seq GRU + Att: test 0.805 ± 0.002 / RMSE 14.18, 2026 0.788 ± 0.008 / 13.82; linear-45 0.798 / 0.770. Gain vs linear +0.007 / +0.019 (3 seeds), seed-0 bootstrap CIs include 0; significant at t+2, t+3 | `results/task2_e4.csv`, scratch `agents/clean/` |
| 30/11 | **NO2 effect on hourly Task 1 (t+2 h)**, our GRU+Att (24 h, 64 units) and linear, group's 15 inputs vs 14 without NO2, 3 seeds. GRU+Att NSE with / without: val 0.913 / 0.917, test 0.889 / 0.888, 2026 0.879 / 0.877; linear test 0.887 / 0.884. At origins 11–15 h and 23–03 h Hanoi (windows holding a future-based NO2 value) no gain from NO2 (GRU+Att test 0.934 / 0.939). Effect within seed noise; the mate's numbers are probably barely affected (their model not re-run) | scratch `task1_no2_check.py` / `.csv` |
| 30/11 | **Decided by the lead (Lam: "you can decide for me").** Task 1 in the group report: the mate's hourly 2 h model as the main Task 1 (requirements: 2 steps ahead, same dataset as Task 2, which is hourly), our 3 h / 6 h work as an extension, on condition that the mate re-runs without NO2. Report language: English, as in the template; Vietnamese drafts translated once results are final. Part 1 (theory): lead drafts it from the course material for Lam to review. Deadline: not decidable, still to be confirmed with the teacher | — |
| 01/12 | **CAMS fault 13–16/12/2022.** From 12 UTC 13/12 to 23 UTC 15/12/2022 (19:00 13/12 – 06:00 16/12 Hanoi, five whole CAMS runs) every CAMS variable collapses (PM2.5 0.3–2, NO2 0, AOD 0.04); ERA5 normal; PM2.5 < 3 at no other hour; same 60 h in the group's file. Blanked in `data.clean` (`CAMS_FAULT`), windows touching it dropped (hourly train: Task 1 −85, Task 2 −88 of ~21,100); train std of log PM2.5 0.562 → 0.541. Mate measured ≈ +0.4 test RMSE from it with linear regression (not checked here) | `test_data.check_cams_fault` |
| 01/12 | **Lam: rebuild Task 1 hourly to align with Task 2 (mate agreed); "Task 1 picks, Task 2 inherits"; old Task 1 versions replaced, 3 h as short appendix.** Hourly Task 1 order: E3 input set (14 / 18 / 45, `data.INPUT_SETS_1H`, GRU+Att at 24 h / 64 / 1 layer, 3 seeds) → E2/E2c window 24/48 × units 64/128 (GRU+Att) → E1. Task 2 drops its own input-set step and runs E4 with Task 1's picks (`exp_task1.hourly_choice`). Supersedes the 30/11 lead decision on Task 1. Old hourly results moved to `results/archive_before_2026-12-01/` | `exp_task1.py`, `exp_task2.py` |
| 01/12 | **Aligned re-run results.** Screening (val NSE, GRU+Att t+2, 3 seeds): inputs 14 → 0.911, **18 → 0.920**, 45 → 0.898; window/units 24 h/64 0.9195 vs **24 h/128 0.9198** (tie, rule picks 128), 48 h worse. Task 2 E4 (pooled, 3 seeds): Seq2Seq GRU+Att val 0.832 / test 0.806 / 2026 0.787 (main among encoder–decoders; vector model val 0.835 but test 0.788); linear-45 0.826 / 0.794 / 0.770. Blanking the CAMS fault moves linear test RMSE by −0.16…+0.05 only (mate's +0.4 not reproduced in our pipeline) | `results/task1_1h_e3/e2.csv`, `results/task2_e4.csv`, scratch `linear_fault_check.py` |
| 01/12 | **Lam: focus on Task 2; bring useful ideas into it, then write the final Task 2 report.** E5 (3 seeds each): scheduled sampling (p 0 → 1 over 20 epochs) val 0.840 (kept), peak weights √PM val 0.828 (dropped), 3-run averages. **Final = scheduled sampling, 3 runs averaged:** val 0.846 / test 0.808 (RMSE 14.06) / 2026 0.795 (13.61). vs linear-45: +0.015 [0.001, 0.028] test, +0.025 [0.015, 0.036] 2026 (day blocks). Scheduled sampling cuts error amplification 1.5–1.7× → ~1.0× but adds nothing on test/2026 vs the averaged base (−0.002 / 0.000); attention near uniform, uniform weights score the same. Report: `report/task2_report.md` (English) | `results/task2_e5.csv`, scratch `agents/final/` |
| 01/12 | **Repo cleanup (Lam delegated: keep what the project uses now, delete what is out of date).** Removed: the 3 h Task 1 (notebook, report draft, builder, findings, figures), `exp_bias.py`, the original 3 h proposal PDF, `data/stats.json`; the 3 h path of `exp_task1.py` (now the hourly screening only; same tables and picks); `baselines.py` 3 h main block. Local: 3 h results, the pre-fix archives (`results/archive_before_2026-12-01/`, `results/task2_with_gases/`; their numbers stay in this log), old logs. Kept: the 3 h CSV (EDA, rule tests). Older rows above refer to removed files; they are history | git history |

## Open questions

- The group's 1 h proposal (26/11, Hồng Minh) no longer matches: it describes the mate's Task 1 (2 × 128 GRU+Att learning the change, 8-run average, retrain on train + val), says the hourly CAMS values are not interpolated, keeps NO2, and gives Task 2 a different design. Update it if the group submits that version (owner of its source: unknown).
- Deadline and defence date: unknown (the template still says December 2025). Ask the teacher.
- Teacher's answers on the data source (own Open-Meteo download) and on Task 2 = t+1 … t+5 (vs t … t+4).
- Peaks stay under-forecast (final Task 2 model: −16 µg/m³ when obs > 75); peak weighting did not help on val. Reported as a limit.
