# Work plan: Task 1 + Task 2 (PM2.5 Hanoi)

Scope: Task 1 (one step, t+2 = 6 h ahead) and Task 2 (five steps, t+1..t+5 = 3..15 h ahead) of the
proposal (`Proposal_PM2.5_Ha_Noi_va_chuoi_so_viet_tay.pdf`, sections 2.1, 3, 4, 6, 7). Task 3 is
done by the other pair.

People: Lam works alone until Thursday 26/11/2026, then the work splits in two:
- **P1 = Lam**: data, baselines, Task 1 (items D, B, T1)
- **P2 = mate**: Task 2 and demo tab 1 (items T2, G)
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

## T2. Task 2: five steps, 3–15 h ahead (P2) → experiments E4, E5

| ID | Task | Depends | Done when | Status |
|---|---|---|---|---|
| T2.1 | Decoder inputs from `make_windows`: teacher forcing sequence [PM(t), PM(t+1)..PM(t+4)] (log + normalized); time features of the 5 target stamps. No future weather | D7 | Shapes (N, 5, 1) and (N, 5, 6) | ⬜ |
| T2.2 | Vector LSTM: the Task 1 LSTM with Dense(5) | H1 | Trains | ⬜ |
| T2.3 | `Seq2Seq(keras.Model)`: encoder LSTM; decoder LSTM initialised from the encoder's final state; a 5-step Python loop; `teacher_forcing_ratio` (1.0 in training; `training=False` → feeds back its own predictions). Fixed context = the encoder's last state (chapter 8) | T2.1 | Trains; the val loss Keras reports is the free-running loss | ⬜ |
| T2.4 | Seq2Seq + Bahdanau attention at each decoder step (query = decoder state, keys = 16 encoder states); also returns α (N, 5, 16) | T2.3 | α rows sum to 1 | ⬜ |
| T2.5 | Check for error build-up: free-running vs teacher-forced val RMSE per step; compare with the vector LSTM at steps 4–5 | T2.3–T2.4 | Plot + decision on whether E5 is needed | ⬜ |
| T2.6 | **E4**: persistence, linear ×5, vector LSTM, Seq2Seq, Seq2Seq+Att; 3 seeds; per step + pooled (the table states which) | T2.2–T2.4, B4 | Results table + metric-vs-step plot for all models | ⬜ |
| T2.7 | 5 × 16 attention map: mean over the test set + 2 examples. Answer: does attention help more at near or far steps? | T2.4 | Figure + 2–3 sentences | ⬜ |
| T2.8 | **E5 (optional, cut first)**: scheduled sampling (linear decay of `teacher_forcing_ratio`), only if T2.5 shows build-up | T2.5 | Table row or "skipped: no build-up" | ⬜ |
| T2.9 | `03_task2.ipynb` runs top to bottom | all T2 | Restart & Run All works | ⬜ |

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

## Open questions

- A1 answers from the teacher (data source, 3 h step, t+1 vs t).
- Keep 3 h steps or move to 1 h (D2 found the hourly values genuine)? Default: keep 3 h.
- Log-transform the other skewed pollutants (pm10, CO) too? Default: no, only the target; revisit if training is unstable.
- ~~Drop `dust` and `pm10`?~~ → decided 25/11 (Lam): dropped, 21 features.
- ~~Under-prediction on val/test~~ → decided 24/11 (Lam: test two fixes on val, keep what helps). See the decision log: smearing adopted, window level kept as an option. **Still open:** high episodes stay under-predicted by 25–39 µg/m³ with any fix. Confirmed in T1.7: main model bias −32.8 µg/m³ when obs > 75. Reported as a limit; not fixed.
