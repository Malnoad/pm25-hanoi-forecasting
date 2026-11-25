## 6. Findings (Task 1, PM2.5 six hours ahead)

All numbers come from the outputs above. Deep models are reported as mean ± std over 3 seeds. Validation
was used for early stopping and for every choice, so validation scores are optimistic; test is the
clean comparison.

**E2: how far back, how big?**
- A 16-step window (48 h), 128 units and 1 layer works best. The 24-step (72 h) windows are
  consistently worse, and a second layer doesn't help.
- The top three seed-0 configurations were within seed noise of each other (0.470 / 0.442 / 0.439,
  while seeds vary by about 0.04). So they were re-run with two more seeds; L16/u128/l1 stays best
  (mean 0.444, on 23 features).

**E1: do recurrent models beat the baselines, and does attention help?** (21 features)
- **All learned models beat the naive baselines by a wide margin:** test MAE 14.3–15.6 vs 19.2
  (same time yesterday) and 21.5 µg/m³ (persistence). Persistence has negative NSE at 6 h.
- **Linear regression is a strong baseline:** test NSE 0.495, MAE 14.95. Only the two GRU models beat
  it on test. GRU + Attention reaches NSE 0.524 ± 0.007 and MAE 14.30 ± 0.17; GRU reaches 0.509 / 14.49.
  SimpleRNN, LSTM, 2-layer LSTM and LSTM + Attention don't beat linear regression on test.
- **GRU beats LSTM on both validation and test** (test NSE 0.509 vs 0.460). A likely reason is that GRU
  has fewer parameters with only ~7,000 training windows; this explanation is not tested here.
- **Attention's effect is small and not consistent.** It adds 0.008 validation / 0.015 test NSE to
  GRU, but costs 0.010 / 0.014 on LSTM. Both changes are about one to two seed standard deviations.
  The main model is GRU + Attention because it has the best validation score. Most of its edge comes
  from the GRU encoder, not from attention.

**E3: what do the inputs contribute?** (main model, GRU + Attention)
- **Dropping `dust` and `pm10` helps:** validation NSE 0.510 → 0.561, and test 0.503 → 0.524. That
  choice was made on validation (first E3 run, LSTM + Attention), and test now confirms it.
- **Weather matters:** without the 9 weather inputs, test NSE falls from 0.524 to 0.475 and MAE rises
  from 14.30 to 15.42. On validation the drop is smaller (0.561 → 0.537).

**Attention (main model, seed 0, test set)**
- On average α is close to uniform: 0.057–0.076 per step against 1/16 = 0.0625. The model spreads its
  attention over the window rather than picking one step.
- For high-pollution targets (> 75 µg/m³) the pattern is sharper. Weight concentrates on the latest
  step (lag 0: α ≈ 0.097) and on lags 6–7 (18–21 h before now, i.e. around the same time of day as the
  target one day earlier), and less on lags 10–11 (30–33 h ago). This matches the EDA: the
  autocorrelation peaks again at 24 h. The oldest step (lag 15) also gets above-uniform weight in both
  groups (0.073–0.076); why is not tested. It is a pattern in averages, not proof of a causal mechanism.

**Errors (main model, seed 0, test)**
- **Peaks are under-predicted and low values over-predicted:** the bias is −32.8 µg/m³ when the
  observed value is above 75 (MAE 35.8) and +8.4 when it is at most 25. Expect this from an MSE model
  that pulls towards the mean. Smearing reduced but did not remove it.
- **Evening and night targets are hardest:** MAE is 17–20 µg/m³ for 19:00–01:00 Hanoi time and 8–12
  for 10:00–16:00. This is when the daily cycle rises steeply to its evening peak.
- The highest monthly errors are in April, August and September of the test year.

**Limits:** one test year (10/2025–10/2026); PM2.5 is CAMS model output for a ~45 km cell, not a
station; E2 was tuned on 23 features before the switch to 21.

**Carried over to Task 2:** 21 features, a 16-step window, smearing, and the observation that a GRU
encoder beat LSTM here, which is worth trying for the Seq2Seq encoder.
