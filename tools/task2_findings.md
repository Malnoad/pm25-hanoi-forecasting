## 6. Key findings (final model, 01/12/2026)

Full write-up with sources: `report/task2_report.md`. Bootstrap and analysis numbers come from the scratch
script `agents/final/analysis.py` (day blocks, 2,000 draws).

- **Final model:** Seq2Seq GRU + additive attention (18 inputs, 24 h window, 128 units), trained with scheduled
  sampling, 3 runs averaged. Pooled NSE: validation 0.846, test 0.808 (RMSE 14.06), 2026 0.795 (RMSE 13.61).
- **It beats the best linear regression** (45 inputs, its validation-best set):
  - test: +0.015 NSE [0.001, 0.028];
  - 2026: +0.025 [0.015, 0.036];
  - with 14-day blocks the test interval touches 0, the 2026 interval does not.
- **The gain grows with the horizon:** +0.004 at t+1, up to +0.039 at t+5 (2026). Persistence falls to NSE 0.15
  at t+5.
- **Attention:**
  - It helps on held-out data (+0.021 test, +0.017 2026 over no attention), but not on validation (+0.001).
  - The weights are near uniform (entropy 0.97–0.98 of ln 24), and uniform weights score the same. The benefit is
    access to all encoder states, not selective weighting.
- **Scheduled sampling:**
  - It cuts the growth of early errors: later steps move 1.5–1.7× a step-1 shift without it, about 1.0× with it.
  - It improves validation (+0.008) but not test or 2026 against the same model without it (−0.002 / 0.000).
  - Averaging 3 runs gives a small, consistent gain on every split.
- **Peak weighting** (√ of PM2.5) was worse on validation and was not kept.
- **Errors:**
  - Target hours 07:00 and 19:00 (CAMS run switches) are 8.3 % of t+1 cases but 38–44 % of the t+1 squared error.
  - Above 75 µg/m³ the forecast is about 16 µg/m³ too low.
  - Rises of more than 30 µg/m³ in 5 h are 13 % of test windows but 55 % of the t+5 squared error, and only about
    33 % of their size is captured.
- **Limits:**
  - The evaluation is a hindcast against archived CAMS model output (≈ 45 km cell), not station data.
  - The CAMS product changed on 12/11/2024.
  - The inputs and window were screened with a one-step proxy model.
