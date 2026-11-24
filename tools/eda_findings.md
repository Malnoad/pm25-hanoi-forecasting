## 7. Findings and what they mean for modelling

Numbers below come from the outputs above (data downloaded 24/11/2026).

**Coverage and quality**
- 12,400 rows, all exactly 3 h apart, no gaps, duplicates or missing values, and nothing outside
  physical ranges. The 14 negative dew points are real winter values, down to −2 °C.
- `dust` is 0 in 9,897 of 12,400 steps (80 %) and stays constant for up to 586 steps (73 days).
  It carries almost no signal in Hanoi; the Open-Meteo definition describes it as Saharan dust.
  **Candidate to drop.**
- `nitrogen_dioxide` has 20 zero values in one stretch; there are no other stuck sensors (this is
  model data, so none were expected).

**The target, PM2.5**
- Mean 45.5, median 38.2, max 232.8 µg/m³. 98.3 % of days are above the WHO 2021 24-hour guideline of
  15 µg/m³.
- Right-skewed (skew 1.58). `log1p` brings it to −0.20, which **confirms the log target** in the
  proposal (3.1, step 4).
- **The daily cycle is the strongest pattern.** The evening peak at 19:00–22:00 local is 52–59 µg/m³
  in every season; the midday low at 10:00–16:00 is 28–46. The swing is about 23 µg/m³ in DJF.
- The weekly pattern is weak: day-of-week means differ by only 2.5 µg/m³. Day-of-week sin/cos will
  probably add little.
- **The seasonal cycle is weak in this data.** Monthly medians range from 33 to 51 µg/m³; April and
  January are highest and October–November lowest. Station measurements in Hanoi are usually
  described as peaking in winter (unverified here). This is one more reason to say in the report that
  CAMS values are model output for a ~45 km cell, not station data.
- Autocorrelation (log, train): 0.85 at 3 h, 0.66 at 6 h, falling to 0.41 at 15 h, then **rising
  again to 0.55 at 24 h (lag 8)**, with smaller peaks every 24 h after that. Yesterday's value at the
  same hour therefore matters. This supports the 16-step (48 h) window and the "same time yesterday"
  baseline, and it explains why plain persistence degrades so fast with distance.

**Inputs (train period)**
- `pm10` is almost a copy of `pm2_5` (ρ = 0.99), so it adds little. **Candidate to drop.**
- Other pollutants carry moderate signal for PM2.5 six hours later: SO₂ 0.40, AOD 0.38, CO 0.34.
- Wind speed is the strongest weather signal (ρ = −0.40). PM2.5 falls from ~54 µg/m³ in the calmest
  fifth of steps to ~30 in the windiest. South-west and west winds go with higher PM2.5, but those
  groups are small (n = 189 and 249).
- Rain lowers PM2.5: 35 vs 45 µg/m³ in steps with and without rain.
- Temperature, dew point and surface pressure are strongly inter-correlated (|ρ| 0.80–0.87). This is
  fine for an LSTM, but it is why the linear baseline may need ridge regularization if it turns
  unstable.

**The train / validation / test periods differ**
- Validation and test are higher than train: means 53.5 and 48.7 vs 41.6 µg/m³; steps above
  75 µg/m³ are 19 % and 17 % vs 10 %. The share of Dec–Feb steps is the same (22–24 %), so this is a
  **level shift (2025–26 higher), not a seasonal-mix effect**.
- Consequence: a model trained on 2022–24 may under-predict high episodes. Early stopping on
  validation helps, since validation is closer to test. Normalizing with train statistics is still
  correct; it just means val/test inputs sit slightly above 0 on average. Report this shift.

**The hours between the 3-hour stamps**
- The hourly values the API returns are not a linear interpolation of the stamps: the mean gap is
  2.7 µg/m³ and only 4.6 % of off-stamp hours match within 0.1. The week plot even shows local peaks
  at off-stamp hours, and the match rate is 4–6 % in every year from 2022 to 2026.
- Open-Meteo's source code stores CAMS Global hourly (`dtSeconds = 3600` in `CamsDomain.swift`) and
  downloads every forecast hour. So the hourly values look like genuine CAMS output; the "3-Hourly"
  in the docs table looks outdated (unverified for how 2022 data were first stored).
- Keeping only 3-hour stamps is still valid (a subset of real data) but no longer needed to avoid
  leakage. Whether to move to a 1-hour step is a decision for the group (PLAN item D2).

**Decisions to make before `data.py`**
1. Keep the proposal's 23 features, or drop `dust` (near-empty) and `pm10` (duplicate of PM2.5)?
   Default suggestion: keep 23 for now and test dropping them in the E3 ablation.
2. Keep the day-of-week sin/cos (weak weekly signal)? Cheap to keep, so the default is keep.
