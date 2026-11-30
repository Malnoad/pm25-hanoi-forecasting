## 5. Findings (multi-agent review 29/11/2026, re-run without interpolated gases 30/11/2026)

Reviewers:
- **Round 1:** Claude tester, Claude analyst, GPT auditor, Gemini analyst.
- **Round 2:** GPT and Gemini rebuttals.
- **30/11:** every model re-trained without CO, NO2, SO2 and dust (`data.INTERPOLATED`); the analyses were
  re-run on the new main model (Claude). The runs with those inputs are in `results/task2_with_gases/`.

Bootstrap and subgroup numbers use seed 0 (the saved model) and are exploratory; on 2026 seed 0 is the weakest
seed (0.780 vs the 3-seed mean 0.788). The full Vietnamese write-up is in `report/task2_sections.md`, 2.3.5–2.3.8.

**Validity.**
- No leakage in the code:
  - The decoder never reads true targets at inference (invariant to zeros, noise or NaN).
  - Future decoder inputs are calendar only.
  - Normalization and smearing come from train; selection uses validation.
  - Targets stay in their split, and the three input sets share windows.
  - The saved model reproduces exactly.
- **Data limits:**
  1. **This is a hindcast of archived CAMS output.** It uses same-hour ERA5, whose first release arrives about
     5 days late, so it is not a live forecast and not station skill.
  2. **The CAMS product changes on 2024-11-12, 12 UTC.** The PM2.5/PM10 ratio jumps from 0.690 to 0.998 at the
     first run of CAMS cycle 49r1, which revised the PM diagnostics. The local cause is unverified. About 94 % of
     train origins come before the break and all evaluation origins after it.
  3. **Gases interpolated from future values were removed.** Open-Meteo downloads CAMS-global CO, NO2, SO2, O3
     and dust only every 3 h and fills the hours between with a Catmull-Rom (Hermite) curve
     (open-meteo/open-meteo @ 7e8b503: `CamsDownload.swift:145-146`, `CamsDomain.swift:164-169`,
     `Interpolation.swift:155-164`). In our file NO2, SO2 and CO equal that curve at 04/05/16/17 UTC on 100 % of
     days from 2024 (CO at every off-3h hour from 2024-11-13); see `python tools/check_interpolation.py`. Ozone
     is not interpolated in the file (unexplained) and is kept. Removing the gases did not hurt: Seq2Seq val
     15 → 14: 0.841 → 0.840, 21 → 18: 0.822 → 0.835, 49 → 45: 0.808 → 0.843.

**Inputs.** Validation picks the 45-input set (0.843 ± 0.008) over 14 (0.840 ± 0.002), a gap below the seed
spread; on test and 2026 the 14-input set is better (0.815 / 0.798 vs 0.805 / 0.788). The rule was fixed
beforehand, so 45 stays; 14 is reported as a sensitivity check.

**Versus linear regression** (45 inputs, also the linear model's val-best set).
- 3-seed mean pooled NSE gain: test +0.007 (worst seed +0.005), 2026 +0.019 (worst +0.011).
- Seed 0, day-block bootstrap: test +0.008 [−0.002, 0.020], 2026 +0.011 [−0.002, 0.024]; 7- and 14-day
  blocks agree.
- By step: significantly better at t+2 and t+3 on both holdouts, slightly worse at t+1 on test, t+4 and t+5
  not significant.
- With the 14-input Seq2Seq instead: +0.017 (test) and +0.029 (2026) over the 45-input linear model.
- **Conclusion:** clearly better at 2–3 h ahead; over all 5 steps only slightly better and not yet significant.

**Errors (seed 0).**
- **CAMS run-switch hours:** targets at 07:00 and 19:00 Hanoi are 8.3 % of t+1 cases but 34 % (test) and 41 %
  (2026) of t+1 squared error; similar for linear.
- **Peaks are under-predicted:** about −13 µg/m³ above 75 on test (linear −15). The slope of prediction on
  observation falls from 1.00 (t+1) to 0.57 (t+5): forecasts shrink toward the mean with lead time.
- **Large rises are missed:** rises over 30 µg/m³ in 5 h are 12.7 % of test windows but 53 % of t+5 squared
  error; about 36 % of their size is captured vs about 74 % for falls.

**Interpretation.**
- **Attention helps little and not consistently.** Paired differences with vs without attention: test +0.010,
  +0.008, −0.005; 2026 +0.007, +0.020, +0.027; val +0.003, +0.009, −0.003. The weights are near uniform
  (entropy 0.96–0.98 of ln 24) and sharpen toward the last 3 h when PM2.5(t) > 75. Uniform weights drop test
  NSE 0.807 → 0.782. The oldest-hour peak is a window-edge effect (with 30-h windows it moves to t−29).
- **Seq2Seq vs the vector model** does not isolate the value of feedback: the vector model has the same or
  higher R² (test 0.814 vs 0.808) but much lower NSE (0.756 vs 0.805), a level/scale error.
- **The decoder leans hard on its fed-back value.** Perturbing the step-1 feedback moves later steps by 1.1–1.4×.
  Feeding true values (analysis only) lifts test NSE to 0.959; always feeding PM2.5(t) drops it to 0.624.
  Scheduled sampling (E5) is worth trying.
- **"Learn the change" failed as implemented; the cause is unresolved.** Origin-anchored t+5 NSE is 0.161 on
  validation (persistence 0.340) and negative on test and 2026.
- **The validation → test NSE drop is not simply overfitting.** Test changes faster (persistence 0.650 → 0.553);
  skill relative to persistence is 0.551 / 0.565 / 0.539 (val / test / 2026). Optimism from selecting on
  validation cannot be excluded.
