# Data dictionary: Hanoi PM2.5 and weather (Task 1 + 2)

Definitions in quotes are copied from the Open-Meteo documentation pages (accessed 24/11/2026):
[Air Quality API](https://open-meteo.com/en/docs/air-quality-api),
[Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api),
[Licence](https://open-meteo.com/en/licence). Observed ranges come from `eda.ipynb`, computed on the
full period.

## 1. Dataset at a glance

| Item | Value |
|---|---|
| Location requested | 21.03° N, 105.85° E (central Hanoi) |
| Grid cell returned, air quality | 21.0° N, 105.9° E (CAMS Global, 0.4° ≈ 45 km) |
| Grid cell returned, weather | 21.0° N, 105.75° E (ERA5, 0.25° ≈ 25 km) |
| Period | 2022-08-04 00:00 UTC → 2026-10-31 21:00 UTC |
| Time step | 3 hours: 00, 03, …, 21 UTC = 07, 10, 13, 16, 19, 22, 01, 04 Hanoi time (UTC+7) |
| Rows | 12,400 · no gaps · no missing values |
| Splits (by forecast origin) | train 2022-08 → 2024-12 (7,048) · val 2025-01 → 2025-09 (2,184) · test 2025-10 → 2026-10 (3,168) |
| Produced by | `python download_data.py` (download date stored in `data/meta.json`) |

### Files

| File | Content |
|---|---|
| `data/hanoi_3h.csv` | Modelling table: index `time_utc` + the 17 columns in section 2 |
| `data/hanoi_1h.csv` | Hourly version (added 26/11/2026, for the hourly Task 1 rework): 37,200 rows, 2022-08-04 00:00 → 2026-10-31 23:00 UTC, same 17 columns, values exactly as the API returns them; `precipitation` is the sum over the preceding **1** hour. Rebuild with `python download_data.py --from-raw`. Split (`data.SPLITS_1H`, Hanoi dates, the other repo's split): train → 12/2024, val 01–06/2025, test 07–12/2025, extra test 01–10/2026 |
| `data/raw/cams_hourly.csv` | Air-quality variables, hourly, exactly as returned by the API |
| `data/raw/era5_hourly.csv` | Weather variables, hourly, exactly as returned (starts one day earlier so the first precipitation sum is complete) |
| `data/meta.json` | `downloaded_at`, requested point, request URLs, returned grid cells, units, attribution |

**Same data as the other repo (checked 26/11/2026).** Against `hanoi_hourly_2022_2026_v2.csv` of
github.com/haminh109/hanoi-pm25-and-digit-string-recognition (commit 79d2e59), over 37,193 common hours:
all 8 CAMS columns and temperature, dew point, cloud, precipitation, wind speed/direction and radiation
are identical. `surface_pressure` is 0.57 hPa lower on average (max 0.7) and `relative_humidity_2m`
differs by 1 % in 0.4 % of hours: their weather request fixes `elevation=19`, ours lets the API use the
elevation of 21.03° N, 105.85° E.

## 2. Columns of `data/hanoi_3h.csv`

"Valid time" is Open-Meteo's own column. **Instant**: value at the indicated hour. **Preceding hour
sum / mean**: aggregated over the hour that ends at the indicated time.

### 2.1 Air quality: CAMS Global, via the Open-Meteo Air Quality API (`domains=cams_global`)

| Column | Open-Meteo definition | Unit | Valid time | Our 3 h value | Observed range (median) | Role |
|---|---|---|---|---|---|---|
| `time_utc` | Timestamp of the record (ISO 8601, UTC) | – | – | 3-hour stamps only | 2022-08-04 → 2026-10-31 | Index |
| `pm2_5` | "Particulate matter with diameter … smaller than 2.5 µm (PM2.5) close to surface" (10 m above ground) | µg/m³ | Instant | value at the stamp | 0.6–232.8 (38.2) | **Target** + input |
| `pm10` | "Particulate matter with diameter smaller than 10 µm (PM10) …" (same row as PM2.5) | µg/m³ | Instant | value at the stamp | 0.8–291.5 (47.7) | Input |
| `carbon_monoxide` | "Atmospheric gases close to surface (10 meter above ground)" | µg/m³ | Instant | value at the stamp | 59–6,534 (571) | Input |
| `nitrogen_dioxide` | same as above | µg/m³ | Instant | value at the stamp | 0–161 (22.1) | Input |
| `sulphur_dioxide` | same as above | µg/m³ | Instant | value at the stamp | 0.2–104.6 (23.6) | Input |
| `ozone` | same as above | µg/m³ | Instant | value at the stamp | 0–383 (58) | Input |
| `dust` | "Saharan dust particles close to surface level (10 meter above ground)." | µg/m³ | Instant | value at the stamp | 0–67 (0; zero in 80 % of steps) | Input (candidate to drop) |
| `aerosol_optical_depth` | "Aerosol optical depth at 550 nm of the entire atmosphere to indicate haze." | dimensionless | Instant | value at the stamp | 0.03–4.23 (0.54) | Input |

### 2.2 Weather: ERA5 reanalysis, via the Open-Meteo Historical Weather API (`models=era5`)

| Column | Open-Meteo definition | Unit | Valid time | Our 3 h value | Observed range (median) | Role |
|---|---|---|---|---|---|---|
| `temperature_2m` | "Air temperature at 2 meters above ground" | °C | Instant | value at the stamp | 8.2–39.8 (26.2) | Input |
| `dew_point_2m` | "Dew point temperature at 2 meters above ground" | °C | Instant | value at the stamp | −2.0–28.8 (23.3) | Input |
| `relative_humidity_2m` | "Relative humidity at 2 meters above ground" | % | Instant | value at the stamp | 23–100 (82) | Input |
| `cloud_cover` | "Total cloud cover as an area fraction" | % | Instant | value at the stamp | 0–100 (92) | Input |
| `precipitation` | "Total precipitation (rain, showers, snow) sum of the preceding hour." | mm | Preceding hour sum | **sum of the 3 hourly values ending at the stamp** = mm per 3 h | 0–63.1 (0; zero in 63 %) | Input |
| `surface_pressure` | "Atmospheric air pressure reduced to mean sea level (msl) or pressure at surface." (we use pressure at surface) | hPa | Instant | value at the stamp | 984.5–1,031.6 (1,007.7) | Input |
| `wind_speed_10m` | "Wind speed at 10 or 100 meters above ground. Wind speed on 10 meters is the standard level." | km/h | Instant | value at the stamp | 0–48.1 (6.9) | Input → converted to u, v |
| `wind_direction_10m` | "Wind direction at 10 or 100 meters above ground" (direction the wind comes **from**, meteorological convention) | ° | Instant | value at the stamp | 1–360 (144) | Input → converted to u, v |
| `shortwave_radiation` | "Shortwave solar radiation as average of the preceding hour. This is equal to the total global horizontal irradiation" | W/m² | Preceding hour mean | value at the stamp = mean of the hour before it | 0–993 (6) | Input |

Every column describes the present or the past at its stamp. None of them uses information from
after the stamp.

## 3. Derived features (built in `data.py`, not stored in the CSV)

| Feature | Formula | Why |
|---|---|---|
| `wind_u`, `wind_v` | u = −speed · sin(dir), v = −speed · cos(dir), dir in radians (meteorological "from" convention) | 359° and 1° are almost the same direction; u/v makes that visible to the model |
| `hour_sin`, `hour_cos` | sin/cos(2π · local hour / 24) | 22:00 and 01:00 are close in time |
| `dow_sin`, `dow_cos` | sin/cos(2π · day of week / 7) | Weekly cycle (weak in the EDA) |
| `doy_sin`, `doy_cos` | sin/cos(2π · day of year / 365.25) | Seasonal cycle |
| target | log(1 + `pm2_5`), then standardised | PM2.5 is right-skewed (skew 1.58 → −0.20 after log) |
| all inputs | (x − mean_train) / std_train | Train statistics only, so the future never leaks into training |

Candidate inputs: 8 pollution + 9 weather (with u, v replacing speed and direction) + 6 time = 23 (`data.FEATURES_ALL`). **Model default since 25/11/2026: 21** (`data.FEATURES`), without `dust` and `pm10`: decided on validation in E3 (LSTM+Att val NSE 0.44 → 0.50, linear 0.46 → 0.50).

## 4. Glossary

| Term | Meaning in this project |
|---|---|
| **Open-Meteo** | Free weather and air-quality API that serves the CAMS and ERA5 data used here; no API key needed. |
| **CAMS** | Copernicus Atmosphere Monitoring Service. Open-Meteo lists the "CAMS Global Atmospheric Composition Forecasts" source as 0.4° (~45 km), "3-Hourly", "August 2022 onwards", updated "Every 12 hours". |
| **Archived forecast** | Past air-quality values on Open-Meteo are stored forecasts, not measurements; the docs mention "archived forecasts". PM2.5 here is model output for a grid cell, not a station reading. |
| **ERA5** | ECMWF's fifth-generation global **reanalysis**: past weather rebuilt by a model combined with observations. Open-Meteo lists it as 0.25° (~25 km), hourly, "1940 to present", "Daily with 5 days delay". |
| **Reanalysis** | A consistent historical record produced by running a weather model with past observations assimilated. |
| **Grid cell** | The model square a value represents. Per the docs, the returned latitude/longitude is the "center of the weather grid-cell", and it "might be a few kilometres away from the requested coordinate". |
| **Instant** | Valid-time label: value at the indicated hour. |
| **Preceding hour sum / mean** | Valid-time label: the total or average over the hour that ends at the indicated time. |
| **µg/m³** | Micrograms of substance per cubic metre of air. |
| **AOD (aerosol optical depth)** | How much the whole air column dims sunlight at 550 nm because of particles. A haze indicator with no unit. |
| **PM2.5 / PM10** | Mass of particles smaller than 2.5 / 10 µm per m³. PM10 includes PM2.5. |
| **UTC / local time** | The data are stored in UTC. Hanoi = UTC+7 with no daylight saving. Time features use local time. |
| **3-hour stamp** | One of the 8 daily times 00, 03, …, 21 UTC kept in the dataset. |
| **Step** | One 3-hour interval. "t + 2" = 2 steps = 6 hours ahead. |
| **Origin t** | The "now" of a forecast. Inputs are steps t−15 … t; targets are t + h. |
| **Window / lookback** | The input block: 16 steps (48 h) by default; E2 compares 8, 16 and 24. |
| **Horizon h** | How many steps ahead. Task 1: h = 2. Task 2: h = 1 … 5 (3–15 h). |
| **Persistence** | Baseline forecast: future PM2.5 = PM2.5 now. |
| **Same time yesterday** | Baseline forecast: PM2.5 at t + h = PM2.5 at t + h − 8. |
| **WHO guideline** | WHO 2021 air-quality guideline for PM2.5: 15 µg/m³ as a 24-hour mean, 5 µg/m³ as an annual mean. Used only for context in the EDA. |

## 5. Attribution and licence

- Open-Meteo API data: **CC BY 4.0**. Give credit, link the licence and say what was changed. In
  the report: "Weather and air-quality data by Open-Meteo.com".
- Copernicus line, per Open-Meteo's licence page: "Weather reanalysis, air quality forecasts and
  elevation data from Copernicus Climate Change Service C3S". The air-quality docs also require
  attribution to CAMS.
- ERA5: "Generated using Copernicus Climate Change Service information" (with the year of
  download). Cite Hersbach et al. (2020), doi:10.1002/qj.3803.
- Open-Meteo citation: Zippenfenig, P. (2023). Open-Meteo.com Weather API [Computer software].
  Zenodo.

## 6. Known caveats

1. PM2.5 is **CAMS model output for a ~45 km cell**, not a station measurement. Its seasonal cycle
   is weak (see the EDA).
2. The air-quality and weather cells differ: 105.9° E vs 105.75° E.
3. Open-Meteo's docs table lists CAMS Global as "3-Hourly", but the API returns hourly values.
   **Corrected 30/11/2026:** this holds for PM2.5, PM10, AOD and UV only. Open-Meteo downloads the
   model-level variables CO, NO2, SO2, O3 and dust every 3 h and fills the hours between with a 4-point
   Hermite (Catmull-Rom) curve (open-meteo/open-meteo @ 7e8b503: `Sources/App/Cams/CamsDownload.swift:145-146`
   "multi level variables are only 3 hour"; `CamsDomain.swift:164-169` `.hermite`; `Helper/Interpolation.swift:155-164`).
   In `hanoi_1h.csv`, NO2, SO2 and CO at 04/05/16/17 UTC equal that curve on 100 % of days from 2024 (CO at every
   off-3h hour from 2024-11-13), so those values use source values up to 5 h later. Ozone is not interpolated in
   the file (unexplained). Check: `python tools/check_interpolation.py`. Hourly models drop these inputs
   (`data.INTERPOLATED`). The earlier D2 check (26/11) only tested a *linear* fill and missed this.
   The 3 h file keeps only the 3-hour stamps, which are real source values, so it is not affected.
4. `shortwave_radiation` at a stamp is the mean over the **1 hour** before it, not the 3 hours. A 3 h
   mean would match how precipitation is handled; this is optional and not done.
5. Validation and test PM2.5 levels are higher than train (mean 53.5 / 48.7 vs 41.6 µg/m³).
6. **CAMS fault, 13–16/12/2022 (found 01/12/2026).** From 12 UTC 13/12 to 23 UTC 15/12/2022 (19:00 13/12 –
   06:00 16/12 Hanoi, five whole 12-hour CAMS runs) every CAMS variable collapses: PM2.5 0.3–2 µg/m³, NO2 = 0,
   AOD 0.04, while ERA5 stays normal. PM2.5 is below 3 µg/m³ at no other hour, and the group's file has the same
   60 hours. The CSVs keep the values as downloaded; `data.clean` blanks the rows (`data.CAMS_FAULT`), so every
   window touching them is dropped. Check: `test_data.check_cams_fault`.
7. **CAMS product change, 12/11/2024 12 UTC.** The PM2.5/PM10 ratio jumps from 0.690 to 0.998 at the first run
   of CAMS cycle 49r1, which revised the aerosol diagnostics. Not corrected; reported as a limitation.
