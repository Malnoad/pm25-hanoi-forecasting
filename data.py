"""Data pipeline: clean → features → train-only normalization → sliding windows.

Typical use (hourly grid, the one every model uses):
    from data import INPUT_SETS_1H, load_dataset, to_ugm3
    ds = load_dataset(lookback=24, horizons=range(1, 6), features=INPUT_SETS_1H["f18"][1], grid="1h")  # Task 2
    ds = load_dataset(lookback=24, horizons=(2,), features=INPUT_SETS_1H["f18"][1], grid="1h")  # t + 2 screening
    ds["train"].X, ds["train"].y, ds["stats"]

Two time grids (GRIDS): "1h" = every hour, split by Hanoi dates (train 08/2022–12/2024, val 01–06/2025, test
07–12/2025, extra test 01–10/2026); "3h" = the 3-hour UTC stamps of the original proposal, still used by the
EDA and by the rule checks in test_data.py. Horizons and lookback are counted in steps of the chosen grid.

Rules from FEATURE_RULES.md enforced here (and checked in test_data.py):
  S1 time split by forecast origin · S2 stats from train rows only · S3 inputs end at origin t
  S4 decoder-side data = calendar features of target stamps only · S5 lags only if lag > horizon
  S6 backward-only gap filling · S7 assertions after cleaning · S8 single inverse `to_ugm3`
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
STEP = pd.Timedelta(hours=3)
STEPS_PER_DAY = 8

TARGET = "pm2_5"
POLLUTION = ["pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide", "sulphur_dioxide", "ozone", "dust",
             "aerosol_optical_depth"]
WEATHER = ["temperature_2m", "dew_point_2m", "relative_humidity_2m", "cloud_cover", "precipitation",
           "surface_pressure", "shortwave_radiation", "wind_u", "wind_v"]
TIME = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]
FEATURES_ALL = POLLUTION + WEATHER + TIME  # the proposal's 23 inputs
# Decided 25/11/2026 from E3 (val NSE: linear 0.46 -> 0.50, LSTM+Att 0.44 -> 0.50): dust is zero in 80 % of
# steps and pm10 has rho = 0.99 with pm2_5. Default model inputs are the remaining 21.
DROPPED = ["dust", "pm10"]
FEATURES = [f for f in FEATURES_ALL if f not in DROPPED]

# Task 2 input sets (Lam, 29/11/2026: download all, then select; compared on validation). Hourly file only.
# EXTRA = every other downloaded variable that is complete for 08/2022–10/2026 and usable as a number.
# Left out of the pool: snowfall (always 0), weather_code (a category code), is_day (= hour of day),
# wind_direction_100m (raw angle), carbon_dioxide / methane (empty before 26/10/2024) and
# boundary_layer_height / total_column_integrated_water_vapour (empty 01–06/2024, inside train: they would
# remove those windows and break the shared-window comparison).
EXTRA = ["uv_index", "uv_index_clear_sky",
         "apparent_temperature", "wet_bulb_temperature_2m", "vapour_pressure_deficit", "pressure_msl", "rain",
         "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
         "direct_radiation", "direct_normal_irradiance", "diffuse_radiation", "sunshine_duration",
         "et0_fao_evapotranspiration", "wind_speed_10m", "wind_speed_100m", "wind_gusts_10m",
         "soil_temperature_0_to_7cm", "soil_temperature_7_to_28cm", "soil_temperature_28_to_100cm",
         "soil_temperature_100_to_255cm", "soil_moisture_0_to_7cm", "soil_moisture_7_to_28cm",
         "soil_moisture_28_to_100cm", "soil_moisture_100_to_255cm"]
FEATURES_15 = ["pm2_5", "pm10", "nitrogen_dioxide", "temperature_2m", "relative_humidity_2m", "surface_pressure",
               "wind_speed_10m", "wind_speed_100m", "precipitation"] + TIME  # the group's Task 1 set
FEATURES_EVERY = POLLUTION + WEATHER + EXTRA + TIME  # the whole pool: 49 inputs

# Hourly file only: CAMS-global variables that Open-Meteo downloads 3-hourly (model levels) and fills to hourly
# with a 4-point Hermite / Catmull-Rom curve, so an off-3h value uses source values up to 5 h later.
# Source: open-meteo/open-meteo @ 7e8b503, Sources/App/Cams/CamsDomain.swift getCamsGlobalMeta()
# (isMultiLevel = true for co, no2, so2, dust, go3), CamsDownload.swift:145-146 ("multi level variables are
# only 3 hour"), CamsDomain.swift:164-169 (.hermite) and Helper/Interpolation.swift:155-164.
# Data check (scratch interp check, 29-30/11): NO2, SO2, CO equal the Catmull-Rom curve at 04/05/16/17 UTC on
# 100 % of days from 2024 (CO at every off-3h hour from 2024-11-13); dust matches at all hours (mostly zeros).
# Ozone is listed as 3-hourly in the code but its hourly values are not interpolated in our file (unexplained),
# so it is kept. Task 2 sets drop these 4 (decided 30/11, lead on Lam's request "rerun without NO2").
INTERPOLATED = ["carbon_monoxide", "nitrogen_dioxide", "sulphur_dioxide", "dust"]


def without_interpolated(features: list[str]) -> list[str]:
    """`features` minus the interpolated CAMS gases (and dust) above."""
    return [f for f in features if f not in INTERPOLATED]


# Hourly input sets shared by Task 1 and Task 2 (01/12/2026: Task 1 picks one on val in its E3, Task 2 inherits
# it). Each drops INTERPOLATED: the group's 15 → 14, our 3 h Task 1 set 21 → 18, the whole pool 49 → 45.
_F14, _F18, _FALL = (without_interpolated(f) for f in (FEATURES_15, FEATURES, FEATURES_EVERY))
INPUT_SETS_1H = {"f14": (f"{len(_F14)} (group Task 1 set without NO2)", _F14),
                 "f18": (f"{len(_F18)} (our 3 h Task 1 set without CO, NO2, SO2)", _F18),
                 "fall": (f"all {len(_FALL)}", _FALL)}

# split by forecast origin t (UTC). A window's targets must stay inside its origin's split.
SPLITS = {
    "train": (pd.Timestamp("2022-08-01", tz="UTC"), pd.Timestamp("2024-12-31 21:00", tz="UTC")),
    "val": (pd.Timestamp("2025-01-01", tz="UTC"), pd.Timestamp("2025-09-30 21:00", tz="UTC")),
    "test": (pd.Timestamp("2025-10-01", tz="UTC"), pd.Timestamp("2026-10-31 21:00", tz="UTC")),
}


def _hanoi(stamp: str) -> pd.Timestamp:
    """Hanoi local time (UTC+7, no daylight saving) → UTC timestamp."""
    return (pd.Timestamp(stamp) - pd.Timedelta(hours=7)).tz_localize("UTC")


# Hourly grid: split of the other repo (train ≤ 2024, val 01–06/2025, test 07–12/2025, extra 01–10/2026),
# boundaries at Hanoi midnight. Origins and targets must stay inside one split, as for 3 h.
SPLITS_1H = {
    "train": (pd.Timestamp("2022-08-01", tz="UTC"), _hanoi("2024-12-31 23:00")),
    "val": (_hanoi("2025-01-01 00:00"), _hanoi("2025-06-30 23:00")),
    "test": (_hanoi("2025-07-01 00:00"), _hanoi("2025-12-31 23:00")),
    "test2026": (_hanoi("2026-01-01 00:00"), _hanoi("2026-10-31 23:00")),
}


@dataclass(frozen=True)
class Grid:
    """A time grid: the CSV it reads (from download_data.py), its step in hours and its split."""
    name: str
    path: Path
    hours: int
    splits: dict

    @property
    def step(self) -> pd.Timedelta:
        return pd.Timedelta(hours=self.hours)

    @property
    def steps_per_day(self) -> int:
        return 24 // self.hours


GRIDS = {"3h": Grid("3h", DATA / "hanoi_3h.csv", 3, SPLITS),
         "1h": Grid("1h", DATA / "hanoi_1h.csv", 1, SPLITS_1H)}
MAX_FFILL_STEPS = 2  # proposal 3.1: gaps of ≤ 2 steps filled with the previous value
# CAMS fault (found 01/12/2026): from 12 UTC 13/12/2022 to 23 UTC 15/12/2022 (19:00 13/12 – 06:00 16/12 Hanoi,
# five whole 12-hour CAMS runs) every CAMS variable collapses (PM2.5 0.3–2 µg/m³, NO2 = 0, AOD 0.04) while ERA5
# stays normal. PM2.5 is below 3 µg/m³ at no other hour; the group's file has the same 60 hours. `clean` blanks
# these rows, so every window touching them is dropped (hourly train: Task 1 −85, Task 2 −88 of ~21,100).
CAMS_FAULT = (pd.Timestamp("2022-12-13 12:00", tz="UTC"), pd.Timestamp("2022-12-15 23:00", tz="UTC"))

PHYSICAL_RANGE = {"relative_humidity_2m": (0, 100), "cloud_cover": (0, 100), "wind_direction_10m": (0, 360)}
NON_NEGATIVE = POLLUTION + ["precipitation", "shortwave_radiation", "rain", "wind_speed_10m", "wind_speed_100m",
                             "wind_gusts_10m", "uv_index", "uv_index_clear_sky", "direct_radiation",
                             "diffuse_radiation", "sunshine_duration", "boundary_layer_height"]


# ---------------------------------------------------------------- loading and cleaning

def load_raw(path: Path = DATA / "hanoi_3h.csv") -> pd.DataFrame:
    """Read a CSV written by download_data.py (hanoi_3h.csv or hanoi_1h.csv, UTC index)."""
    return pd.read_csv(path, index_col="time_utc", parse_dates=True)


def clean(raw: pd.DataFrame, grid: Grid = GRIDS["3h"]) -> pd.DataFrame:
    """Put rows on the regular grid; forward-fill gaps of ≤ 2 steps; longer gaps stay fully NaN (S6, S7);
    blank the CAMS_FAULT hours.

    Windows touching a remaining NaN are dropped later by make_windows.
    """
    assert raw.index.is_monotonic_increasing and not raw.index.duplicated().any(), "unsorted or duplicate stamps"
    assert (raw.index.hour % grid.hours == 0).all() and (raw.index.minute == 0).all(), \
        f"rows off the {grid.name} UTC stamps"
    stamps = pd.date_range(raw.index[0], raw.index[-1], freq=grid.step)
    df = raw.reindex(stamps)
    df.index.name = raw.index.name
    filled = df.ffill(limit=MAX_FFILL_STEPS)  # past values only, never interpolation (S6)
    for c in df.columns:  # proposal 3.1: a gap longer than 2 steps is not filled at all
        na = df[c].isna()
        gap_len = na.groupby((~na).cumsum()).transform("sum")
        filled.loc[na & (gap_len > MAX_FFILL_STEPS), c] = np.nan
    df = filled
    df.loc[CAMS_FAULT[0]:CAMS_FAULT[1]] = np.nan  # whole rows, after filling so nothing is carried into them

    for c in (c for c in NON_NEGATIVE if c in df.columns):  # extras exist in the hourly file only
        assert (df[c].dropna() >= 0).all(), f"negative values in {c}"
    for c, (lo, hi) in PHYSICAL_RANGE.items():
        assert df[c].dropna().between(lo, hi).all(), f"{c} outside [{lo}, {hi}]"
    return df


# ---------------------------------------------------------------- features

def calendar_features(times: pd.DatetimeIndex) -> np.ndarray:
    """sin/cos of Hanoi local hour, day of week, day of year → (len(times), 6). Known in advance (S4)."""
    local = (times + pd.Timedelta(hours=7)).tz_localize(None)  # Hanoi = UTC+7, no daylight saving
    parts = [(local.hour.to_numpy(), 24), (local.dayofweek.to_numpy(), 7), (local.dayofyear.to_numpy() - 1, 365.25)]
    cols = []
    for value, period in parts:
        angle = 2 * np.pi * value / period
        cols += [np.sin(angle), np.cos(angle)]
    return np.stack(cols, axis=1)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw columns → the 23 candidate columns (+ EXTRA when the file has them, i.e. hourly).
    PM2.5 enters as log1p, the same space as the target."""
    out = pd.DataFrame(index=df.index)
    for c in POLLUTION:
        out[c] = df[c]
    out[TARGET] = np.log1p(df[TARGET])
    for c in WEATHER[:-2]:
        out[c] = df[c]
    # wind direction is where the wind comes FROM (meteorological), so the vector points the other way
    theta = np.deg2rad(df["wind_direction_10m"])
    out["wind_u"] = -df["wind_speed_10m"] * np.sin(theta)  # + = blowing towards east
    out["wind_v"] = -df["wind_speed_10m"] * np.cos(theta)  # + = blowing towards north
    out[TIME] = calendar_features(df.index)
    extra = [c for c in EXTRA if c in df.columns]
    out[extra] = df[extra]
    return out[FEATURES_ALL + extra]


# ---------------------------------------------------------------- normalization (S2)

@dataclass
class Stats:
    """Per-column mean/std fitted on train rows. `mean[TARGET]` / `std[TARGET]` are in log1p space."""
    mean: dict[str, float]
    std: dict[str, float]

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"mean": self.mean, "std": self.std}, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Stats":
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(d["mean"], d["std"])


def fit_stats(feat: pd.DataFrame, splits: dict = SPLITS) -> Stats:
    """Mean/std of every column over the train period only (rows up to the train end)."""
    train = feat.loc[: splits["train"][1]]
    std = train.std()
    assert (std > 0).all(), f"constant columns in train: {list(std[std == 0].index)}"
    return Stats(train.mean().to_dict(), std.to_dict())


def normalize(feat: pd.DataFrame, stats: Stats) -> pd.DataFrame:
    cols = list(feat.columns)
    return (feat - pd.Series(stats.mean)[cols]) / pd.Series(stats.std)[cols]


def to_ugm3(y_norm: np.ndarray, stats: Stats, smear=1.0) -> np.ndarray:
    """Normalized log target → PM2.5 in µg/m³. The only inverse transform used anywhere (S8).

    smear: Duan's smearing factor(s) from `smearing_factor` (scalar or one per horizon). Converting a
    log-space mean back with expm1 under-predicts; multiplying exp(·) by mean(exp(residual)) corrects
    that. Chosen 24/11/2026 on validation (PLAN.md decision log). 1.0 = no correction.
    """
    z = np.asarray(y_norm) * stats.std[TARGET] + stats.mean[TARGET]
    smear = np.asarray(smear)
    return smear * np.expm1(z) + (smear - 1)  # = exp(z) * smear - 1, precise near 0


def smearing_factor(pred_norm: np.ndarray, y_norm: np.ndarray, stats: Stats) -> np.ndarray:
    """mean(exp(log residual)) per horizon column, from TRAIN predictions only (S2)."""
    resid = (np.asarray(y_norm) - np.asarray(pred_norm).reshape(np.shape(y_norm))) * stats.std[TARGET]
    return np.exp(resid).mean(axis=0)


# ---------------------------------------------------------------- windows (S1, S3, S4, S5)

@dataclass
class Windows:
    """Samples for one split. N windows, L lookback steps, F features, H horizons.

    X            (N, L, F)  inputs, rows origin-L+1 … origin (normalized)
    y            (N, H)     targets, normalized log1p PM2.5 at origin + h
    y_ugm3       (N, H)     same targets in µg/m³ (for metrics)
    pm_now       (N,)       normalized log1p PM2.5 at the origin (decoder start value)
    lag_day      (N, H)     normalized log1p PM2.5 at origin + h − 1 day (same time yesterday; past, S5)
    time_future  (N, H, 6)  calendar features of the target stamps (known in advance, S4)
    origin       (N,)       origin timestamps (UTC)
    step_hours   int        hours per step of the grid (3 or 1)
    """
    X: np.ndarray
    y: np.ndarray
    y_ugm3: np.ndarray
    pm_now: np.ndarray
    lag_day: np.ndarray
    time_future: np.ndarray
    origin: pd.DatetimeIndex
    features: list[str]
    horizons: tuple[int, ...]
    step_hours: int = 3


def make_windows(norm: pd.DataFrame, raw_pm: pd.Series, split: str, lookback: int = 16,
                 horizons=(2,), features: list[str] = FEATURES, grid: Grid = GRIDS["3h"]) -> Windows:
    """Cut sliding windows whose origin lies in `split` and whose targets don't leave it.

    norm:   normalized feature frame on the regular grid (from `normalize`)
    raw_pm: PM2.5 in µg/m³ on the same grid (for y_ugm3)
    """
    horizons = tuple(int(h) for h in horizons)
    day = grid.steps_per_day
    assert min(horizons) >= 1, "targets must lie after the origin"
    assert max(horizons) < day, "lag_day needs a one-day lag > every horizon (S5)"
    assert norm.index.equals(raw_pm.index)
    T, H = len(norm), max(horizons)
    times = norm.index
    a, b = grid.splits[split]

    values = norm[features].to_numpy(np.float32)
    target = norm[TARGET].to_numpy(np.float32)
    row_ok = ~np.isnan(values).any(axis=1)

    # an origin i is usable if inputs i-L+1..i, targets i+h and the day lag exist and are complete
    first = max(lookback - 1, day - min(horizons))
    idx = np.arange(first, T - H)
    idx = idx[(times[idx] >= a) & (times[idx] <= b) & (times[idx + H] <= b)]  # targets stay in split
    ok_inputs = np.lib.stride_tricks.sliding_window_view(row_ok, lookback)[idx - lookback + 1].all(axis=1)
    ok_targets = np.stack([row_ok[idx + h] & row_ok[idx + h - day] for h in horizons], 1).all(axis=1)
    idx = idx[ok_inputs & ok_targets]

    win = np.lib.stride_tricks.sliding_window_view(values, lookback, axis=0)  # (T-L+1, F, L)
    X = win[idx - lookback + 1].transpose(0, 2, 1)
    tgt_idx = idx[:, None] + np.array(horizons)[None, :]
    cal = calendar_features(times)
    return Windows(
        X=np.ascontiguousarray(X),
        y=target[tgt_idx],
        y_ugm3=raw_pm.to_numpy(np.float32)[tgt_idx],
        pm_now=target[idx],
        lag_day=target[tgt_idx - day],
        time_future=cal[tgt_idx].astype(np.float32),
        origin=times[idx],
        features=list(features),
        horizons=horizons,
        step_hours=grid.hours,
    )


def load_dataset(lookback: int = 16, horizons=(2,), features: list[str] = FEATURES, grid: str = "3h",
                 path: Path | None = None) -> dict:
    """Full pipeline → {<split>: Windows for every split of the grid, "stats": Stats}.

    3h splits: train / val / test. 1h splits: train / val / test / test2026.
    """
    g = GRIDS[grid]
    df = clean(load_raw(path or g.path), g)
    stats = fit_stats(add_features(df), g.splits)
    norm = normalize(add_features(df), stats)
    out = {s: make_windows(norm, df[TARGET], s, lookback, horizons, features, g) for s in g.splits}
    out["stats"] = stats
    return out


if __name__ == "__main__":
    for hz in [(2,), tuple(range(1, 6))]:  # hourly windows on the 18-input set
        ds = load_dataset(lookback=24, horizons=hz, features=INPUT_SETS_1H["f18"][1], grid="1h")
        print(f"horizons {hz}: " + ", ".join(f"{s} X{ds[s].X.shape} y{ds[s].y.shape}" for s in SPLITS_1H))
