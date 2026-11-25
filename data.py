"""Data pipeline for Task 1 + 2: clean → features → train-only normalization → sliding windows.

Typical use:
    from data import load_dataset, to_ugm3
    ds = load_dataset(lookback=16, horizons=(2,))          # Task 1
    ds = load_dataset(lookback=16, horizons=range(1, 6))   # Task 2
    ds["train"].X, ds["train"].y, ds["stats"]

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

# split by forecast origin t (UTC). A window's targets must stay inside its origin's split.
SPLITS = {
    "train": (pd.Timestamp("2022-08-01", tz="UTC"), pd.Timestamp("2024-12-31 21:00", tz="UTC")),
    "val": (pd.Timestamp("2025-01-01", tz="UTC"), pd.Timestamp("2025-09-30 21:00", tz="UTC")),
    "test": (pd.Timestamp("2025-10-01", tz="UTC"), pd.Timestamp("2026-10-31 21:00", tz="UTC")),
}
MAX_FFILL_STEPS = 2  # proposal 3.1: gaps of ≤ 2 steps filled with the previous value

PHYSICAL_RANGE = {"relative_humidity_2m": (0, 100), "cloud_cover": (0, 100), "wind_direction_10m": (0, 360)}
NON_NEGATIVE = POLLUTION + ["precipitation", "shortwave_radiation", "wind_speed_10m"]


# ---------------------------------------------------------------- loading and cleaning

def load_raw(path: Path = DATA / "hanoi_3h.csv") -> pd.DataFrame:
    """Read the 3-hour CSV written by download_data.py (UTC index)."""
    return pd.read_csv(path, index_col="time_utc", parse_dates=True)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Put rows on a regular 3 h grid; forward-fill gaps of ≤ 2 steps; longer gaps stay fully NaN (S6, S7).

    Windows touching a remaining NaN are dropped later by make_windows.
    """
    assert raw.index.is_monotonic_increasing and not raw.index.duplicated().any(), "unsorted or duplicate stamps"
    assert (raw.index.hour % 3 == 0).all() and (raw.index.minute == 0).all(), "rows off the 3 h UTC stamps"
    grid = pd.date_range(raw.index[0], raw.index[-1], freq=STEP)
    df = raw.reindex(grid)
    df.index.name = raw.index.name
    filled = df.ffill(limit=MAX_FFILL_STEPS)  # past values only, never interpolation (S6)
    for c in df.columns:  # proposal 3.1: a gap longer than 2 steps is not filled at all
        na = df[c].isna()
        gap_len = na.groupby((~na).cumsum()).transform("sum")
        filled.loc[na & (gap_len > MAX_FFILL_STEPS), c] = np.nan
    df = filled

    for c in NON_NEGATIVE:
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
    """Raw columns → all 23 candidate columns. PM2.5 enters as log1p, the same space as the target."""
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
    return out[FEATURES_ALL]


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


def fit_stats(feat: pd.DataFrame) -> Stats:
    """Mean/std of every column over the train period only (rows up to the train end)."""
    train = feat.loc[: SPLITS["train"][1]]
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
    that. Chosen 24/11/2026 from exp_bias.py (val). 1.0 = no correction.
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
    lag_day      (N, H)     normalized log1p PM2.5 at origin + h − 8 (same time yesterday; past, S5)
    time_future  (N, H, 6)  calendar features of the target stamps (known in advance, S4)
    origin       (N,)       origin timestamps (UTC)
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


def make_windows(norm: pd.DataFrame, raw_pm: pd.Series, split: str, lookback: int = 16,
                 horizons=(2,), features: list[str] = FEATURES) -> Windows:
    """Cut sliding windows whose origin lies in `split` and whose targets don't leave it.

    norm:   normalized feature frame on the regular 3 h grid (from `normalize`)
    raw_pm: PM2.5 in µg/m³ on the same grid (for y_ugm3)
    """
    horizons = tuple(int(h) for h in horizons)
    assert min(horizons) >= 1, "targets must lie after the origin"
    assert max(horizons) < STEPS_PER_DAY, "lag_day needs lag 8 > every horizon (S5)"
    assert norm.index.equals(raw_pm.index)
    T, H = len(norm), max(horizons)
    times = norm.index
    a, b = SPLITS[split]

    values = norm[features].to_numpy(np.float32)
    target = norm[TARGET].to_numpy(np.float32)
    row_ok = ~np.isnan(values).any(axis=1)

    # an origin i is usable if inputs i-L+1..i, targets i+h and the day lag exist and are complete
    first = max(lookback - 1, STEPS_PER_DAY - min(horizons))
    idx = np.arange(first, T - H)
    idx = idx[(times[idx] >= a) & (times[idx] <= b) & (times[idx + H] <= b)]  # targets stay in split
    ok_inputs = np.lib.stride_tricks.sliding_window_view(row_ok, lookback)[idx - lookback + 1].all(axis=1)
    ok_targets = np.stack([row_ok[idx + h] & row_ok[idx + h - STEPS_PER_DAY] for h in horizons], 1).all(axis=1)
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
        lag_day=target[tgt_idx - STEPS_PER_DAY],
        time_future=cal[tgt_idx].astype(np.float32),
        origin=times[idx],
        features=list(features),
        horizons=horizons,
    )


def load_dataset(lookback: int = 16, horizons=(2,), features: list[str] = FEATURES,
                 path: Path = DATA / "hanoi_3h.csv") -> dict:
    """Full pipeline → {"train": Windows, "val": Windows, "test": Windows, "stats": Stats}."""
    df = clean(load_raw(path))
    stats = fit_stats(add_features(df))
    norm = normalize(add_features(df), stats)
    out = {s: make_windows(norm, df[TARGET], s, lookback, horizons, features) for s in SPLITS}
    out["stats"] = stats
    return out


if __name__ == "__main__":
    for hz in [(2,), tuple(range(1, 6))]:
        ds = load_dataset(horizons=hz)
        print(f"horizons {hz}: " + ", ".join(f"{s} X{ds[s].X.shape} y{ds[s].y.shape}" for s in SPLITS))
    ds["stats"].save(DATA / "stats.json")
    print("saved", DATA / "stats.json")
