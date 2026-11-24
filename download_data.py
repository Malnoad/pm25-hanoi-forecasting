"""Download Hanoi PM2.5 (CAMS Global) and weather (ERA5) from Open-Meteo, build the 3-hour dataset.

Run once:  python download_data.py
Writes:
  data/raw/cams_hourly.csv   hourly air-quality values exactly as the API returns them
  data/raw/era5_hourly.csv   hourly ERA5 weather exactly as the API returns them
  data/hanoi_3h.csv          one row per 3-hour UTC stamp (00, 03, ..., 21), the modelling dataset
  data/meta.json             download date, request URLs, grid cells the API snapped to

Why 3 hours: the proposal's choice (6 h / 15 h horizons, CAMS Global listed as "3-Hourly" in the
Open-Meteo docs). Note: Open-Meteo's source code stores CAMS Global hourly, and the in-between hours
are not interpolations, so they look like genuine model output (see DATA_DICTIONARY.md, caveat 3).
Weather is taken at the same stamps; precipitation is summed over the 3 hours ending at each stamp
(Open-Meteo precipitation at hour h is the sum over the preceding hour, so we sum h-2, h-1, h).
"""

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

LAT, LON = 21.03, 105.85  # central Hanoi
START, END = "2022-08-04", "2026-10-31"  # first CAMS Global record for Hanoi .. end of study period

AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
ERA5_URL = "https://archive-api.open-meteo.com/v1/archive"

AIR_VARS = [
    "pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide",
    "sulphur_dioxide", "ozone", "dust", "aerosol_optical_depth",
]
ERA5_VARS = [
    "temperature_2m", "dew_point_2m", "relative_humidity_2m", "cloud_cover", "precipitation",
    "surface_pressure", "wind_speed_10m", "wind_direction_10m", "shortwave_radiation",
]

DATA = Path(__file__).parent / "data"


def fetch(url: str, params: dict) -> tuple[pd.DataFrame, dict]:
    """Call one Open-Meteo endpoint; return the hourly table (UTC index) and the response header."""
    r = requests.get(url, params=params, timeout=120)
    r.raise_for_status()
    body = r.json()
    hourly = body.pop("hourly")
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.set_index("time"), {"url": r.url, **{k: v for k, v in body.items() if k != "hourly_units"},
                                  "units": body.get("hourly_units", {})}


def to_3h(air: pd.DataFrame, era5: pd.DataFrame) -> pd.DataFrame:
    """Keep the 3-hour UTC stamps; sum precipitation over the 3 hours ending at each stamp."""
    era5 = era5.copy()
    # rolling over a time window, so a missing hour can't silently shift the sum
    era5["precipitation"] = era5["precipitation"].rolling("3h", min_periods=3).sum()
    df = air.join(era5, how="inner")
    return df[df.index.hour % 3 == 0]


def main() -> None:
    (DATA / "raw").mkdir(parents=True, exist_ok=True)
    common = {"latitude": LAT, "longitude": LON, "start_date": START, "end_date": END, "timezone": "GMT"}

    air, air_meta = fetch(AIR_URL, {**common, "hourly": ",".join(AIR_VARS), "domains": "cams_global"})
    # ERA5 starts one day early so the first 3h precipitation sum has its preceding hours
    era5_start = (date.fromisoformat(START) - timedelta(days=1)).isoformat()
    era5, era5_meta = fetch(ERA5_URL, {**common, "start_date": era5_start,
                                       "hourly": ",".join(ERA5_VARS), "models": "era5"})

    air.to_csv(DATA / "raw" / "cams_hourly.csv")
    era5.to_csv(DATA / "raw" / "era5_hourly.csv")

    df = to_3h(air, era5)
    df.index.name = "time_utc"
    df.to_csv(DATA / "hanoi_3h.csv")

    meta = {
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "requested_point": {"latitude": LAT, "longitude": LON},
        "period": {"start": START, "end": END},
        "cams_global": air_meta,
        "era5": era5_meta,
        "attribution": "Air quality: CAMS Global (Copernicus) via Open-Meteo. Weather: ERA5 via Open-Meteo.",
        "rows_3h": len(df),
    }
    (DATA / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # quick report
    print(f"CAMS cell {air_meta['latitude']}, {air_meta['longitude']} | "
          f"ERA5 cell {era5_meta['latitude']}, {era5_meta['longitude']}")
    print(f"hourly rows: CAMS {len(air)}, ERA5 {len(era5)} | 3h rows: {len(df)} "
          f"({df.index.min()} .. {df.index.max()})")
    expected = pd.date_range(df.index.min(), df.index.max(), freq="3h")
    print(f"missing 3h stamps: {len(expected.difference(df.index))}")
    print("NaN per column:\n" + df.isna().sum()[lambda s: s > 0].to_string() if df.isna().any().any()
          else "no NaN values")
    print(df["pm2_5"].describe().round(1).to_string())


if __name__ == "__main__":
    print(f"Open-Meteo download, {date.today()}")
    main()
