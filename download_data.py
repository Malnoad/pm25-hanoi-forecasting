"""Download Hanoi PM2.5 (CAMS Global) and weather (ERA5) from Open-Meteo, build the modelling datasets.

Run once:  python download_data.py
Rebuild the two datasets from the saved raw files, no download:  python download_data.py --from-raw
Writes:
  data/raw/cams_hourly.csv   hourly air-quality values exactly as the API returns them
  data/raw/era5_hourly.csv   hourly ERA5 weather exactly as the API returns them
  data/hanoi_3h.csv          one row per 3-hour UTC stamp (00, 03, ..., 21), the proposal's dataset
  data/hanoi_1h.csv          one row per hour (hourly rework, 26/11/2026); precipitation = the preceding hour;
                             also has AIR_EXTRA + ERA5_EXTRA (29/11/2026: every variable the API returns
                             for Hanoi, so Task 2 inputs are selected from the full pool)
  data/meta.json             download date, request URLs, grid cells the API snapped to

Why 3 hours: the proposal's choice (6 h / 15 h horizons, CAMS Global listed as "3-Hourly" in the
Open-Meteo docs). Hourly values are genuine model output only for PM2.5, PM10, AOD and UV: Open-Meteo fills
the in-between hours of CO, NO2, SO2, O3 and dust from 3-hourly values (DATA_DICTIONARY.md, caveat 3; the
hourly models drop them). The CSVs keep every value as downloaded, including the 13–16/12/2022 CAMS fault
(caveat 6), which data.clean blanks.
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
# 29/11/2026, Task 2 ("download all, select later"): every other hourly variable that the API accepts and
# that has data for Hanoi (probed one by one). Hourly file only: hanoi_3h.csv keeps the columns Task 1 used.
# Not requested: snow_depth, ammonia and the 6 pollen types (all empty here; pollen/ammonia are CAMS Europe
# only per the docs) and european_aqi / us_aqi (indices derived from the pollutants above).
# boundary_layer_height, total_column_integrated_water_vapour, wet_bulb_temperature_2m, is_day are listed
# in the docs by display name only; the API accepted these parameter names (probe 29/11/2026).
# The docs mark wind_gusts_10m as not available for ERA5, yet the API returns values with models=era5:
# its source is unverified.
AIR_EXTRA = ["carbon_dioxide", "methane", "uv_index", "uv_index_clear_sky"]
ERA5_EXTRA = [
    "apparent_temperature", "pressure_msl", "rain", "snowfall", "weather_code",
    "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
    "direct_radiation", "direct_normal_irradiance", "diffuse_radiation", "sunshine_duration",
    "wind_speed_100m", "wind_direction_100m", "wind_gusts_10m",
    "et0_fao_evapotranspiration", "vapour_pressure_deficit",
    "soil_temperature_0_to_7cm", "soil_temperature_7_to_28cm", "soil_temperature_28_to_100cm",
    "soil_temperature_100_to_255cm", "soil_moisture_0_to_7cm", "soil_moisture_7_to_28cm",
    "soil_moisture_28_to_100cm", "soil_moisture_100_to_255cm",
    "boundary_layer_height", "total_column_integrated_water_vapour", "wet_bulb_temperature_2m", "is_day",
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
    df = air[AIR_VARS].join(era5[ERA5_VARS], how="inner")  # the proposal's columns only
    return df[df.index.hour % 3 == 0]


def to_1h(air: pd.DataFrame, era5: pd.DataFrame) -> pd.DataFrame:
    """Every hour where both sources have a row; values exactly as the API returns them."""
    return air.join(era5, how="inner")


def write_datasets(air: pd.DataFrame, era5: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Write data/hanoi_3h.csv and data/hanoi_1h.csv; return both frames."""
    out = {"3h": to_3h(air, era5), "1h": to_1h(air, era5)}
    for name, df in out.items():
        df.index.name = "time_utc"
        df.to_csv(DATA / f"hanoi_{name}.csv")
    return out


def from_raw() -> None:
    """Rebuild both datasets from data/raw/*.csv (no download); record the 1 h row count in meta.json."""
    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(DATA / "raw" / name, index_col="time", parse_dates=True)

    out = write_datasets(read("cams_hourly.csv"), read("era5_hourly.csv"))
    meta_path = DATA / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.update(rows_3h=len(out["3h"]), rows_1h=len(out["1h"]))
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, df in out.items():
        print(f"{name}: {len(df)} rows ({df.index.min()} .. {df.index.max()}), NaN cells {int(df.isna().sum().sum())}")


def main() -> None:
    (DATA / "raw").mkdir(parents=True, exist_ok=True)
    common = {"latitude": LAT, "longitude": LON, "start_date": START, "end_date": END, "timezone": "GMT"}

    air, air_meta = fetch(AIR_URL, {**common, "hourly": ",".join(AIR_VARS + AIR_EXTRA), "domains": "cams_global"})
    # ERA5 starts one day early so the first 3h precipitation sum has its preceding hours
    era5_start = (date.fromisoformat(START) - timedelta(days=1)).isoformat()
    era5, era5_meta = fetch(ERA5_URL, {**common, "start_date": era5_start,
                                       "hourly": ",".join(ERA5_VARS + ERA5_EXTRA), "models": "era5"})

    air.to_csv(DATA / "raw" / "cams_hourly.csv")
    era5.to_csv(DATA / "raw" / "era5_hourly.csv")

    datasets = write_datasets(air, era5)
    df = datasets["3h"]

    meta = {
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "requested_point": {"latitude": LAT, "longitude": LON},
        "period": {"start": START, "end": END},
        "cams_global": air_meta,
        "era5": era5_meta,
        "attribution": "Air quality: CAMS Global (Copernicus) via Open-Meteo. Weather: ERA5 via Open-Meteo.",
        "rows_3h": len(df),
        "rows_1h": len(datasets["1h"]),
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
    import sys

    if sys.argv[1:] == ["--from-raw"]:
        from_raw()
    else:
        print(f"Open-Meteo download, {date.today()}")
        main()
