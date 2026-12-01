"""Which hourly CAMS columns are interpolated from 3-hourly values (and so use future values)?

Open-Meteo downloads CAMS-global gases 3-hourly and fills the hours in between with a 4-point Catmull-Rom
(Hermite) curve through the values at -3, 0, +3 and +6 h of the segment start (see data.INTERPOLATED for the
source lines). An off-3h value that equals that curve was computed from values up to 5 h after it.

For each column and UTC hour, prints the share of days on which the value equals the curve to within the
file's rounding (0.05 µg/m³; 0.5 for CO, which is stored with no decimals). Genuine hourly data matches on a
few % of days; interpolated hours on ~100 %.

  python tools/check_interpolation.py [data/hanoi_1h.csv] [columns...]
"""
import sys

import numpy as np
import pandas as pd

HOURS = (1, 4, 5, 16, 17, 20)  # 04/05/16/17 UTC = 11/12/23/00 h Hanoi; 01 and 20 UTC as controls
PERIODS = [("2022-08-01", "2022-12-31"), ("2023-01-01", "2023-12-31"), ("2024-01-01", "2024-11-11"),
           ("2024-11-13", "2024-12-31"), ("2025-01-01", "2025-12-31"), ("2026-01-01", "2026-12-31")]


def catmull_rom(p0, p1, p2, p3, t):
    """Uniform Catmull-Rom value between p1 (t = 0) and p2 (t = 1)."""
    return 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)


def matches(s: pd.Series, hour: int, tol: float) -> pd.Series:
    """For each day, whether the value at `hour` UTC equals the Catmull-Rom curve (NaN if a value is missing)."""
    idx = s.index[s.index.hour == hour]
    at = lambda off: s.reindex(idx + pd.Timedelta(hours=off - hour % 3)).to_numpy()
    est = catmull_rom(at(-3), at(0), at(3), at(6), (hour % 3) / 3)
    ok = np.abs(s.reindex(idx).to_numpy() - est) <= tol
    return pd.Series(np.where(np.isfinite(est), ok, np.nan), index=idx)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/hanoi_1h.csv"
    cols = sys.argv[2:] or ["nitrogen_dioxide", "sulphur_dioxide", "carbon_monoxide", "ozone", "pm2_5", "pm10"]
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    for c in cols:
        tol = 0.51 if c == "carbon_monoxide" else 0.051
        m = {h: matches(df[c], h, tol) for h in HOURS}
        for a, b in PERIODS:
            shares = [m[h].loc[a:b].mean() for h in HOURS]
            print(f"{c:17s} {a}..{b}  " + "  ".join(f"{h:02d}UTC {v:4.0%}" for h, v in zip(HOURS, shares)))
