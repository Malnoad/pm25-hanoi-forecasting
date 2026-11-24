"""Generate eda.ipynb from cell sources (keeps notebook JSON out of hand editing), then execute it.

Run from the repo root:  python tools/build_eda.py
Edit the analysis here and the findings text in tools/eda_findings.md, not in the notebook.
"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
FINDINGS = (Path(__file__).parent / "eda_findings.md").read_text(encoding="utf-8")

cells: list = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# EDA: Hanoi PM2.5 and weather, 3-hour steps (Task 1 + 2)

**Goal.** Describe the dataset built by `download_data.py` before any modelling: its coverage and
quality, how PM2.5 behaves (level, skew, seasons, daily cycle, memory), how the inputs relate to the
target, and whether the train / validation / test periods look alike.

**Data.** `data/hanoi_3h.csv`: one row per 3-hour UTC stamp (00, 03, …, 21 UTC = 07, 10, 13, 16,
19, 22, 01, 04 Hanoi time). Air quality comes from CAMS Global and weather from ERA5, both through
Open-Meteo. Every column is defined in `DATA_DICTIONARY.md`.

**Rule for this notebook.** Purely descriptive views of the target may use all periods. Anything
that could steer feature or model choices (correlations, feature relationships) uses the
**train period only**, so the test set stays unseen.
""")

md("## 0. Setup")
code("""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from scipy.interpolate import PchipInterpolator

DATA, FIG = Path("data"), Path("figures/eda")
FIG.mkdir(parents=True, exist_ok=True)

# split boundaries from the proposal (section 3.1, step 5)
SPLITS = {"train": ("2022-08", "2024-12"), "val": ("2025-01", "2025-09"), "test": ("2025-10", "2026-10")}

# colours: reference categorical palette (slots 1-4) + neutral inks
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
     "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#8a8984", "grid": "#e4e3df"}
SPLIT_COLOR = {"train": C["blue"], "val": C["orange"], "test": C["aqua"]}
DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#184f95", "#f0efec", "#e34948"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10, "axes.titlesize": 11,
    "axes.edgecolor": C["muted"], "axes.labelcolor": C["ink2"], "xtick.color": C["ink2"],
    "ytick.color": C["ink2"], "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.axisbelow": True,
})

def save(fig, name):
    \"\"\"Save a figure to figures/eda/<name>.png for the report.\"\"\"
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
""")

code("""
df = pd.read_csv(DATA / "hanoi_3h.csv", index_col="time_utc", parse_dates=True)
meta = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
UNITS = {**meta["cams_global"]["units"], **meta["era5"]["units"]}
VARS = [c for c in df.columns]                      # 17 raw columns
POLL, WX = VARS[:8], VARS[8:]

# Hanoi is UTC+7 all year (no daylight saving)
local = (df.index + pd.Timedelta(hours=7)).tz_localize(None)
df["hour_local"], df["month"], df["dow"] = local.hour, local.month, local.dayofweek
df["date_local"] = local.normalize()
df["season"] = pd.Series(local.month, index=df.index).map(
    {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
     6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"})
df["split"] = None
for name, (a, b) in SPLITS.items():
    df.loc[a:b, "split"] = name
train = df[df.split == "train"]
print(f"downloaded {meta['downloaded_at']} | CAMS cell {meta['cams_global']['latitude']}, "
      f"{meta['cams_global']['longitude']} | ERA5 cell {meta['era5']['latitude']}, {meta['era5']['longitude']}")
df[VARS].head()
""")

md("## 1. Coverage and data quality")
code("""
steps = df.index.to_series().diff().value_counts()
quality = pd.DataFrame({
    "rows": [len(df)], "first": [df.index.min()], "last": [df.index.max()],
    "step sizes": [dict(steps.astype(int))], "duplicate stamps": [df.index.duplicated().sum()],
    "missing values": [int(df[VARS].isna().sum().sum())],
})
quality.T
""")

code("""
# physical plausibility and stuck-value checks per column
def longest_constant_run(s):
    runs = (s.diff() != 0).cumsum()
    return int(s.groupby(runs).size().max())

limits = {"relative_humidity_2m": (0, 100), "cloud_cover": (0, 100), "wind_direction_10m": (0, 360)}
checks = pd.DataFrame({
    "unit": [UNITS[c] or "–" for c in VARS],
    "min": df[VARS].min(), "max": df[VARS].max(),
    "negatives": (df[VARS] < 0).sum(),
    "zeros": (df[VARS] == 0).sum(),
    "longest constant run (steps)": [longest_constant_run(df[c]) for c in VARS],
    "out of physical range": [int(((df[c] < limits[c][0]) | (df[c] > limits[c][1])).sum()) if c in limits else 0
                              for c in VARS],
}, index=VARS)
checks.round(2)
""")

code("""
split_sizes = df.groupby("split", sort=False).size().rename("3h steps").to_frame()
split_sizes["from"] = df.groupby("split", sort=False).apply(lambda g: g.index.min().date())
split_sizes["to"] = df.groupby("split", sort=False).apply(lambda g: g.index.max().date())
split_sizes
""")

md("## 2. Summary statistics")
code("""
summary = df[VARS].describe(percentiles=[.05, .25, .5, .75, .95]).T
summary.insert(0, "unit", [UNITS[c] or "–" for c in VARS])
summary["skew"] = df[VARS].skew()
summary.drop(columns="count").round(2)
""")

md("## 3. The target: PM2.5")
md("### 3.1 Whole series and the three periods")
code("""
pm = df["pm2_5"]
fig, ax = plt.subplots(figsize=(11, 3.6))
for name, (a, b) in SPLITS.items():
    seg = df.loc[a:b]
    ax.axvspan(seg.index.min(), seg.index.max(), color=SPLIT_COLOR[name], alpha=0.07, lw=0)
    ax.text(seg.index.min(), 1.02, f" {name}", transform=ax.get_xaxis_transform(),
            color=C["ink2"], fontsize=9, va="bottom")
ax.plot(pm.index, pm, color=C["muted"], lw=0.4, alpha=0.6, label="3-hour value")
ax.plot(pm.index, pm.rolling("7D").mean(), color=C["blue"], lw=1.6, label="7-day rolling mean")
ax.set_ylabel("PM2.5 (µg/m³)")
ax.set_title("PM2.5 at the Hanoi grid cell, Aug 2022 – Oct 2026", loc="left", pad=16)
ax.legend(loc="lower right", bbox_to_anchor=(1, 1.06), ncols=2)
save(fig, "01_pm25_timeseries")
""")

code("""
# WHO 2021 air-quality guideline levels for PM2.5: 15 µg/m³ (24-hour mean), 5 µg/m³ (annual mean)
daily = df.groupby("date_local")["pm2_5"].mean()
yearly = df.groupby(df["date_local"].dt.year)["pm2_5"].agg(["mean", "count"])
yearly["days"] = (yearly["count"] / 8).round().astype(int)
print(f"days with mean > 15 µg/m³: {(daily > 15).mean():.1%} of {len(daily)} days")
yearly.drop(columns="count").round(1).rename(columns={"mean": "mean PM2.5 (µg/m³)"})
""")

md("### 3.2 Distribution: raw vs log(1 + PM2.5)")
code("""
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for ax, (x, label) in zip(axes, [(pm, "PM2.5 (µg/m³)"), (np.log1p(pm), "log(1 + PM2.5)")]):
    ax.hist(x, bins=60, color=C["blue"], edgecolor="white", linewidth=0.4)
    ax.set_xlabel(label); ax.set_ylabel("3-hour steps")
    ax.set_title(f"skew = {stats.skew(x):.2f}", loc="left")
fig.suptitle("PM2.5 is right-skewed; the log transform makes it close to symmetric", x=0.01, ha="left")
fig.tight_layout()
save(fig, "02_pm25_distribution")
""")

md("### 3.3 Seasonal cycle")
code("""
fig, ax = plt.subplots(figsize=(10, 3.6))
groups = [df.loc[df.month == m, "pm2_5"] for m in range(1, 13)]
ax.boxplot(groups, tick_labels=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
           showfliers=False, widths=0.55, patch_artist=True,
           boxprops=dict(facecolor="#cde2fb", edgecolor=C["blue"]), medianprops=dict(color=C["blue"], lw=2),
           whiskerprops=dict(color=C["muted"]), capprops=dict(color=C["muted"]))
ax.set_ylabel("PM2.5 (µg/m³)")
ax.set_title("PM2.5 by month (all years; whiskers 1.5 × IQR, outliers hidden)", loc="left")
save(fig, "03_pm25_monthly")
df.groupby("month")["pm2_5"].median().round(1).to_frame("median").T
""")

md("### 3.4 Daily cycle (Hanoi local time)")
code("""
order = [7, 10, 13, 16, 19, 22, 1, 4]            # the 8 stamps, starting from 07:00 local
season_color = {"DJF": C["blue"], "MAM": C["orange"], "JJA": C["aqua"], "SON": C["yellow"]}
diurnal = df.groupby(["season", "hour_local"])["pm2_5"].mean().unstack(0).loc[order]
fig, ax = plt.subplots(figsize=(8, 3.8))
x = np.arange(len(order))
for s, col in season_color.items():
    ax.plot(x, diurnal[s], color=col, lw=2, marker="o", ms=5, label=s)
    ax.text(x[-1] + 0.12, diurnal[s].iloc[-1], s, color=C["ink2"], va="center", fontsize=9)
ax.set_xticks(x, [f"{h:02d}:00" for h in order])
ax.set_xlabel("Hanoi local time"); ax.set_ylabel("mean PM2.5 (µg/m³)")
ax.set_title("Mean PM2.5 by time of day and season", loc="left")
ax.legend(ncols=4, loc="lower left", bbox_to_anchor=(0, -0.32))
save(fig, "04_pm25_diurnal")
diurnal.round(1).T
""")

code("""
dow = df.groupby("dow")["pm2_5"].mean()
dow.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
print(f"weekday spread: max − min of day-of-week means = {dow.max() - dow.min():.1f} µg/m³ "
      f"(daily-cycle spread in DJF: {diurnal['DJF'].max() - diurnal['DJF'].min():.1f})")
dow.round(1).to_frame("mean PM2.5").T
""")

md("""
### 3.5 Memory of the series (autocorrelation)

How strongly PM2.5 now predicts PM2.5 k steps later. Peaks at multiples of 8 steps (24 h) mean
"same time yesterday" carries information, which supports the 16-step (48 h) window and the
same-time-yesterday baseline.
""")
code("""
lags = np.arange(0, 57)                           # up to 7 days
x = np.log1p(train["pm2_5"])                      # train only, log scale
acf = np.array([x.autocorr(k) for k in lags])
fig, ax = plt.subplots(figsize=(9, 3.4))
ax.vlines(lags, 0, acf, color=C["blue"], lw=1.6)
ax.plot(lags, acf, "o", color=C["blue"], ms=3)
for k in range(8, 57, 8):
    ax.axvline(k, color=C["muted"], lw=0.6, alpha=0.5)
ax.set_xticks(range(0, 57, 8), [f"{k}\\n({3*k} h)" for k in range(0, 57, 8)])
ax.set_xlabel("lag in steps (hours)"); ax.set_ylabel("autocorrelation")
ax.set_title("Autocorrelation of log(1 + PM2.5), train period", loc="left")
save(fig, "05_pm25_acf")
pd.Series(acf[[1, 2, 3, 4, 5, 8, 16]], index=[f"lag {k}" for k in [1, 2, 3, 4, 5, 8, 16]]).round(3).to_frame("ACF").T
""")

md("## 4. Input variables (train period)")
code("""
fig, axes = plt.subplots(5, 4, figsize=(12, 11))
for ax, c in zip(axes.flat, VARS):
    ax.hist(train[c], bins=50, color=C["blue"], edgecolor="white", linewidth=0.3)
    ax.set_title(f"{c} ({UNITS[c] or '–'})", fontsize=9, loc="left")
    ax.tick_params(labelsize=8)
for ax in axes.flat[len(VARS):]:
    ax.set_visible(False)
fig.suptitle("Distribution of every raw column, train period", x=0.01, ha="left")
fig.tight_layout()
save(fig, "06_feature_distributions")
""")

md("""
### 4.1 Which inputs relate to PM2.5 six hours later?

Spearman rank correlation between each input at time *t* and PM2.5 at *t + 2* (the Task 1 target).
Rank correlation is used because most variables are skewed. This only measures monotonic,
one-variable relationships; it is not a feature-importance ranking.
""")
code("""
target = train["pm2_5"].shift(-2)
rho = train[VARS].apply(lambda s: stats.spearmanr(s, target, nan_policy="omit").statistic)
rho = rho.sort_values()
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(rho.index, rho.values, color=[C["blue"] if v >= 0 else C["orange"] for v in rho], height=0.6)
ax.axvline(0, color=C["ink2"], lw=0.8)
for i, v in enumerate(rho.values):
    ax.text(v + (0.02 if v >= 0 else -0.02), i, f"{v:.2f}", va="center",
            ha="left" if v >= 0 else "right", fontsize=8, color=C["ink2"])
ax.set_xlim(-1, 1.1)
ax.set_xlabel("Spearman ρ with PM2.5 at t + 6 h")
ax.set_title("Input at t vs PM2.5 six hours later (train)", loc="left")
save(fig, "07_corr_with_target")
""")

md("### 4.2 Correlation between inputs (redundancy)")
code("""
corr = train[VARS].corr(method="spearman")
fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
ax.set_xticks(range(len(VARS)), VARS, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(VARS)), VARS, fontsize=8)
ax.grid(False)
for i in range(len(VARS)):
    for j in range(len(VARS)):
        if i != j and abs(corr.iat[i, j]) >= 0.7:
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(corr.iat[i, j]) > 0.85 else C["ink"])
fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman ρ")
ax.set_title("Spearman correlation between raw columns (train; |ρ| ≥ 0.7 labelled)", loc="left")
save(fig, "08_corr_matrix")
pairs = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack()
pairs[pairs.abs() >= 0.7].sort_values(key=abs, ascending=False).round(2).to_frame("ρ")
""")

md("### 4.3 Wind and rain")
code("""
sectors = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
sector = pd.Series(pd.Categorical(np.array(sectors)[((train["wind_direction_10m"] + 22.5) % 360 // 45).astype(int)],
                                  categories=sectors), index=train.index)
speed_bin = pd.qcut(train["wind_speed_10m"], 5)
by_sector = train.groupby(sector, observed=False)["pm2_5"].agg(["mean", "size"])
by_speed = train.groupby(speed_bin, observed=True)["pm2_5"].mean()

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].bar(by_sector.index.astype(str), by_sector["mean"], color=C["blue"], width=0.6)
for i, (m, n) in enumerate(by_sector.values):
    axes[0].text(i, m + 1, f"n={int(n)}", ha="center", fontsize=7.5, color=C["ink2"])
axes[0].set_xlabel("wind coming from"); axes[0].set_ylabel("mean PM2.5 (µg/m³)")
axes[0].set_title("PM2.5 by wind direction (train)", loc="left")
axes[1].bar([f"{max(iv.left, 0):.0f}–{iv.right:.0f}" for iv in by_speed.index], by_speed.values, color=C["blue"], width=0.6)
axes[1].set_xlabel("wind speed quintile (km/h)")
axes[1].set_title("PM2.5 by wind speed (train)", loc="left")
fig.tight_layout()
save(fig, "09_wind")

rain = train["precipitation"] > 0.1
pd.DataFrame({"steps": [(~rain).sum(), rain.sum()],
              "mean PM2.5 now": [train.loc[~rain, "pm2_5"].mean(), train.loc[rain, "pm2_5"].mean()],
              "mean PM2.5 at t+6 h": [target[~rain].mean(), target[rain].mean()]},
             index=["no rain (≤ 0.1 mm / 3 h)", "rain (> 0.1 mm / 3 h)"]).round(1)
""")

md("""
## 5. Do the three periods look alike?

Models are tuned on validation and judged on test, so differences between the periods matter.
""")
code("""
fig, ax = plt.subplots(figsize=(7.5, 3.8))
for name in SPLITS:
    v = np.sort(df.loc[df.split == name, "pm2_5"].values)
    ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=SPLIT_COLOR[name], lw=2, label=name)
ax.set_xscale("log"); ax.set_xlim(5, 250)
ax.set_xlabel("PM2.5 (µg/m³, log scale)"); ax.set_ylabel("share of steps ≤ x")
ax.set_title("Cumulative distribution of PM2.5 per period", loc="left")
ax.legend(loc="lower right")
save(fig, "10_split_ecdf")

def describe_split(g):
    return pd.Series({"steps": len(g), "mean": g.pm2_5.mean(), "median": g.pm2_5.median(),
                      "p95": g.pm2_5.quantile(.95), "max": g.pm2_5.max(),
                      "share in Dec–Feb": g.month.isin([12, 1, 2]).mean(),
                      "share > 75 µg/m³": (g.pm2_5 > 75).mean()})
df.groupby("split", sort=False).apply(describe_split).round(2)
""")

md("""
## 6. Are the hours between 3-hour stamps real data?

Open-Meteo documents CAMS Global as 3-hourly but returns hourly values. If the in-between hours
were interpolated from the stamps around them, a simple interpolation would reproduce them. This
check uses the raw hourly file from `download_data.py`.
""")
code("""
raw = pd.read_csv(DATA / "raw" / "cams_hourly.csv", index_col="time", parse_dates=True)["pm2_5"]
t = np.arange(len(raw)); k = t[raw.index.hour % 3 == 0]; o = t[raw.index.hour % 3 != 0]
inner = (o > k[0]) & (o < k[-1])
o = o[inner]
y = raw.values
err = pd.DataFrame({
    "linear": np.abs(np.interp(o, k, y[k]) - y[o]),
    "PCHIP": np.abs(PchipInterpolator(k, y[k])(o) - y[o]),
})
print("MAE of off-stamp hours vs interpolation of the 3-hour stamps (µg/m³):")
print(err.mean().round(2).to_string())
print(f"share of off-stamp hours reproduced within 0.1 µg/m³ by linear interpolation: {(err['linear'] <= 0.1).mean():.1%}")

week = raw.loc["2025-01-06":"2025-01-12"]
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.plot(week.index, week, color=C["muted"], lw=1, label="hourly value from API")
st = week[week.index.hour % 3 == 0]
ax.plot(st.index, st, "o", color=C["blue"], ms=5, label="3-hour stamps (kept)")
ax.set_ylabel("PM2.5 (µg/m³)")
ax.set_title("One week of raw hourly PM2.5 vs the 3-hour stamps we keep (UTC)", loc="left", pad=16)
ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncols=2)
save(fig, "11_hourly_vs_stamps")
""")

if FINDINGS:
    md(FINDINGS)

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
nbf.write(nb, ROOT / "eda.ipynb")
print("wrote", ROOT / "eda.ipynb")
