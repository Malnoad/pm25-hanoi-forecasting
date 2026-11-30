"""Generate and execute 03_task2.ipynb: Task 2, PM2.5 1–5 h ahead with an encoder–decoder.

Run from the repo root after `python exp_task2.py collect` and `python exp_task2.py run main`:
    python tools/build_task2.py
Findings text lives in tools/task2_findings.md. The notebook only reads results; it trains nothing.
"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
FINDINGS_FILE = Path(__file__).parent / "task2_findings.md"

cells: list = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Task 2: PM2.5 at the next 5 hours with an encoder–decoder

**Task (requirements, Task 2).** From the same hourly dataset as Task 1, forecast PM2.5 at the next five
hours (t+1 … t+5 h) with an Encoder–Decoder (sequence-to-sequence) network with attention, scored with
R², NSE, MAE and RMSE.

**Setup.** Hourly CAMS Global (PM2.5 and other pollutants) + ERA5 weather from Open-Meteo, 08/2022–10/2026.
Window: the last 24 hours. Split by forecast time (Hanoi dates): train 08/2022–12/2024, validation
01–06/2025, test 07–12/2025, extra test 01–10/2026. Training: MSE on log(1 + PM2.5), normalized with train
statistics; Adam 1e-3, batch 64, early stopping on validation (patience 10); 3 seeds (mean ± std);
smearing when converting back to µg/m³. Every choice is made on validation; test is only reported.

**How the four metrics apply to a 5-step forecast.** Each window gives 5 predictions. We report them
two ways:
- **per step**: the metric over all windows at one horizon (t+1, …, t+5), which shows how skill falls
  with lead time;
- **pooled**: the metric over all N × 5 (actual, predicted) pairs at once. Pooled MAE is the mean of the
  per-step MAEs and pooled RMSE is the root of the mean per-step MSE; pooled NSE and R² are *not* the
  mean of the per-step values, because they use the spread of all 5 steps together.

R² is the squared Pearson correlation (course slides); NSE = 1 − SSE / SST (what sklearn calls `r2_score`).
↑ higher is better, ↓ lower is better.
""")

code("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import exp_task2 as X
from data import INTERPOLATED
from plot_style import C, saver
from train import summarize

save = saver("task2")
ARROW = {"R2": "R² ↑", "NSE": "NSE ↑", "MAE": "MAE ↓", "RMSE": "RMSE ↓"}
f, e4 = pd.read_csv("results/task2_f.csv"), pd.read_csv("results/task2_e4.csv")
main = np.load("results/task2/main_seed0_test.npz")
chosen, main_name = X.chosen_set(), X.main_model()
chosen, main_name
""")

md("""
## 1. Inputs: 14, 18 or all 45?

All three sets come from one download that holds every hourly variable Open-Meteo returns for Hanoi.
They start from the group's Task 1 set (15: PM2.5, PM10, NO2, temperature, humidity, pressure, 10 m and
100 m wind speed, rain, 6 calendar features), our Task 1 set (21: PM2.5, CO, NO2, SO2, O3, aerosol optical
depth, 9 weather variables incl. wind u/v, 6 calendar) and the whole pool (49: also radiation components,
cloud layers, soil, gusts, UV, …), and each drops CO, NO2, SO2 and dust (`data.INTERPOLATED`). Open-Meteo
stores those 3-hourly and fills the other hours with a Catmull-Rom curve, so some of their hourly values are
computed from values up to 5 h later (check: `python tools/check_interpolation.py`). Hence **14 / 18 / 45**.
The three sets use exactly the same windows. Scored with Seq2Seq GRU + Attention (3 seeds) and linear
regression. The earlier runs with those gases (15 / 21 / 49) are in `results/task2_with_gases/`.
""")
code("""
print("dropped:", INTERPOLATED); print({k: len(v) for k, (_, v) in X.FEATURE_SETS.items()})
t = summarize(f[f.step == "pooled"]).reset_index()
t[["model", "config", "split", "R2", "NSE", "MAE", "RMSE"]].sort_values(["split", "model"]).rename(columns=ARROW)
""")

md("## 2. E4: which model? (chosen input set, 3 seeds)")
code("""
ORDER = ["persistence", "same_time_yesterday", "linear_regression", "vector_gru_att", "s2s_gru", "s2s_gru_att",
         "s2s_gru_att_change", "s2s_gru_att_step"]
LABEL = {"persistence": "Persistence", "same_time_yesterday": "Same time yesterday",
         "linear_regression": "Linear regression (1 per step)", "vector_gru_att": "Vector GRU + Att (5 outputs)",
         "s2s_gru": "Seq2Seq GRU", "s2s_gru_att": "Seq2Seq GRU + Att",
         "s2s_gru_att_change": "Seq2Seq GRU + Att, change since t",
         "s2s_gru_att_step": "Seq2Seq GRU + Att, change per step"}
pooled = summarize(e4[e4.step == "pooled"]).reset_index()
pooled["model"] = pd.Categorical(pooled["model"], ORDER, ordered=True)
for split in ("val", "test", "test2026"):
    print(f"--- {split}, pooled over the 5 steps ---")
    t = pooled[pooled.split == split].sort_values("model").set_index("model")[["R2", "NSE", "MAE", "RMSE"]]
    t.index = [LABEL[m] for m in t.index]
    display(t.rename(columns=ARROW))
""")
code("""
# per-step NSE and RMSE on test (mean of seeds)
steps = e4[(e4.split == "test") & (e4.step != "pooled")].copy()
steps["h"] = steps.step.str.extract(r"t\\+(\\d)").astype(int)
m = steps.groupby(["model", "h"])[["NSE", "RMSE"]].mean().reset_index()
show = ["persistence", "linear_regression", "vector_gru_att", "s2s_gru", main_name]
colors = dict(zip(show, [C["muted"], C["ink2"], C["yellow"], C["aqua"], C["blue"]]))
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, metric in zip(axes, ("NSE", "RMSE")):
    for name in show:
        d = m[m.model == name]
        ax.plot(d.h, d[metric], marker="o", lw=2, color=colors[name], label=LABEL[name])
    ax.set_xticks(range(1, 6), [f"t+{h} h" for h in range(1, 6)])
    ax.set_title(f"Test 07–12/2025: {ARROW[metric]} by lead time", loc="left")
axes[0].legend(loc="lower left", fontsize=8)
fig.tight_layout()
save(fig, "01_metric_by_step")
""")

md("""
## 3. Does the decoder's error build up?

The encoder–decoder feeds each prediction back as the next step's input, so an early error can
grow. The vector model has no feedback: it outputs all 5 steps at once. If feedback hurt, the Seq2Seq
advantage over the vector model would shrink at later steps.
""")
code("""
nse = steps.groupby(["model", "h"]).NSE.mean().unstack(0)
pd.DataFrame({"Seq2Seq GRU + Att": nse["s2s_gru_att"], "Vector GRU + Att": nse["vector_gru_att"],
              "difference": nse["s2s_gru_att"] - nse["vector_gru_att"]}).round(3)
""")

md("## 4. Main model: where does it look, and how do the forecasts look?")
code("""
if "alpha" in main.files:
    a = main["alpha"].mean(axis=0)  # (5, 24): decoder step × input hour
    fig, ax = plt.subplots(figsize=(10, 3.2))
    im = ax.imshow(a, aspect="auto", cmap="Blues")
    ax.set_yticks(range(5), [f"t+{h} h" for h in range(1, 6)])
    ax.set_xticks(range(0, 24, 3), [f"t−{23 - i}" for i in range(0, 24, 3)])
    ax.set_xlabel("input hour (t−0 = now)"); ax.grid(False)
    ax.set_title(f"Mean attention weight on test ({main['model']}, seed 0)", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.025)
    save(fig, "02_attention")
    print("weight on the last 3 hours, per step:", a[:, -3:].sum(axis=1).round(3), "(uniform: 0.125)")
""")
code("""
# 5-hour forecasts issued every 6 hours around the highest test value
y, p = main["y_ugm3"], main["pred_ugm3"]
origin = pd.to_datetime(main["origin_s"], unit="s", utc=True).tz_convert("Asia/Ho_Chi_Minh")
peak = int(np.argmax(y[:, 0]))
idx = range(max(peak - 72, 0), min(peak + 48, len(y)))
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(origin[list(idx)] + pd.Timedelta(hours=1), y[list(idx), 0], color=C["ink"], lw=1.5, label="actual")
for k, i in enumerate(list(idx)[::6]):
    ax.plot([origin[i] + pd.Timedelta(hours=h) for h in range(1, 6)], p[i], color=C["blue"], lw=1.6,
            alpha=0.9, label="5-hour forecast" if k == 0 else None)
ax.set_ylabel("PM2.5 (µg/m³)"); ax.legend(loc="upper left")
ax.set_title("Test: forecasts from every 6th hour around the highest PM2.5 value", loc="left")
fig.autofmt_xdate(); fig.tight_layout()
save(fig, "03_forecast_example")
""")

if FINDINGS_FILE.exists():
    md(FINDINGS_FILE.read_text(encoding="utf-8"))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
nbf.write(nb, ROOT / "03_task2.ipynb")
print("wrote", ROOT / "03_task2.ipynb")
