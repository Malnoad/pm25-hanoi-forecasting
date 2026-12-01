"""Generate and execute 03_task2.ipynb: Task 2, PM2.5 at the next 5 hours with an encoder–decoder.

Run from the repo root after the screening (`exp_task1.py --grid 1h` e3, e2, e2c), `python exp_task2.py collect`
(E4 + E5) and `python exp_task2.py run main` (final model):
    python tools/build_task2.py
Key findings text lives in tools/task2_findings.md; the full write-up is report/task2_report.md.
The notebook only reads results (and fits the closed-form linear baseline); it trains no network.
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
# Task 2: PM2.5 in Hanoi for the next 5 hours with an encoder–decoder

**Task.** Forecast PM2.5 at the next five hours (t+1 … t+5) with an encoder–decoder (sequence-to-sequence)
network with attention, scored with R², NSE, MAE and RMSE.

**Data.** Hourly CAMS Global (pollution) + ERA5 (weather) from Open-Meteo, 04/08/2022–31/10/2026 (Hanoi time).
Cleaning: CO, NO2, SO2 and dust are removed (Open-Meteo fills their hourly values from 3-hourly ones with a curve
that uses later values, `data.INTERPOLATED`); a 60-hour CAMS fault on 13–16/12/2022 is blanked (`data.CAMS_FAULT`).
Split by forecast time: train 08/2022–12/2024, validation 01–06/2025, test 07–12/2025, extra test 01–10/2026.

**Training.** MSE on log(1 + PM2.5), normalized with train statistics; Adam 1e-3, batch 64, early stopping on
validation (patience 10); 3 seeds (mean ± std); Duan smearing back to µg/m³. Every choice is made on validation;
the test periods are only reported.

**Metrics for 5 steps.** *Per step*: over all windows at one horizon. *Pooled*: once over all N × 5 pairs.
Pooled NSE and R² are not the mean of the per-step values. R² = squared Pearson correlation (course slides);
NSE = 1 − SSE / SST. ↑ higher is better, ↓ lower is better. Full write-up: `report/task2_report.md`.
""")

code("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import data, baselines
import exp_task1, exp_task2 as X
from plot_style import C, saver
from train import summarize

save = saver("task2")
ARROW = {"R2": "R² ↑", "NSE": "NSE ↑", "MAE": "MAE ↓", "RMSE": "RMSE ↓"}
e4, e5 = pd.read_csv("results/task2_e4.csv"), pd.read_csv("results/task2_e5.csv")
final = np.load("results/task2/final_test.npz")
c = X.shared()
print("design:", c, "| E4 main:", X.main_model(), "| final:", X.final_model())
""")

md("""
## 1. Screening the inputs and the window (validation)

Screened before the main comparison with a one-output GRU + attention network (PM2.5 at t+2, 3 seeds): first the
input set (all without the removed gases), then window × units on the chosen set.
""")
code("""
e3 = pd.read_csv("results/task1_1h_e3.csv"); e2 = pd.read_csv("results/task1_1h_e2.csv")
sets = e3[(e3.split == "val") & (e3.model == "gru_attention")].groupby("config").NSE.agg(["mean", "std"]).round(4)
display(sets.rename(columns={"mean": "val NSE ↑ (mean)", "std": "std"}))
display(e2.groupby(["lookback", "units"]).NSE.agg(["mean", "std", "count"]).round(4))
print("inputs:", data.INPUT_SETS_1H[c["set"]][1])
""")

md("## 2. E4: which model? (pooled over the 5 steps, 3 seeds)")
code("""
ORDER = ["persistence", "same_time_yesterday", "linear_regression", "vector_gru_att", "s2s_gru", "s2s_gru_att",
         "s2s_gru_att_change", "s2s_gru_att_step"]
LABEL = {"persistence": "Persistence", "same_time_yesterday": "Same hour yesterday",
         "linear_regression": "Linear regression (1 per step)", "vector_gru_att": "Vector GRU + Att (5 outputs)",
         "s2s_gru": "Seq2Seq GRU", "s2s_gru_att": "Seq2Seq GRU + Att",
         "s2s_gru_att_change": "Seq2Seq GRU + Att, change since t",
         "s2s_gru_att_step": "Seq2Seq GRU + Att, change per step"}
pooled = summarize(e4[e4.step == "pooled"]).reset_index()
pooled["model"] = pd.Categorical(pooled["model"], ORDER, ordered=True)
for split in ("val", "test", "test2026"):
    print(f"--- {split} ---")
    t = pooled[pooled.split == split].sort_values("model").set_index("model")[["R2", "NSE", "MAE", "RMSE"]]
    t.index = [LABEL[m] for m in t.index]
    display(t.rename(columns=ARROW))
""")

md("""
## 3. E5: improvements to the main model

`base` = the main model again; `ss` = scheduled sampling (own output fed back during training with probability
rising 0 → 1 over 20 epochs); `wpeak` = high-PM windows weighted by √(mean target / train mean); `_mean3` = the
3 runs averaged on the log scale. A change is kept if it beats `base` on validation; the final model has the best
validation NSE.
""")
code("""
t = summarize(e5[e5.step == "pooled"]).reset_index()
t = t.pivot(index="model", columns="split", values="NSE")[["val", "test", "test2026"]]
display(t.rename(columns=lambda s: f"{s} NSE ↑"))
print("kept:", X.e5_kept(), "| final:", X.final_model())
""")

md("## 4. Final model by forecast step")
code("""
ds = data.load_dataset(lookback=c["lookback"], horizons=X.HORIZONS, features=data.INPUT_SETS_1H[c["set"]][1], grid="1h")
ds45 = data.load_dataset(lookback=c["lookback"], horizons=X.HORIZONS, features=data.INPUT_SETS_1H["fall"][1], grid="1h")
w = ds["test"]; y = w.y_ugm3
assert np.array_equal(w.origin.as_unit("s").asi8, final["origin_s"])
lin45 = baselines.LinearBaseline().fit(ds45["train"], ds45["stats"]).predict(ds45["test"], ds45["stats"])
pers = baselines.persistence(w, ds["stats"])
nse = lambda o, p: 1 - ((o - p) ** 2).sum(0) / ((o - o.mean(0)) ** 2).sum(0)
rmse = lambda o, p: np.sqrt(((o - p) ** 2).mean(0))
seq = e4[(e4.split == "test") & (e4.step != "pooled")].assign(h=lambda d: d.step.str.extract(r"t\\+(\\d)")[0].astype(int))
curves = {"Persistence": pers, "Linear regression (45 inputs)": lin45, "Final model": final["pred_ugm3"]}
colors = {"Persistence": C["muted"], "Linear regression (45 inputs)": C["ink2"], "Vector GRU + Att": C["yellow"],
          "Seq2Seq GRU (no attention)": C["aqua"], "Final model": C["blue"]}
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (metric, fn) in zip(axes, (("NSE", nse), ("RMSE", rmse))):
    for name, p in curves.items():
        ax.plot(range(1, 6), fn(y, p), marker="o", lw=2, color=colors[name], label=name)
    for name, model in (("Vector GRU + Att", "vector_gru_att"), ("Seq2Seq GRU (no attention)", "s2s_gru")):
        d = seq[seq.model == model].groupby("h")[metric].mean()
        ax.plot(d.index, d.values, marker="o", lw=1.5, ls="--", color=colors[name], label=name + " (3-seed mean)")
    ax.set_xticks(range(1, 6), [f"t+{h} h" for h in range(1, 6)])
    ax.set_title(f"Test 07–12/2025: {ARROW[metric]} by forecast step", loc="left")
axes[0].legend(loc="lower left", fontsize=8)
fig.tight_layout()
save(fig, "01_metric_by_step")
pd.DataFrame({f"{n} NSE": nse(y, p) for n, p in curves.items()} | {f"{n} RMSE": rmse(y, p) for n, p in curves.items()},
             index=[f"t+{h}" for h in range(1, 6)]).round(3)
""")

md("## 5. Attention and an example")
code("""
a = final["alpha"].mean(axis=(0, 1))  # (5, L): decoder step × input hour, averaged over runs and windows
L = a.shape[1]
fig, ax = plt.subplots(figsize=(10, 3.2))
im = ax.imshow(a, aspect="auto", cmap="Blues")
ax.set_yticks(range(5), [f"t+{h} h" for h in range(1, 6)])
ax.set_xticks(range(0, L, 3), [f"t−{L - 1 - i}" for i in range(0, L, 3)])
ax.set_xlabel("input hour (t−0 = now)"); ax.grid(False)
ax.set_title(f"Mean attention weight on test (final model, {len(final['seeds'])} runs)", loc="left")
fig.colorbar(im, ax=ax, fraction=0.025)
save(fig, "02_attention")
ent = -(final["alpha"].mean(0) * np.log(np.clip(final["alpha"].mean(0), 1e-12, None))).sum(-1).mean(0) / np.log(L)
print("uniform weight:", round(1 / L, 4), "| entropy / ln L per step:", ent.round(3))
""")
code("""
# 5-hour forecasts issued every 6 hours around the highest test value
y, p = final["y_ugm3"], final["pred_ugm3"]
origin = pd.to_datetime(final["origin_s"], unit="s", utc=True).tz_convert("Asia/Ho_Chi_Minh")
peak = int(np.argmax(y[:, 0]))
idx = list(range(max(peak - 72, 0), min(peak + 48, len(y))))
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(origin[idx] + pd.Timedelta(hours=1), y[idx, 0], color=C["ink"], lw=1.5, label="actual")
for k, i in enumerate(idx[::6]):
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
