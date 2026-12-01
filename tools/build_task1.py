"""Generate and execute A1_task1_3h.ipynb: the appendix with Task 1 at 3-hour steps (6 h ahead; superseded by
the hourly pipeline on 01/12/2026, kept as an appendix). Results, attention, error analysis.

Run from the repo root after the E2, E2c, E1 and E3 jobs + `python exp_task1.py collect`:
    python tools/build_task1.py
Findings text lives in tools/task1_findings.md.
"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
FINDINGS_FILE = Path(__file__).parent / "task1_findings.md"

cells: list = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Task 1: PM2.5 six hours ahead (one step, t + 2)

**Question (E1–E3, proposal 6.4).** Do recurrent models beat the baselines, and how much does attention
add? How far back should the model look? How much do the weather inputs contribute?

**Setup.** Windows of 21 features (the proposal's 23 minus `dust` and `pm10`, decided on validation in
the first E3 run) → PM2.5 at t + 2 (6 h). Window length and size were tuned in E2 (on 23 features). The models are trained on
normalized log1p PM2.5 with MSE, Adam 1e-3, batch 64, early stopping on validation (patience 10), and
the smearing correction on the way back to µg/m³. Every deep model is run with 3 seeds and reported
as mean ± std. All tuning uses validation only; the test numbers are reported, never used to choose.

Results come from `exp_task1.py` (CSV files in `results/`). This notebook only reads them, except for
section 4, which retrains the main model (seed 0) to inspect attention. The main model is the attention
variant (LSTM + Attention or GRU + Attention) with the best mean validation NSE in E1.
""")

code("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from plot_style import C, saver
from data import STEP, load_dataset
from train import fit, predict_ugm3, train_smearing, summarize
from models_task1 import build_attention, attention_weights
from exp_task1 import chosen_config, main_model

save = saver("task1")
ARROW = {"R2": "R² ↑", "NSE": "NSE ↑", "MAE": "MAE ↓", "RMSE": "RMSE ↓"}  # ↑ higher is better, ↓ lower is better
e1, e2, e3 = (pd.read_csv(f"results/task1_{s}.csv") for s in ("e1", "e2", "e3"))
cfg, main = chosen_config(), main_model()
cfg, main
""")

md("""## 1. E2: how far back, how big? (validation, LSTM + Attention, 23 features)

Grid values are validation NSE ↑. In all tables ↑ means higher is better and ↓ lower is better.""")
code("""
grid = e2[e2.seed == 0].pivot_table(index=["lookback", "layers"], columns="units", values="NSE").round(3)
grid.columns = [f"{u} units" for u in grid.columns]
grid.index = [f"L = {l} steps ({3 * l} h), {n} layer{'s' if n > 1 else ''}" for l, n in grid.index]
grid
""")
code("""
# top 3 seed-0 configs re-run with seeds 1, 2: the choice uses the 3-seed mean
top = e2.groupby(["lookback", "units", "layers"]).filter(lambda g: g.seed.nunique() == 3)
top.groupby(["lookback", "units", "layers"])[["NSE", "MAE", "RMSE"]].agg(["mean", "std"]).round(3).rename(columns=ARROW)
""")

md("## 2. E1: baselines vs the six recurrent models")
code("""
ORDER = ["persistence", "same_time_yesterday", "linear_regression", "rnn", "gru", "lstm", "lstm_2layer",
         "lstm_attention", "gru_attention"]
LABEL = {"persistence": "Persistence", "same_time_yesterday": "Same time yesterday", "linear_regression": "Linear regression",
         "rnn": "SimpleRNN", "gru": "GRU", "lstm": "LSTM", "lstm_2layer": "LSTM, 2 layers", "lstm_attention": "LSTM + Attention",
         "gru_attention": "GRU + Attention"}
table = summarize(e1).reset_index()
table["model"] = pd.Categorical(table["model"], ORDER, ordered=True)
for split in ("val", "test"):
    print(f"--- {split} (deep models: mean ± std over 3 seeds) ---")
    t = table[table.split == split].sort_values("model").set_index("model")[["R2", "NSE", "MAE", "RMSE"]]
    t.index = [LABEL[m] for m in t.index]
    display(t.rename(columns=ARROW))
""")
code("""
agg = e1[e1.split == "test"].groupby("model")[["MAE", "NSE"]].agg(["mean", "std"]).reindex(ORDER)
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
y = np.arange(len(ORDER))
for ax, metric, better in zip(axes, ["MAE", "NSE"], ["lower is better", "higher is better"]):
    vals, errs = agg[(metric, "mean")], agg[(metric, "std")].fillna(0)
    colors = [C["muted"] if m in ORDER[:3] else (C["blue"] if m == main else C["light"]) for m in ORDER]
    ax.barh(y, vals, xerr=errs, color=colors, height=0.6, error_kw=dict(ecolor=C["ink2"], lw=1, capsize=3))
    for yi, v, e in zip(y, vals, errs):  # label right of the error bar, also for negative values
        ax.text(max(v, 0) + e, yi, f"  {v:.2f}", va="center", fontsize=8, color=C["ink2"])
    ax.set_title(f"Test {ARROW[metric]} ({better})", loc="left")
    ax.set_xlim(min(0, (vals - errs).min() * 1.25), max(vals + errs) * 1.18)  # NSE can be negative
    ax.axvline(0, color=C["ink2"], lw=0.8)
axes[0].set_yticks(y, [LABEL[m] for m in ORDER]); axes[0].invert_yaxis()
axes[0].set_xlabel("µg/m³"); axes[1].set_xlabel("NSE")
fig.suptitle(f"Task 1, 6 h ahead: grey = baselines, blue = main model ({LABEL[main]}); mean ± std over 3 seeds",
             x=0.01, ha="left")
fig.tight_layout()
save(fig, "01_e1_test_metrics")
""")

md("## 3. E3: what do the inputs contribute? (GRU + Attention and LSTM + Attention, 3 seeds; linear regression for reference)")
code("""
t3 = summarize(e3).reset_index()
t3[["model", "config", "split", "R2", "NSE", "MAE", "RMSE"]].sort_values(["split", "model", "config"]).rename(columns=ARROW)
""")

md("""
## 4. Attention: which past steps does the model look at?

Retrain the main model (chosen config, seed 0; identical to E1's seed-0 run) and read
α for every test window. Lag 0 is the origin t (now); lag 8 is the same time yesterday.
""")
code("""
ds = load_dataset(lookback=cfg["lookback"], horizons=(2,))
model, _ = fit(build_attention(main.split("_")[0], cfg["units"], cfg["layers"], ds["train"].X.shape[1:]), ds, seed=0)
w, stats = ds["test"], ds["stats"]
pred = predict_ugm3(model, w, stats, smear=train_smearing(model, ds))[:, 0]
obs = w.y_ugm3[:, 0]
alpha = attention_weights(model, w.X)            # (N, L), oldest step first
L = alpha.shape[1]
lags = np.arange(L - 1, -1, -1)                  # steps before the origin, aligned with alpha columns
print(f"test (seed 0): MAE {np.mean(np.abs(pred - obs)):.2f}, bias {np.mean(pred - obs):+.2f} µg/m³")
""")
code("""
high = obs > 75
fig, ax = plt.subplots(figsize=(9, 3.8))
for mask, label, col in [(~high, f"target ≤ 75 µg/m³ (n={(~high).sum()})", C["blue"]),
                         (high, f"target > 75 µg/m³ (n={high.sum()})", C["orange"])]:
    ax.plot(lags, alpha[mask].mean(0), color=col, lw=2, marker="o", ms=4, label=label)
ax.axhline(1 / L, color=C["muted"], lw=0.8)
ax.text(lags[0], 1 / L, " uniform 1/L", va="bottom", fontsize=8, color=C["ink2"])
ax.set_xticks(lags[1::2], [f"{k}\\n({3*k} h)" for k in lags[1::2]])  # even lags, so lag 0 is labelled
ax.invert_xaxis()
ax.set_xlabel("steps before now (hours)"); ax.set_ylabel("mean attention weight α")
ax.set_title(f"Where {LABEL[main]} looks, test set", loc="left")
ax.legend(loc="upper left")
save(fig, "02_attention_by_lag")
pd.Series(alpha.mean(0)[::-1][:9], index=[f"lag {k}" for k in range(9)]).round(3).to_frame("mean α").T
""")
code("""
# two example windows: the highest observed target and a typical one
examples = [int(np.argmax(obs)), int(np.argsort(np.abs(obs - np.median(obs)))[0])]
pm_in = np.expm1(w.X[:, :, 0] * stats.std["pm2_5"] + stats.mean["pm2_5"])   # PM2.5 input channel, µg/m³
fig, axes = plt.subplots(2, 2, figsize=(11, 5), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
for col, i in enumerate(examples):
    hours = -3 * lags
    ax = axes[0, col]
    ax.plot(hours, pm_in[i], color=C["ink2"], lw=1.5, marker="o", ms=3, label="PM2.5 input")
    ax.plot([6], [obs[i]], "o", color=C["orange"], ms=7, label="observed at +6 h")
    ax.plot([6], [pred[i]], "s", color=C["blue"], ms=6, label="predicted at +6 h")
    ax.set_title(f"origin {(w.origin[i] + pd.Timedelta(hours=7)):%d %b %Y %H:%M} Hanoi", loc="left", fontsize=10)
    ax.set_ylabel("PM2.5 (µg/m³)")
    axes[1, col].bar(hours, alpha[i], width=2.2, color=C["blue"])
    axes[1, col].set_ylabel("α"); axes[1, col].set_xlabel("hours relative to now")
axes[0, 0].legend(loc="upper left", fontsize=8)
fig.tight_layout()
save(fig, "03_attention_examples")
""")

md("## 5. Error analysis (test, seed 0)")
code("""
target_time = w.origin + 2 * STEP
local = (target_time + pd.Timedelta(hours=7)).tz_localize(None)
err = pd.DataFrame({"obs": obs, "pred": pred, "hour": local.hour, "month": local.month})
err["abs"] = (err.pred - err.obs).abs(); err["bias"] = err.pred - err.obs
bands = pd.cut(err.obs, [0, 25, 50, 75, 1000], labels=["≤ 25", "25–50", "50–75", "> 75"])
err.groupby(bands, observed=True).agg(n=("obs", "size"), MAE=("abs", "mean"), bias=("bias", "mean")).round(2).rename(columns=ARROW)
""")
code("""
order_h = [7, 10, 13, 16, 19, 22, 1, 4]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
ax = axes[0]
ax.scatter(err.obs, err.pred, s=4, alpha=0.25, color=C["blue"], linewidths=0)
lim = [0, max(err.obs.max(), err.pred.max()) * 1.02]
ax.plot(lim, lim, color=C["ink2"], lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("observed (µg/m³)"); ax.set_ylabel("predicted (µg/m³)"); ax.set_title("Predicted vs observed", loc="left")
by_h = err.groupby("hour")[["abs", "bias"]].mean().loc[order_h]
axes[1].bar(range(8), by_h["abs"], color=C["blue"], width=0.6)
axes[1].set_xticks(range(8), [f"{h:02d}" for h in order_h]); axes[1].set_xlabel("target hour (Hanoi)")
axes[1].set_ylabel("MAE (µg/m³)"); axes[1].set_title("Error by time of day", loc="left")
by_m = err.groupby("month")[["abs", "bias"]].mean()
axes[2].bar(by_m.index, by_m["abs"], color=C["blue"], width=0.6)
axes[2].set_xticks(range(1, 13)); axes[2].set_xlabel("target month"); axes[2].set_title("Error by month", loc="left")
fig.tight_layout()
save(fig, "04_errors")
pd.concat({ARROW["MAE"]: by_h["abs"], "bias": by_h["bias"]}, axis=1).round(1).T
""")
code("""
# two winter weeks of the test period: observed vs predicted
win = (w.origin + 2 * STEP >= pd.Timestamp("2026-01-05", tz="UTC")) & (w.origin + 2 * STEP < pd.Timestamp("2026-01-19", tz="UTC"))
t_local = local[win]
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.plot(t_local, obs[win], color=C["ink2"], lw=1.4, label="observed")
ax.plot(t_local, pred[win], color=C["blue"], lw=1.4, label="predicted 6 h ahead")
ax.set_ylabel("PM2.5 (µg/m³)"); ax.set_title("Two winter weeks of the test period (Hanoi time)", loc="left", pad=16)
ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncols=2)
save(fig, "05_winter_example")
""")

if FINDINGS_FILE.exists():
    md(FINDINGS_FILE.read_text(encoding="utf-8"))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
nbf.write(nb, ROOT / "A1_task1_3h.ipynb")
print("wrote", ROOT / "A1_task1_3h.ipynb")
