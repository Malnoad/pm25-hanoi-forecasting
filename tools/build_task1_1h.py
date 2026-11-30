"""Generate and execute 03_task1_hourly.ipynb: Task 1 on hourly data (t + 2 h) and the comparison with
the other repo (haminh109/hanoi-pm25-and-digit-string-recognition, numbers in reference/other_repo_task1.csv).

Run from the repo root after the hourly jobs + `python exp_task1.py --grid 1h collect`:
    python tools/build_task1_1h.py
Findings text lives in tools/task1_1h_findings.md. The notebook only reads results; it trains nothing.
"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
FINDINGS_FILE = Path(__file__).parent / "task1_1h_findings.md"

cells: list = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Task 1 on hourly data: PM2.5 two hours ahead, compared with the other repo

**Why.** The proposal uses 3-hour steps (t + 2 = 6 h). The hourly CAMS values turned out to be genuine
model output, not interpolation (DATA_DICTIONARY.md, caveat 3), and the other Task 1 implementation
(github.com/haminh109/hanoi-pm25-and-digit-string-recognition, commit 79d2e59) works hourly: it predicts
PM2.5 **2 hours** ahead. This notebook reruns our Task 1 pipeline on the hourly grid with their time
split, so the two sets of results can sit side by side.

**Same as our 3 h Task 1:** 21 features, log1p target, train-only normalization, MSE + Adam 1e-3, batch 64,
early stopping on validation, smearing, 3 seeds (mean ± std), every choice on validation only.

**Changed for the comparison:** 1-hour steps, horizon t + 2 = 2 h, lookback in hours, and their split
(Hanoi local dates): train 08/2022–12/2024, validation 01–06/2025, test 07–12/2025, plus an extra test on
01–10/2026. E2 is reduced to lookback 24/48 h × 64/128 units × 1 layer (top 2 re-run with 3 seeds), and
E3 runs on the main model only.

Results come from `python exp_task1.py --grid 1h …` (CSV files in `results/`). ↑ means higher is better,
↓ lower is better.
""")

code("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import exp_task1
from plot_style import C, saver
from data import load_dataset
from baselines import persistence
from metrics import all_metrics
from train import summarize

exp_task1.GRID = "1h"
save = saver("task1_1h")
ARROW = {"R2": "R² ↑", "NSE": "NSE ↑", "MAE": "MAE ↓", "RMSE": "RMSE ↓"}
e1, e2, e3 = (pd.read_csv(exp_task1.table_path(s)) for s in ("e1", "e2", "e3"))
ref = pd.read_csv("reference/other_repo_task1.csv")
cfg, main = exp_task1.chosen_config(), exp_task1.main_model()
cfg, main
""")

md("""
## 1. Same data, same test samples

Our hourly file is built from the same Open-Meteo requests as the 3-hour file (`python download_data.py
--from-raw`). Against the other repo's `hanoi_hourly_2022_2026_v2.csv`, all CAMS columns, temperature,
wind, rain, cloud and radiation are identical hour by hour. Surface pressure is 0.57 hPa lower on average
and humidity differs by 1 % in 0.4 % of hours, because their weather request fixes `elevation=19`
(their FinalDeepData/README.md explains this). Persistence uses no model, so it shows whether the test
windows match:
""")
code("""
ds = load_dataset(lookback=cfg["lookback"], horizons=(2,), grid="1h")
rows = []
for split in ("test", "test2026"):
    w = ds[split]
    ours = all_metrics(w.y_ugm3[:, 0], persistence(w, ds["stats"])[:, 0])
    theirs = ref[(ref.model == "persistence") & (ref.split == split)].iloc[0]
    rows.append({"split": split, "windows": len(w.y), **{f"ours {k}": ours[k] for k in ("NSE", "MAE", "RMSE")},
                 **{f"theirs {k}": theirs[k] for k in ("NSE", "MAE", "RMSE")}})
print({s: ds[s].X.shape for s in ds if s != "stats"})
pd.DataFrame(rows).set_index("split").round(3)
""")

md("## 2. E2: how far back, how big? (validation, LSTM + Attention)")
code("""
top = e2.groupby(["lookback", "units", "layers"])
table = top[["NSE", "MAE", "RMSE"]].agg(["mean", "std", "count"]).round(3)
table.columns = [f"{ARROW.get(m, m)} {s}" for m, s in table.columns]
table.sort_values(table.columns[0], ascending=False)
""")

md("## 3. E1: baselines vs the six recurrent models (3 seeds)")
code("""
ORDER = ["persistence", "same_time_yesterday", "linear_regression", "rnn", "gru", "lstm", "lstm_2layer",
         "lstm_attention", "gru_attention"]
LABEL = {"persistence": "Persistence", "same_time_yesterday": "Same time yesterday", "linear_regression": "Linear regression",
         "rnn": "SimpleRNN", "gru": "GRU", "lstm": "LSTM", "lstm_2layer": "LSTM, 2 layers", "lstm_attention": "LSTM + Attention",
         "gru_attention": "GRU + Attention"}
table = summarize(e1).reset_index()
table["model"] = pd.Categorical(table["model"], ORDER, ordered=True)
for split in ("val", "test", "test2026"):
    print(f"--- {split} ---")
    t = table[table.split == split].sort_values("model").set_index("model")[["R2", "NSE", "MAE", "RMSE"]]
    t.index = [LABEL[m] for m in t.index]
    display(t.rename(columns=ARROW))
""")

md("## 4. E3: what do the inputs contribute? (main model + linear regression, 3 seeds)")
code("""
t3 = summarize(e3).reset_index()
t3[["model", "config", "split", "R2", "NSE", "MAE", "RMSE"]].sort_values(["split", "model", "config"]).rename(columns=ARROW)
""")

md("""
## 5. Side by side with the other repo

Their E1 trains each model once (seed 42; LSTM and LSTM + Attention also with 3 seeds) on 15 features with
a 48 h window; their final model (two upgrade rounds) is a GRU + Attention that learns the change from
the current PM2.5, averaged over 8 runs and retrained on train + validation. Ours: 21 features, the E2
window, 3 seeds, no ensembling or retraining on validation. Test = 07–12/2025; test2026 = 01–10/2026.
""")
code("""
mean = e1.groupby(["model", "split"])[["R2", "NSE", "MAE", "RMSE"]].mean()
std = e1.groupby(["model", "split"])[["NSE", "RMSE"]].std()
their = ref[ref.stage.isin(["E1 3 seeds", "E1"])].drop_duplicates(["model", "split"], keep="last")  # 3 seeds when given
rows = []
for split in ("test", "test2026"):
    for m in ORDER:
        if (m, split) not in mean.index:
            continue
        r = their[(their.model == m) & (their.split == split)]
        o = mean.loc[(m, split)]
        rows.append({"split": split, "model": LABEL[m], "ours NSE ↑": o.NSE, "ours RMSE ↓": o.RMSE, "ours MAE ↓": o.MAE,
                     "theirs NSE ↑": r.NSE.iloc[0] if len(r) else np.nan, "theirs RMSE ↓": r.RMSE.iloc[0] if len(r) else np.nan,
                     "theirs MAE ↓": r.MAE.iloc[0] if len(r) else np.nan, "their runs": r.seeds.iloc[0] if len(r) else ""})
    f = ref[(ref.stage == "final (round 2)") & (ref.split == split)].iloc[0]
    rows.append({"split": split, "model": "Their final (GRU + Att, learns change, 8 runs)", "theirs NSE ↑": f.NSE,
                 "theirs RMSE ↓": f.RMSE, "theirs MAE ↓": f.MAE, "their runs": f.seeds})
cmp = pd.DataFrame(rows).set_index(["split", "model"])
cmp.round(3)
""")
code("""
# test 07–12/2025: RMSE of every model both repos report
t = cmp.loc["test"].dropna(subset=["theirs RMSE ↓"])
fig, ax = plt.subplots(figsize=(10, 4.4))
y = np.arange(len(t))
ax.barh(y - 0.2, t["ours RMSE ↓"], height=0.38, color=C["blue"], label="ours (mean of 3 seeds)")
ax.barh(y + 0.2, t["theirs RMSE ↓"], height=0.38, color=C["orange"], label="other repo")
for yi, (a, b) in enumerate(zip(t["ours RMSE ↓"], t["theirs RMSE ↓"])):
    if a == a:
        ax.text(a, yi - 0.2, f" {a:.2f}", va="center", fontsize=8, color=C["ink2"])
    ax.text(b, yi + 0.2, f" {b:.2f}", va="center", fontsize=8, color=C["ink2"])
ax.set_yticks(y, t.index); ax.invert_yaxis()
ax.set_xlabel("RMSE (µg/m³)"); ax.set_xlim(0, t[["ours RMSE ↓", "theirs RMSE ↓"]].max().max() * 1.15)
ax.set_title("Test 07–12/2025, PM2.5 2 h ahead: RMSE ↓ (lower is better)", loc="left")
ax.legend(loc="lower right")
fig.tight_layout()
save(fig, "01_compare_rmse")
""")

if FINDINGS_FILE.exists():
    md(FINDINGS_FILE.read_text(encoding="utf-8"))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
nbf.write(nb, ROOT / "03_task1_hourly.ipynb")
print("wrote", ROOT / "03_task1_hourly.ipynb")
