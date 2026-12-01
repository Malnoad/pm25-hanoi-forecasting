"""Design screening for Task 2 (hourly, one output at t + 2 h), one process per job so jobs can run in parallel.

  python exp_task1.py jobs e3        # input sets (first step)
  python exp_task1.py jobs e2        # window × units on the chosen set (needs collected e3)
  python exp_task1.py jobs e2c       # top-2 E2 configs re-run with seeds 1, 2 (needs collected e2)
  python exp_task1.py jobs e1        # baselines + 6 recurrent variants with the chosen set and config
  python exp_task1.py run <job>      # one job → results/task1_1h/<step>/<job>.csv
  python exp_task1.py collect        # merge → results/task1_1h_e3.csv, _e2.csv, _e1.csv

Hourly split (Hanoi dates): train 08/2022–12/2024, val 01–06/2025, test 07–12/2025, extra test 01–10/2026.
  e3       input set: GRU+Att with the start config (24 h, 64 units, 1 layer) on data.INPUT_SETS_1H
           (14 / 18 / 45, interpolated gases removed), 3 seeds, + linear; best 3-seed mean val NSE
  e2, e2c  window 24/48 h × 64/128 units × 1 layer, GRU+Att on the chosen set, seed 0; top 2 re-run with seeds 1, 2
  e1       3 baselines + 6 variants with the chosen set and config, 3 seeds
Task 2 inherits the picks through `hourly_choice()`. Selection uses val only (S9); models within a step share
windows (S11). The original 3 h Task 1 (superseded) was removed on 01/12/2026; it is in the git history.
`--grid 1h` before the command is accepted for older command lines.
"""

import sys
from itertools import product

import pandas as pd

from baselines import LinearBaseline, persistence, same_time_yesterday, score
from data import INPUT_SETS_1H, load_dataset
from models_task1 import ATTENTION_MODELS, VARIANTS, build_attention
from train import RESULTS, run_seeds, summarize

TASK, HORIZONS, SEEDS, GRID = "task1", (2,), (0, 1, 2), "1h"
SPLITS = ("val", "test", "test2026")
E2_GRID, TOP_K = ((24, 48), (64, 128), (1,)), 2  # lookbacks (hours), units, layers; configs re-run with 3 seeds
START = {"lookback": 24, "units": 64, "layers": 1}  # config used to compare the input sets in e3
OUT = RESULTS / "task1_1h"


def table_path(step: str):
    return RESULTS / f"task1_1h_{step}.csv"


def chosen_set() -> str:
    """Key of the input set: best 3-seed mean val NSE of GRU+Att in E3 (S9)."""
    e3 = pd.read_csv(table_path("e3"))
    val = e3[(e3.split == "val") & (e3.model == "gru_attention")]
    assert val.config.nunique() == len(INPUT_SETS_1H) and val.groupby("config").seed.nunique().eq(len(SEEDS)).all(), \
        "E3 incomplete: run the e3 jobs first"
    best = val.groupby("config").NSE.mean().idxmax()
    return next(k for k, (label, _) in INPUT_SETS_1H.items() if label == best)


def e2_val() -> pd.DataFrame:
    """Complete E2 table, val rows only (S9)."""
    e2 = pd.read_csv(table_path("e2"))
    e2 = e2[e2.split == "val"]
    assert e2.groupby(["lookback", "units", "layers"]).ngroups == len(list(product(*E2_GRID))), \
        "E2 incomplete: run all configs first"
    return e2


def top_configs() -> list[tuple[int, int, int]]:
    seed0 = e2_val()[lambda d: d.seed == 0].sort_values("NSE", ascending=False)
    return [tuple(int(v) for v in r) for r in seed0[["lookback", "units", "layers"]].head(TOP_K).to_numpy()]


def chosen_config() -> dict:
    """Best 3-seed mean val NSE among the top-k seed-0 configs (same val samples for every lookback)."""
    e2 = e2_val()
    top = top_configs()
    e2 = e2[[tuple(r) in top for r in e2[["lookback", "units", "layers"]].to_numpy()]]
    assert (e2.groupby(["lookback", "units", "layers"]).seed.nunique() == 3).all(), "run the e2c jobs first"
    L, u, n = e2.groupby(["lookback", "units", "layers"]).NSE.mean().idxmax()
    return {"lookback": int(L), "units": int(u), "layers": int(n)}


def hourly_choice() -> dict:
    """The picks Task 2 inherits: input-set key, lookback, units, layers."""
    return {"set": chosen_set(), **chosen_config()}


def main_model() -> str:
    """Best attention variant by 3-seed mean val NSE in E1."""
    e1 = pd.read_csv(table_path("e1"))
    val = e1[(e1.split == "val") & e1.model.isin(ATTENTION_MODELS)]
    return val.groupby("model").NSE.mean().idxmax()


def baseline_rows(ds, label: str, only=None) -> pd.DataFrame:
    lin = LinearBaseline().fit(ds["train"], ds["stats"])
    rows = []
    for split in SPLITS:
        w = ds[split]
        for name, pred in [("persistence", lambda: persistence(w, ds["stats"])),
                           ("same_time_yesterday", lambda: same_time_yesterday(w, ds["stats"])),
                           ("linear_regression", lambda: lin.predict(w, ds["stats"]))]:
            if only is None or name in only:
                rows += [{**r, "seed": 0, "config": label} for r in score(TASK, name, split, w, pred())]
    return pd.DataFrame(rows)


def jobs(step: str) -> list[str]:
    if step == "e3":
        return [f"e3_{k}" for k in INPUT_SETS_1H]
    if step == "e2":
        return [f"e2_L{L}_u{u}_l{n}" for L, u, n in product(*E2_GRID)]
    if step == "e2c":
        return [f"e2c_L{L}_u{u}_l{n}" for L, u, n in top_configs()]
    if step == "e1":
        return ["e1_baselines"] + [f"e1_{v}" for v in VARIANTS]
    raise ValueError(step)


def run(job: str) -> pd.DataFrame:
    step, rest = job.split("_", 1)
    if step == "e3":
        label, feats = INPUT_SETS_1H[rest]
        ds = load_dataset(lookback=START["lookback"], horizons=HORIZONS, features=feats, grid=GRID)
        build = build_attention("gru", START["units"], START["layers"], ds["train"].X.shape[1:])
        t = pd.concat([baseline_rows(ds, label, only={"linear_regression"}),
                       run_seeds("gru_attention", build, ds, TASK, SEEDS, config=label, splits=SPLITS)])
    elif step in ("e2", "e2c"):
        L, u, n = (int(p[1:]) for p in rest.split("_"))
        ds = load_dataset(lookback=L, horizons=HORIZONS, features=INPUT_SETS_1H[chosen_set()][1], grid=GRID)
        t = run_seeds("gru_attention", build_attention("gru", u, n, ds["train"].X.shape[1:]), ds, TASK,
                      seeds=(0,) if step == "e2" else (1, 2), config=f"L={L} units={u} layers={n}", splits=("val",))
        t[["lookback", "units", "layers"]] = L, u, n
    elif step == "e1":
        c, feats = chosen_config(), INPUT_SETS_1H[chosen_set()][1]
        ds = load_dataset(lookback=c["lookback"], horizons=HORIZONS, features=feats, grid=GRID)
        cfg = f"L={c['lookback']} units={c['units']} layers={c['layers']} F={len(feats)}"
        shape = ds["train"].X.shape[1:]
        if rest == "baselines":
            t = baseline_rows(ds, cfg)
        else:
            build = build_attention(rest.split("_")[0], c["units"], c["layers"], shape) \
                if rest in ATTENTION_MODELS else VARIANTS[rest](c["units"], shape)
            t = run_seeds(rest, build, ds, TASK, SEEDS, config=cfg, splits=SPLITS)
    else:
        raise ValueError(job)
    (OUT / step).mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / step / f"{job}.csv", index=False)
    return t


def collect() -> None:
    """Merge per-job CSVs. E2c rows join the E2 table; E1 must come from a single config."""
    for step, folders in (("e3", ("e3",)), ("e2", ("e2", "e2c")), ("e1", ("e1",))):
        files = sorted(f for d in folders for f in (OUT / d).glob("*.csv"))
        if not files:
            continue
        t = pd.concat(pd.read_csv(f) for f in files)
        if step == "e1":
            assert t.config.nunique() == 1, f"E1 mixes configs {t.config.unique()}: stale job files?"
        t.to_csv(table_path(step), index=False)
        print(f"{step}: {len(files)} jobs merged")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[0] == "--grid":  # older command lines
        assert args[1] == "1h", "only the hourly grid is supported"
        args = args[2:]
    cmd = args[0]
    if cmd == "jobs":
        print("\n".join(jobs(args[1])))
    elif cmd == "run":
        t = run(args[1])
        print(args[1], "done", t[["model", "split", "NSE", "MAE"]].round(3).to_dict("records")[:2], flush=True)
    elif cmd == "collect":
        collect()
        if table_path("e3").exists():
            print("chosen input set:", chosen_set())
        if table_path("e2").exists() and (OUT / "e2c").exists():
            print("chosen:", chosen_config())
        for step in ("e3", "e1"):
            if table_path(step).exists():
                print(summarize(pd.read_csv(table_path(step)).fillna({"config": ""})).to_string())
    else:
        raise SystemExit(f"unknown command {cmd!r}; use jobs | run | collect")
