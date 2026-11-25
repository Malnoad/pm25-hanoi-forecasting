"""Task 1 experiments (proposal 6.4), one process per job so jobs can run in parallel.

  python exp_task1.py jobs e2          # list E2 job names (one per config)
  python exp_task1.py jobs e2c         # top-3 E2 configs re-run with seeds 1, 2 (needs collected E2)
  python exp_task1.py jobs e1e3        # list E1 + E3 job names (needs collected E2 + E2c)
  python exp_task1.py run <job>        # run one job → results/task1/<step>/<job>.csv
  python exp_task1.py collect          # merge per-job CSVs → results/task1_e2.csv, _e1.csv, _e3.csv

Parallel example (9 at a time, 2 threads each):
  python exp_task1.py jobs e2 | xargs -P 9 -I{} python exp_task1.py run {}

  E2  tuning on val: lookback 8/16/24 × units 32/64/128 × layers 1/2, LSTM+Att, seed 0
  E2c the top 3 configs re-run with seeds 1 and 2; the config is chosen by the 3-seed mean val NSE
      (one seed cannot separate them: top-3 gap 0.03 < seed spread ≈ 0.04)
  E1  3 baselines + 5 variants with the E2 config, 3 seeds, val + test
  E3  LSTM+Att with 21 (default) / all 23 / no-weather inputs, 3 seeds (+ linear on each set);
      e3g repeats it on the main model (best attention variant on E1 val)
Selection uses val only (S9): E2 picks the best val NSE. Models within E1/E3 share windows (S11).
"""

import sys
from itertools import product
from pathlib import Path

import pandas as pd

from baselines import LinearBaseline, persistence, same_time_yesterday, score
from data import FEATURES, FEATURES_ALL, WEATHER, load_dataset
from models_task1 import ATTENTION_MODELS, VARIANTS, build_attention, build_lstm_attention
from train import RESULTS, run_seeds, summarize

TASK, HORIZONS, SEEDS = "task1", (2,), (0, 1, 2)
OUT = RESULTS / "task1"
# E2 and the first E1/E3 used all 23 features (archived in results/task1/archive_23features/).
# From 25/11/2026 the default is 21 (data.FEATURES, no dust/pm10); E3 re-checks the alternatives.
_NO_WEATHER = [f for f in FEATURES if f not in WEATHER]
FEATURE_SETS = {
    "default21": ("21 (default, no dust/pm10)", FEATURES),
    "all23": ("all 23 (proposal)", FEATURES_ALL),
    "noweather": (f"21 minus weather ({len(_NO_WEATHER)})", _NO_WEATHER),
}


N_E2, TOP_K = 18, 3


def e2_val() -> pd.DataFrame:
    """Complete E2 table, val rows only (S9)."""
    e2 = pd.read_csv(RESULTS / "task1_e2.csv")
    e2 = e2[e2.split == "val"]
    assert e2.groupby(["lookback", "units", "layers"]).ngroups == N_E2, "E2 incomplete: run all configs first"
    return e2


def top_configs(k: int = TOP_K) -> list[tuple[int, int, int]]:
    seed0 = e2_val()[lambda d: d.seed == 0].sort_values("NSE", ascending=False)
    return [tuple(int(v) for v in r) for r in seed0[["lookback", "units", "layers"]].head(k).to_numpy()]


def chosen_config() -> dict:
    """Best 3-seed mean val NSE among the top-k seed-0 configs (same val samples for every lookback)."""
    e2 = e2_val()
    top = top_configs()
    e2 = e2[[tuple(r) in top for r in e2[["lookback", "units", "layers"]].to_numpy()]]
    assert (e2.groupby(["lookback", "units", "layers"]).seed.nunique() == 3).all(), "run the e2c jobs first"
    L, u, n = e2.groupby(["lookback", "units", "layers"]).NSE.mean().idxmax()
    return {"lookback": int(L), "units": int(u), "layers": int(n)}


def main_model() -> str:
    """Main Task 1 model = the attention variant with the best 3-seed mean val NSE in E1 (decided 25/11)."""
    e1 = pd.read_csv(RESULTS / "task1_e1.csv")
    val = e1[(e1.split == "val") & e1.model.isin(ATTENTION_MODELS)]
    return val.groupby("model").NSE.mean().idxmax()


def baseline_rows(ds, label: str, only=None) -> pd.DataFrame:
    lin = LinearBaseline().fit(ds["train"], ds["stats"])
    rows = []
    for split in ("val", "test"):
        w = ds[split]
        for name, pred in [("persistence", lambda: persistence(w, ds["stats"])),
                           ("same_time_yesterday", lambda: same_time_yesterday(w, ds["stats"])),
                           ("linear_regression", lambda: lin.predict(w, ds["stats"]))]:
            if only is None or name in only:
                rows += [{**r, "seed": 0, "config": label} for r in score(TASK, name, split, w, pred())]
    return pd.DataFrame(rows)


def jobs(step: str) -> list[str]:
    if step == "e2":
        return [f"e2_L{L}_u{u}_l{n}" for L, u, n in product((8, 16, 24), (32, 64, 128), (1, 2))]
    if step == "e2c":
        return [f"e2c_L{L}_u{u}_l{n}" for L, u, n in top_configs()]
    if step == "e3g":  # E3 repeated on the main model (GRU + Attention, chosen 25/11 from E1 val)
        return [f"e3g_{k}" for k in FEATURE_SETS]
    return ["e1_baselines"] + [f"e1_{v}" for v in VARIANTS] + [f"e3_{k}" for k in FEATURE_SETS]


def run(job: str) -> pd.DataFrame:
    step, rest = job.split("_", 1)
    if step in ("e2", "e2c"):
        L, u, n = (int(p[1:]) for p in rest.split("_"))
        ds = load_dataset(lookback=L, horizons=HORIZONS)
        t = run_seeds("lstm_attention", build_lstm_attention(u, n, ds["train"].X.shape[1:]), ds, TASK,
                      seeds=(0,) if step == "e2" else (1, 2), config=f"L={L} units={u} layers={n}",
                      splits=("val",))
        t[["lookback", "units", "layers"]] = L, u, n
    elif step == "e1":
        c = chosen_config()
        ds = load_dataset(lookback=c["lookback"], horizons=HORIZONS)
        cfg = f"L={c['lookback']} units={c['units']} layers={c['layers']} F={len(FEATURES)}"
        shape = ds["train"].X.shape[1:]
        if rest == "baselines":
            t = baseline_rows(ds, cfg)
        else:
            build = build_attention(rest.split("_")[0], c["units"], c["layers"], shape) \
                if rest in ATTENTION_MODELS else VARIANTS[rest](c["units"], shape)
            t = run_seeds(rest, build, ds, TASK, SEEDS, config=cfg)
    elif step in ("e3", "e3g"):
        c = chosen_config()
        label, feats = FEATURE_SETS[rest]
        ds = load_dataset(lookback=c["lookback"], horizons=HORIZONS, features=feats)
        kind = "lstm" if step == "e3" else main_model().split("_")[0]
        build = build_attention(kind, c["units"], c["layers"], ds["train"].X.shape[1:])
        t = run_seeds(f"{kind}_attention", build, ds, TASK, SEEDS, config=label)
        if step == "e3":
            t = pd.concat([baseline_rows(ds, label, only={"linear_regression"}), t])
    else:
        raise ValueError(job)
    (OUT / step).mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / step / f"{job}.csv", index=False)
    return t


def collect() -> None:
    """Merge per-job CSVs. E2c rows join the E2 table; E1/E3 must come from a single E2 config."""
    for step, folders in (("e2", ("e2", "e2c")), ("e1", ("e1",)), ("e3", ("e3", "e3g"))):
        files = sorted(f for d in folders for f in (OUT / d).glob("*.csv"))
        if not files:
            continue
        t = pd.concat(pd.read_csv(f) for f in files)
        if step == "e1":
            assert t.config.nunique() == 1, f"E1 mixes configs {t.config.unique()}: stale job files?"
        t.to_csv(RESULTS / f"task1_{step}.csv", index=False)
        print(f"{step}: {len(files)} jobs merged")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "jobs":
        print("\n".join(jobs(sys.argv[2])))
    elif cmd == "run":
        t = run(sys.argv[2])
        print(sys.argv[2], "done", t[["model", "split", "NSE", "MAE"]].round(3).to_dict("records")[:2], flush=True)
    elif cmd not in ("collect",):
        raise SystemExit(f"unknown command {cmd!r}; use jobs | run | collect")
    if cmd == "collect":
        collect()
        if (RESULTS / "task1_e2.csv").exists():
            print("chosen:", chosen_config())
        for step in ("e1", "e3"):
            p = RESULTS / f"task1_{step}.csv"
            if p.exists():
                print(summarize(pd.read_csv(p).fillna({"config": ""})).to_string())
