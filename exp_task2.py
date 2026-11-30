"""Task 2 experiments (hourly, PM2.5 at t+1 .. t+5 h), one process per job so jobs can run in parallel.

  python exp_task2.py jobs f        # inputs: Seq2Seq GRU+Att on the 15 / 21 / all sets (+ linear), 3 seeds
  python exp_task2.py jobs e4       # models on the chosen input set (needs collected f)
  python exp_task2.py run <job>     # one job → results/task2/<step>/<job>.csv
  python exp_task2.py collect       # merge → results/task2_f.csv, results/task2_e4.csv
  python exp_task2.py run main      # main model, seed 0: weights + test forecasts + α (needs collected e4)

  f   input sets (Lam, 29/11/2026): 15 = the group's Task 1 set, 21 = our Task 1 set, all = the complete
      variable pool (data.FEATURES_EVERY), each without the interpolated gases (30/11) → 14 / 18 / 45. Chosen by the 3-seed mean pooled val NSE of Seq2Seq GRU+Att.
  E4  persistence, same time yesterday, linear regression (one per step), vector GRU+Att (the Task 1 model
      with 5 outputs), Seq2Seq GRU, Seq2Seq GRU+Att, and Seq2Seq GRU+Att learning the change, either since t
      (_change) or since the previous step (_step, added 29/11 after _change collapsed); 3 seeds.
      The Seq2Seq GRU+Att rows come from step f (same set, same seeds → same runs).
Fixed: window 24 h and 64 units (picked on val by the hourly Task 1 E2/E2c), 1 layer, the hourly split
(train 08/2022–12/2024, val 01–06/2025, test 07–12/2025, extra test 01–10/2026). Selection on val only (S9).
"""

import sys
from pathlib import Path

import pandas as pd

from baselines import LinearBaseline, persistence, same_time_yesterday, score
from data import FEATURES, FEATURES_15, FEATURES_EVERY, load_dataset, without_interpolated
from models_task1 import build_attention
from models_task2 import build_seq2seq, task2_inputs
from train import RESULTS, run_seeds, summarize

TASK, HORIZONS, SEEDS = "task2", (1, 2, 3, 4, 5), (0, 1, 2)
LOOKBACK, UNITS, GRID = 24, 64, "1h"
SPLITS = ("val", "test", "test2026")
OUT = RESULTS / "task2"
# Every set drops the gases Open-Meteo interpolates from 3-hourly values (data.INTERPOLATED, 30/11): 15 → 14,
# 21 → 18, 49 → 45. The runs with them are kept in results/task2_with_gases/ for the report.
_F14, _F18, _FALL = (without_interpolated(f) for f in (FEATURES_15, FEATURES, FEATURES_EVERY))
FEATURE_SETS = {"f14": (f"{len(_F14)} (group Task 1 set without NO2)", _F14),
                "f18": (f"{len(_F18)} (our Task 1 set without CO, NO2, SO2)", _F18),
                "fall": (f"all {len(_FALL)}", _FALL)}
MAIN_CANDIDATES = ("s2s_gru", "s2s_gru_att", "s2s_gru_att_change", "s2s_gru_att_step")  # the encoder–decoder variants


def chosen_set() -> str:
    """Input set with the best 3-seed mean pooled val NSE of Seq2Seq GRU+Att (needs collected f)."""
    f = pd.read_csv(RESULTS / "task2_f.csv")
    val = f[(f.split == "val") & (f.step == "pooled") & (f.model == "s2s_gru_att")]
    assert val.groupby("config").seed.nunique().eq(len(SEEDS)).all() and val.config.nunique() == 3, "f incomplete"
    best = val.groupby("config").NSE.mean().idxmax()
    return next(k for k, (label, _) in FEATURE_SETS.items() if label == best)


def main_model() -> str:
    """Encoder–decoder variant with the best 3-seed mean pooled val NSE (needs collected e4)."""
    e4 = pd.read_csv(RESULTS / "task2_e4.csv")
    val = e4[(e4.split == "val") & (e4.step == "pooled") & e4.model.isin(MAIN_CANDIDATES)]
    return val.groupby("model").NSE.mean().idxmax()


def baseline_rows(ds: dict, config: str, only=None) -> pd.DataFrame:
    lin = LinearBaseline().fit(ds["train"], ds["stats"])
    rows = []
    for split in SPLITS:
        w = ds[split]
        for name, pred in [("persistence", lambda: persistence(w, ds["stats"])),
                           ("same_time_yesterday", lambda: same_time_yesterday(w, ds["stats"])),
                           ("linear_regression", lambda: lin.predict(w, ds["stats"]))]:
            if only is None or name in only:
                rows += [{**r, "config": config} for r in score(TASK, name, split, w, pred())]
    return pd.DataFrame(rows)


def jobs(step: str) -> list[str]:
    if step == "f":
        return [f"f_{k}" for k in FEATURE_SETS]
    if step == "e4":
        return ["e4_baselines", "e4_vector_gru_att", "e4_s2s_gru", "e4_s2s_gru_att_change", "e4_s2s_gru_att_step"]
    raise ValueError(step)


def run_main() -> None:
    """Main model (seed 0, chosen set): weights for the demo, test forecasts and attention for the figures."""
    import numpy as np
    from models_task2 import attention_weights
    from train import fit, predict_ugm3, train_smearing

    name, key = main_model(), chosen_set()
    ds = load_dataset(lookback=LOOKBACK, horizons=HORIZONS, features=FEATURE_SETS[key][1], grid=GRID)
    att = "_att" in name
    change = "origin" if name.endswith("_change") else "previous" if name.endswith("_step") else None
    model, hist = fit(build_seq2seq(UNITS, attention=att, change=change), ds, seed=0, inputs_fn=task2_inputs)
    smear = train_smearing(model, ds, task2_inputs)
    OUT.mkdir(parents=True, exist_ok=True)
    model.save_weights(OUT / "main_seed0.weights.h5")
    w = ds["test"]
    out = {"model": name, "features": key, "smear": smear, "origin_s": w.origin.as_unit("s").asi8,  # UTC, seconds
           "y_ugm3": w.y_ugm3, "pred_ugm3": predict_ugm3(model, w, ds["stats"], task2_inputs, smear),
           "epochs": len(hist.history["loss"])}
    if att:
        out["alpha"] = attention_weights(model, task2_inputs(w)).astype("float32")  # (N, 5, 24)
    np.savez_compressed(OUT / "main_seed0_test.npz", **out)
    print("saved", OUT / "main_seed0_test.npz", name, key)


def run(job: str) -> pd.DataFrame:
    step, rest = job.split("_", 1)
    key = rest if step == "f" else chosen_set()
    label, feats = FEATURE_SETS[key]
    ds = load_dataset(lookback=LOOKBACK, horizons=HORIZONS, features=feats, grid=GRID)
    shape = ds["train"].X.shape[1:]
    if step == "f":
        t = pd.concat([baseline_rows(ds, label, only={"linear_regression"}),
                       run_seeds("s2s_gru_att", build_seq2seq(UNITS, attention=True), ds, TASK, SEEDS,
                                 inputs_fn=task2_inputs, config=label, splits=SPLITS)])
    elif rest == "baselines":
        t = baseline_rows(ds, label)
    elif rest == "vector_gru_att":
        t = run_seeds(rest, build_attention("gru", UNITS, 1, shape, horizons=len(HORIZONS)), ds, TASK, SEEDS,
                      config=label, splits=SPLITS)
    else:
        att = rest != "s2s_gru"
        change = "origin" if rest.endswith("_change") else "previous" if rest.endswith("_step") else None
        t = run_seeds(rest, build_seq2seq(UNITS, attention=att, change=change), ds, TASK, SEEDS,
                      inputs_fn=task2_inputs, config=label, splits=SPLITS)
    (OUT / step).mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / step / f"{job}.csv", index=False)
    return t


def collect() -> None:
    for step in ("f", "e4"):
        files = sorted((OUT / step).glob("*.csv"))
        if not files:
            continue
        t = pd.concat(pd.read_csv(f) for f in files)
        if step == "e4":  # Seq2Seq GRU+Att on the chosen set was already run in step f
            f = pd.read_csv(RESULTS / "task2_f.csv")
            t = pd.concat([t, f[(f.model == "s2s_gru_att") & (f.config == FEATURE_SETS[chosen_set()][0])]])
            assert t.config.nunique() == 1, f"E4 mixes input sets {t.config.unique()}"
        t.to_csv(RESULTS / f"task2_{step}.csv", index=False)
        print(f"{step}: {len(files)} jobs merged")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "jobs":
        print("\n".join(jobs(sys.argv[2])))
    elif cmd == "run" and sys.argv[2] == "main":
        run_main()
    elif cmd == "run":
        t = run(sys.argv[2])
        print(sys.argv[2], "done", flush=True)
    elif cmd == "collect":
        collect()
        for step in ("f", "e4"):
            p = RESULTS / f"task2_{step}.csv"
            if p.exists():
                t = pd.read_csv(p)
                print(f"--- {step} (pooled) ---")
                print(summarize(t[t.step == "pooled"]).to_string())
        if (RESULTS / "task2_f.csv").exists():
            print("chosen input set:", chosen_set())
    else:
        raise SystemExit(f"unknown command {cmd!r}; use jobs | run | collect")
