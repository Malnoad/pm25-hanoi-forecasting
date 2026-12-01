"""Task 2 experiments (hourly, PM2.5 at t+1 .. t+5 h), one process per job so jobs can run in parallel.

  python exp_task2.py jobs e4       # models on Task 1's choices (needs the hourly Task 1 E3 + E2/E2c collected)
  python exp_task2.py run <job>     # one job → results/task2/e4/<job>.csv
  python exp_task2.py collect       # merge → results/task2_e4.csv
  python exp_task2.py run main      # final model (E5 rule): member weights, test forecasts, α (needs collected e5)

Inherited from the hourly Task 1 (01/12/2026, Lam: "Task 1 picks, Task 2 inherits"): the input set (its E3,
data.INPUT_SETS_1H), window length, units and layers (its E2/E2c), the data, split, cleaning (CAMS fault blanked)
and training rules. Task 2 no longer runs its own input-set step; the 30/11 runs are archived in results/.
  E4  persistence, same time yesterday, linear regression (one per step), vector GRU+Att (the Task 1 model
      with 5 outputs), Seq2Seq GRU, Seq2Seq GRU+Att, and Seq2Seq GRU+Att learning the change, either since t
      (_change) or since the previous step (_step); 3 seeds. Selection on val only (S9).
  E5  improvements to the main model (01/12/2026), 3 seeds each, predictions saved per seed:
      base (main model again), ss (scheduled sampling, own output fed back with p rising 0 → 1 over 20 epochs),
      wpeak (train windows weighted by sqrt(mean target / train mean)), then ss_wpeak if both beat base on val.
      `collect` adds the 3-seed average of each variant (mean in log space, smearing refit on train) as
      <variant>_mean3. Final model = best pooled val NSE among base, the variants and their averages.

  python exp_task2.py jobs e5 | jobs e5c      # e5c = the combination, only if both changes help on val
"""

import sys
from functools import cache

import pandas as pd

import exp_task1
from baselines import LinearBaseline, persistence, same_time_yesterday, score
from data import INPUT_SETS_1H as FEATURE_SETS, load_dataset
from models_task1 import build_attention
import numpy as np

from baselines import score as score_rows
from data import smearing_factor, to_ugm3
from models_task2 import SamplingSchedule, build_seq2seq, task2_inputs
from train import RESULTS, run_seeds, summarize

TASK, HORIZONS, SEEDS = "task2", (1, 2, 3, 4, 5), (0, 1, 2)
GRID = "1h"
SPLITS = ("val", "test", "test2026")
OUT = RESULTS / "task2"
MAIN_CANDIDATES = ("s2s_gru", "s2s_gru_att", "s2s_gru_att_change", "s2s_gru_att_step")  # the encoder–decoder variants


@cache
def shared() -> dict:
    """Task 1's picks: {"set", "lookback", "units", "layers"}. The Seq2Seq decoder is one GRUCell, so 1 layer."""
    c = exp_task1.hourly_choice()
    assert c["layers"] == 1, "Seq2Seq supports one layer; extend models_task2 before using more"
    return c


def chosen_set() -> str:
    return shared()["set"]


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
    if step == "e4":
        return ["e4_baselines", "e4_vector_gru_att", "e4_s2s_gru", "e4_s2s_gru_att", "e4_s2s_gru_att_change",
                "e4_s2s_gru_att_step"]
    if step == "e5":
        return ["e5_base", "e5_ss", "e5_wpeak"]
    if step == "e5c":
        kept = e5_kept()
        return ["e5_ss_wpeak"] if {"ss", "wpeak"} <= set(kept) else []
    raise ValueError(step)


def run_main() -> None:
    """Final model (E5 rule, `final_model`): retrain its seeds (training is deterministic, so they equal the E5
    runs), save each member's weights for the demo, and the test forecasts (seed average if the final model is
    one) and every member's attention weights for the report."""
    from models_task2 import attention_weights
    from train import fit, predict_norm

    name, c = final_model(), shared()
    variant = name.removeprefix("e5_").removesuffix("_mean3")
    seeds = SEEDS if name.endswith("_mean3") else (0,)
    ds = load_dataset(lookback=c["lookback"], horizons=HORIZONS, features=FEATURE_SETS[c["set"]][1], grid=GRID)
    parts = variant.split("_")
    fit_kw = {"callbacks": (SamplingSchedule(E5_RAMP),) if "ss" in parts else (),
              "sample_weight": peak_weights(ds["train"]) if "wpeak" in parts else None}
    OUT.mkdir(parents=True, exist_ok=True)
    norm, alphas, epochs = {s: [] for s in ("train", *SPLITS)}, [], []
    for seed in seeds:
        model, hist = fit(build_seq2seq(c["units"], attention=True, sampling="ss" in parts), ds, seed,
                          task2_inputs, **fit_kw)
        model.save_weights(OUT / f"final_seed{seed}.weights.h5")
        for s in norm:
            norm[s].append(predict_norm(model, ds[s], task2_inputs))
        alphas.append(attention_weights(model, task2_inputs(ds["test"])).astype("float32"))  # (N, 5, lookback)
        epochs.append(len(hist.history["loss"]))
    avg = {s: np.mean(v, axis=0) for s, v in norm.items()}
    smear = smearing_factor(avg["train"], ds["train"].y, ds["stats"])
    w = ds["test"]
    np.savez_compressed(OUT / "final_test.npz", model=name, variant=variant, seeds=np.array(seeds), features=c["set"],
                        smear=smear, origin_s=w.origin.as_unit("s").asi8, y_ugm3=w.y_ugm3,
                        pred_ugm3=to_ugm3(avg["test"], ds["stats"], smear), alpha=np.stack(alphas),  # (S, N, 5, L)
                        epochs=np.array(epochs))
    print("saved", OUT / "final_test.npz", name, "epochs", epochs)


def run(job: str) -> pd.DataFrame:
    step, rest = job.split("_", 1)
    if step == "e5":
        return run_e5(rest)
    assert step == "e4", job
    c = shared()
    label, feats = FEATURE_SETS[c["set"]]
    ds = load_dataset(lookback=c["lookback"], horizons=HORIZONS, features=feats, grid=GRID)
    shape, units = ds["train"].X.shape[1:], c["units"]
    if rest == "baselines":
        t = baseline_rows(ds, label)
    elif rest == "vector_gru_att":
        t = run_seeds(rest, build_attention("gru", units, 1, shape, horizons=len(HORIZONS)), ds, TASK, SEEDS,
                      config=label, splits=SPLITS)
    else:
        att = rest != "s2s_gru"
        change = "origin" if rest.endswith("_change") else "previous" if rest.endswith("_step") else None
        t = run_seeds(rest, build_seq2seq(units, attention=att, change=change), ds, TASK, SEEDS,
                      inputs_fn=task2_inputs, config=label, splits=SPLITS)
    (OUT / step).mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / step / f"{job}.csv", index=False)
    return t


E5_RAMP = 20


def peak_weights(w) -> np.ndarray:
    """One weight per window ∝ sqrt(mean target PM2.5 / train mean), normalized to mean 1."""
    v = np.sqrt(w.y_ugm3.mean(axis=1) / w.y_ugm3.mean())
    return (v / v.mean()).astype("float32")


def run_e5(variant: str) -> pd.DataFrame:
    assert main_model() == "s2s_gru_att", "E5 builds on Seq2Seq GRU+Att"
    c = shared()
    label, feats = FEATURE_SETS[c["set"]]
    ds = load_dataset(lookback=c["lookback"], horizons=HORIZONS, features=feats, grid=GRID)
    parts = variant.split("_")
    fit_kw = {"callbacks": (SamplingSchedule(E5_RAMP),) if "ss" in parts else (),
              "sample_weight": peak_weights(ds["train"]) if "wpeak" in parts else None}
    t = run_seeds(f"e5_{variant}", build_seq2seq(c["units"], attention=True, sampling="ss" in parts), ds, TASK,
                  SEEDS, inputs_fn=task2_inputs, config=label, splits=SPLITS, fit_kw=fit_kw,
                  preds_to=OUT / "e5_preds" / variant)
    (OUT / "e5").mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "e5" / f"e5_{variant}.csv", index=False)
    return t


def e5_mean3_rows(variant: str, ds: dict) -> list[dict]:
    """Score the 3-seed average of a variant: mean of normalized log predictions, smearing refit on train."""
    P = [np.load(OUT / "e5_preds" / f"{variant}_seed{s}.npz") for s in SEEDS]
    avg = {k: np.mean([p[k] for p in P], axis=0) for k in P[0].files}
    smear = smearing_factor(avg["train"], ds["train"].y, ds["stats"])
    rows = []
    for split in SPLITS:
        pred = to_ugm3(avg[split], ds["stats"], smear)
        rows += [{**r, "seed": -1, "config": FEATURE_SETS[shared()["set"]][0]} for r in
                 score_rows(TASK, f"e5_{variant}_mean3", split, ds[split], pred)]
    return rows


def e5_val() -> pd.Series:
    e5 = pd.read_csv(RESULTS / "task2_e5.csv")
    return e5[(e5.split == "val") & (e5.step == "pooled")].groupby("model").NSE.mean()


def e5_kept() -> list[str]:
    """Single changes whose 3-seed mean pooled val NSE beats base (needs collected e5)."""
    v = e5_val()
    return [x for x in ("ss", "wpeak") if f"e5_{x}" in v and v[f"e5_{x}"] > v["e5_base"]]


def final_model() -> str:
    """Best pooled val NSE among the E5 runs and their 3-seed averages."""
    return e5_val().idxmax()


def collect() -> None:
    files = sorted((OUT / "e4").glob("*.csv"))
    t = pd.concat(pd.read_csv(f) for f in files)
    assert t.config.nunique() == 1, f"E4 mixes input sets {t.config.unique()}: stale job files?"
    t.to_csv(RESULTS / "task2_e4.csv", index=False)
    print(f"e4: {len(files)} jobs merged")
    files = sorted((OUT / "e5").glob("*.csv"))
    if files:
        c = shared()
        ds = load_dataset(lookback=c["lookback"], horizons=HORIZONS, features=FEATURE_SETS[c["set"]][1], grid=GRID)
        t = pd.concat(pd.read_csv(f) for f in files)
        variants = [f.stem.removeprefix("e5_") for f in files]
        t = pd.concat([t, pd.DataFrame([r for v in variants for r in e5_mean3_rows(v, ds)])])
        t.to_csv(RESULTS / "task2_e5.csv", index=False)
        print(f"e5: {len(files)} jobs merged (+ 3-seed averages)")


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
        t = pd.read_csv(RESULTS / "task2_e4.csv")
        print("inherited from Task 1:", shared())
        print(summarize(t[t.step == "pooled"]).to_string())
        if (RESULTS / "task2_e5.csv").exists():
            t = pd.read_csv(RESULTS / "task2_e5.csv")
            print(summarize(t[t.step == "pooled"]).to_string())
            print("E5 kept:", e5_kept(), "| final model:", final_model())
    else:
        raise SystemExit(f"unknown command {cmd!r}; use jobs | run | collect")
