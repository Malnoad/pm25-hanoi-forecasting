"""Experiment: two fixes for under-prediction (PLAN open question, decided 24/11/2026). Val only (S9).

  (a) window level: subtract each window's mean log-PM2.5 from its PM2.5 input channel and its
      target, add it back after prediction (per-window normalization, FEATURE_RULES F6).
  (b) smearing: multiply exp(prediction) by mean(exp(residual)) fitted on train residuals
      (Duan's correction for converting a log-space mean back to the original scale).
Models: linear regression and a 64-unit LSTM (3 seeds), Task 1 (t+2 = 6 h).
Run: python exp_bias.py  → results/bias_fixes.csv + printed summary
"""

import dataclasses

import keras
import numpy as np
import pandas as pd

from baselines import LinearBaseline
from data import FEATURES, TARGET, Windows, load_dataset, smearing_factor
from metrics import all_metrics
from train import RESULTS, fit

PM = FEATURES.index(TARGET)


def window_level(w: Windows) -> np.ndarray:
    """Mean normalized log-PM2.5 over the input window, shape (N, 1)."""
    return w.X[:, :, PM].mean(axis=1, keepdims=True)


def remove_level(w: Windows) -> Windows:
    lvl = window_level(w)
    X = w.X.copy()
    X[:, :, PM] -= lvl
    return dataclasses.replace(w, X=X, y=w.y - lvl)


def to_log1p(pred_norm: np.ndarray, stats) -> np.ndarray:
    return pred_norm * stats.std[TARGET] + stats.mean[TARGET]


def evaluate(name, pred_norm, w: Windows, stats, smear=1.0) -> dict:
    p = np.exp(to_log1p(pred_norm, stats)) * smear - 1
    o, p = w.y_ugm3[:, 0], p[:, 0]
    hi = o > 75
    return {"model": name, **all_metrics(o, p), "bias": float(np.mean(p - o)),
            "bias_obs>75": float(np.mean(p[hi] - o[hi]))}


def build_lstm(shape):
    def build():
        inp = keras.Input(shape=shape)
        h = keras.layers.LSTM(64)(inp)
        return keras.Model(inp, keras.layers.Dense(1)(keras.layers.Dropout(0.2)(h)))
    return build


def predictions(ds, level: bool, seeds):
    """Yield (model name, normalized-log predictions on train and val), level added back if used."""
    tr, va = ds["train"], ds["val"]
    if level:
        tr, va = remove_level(tr), remove_level(va)
    back_tr = window_level(ds["train"]) if level else 0.0
    back_va = window_level(ds["val"]) if level else 0.0
    lin = LinearBaseline().fit(tr, ds["stats"]).model
    yield "linear", lin.predict(tr.X.reshape(len(tr.X), -1)) + back_tr, lin.predict(va.X.reshape(len(va.X), -1)) + back_va
    for seed in seeds:
        m, _ = fit(build_lstm(tr.X.shape[1:]), {"train": tr, "val": va}, seed)
        yield f"lstm_s{seed}", m.predict(tr.X, verbose=0) + back_tr, m.predict(va.X, verbose=0) + back_va


def run(seeds=(0, 1, 2)) -> pd.DataFrame:
    ds = load_dataset(horizons=(2,))
    st, rows = ds["stats"], []
    for level in (False, True):
        for name, p_tr, p_va in predictions(ds, level, seeds):
            s = float(smearing_factor(p_tr, ds["train"].y, st)[0])
            for smear in (False, True):
                fix = "+".join(f for f, on in [("window_level", level), ("smearing", smear)] if on) or "none"
                rows.append({"fix": fix, "smear_factor": s if smear else 1.0,
                             **evaluate(name, p_va, ds["val"], st, s if smear else 1.0)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t = run()
    RESULTS.mkdir(exist_ok=True)
    t.to_csv(RESULTS / "bias_fixes.csv", index=False)
    t["family"] = t["model"].str.replace(r"_s\d+", "", regex=True)
    cols = ["R2", "NSE", "MAE", "RMSE", "bias", "bias_obs>75", "smear_factor"]
    g = t.groupby(["family", "fix"], sort=False)[cols]
    print("val, Task 1 (6 h). LSTM = mean ± std over 3 seeds")
    print((g.mean().round(2).astype(str) + " ± " + g.std().fillna(0).round(2).astype(str)).to_string())
