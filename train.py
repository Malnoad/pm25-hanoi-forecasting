"""Shared training harness for Task 1 + 2 (proposal 3.4): one place for the optimizer, early stopping,
seeds and scoring, so every model is trained and compared the same way.

    from train import fit, run_seeds
    model, hist = fit(build_lstm, ds, seed=0)                       # one run
    table = run_seeds("lstm", build_lstm, ds, task="task1")         # 3 seeds → per-run metrics

`build_fn()` returns an uncompiled keras.Model. `inputs_fn(windows)` returns what the model takes
(default: windows.X); Task 2 models pass their own (e.g. X + time_future + teacher-forcing inputs).
"""

from pathlib import Path
from typing import Callable

import keras
import numpy as np
import pandas as pd

from baselines import score
from data import Windows, smearing_factor, to_ugm3

RESULTS = Path(__file__).parent / "results"

# proposal 3.4: Adam 1e-3, batch 64, ≤ 100 epochs, early stop after 10 epochs without val improvement
LR, BATCH, EPOCHS, PATIENCE = 1e-3, 64, 100, 10


def default_inputs(w: Windows):
    return w.X


def fit(build_fn: Callable[[], keras.Model], ds: dict, seed: int,
        inputs_fn: Callable = default_inputs, epochs: int = EPOCHS, verbose: int = 0,
        sample_weight: np.ndarray | None = None, callbacks: tuple = ()):
    """Train on ds["train"], early-stop on ds["val"] (never test, S9). Returns (model, history).
    sample_weight: one weight per train window (validation loss stays unweighted); callbacks: extra Keras
    callbacks, e.g. models_task2.SamplingSchedule."""
    keras.utils.set_random_seed(seed)  # python, numpy and backend seeds
    model = build_fn()
    model.compile(optimizer=keras.optimizers.Adam(LR), loss="mse")
    hist = model.fit(
        inputs_fn(ds["train"]), ds["train"].y,
        validation_data=(inputs_fn(ds["val"]), ds["val"].y),
        epochs=epochs, batch_size=BATCH, shuffle=True,  # shuffles windows inside train only
        sample_weight=sample_weight,
        callbacks=[*callbacks, keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                                             restore_best_weights=True)],
        verbose=verbose,
    )
    return model, hist


def predict_norm(model: keras.Model, w: Windows, inputs_fn: Callable = default_inputs) -> np.ndarray:
    """Model output in normalized log space, shape (N, H)."""
    return np.asarray(model.predict(inputs_fn(w), batch_size=512, verbose=0)).reshape(len(w.y), -1)


def train_smearing(model: keras.Model, ds: dict, inputs_fn: Callable = default_inputs) -> np.ndarray:
    """Smearing factor per horizon from train predictions (applied to every split's predictions)."""
    return smearing_factor(predict_norm(model, ds["train"], inputs_fn), ds["train"].y, ds["stats"])


def predict_ugm3(model: keras.Model, w: Windows, stats, inputs_fn: Callable = default_inputs,
                 smear=1.0) -> np.ndarray:
    return to_ugm3(predict_norm(model, w, inputs_fn), stats, smear)


def run_seeds(name: str, build_fn: Callable[[], keras.Model], ds: dict, task: str, seeds=(0, 1, 2),
              inputs_fn: Callable = default_inputs, config: str = "", splits=("val", "test"),
              save_as: str | None = None, fit_kw: dict | None = None,
              preds_to: Path | None = None) -> pd.DataFrame:
    """Train once per seed; score val and test in µg/m³. Appends to results/<save_as>.csv if given.
    fit_kw: extra arguments for `fit`. preds_to: also save each seed's normalized log predictions for train and
    `splits` to <preds_to>_seed<k>.npz (used to average seeds afterwards)."""
    rows = []
    for seed in seeds:
        model, hist = fit(build_fn, ds, seed, inputs_fn, **(fit_kw or {}))
        smear = train_smearing(model, ds, inputs_fn)
        if preds_to is not None:
            preds_to.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(f"{preds_to}_seed{seed}.npz",
                                **{s: predict_norm(model, ds[s], inputs_fn) for s in ("train", *splits)})
        for split in splits:
            pred = predict_ugm3(model, ds[split], ds["stats"], inputs_fn, smear)
            for r in score(task, name, split, ds[split], pred):
                rows.append({**r, "seed": seed, "config": config, "epochs": len(hist.history["loss"])})
    table = pd.DataFrame(rows)
    if save_as:
        RESULTS.mkdir(exist_ok=True)
        path = RESULTS / f"{save_as}.csv"
        table.to_csv(path, mode="a", header=not path.exists(), index=False)
    return table


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Mean ± std over seeds for each model / split / step."""
    g = table.groupby(["task", "model", "config", "split", "step"], sort=False)[["R2", "NSE", "MAE", "RMSE"]]
    mean, std = g.mean(), g.std()
    text = mean.round(3).astype(str) + " ± " + std.round(3).astype(str)
    return text.where(std.notna(), mean.round(3).astype(str))  # single-run rows (baselines): no ± part


if __name__ == "__main__":
    # smoke test: one small LSTM for Task 1, one seed, few epochs
    from data import load_dataset

    ds = load_dataset(horizons=(2,))

    def build_lstm():
        inp = keras.Input(shape=ds["train"].X.shape[1:])
        h = keras.layers.LSTM(64)(inp)
        return keras.Model(inp, keras.layers.Dense(1)(keras.layers.Dropout(0.2)(h)))

    t = run_seeds("lstm_smoke", build_lstm, ds, task="task1", seeds=(0,), splits=("val",))
    print(t[["model", "split", "step", "R2", "NSE", "MAE", "RMSE", "epochs"]].round(3).to_string(index=False))
