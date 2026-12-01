"""The three baselines (proposal 3.2 / 4.3) for Task 1 and Task 2.  Run: python baselines.py

Each baseline maps a Windows object to predictions in µg/m³, shape (N, H):
  persistence(w)        PM2.5(t + h) = PM2.5(t)
  same_time_yesterday(w) PM2.5(t + h) = PM2.5(t + h − 1 day)  (8 steps at 3 h, 24 at 1 h)
  LinearBaseline        least squares on the flattened window (L × F numbers) → normalized log target.
                        One output column per horizon = one independent linear model per step
                        (least squares fits each output column separately). Smearing-corrected
                        like every model trained in log space (see data.to_ugm3).
Writes results/baselines.csv with per-step and pooled metrics for val and test.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from data import Stats, Windows, load_dataset, smearing_factor, to_ugm3
from metrics import per_step_metrics, pooled_metrics

RESULTS = Path(__file__).parent / "results"


def persistence(w: Windows, stats: Stats) -> np.ndarray:
    return np.repeat(to_ugm3(w.pm_now, stats)[:, None], len(w.horizons), axis=1)


def same_time_yesterday(w: Windows, stats: Stats) -> np.ndarray:
    return to_ugm3(w.lag_day, stats)


class LinearBaseline:
    """Linear regression on the flattened input window (chapter 2.1 model, closed-form fit)."""

    def fit(self, w: Windows, stats: Stats) -> "LinearBaseline":
        self.model = LinearRegression().fit(w.X.reshape(len(w.X), -1), w.y)
        self.smear = smearing_factor(self.model.predict(w.X.reshape(len(w.X), -1)), w.y, stats)
        return self

    def predict(self, w: Windows, stats: Stats) -> np.ndarray:
        return to_ugm3(self.model.predict(w.X.reshape(len(w.X), -1)), stats, self.smear)


def score(task: str, model: str, split: str, w: Windows, pred: np.ndarray) -> list[dict]:
    """One row per horizon step, plus a pooled row when there is more than one step."""
    rows = [{"task": task, "model": model, "split": split, "step": f"t+{h} ({w.step_hours * h} h)", **m}
            for h, m in zip(w.horizons, per_step_metrics(w.y_ugm3, pred))]
    if len(w.horizons) > 1:
        rows.append({"task": task, "model": model, "split": split, "step": "pooled",
                     **pooled_metrics(w.y_ugm3, pred)})
    return rows


def run() -> pd.DataFrame:
    rows = []
    for task, horizons in [("task1", (2,)), ("task2", tuple(range(1, 6)))]:
        ds = load_dataset(lookback=16, horizons=horizons)
        lin = LinearBaseline().fit(ds["train"], ds["stats"])
        for split in ("val", "test"):
            w = ds[split]
            for name, pred in [("persistence", persistence(w, ds["stats"])),
                               ("same_time_yesterday", same_time_yesterday(w, ds["stats"])),
                               ("linear_regression", lin.predict(w, ds["stats"]))]:
                rows += score(task, name, split, w, pred)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    table = run()
    table.to_csv(RESULTS / "baselines.csv", index=False)
    pd.set_option("display.width", 140)
    print(table.round(3).to_string(index=False))
