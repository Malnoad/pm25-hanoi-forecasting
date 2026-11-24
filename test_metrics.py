"""Checks that R² and NSE behave as the slides define them.  Run: python test_metrics.py"""

import numpy as np
from sklearn.metrics import r2_score

from metrics import all_metrics, per_step_metrics, pooled_metrics

rng = np.random.default_rng(0)
o = rng.gamma(2.0, 20.0, size=500)  # PM2.5-like, right-skewed

# perfect forecast
m = all_metrics(o, o)
assert np.isclose(m["R2"], 1) and np.isclose(m["NSE"], 1) and m["MAE"] == 0 and m["RMSE"] == 0

# systematic +10 µg/m³ bias: R² stays 1, NSE drops, MAE = RMSE = 10
m = all_metrics(o, o + 10)
assert np.isclose(m["R2"], 1) and m["NSE"] < 1
assert np.isclose(m["MAE"], 10) and np.isclose(m["RMSE"], 10)

# always predicting the mean: NSE = 0
assert np.isclose(all_metrics(o, np.full_like(o, o.mean()))["NSE"], 0)

# sklearn's r2_score is NSE, not the slides' R²
p = o + rng.normal(5, 10, size=o.size)
assert np.isclose(r2_score(o, p), all_metrics(o, p)["NSE"])
assert not np.isclose(r2_score(o, p), all_metrics(o, p)["R2"])

# multi-step: pooled NSE differs from the mean of per-step NSE
O = np.stack([o, 1.5 * np.roll(o, 1), 2 * np.roll(o, 2)], axis=1)  # steps with different spread
P = O + rng.normal(0, [5, 15, 30], size=O.shape)  # error grows with the step
steps = per_step_metrics(O, P)
assert steps[0]["RMSE"] < steps[1]["RMSE"] < steps[2]["RMSE"]
assert not np.isclose(pooled_metrics(O, P)["NSE"], np.mean([s["NSE"] for s in steps]))

print("metrics OK")
