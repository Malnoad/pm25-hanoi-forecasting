"""The four metrics from the course slides (chapter 2.1), shared by all three tasks.

Use on values in original units (µg/m³ for PM2.5), never on log/normalized values.
  all_metrics(o, p)          -> {"R2", "NSE", "MAE", "RMSE"} for 1-D arrays
  per_step_metrics(O, P)     -> one dict per forecast step, for (N, H) arrays (Task 2)
  pooled_metrics(O, P)       -> one dict over all N*H pairs flattened (Task 2)

Note: sklearn's r2_score computes NSE (1 - SSE/SST), not the slides' R² (squared Pearson
correlation). Don't use it for the R² column.
"""

import numpy as np


def r2(o: np.ndarray, p: np.ndarray) -> float:
    """Squared Pearson correlation between observed o and predicted p (slides' R², range 0..1)."""
    o, p = np.asarray(o, float).ravel(), np.asarray(p, float).ravel()
    if o.std() == 0 or p.std() == 0:
        return float("nan")  # undefined for a constant series
    return float(np.corrcoef(o, p)[0, 1] ** 2)


def nse(o: np.ndarray, p: np.ndarray) -> float:
    """Nash–Sutcliffe efficiency: 1 - SSE / sum((o - mean(o))^2). 1 perfect, 0 = predicting the mean."""
    o, p = np.asarray(o, float).ravel(), np.asarray(p, float).ravel()
    return float(1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2))


def mae(o: np.ndarray, p: np.ndarray) -> float:
    o, p = np.asarray(o, float).ravel(), np.asarray(p, float).ravel()
    return float(np.mean(np.abs(o - p)))


def rmse(o: np.ndarray, p: np.ndarray) -> float:
    o, p = np.asarray(o, float).ravel(), np.asarray(p, float).ravel()
    return float(np.sqrt(np.mean((o - p) ** 2)))


def all_metrics(o: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {"R2": r2(o, p), "NSE": nse(o, p), "MAE": mae(o, p), "RMSE": rmse(o, p)}


def per_step_metrics(O: np.ndarray, P: np.ndarray) -> list[dict[str, float]]:
    """Metrics for each forecast step h (column) of (N, H) arrays."""
    O, P = np.asarray(O, float), np.asarray(P, float)
    assert O.shape == P.shape and O.ndim == 2, f"expected matching (N, H) arrays, got {O.shape}, {P.shape}"
    return [all_metrics(O[:, h], P[:, h]) for h in range(O.shape[1])]


def pooled_metrics(O: np.ndarray, P: np.ndarray) -> dict[str, float]:
    """Metrics over all N*H pairs at once. Not equal to the mean of per_step_metrics for R²/NSE."""
    return all_metrics(np.ravel(O), np.ravel(P))
