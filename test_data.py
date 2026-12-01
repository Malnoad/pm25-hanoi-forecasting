"""Checks that data.py follows the strict rules in FEATURE_RULES.md.  Run: python test_data.py"""

from pathlib import Path

import numpy as np
import pandas as pd

from data import (CAMS_FAULT, FEATURES, FEATURES_EVERY, GRIDS, SPLITS, STEP, TARGET, Stats, add_features, calendar_features, clean, fit_stats,
                  load_dataset, load_raw, make_windows, normalize, smearing_factor, to_ugm3)

raw = load_raw()
df = clean(raw)
feat = add_features(df)
stats = fit_stats(feat)
norm = normalize(feat, stats)
task1 = {s: make_windows(norm, df[TARGET], s, 16, (2,)) for s in SPLITS}
task2 = {s: make_windows(norm, df[TARGET], s, 16, range(1, 6)) for s in SPLITS}
utc = lambda s: pd.Timestamp(s, tz="UTC")


def check_proposal_example():
    """S3: proposal 3.1 example. Origin 13:00 10/1 Hanoi (= 06:00 UTC) in the test period."""
    w2, w1 = task2["test"], task1["test"]
    o = utc("2026-01-10 06:00")
    i = w2.origin.get_loc(o)
    first_input = utc("2026-01-08 09:00")  # 16:00 8/1 Hanoi
    expected_X = norm.loc[first_input:o, FEATURES].to_numpy(np.float32)
    assert expected_X.shape == (16, len(FEATURES)) and np.allclose(w2.X[i], expected_X)
    # Task 2 labels: 16, 19, 22 h on 10/1 and 01, 04 h on 11/1 Hanoi time
    targets = [utc("2026-01-10 09:00") + k * STEP for k in range(5)]
    assert np.allclose(w2.y_ugm3[i], df.loc[targets, TARGET])
    # Task 1 label: 19 h on 10/1 Hanoi
    assert np.isclose(w1.y_ugm3[w1.origin.get_loc(o), 0], df.loc[utc("2026-01-10 12:00"), TARGET])


def check_no_future_leak():
    """S2 + S3: corrupting everything after an origin changes neither that window nor the stats."""
    o = utc("2026-01-10 06:00")
    bad = df.copy()
    bad.loc[bad.index > o, [c for c in bad.columns if c != "wind_direction_10m"]] *= 1000
    bad_feat = add_features(bad)
    bad_stats = fit_stats(bad_feat)
    assert bad_stats.mean == stats.mean and bad_stats.std == stats.std
    w_bad = make_windows(normalize(bad_feat, bad_stats), bad[TARGET], "test", 16, range(1, 6))
    w = task2["test"]
    i, j = w.origin.get_loc(o), w_bad.origin.get_loc(o)
    assert np.array_equal(w.X[i], w_bad.X[j]) and w.pm_now[i] == w_bad.pm_now[j]
    assert np.array_equal(w.lag_day[i], w_bad.lag_day[j])


def check_stats_from_train_only():
    """S2: stats equal a recomputation on train rows only."""
    train_rows = feat[feat.index <= SPLITS["train"][1]]
    assert np.allclose(pd.Series(stats.mean)[FEATURES], train_rows.mean()[FEATURES])
    assert np.allclose(pd.Series(stats.std)[FEATURES], train_rows.std()[FEATURES])


def check_time_split():
    """S1: origins and targets stay in their split; splits are ordered in time."""
    for windows in (task1, task2):
        for s, (a, b) in SPLITS.items():
            w = windows[s]
            last_target = w.origin + max(w.horizons) * STEP
            assert (w.origin >= a).all() and (last_target <= b).all(), s
        assert windows["train"].origin.max() < windows["val"].origin.min()
        assert windows["val"].origin.max() < windows["test"].origin.min()


def check_decoder_inputs_are_calendar_only():
    """S4: time_future is exactly the calendar features of the target stamps."""
    w = task2["val"]
    for k, h in enumerate(w.horizons):
        assert np.allclose(w.time_future[:, k], calendar_features(w.origin + h * STEP))


def check_lag_rule():
    """S5: a day lag (8 steps) is refused when a horizon reaches 8 steps."""
    try:
        make_windows(norm, df[TARGET], "train", 16, range(1, 9))
    except AssertionError:
        return
    raise AssertionError("horizon 8 should be rejected")


def check_gap_filling():
    """S6: gaps ≤ 2 steps are forward-filled; longer gaps stay fully NaN and no window touches them."""
    holed = raw.drop(raw.index[100:102]).drop(raw.index[200:203])
    c = clean(holed)
    assert np.allclose(c.iloc[100:102][TARGET], raw.iloc[99][TARGET])   # 2-step gap filled from the past
    assert c.iloc[200:203][TARGET].isna().all()  # a 3-step gap is not filled at all
    f = add_features(c)
    w = make_windows(normalize(f, fit_stats(f)), c[TARGET], "train", 16, (2,))
    for nan_time in c.index[200:203]:
        used_inputs = (w.origin - 15 * STEP <= nan_time) & (nan_time <= w.origin)
        used_target = (w.origin + 2 * STEP == nan_time) | (w.origin + (2 - 8) * STEP == nan_time)
        assert not (used_inputs | used_target).any()
    assert not np.isnan(w.X).any()


def check_inverse_and_wind():
    """S8: to_ugm3 inverts the target transform. Wind vector uses the 'from' convention."""
    assert np.allclose(to_ugm3(norm[TARGET].to_numpy(), stats), df[TARGET].to_numpy(), rtol=1e-6, equal_nan=True)
    probe = df.iloc[:2].copy()
    probe["wind_speed_10m"] = 10.0
    probe["wind_direction_10m"] = [360.0, 90.0]  # from north, from east
    uv = add_features(probe)[["wind_u", "wind_v"]].to_numpy()
    assert np.allclose(uv, [[0, -10], [-10, 0]], atol=1e-9)
    # smearing: perfect predictions → factor 1 → same as no correction
    y = task2["train"].y
    assert np.allclose(smearing_factor(y, y, stats), 1.0)
    assert np.allclose(to_ugm3(y, stats, smearing_factor(y, y, stats)), to_ugm3(y, stats))

def check_stats_round_trip(tmp=Path("data") / "_stats_test.json"):
    """S10: the demo reuses the exact saved stats."""
    stats.save(tmp)
    loaded = Stats.load(tmp)
    tmp.unlink()
    assert loaded.mean == stats.mean and loaded.std == stats.std


def check_hourly_grid():
    """1 h grid: the 3 h stamps agree with hanoi_3h.csv, splits follow Hanoi dates, t + 2 means 2 hours,
    lags count in hours (S1, S3, S5), stats come from train hours only (S2)."""
    g = GRIDS["1h"]
    d1 = clean(load_raw(g.path), g)
    same = [c for c in raw.columns if c != "precipitation"]  # 3 h precipitation is a 3-hour sum
    pd.testing.assert_frame_equal(d1.loc[df.index, same], df[same], check_dtype=False)  # values identical
    ds = load_dataset(lookback=48, horizons=(2,), grid="1h")
    hanoi = lambda s: utc(s) - pd.Timedelta(hours=7)
    w = ds["test"]
    assert w.origin.min() == hanoi("2025-07-01 00:00") and w.origin.max() == hanoi("2025-12-31 21:00")
    assert w.X.shape[1:] == (48, len(FEATURES)) and w.step_hours == 1
    i = w.origin.get_loc(hanoi("2025-12-01 10:00"))  # 10:00 Hanoi → target 12:00, yesterday = 12:00 on 30/11
    assert np.isclose(w.y_ugm3[i, 0], d1.loc[hanoi("2025-12-01 12:00"), TARGET])
    assert np.isclose(to_ugm3(w.lag_day[i, 0], ds["stats"]), d1.loc[hanoi("2025-11-30 12:00"), TARGET], rtol=1e-5)
    assert np.allclose(w.X[i, -1], normalize(add_features(d1), ds["stats"]).loc[hanoi("2025-12-01 10:00"), FEATURES])
    train_rows = add_features(d1).loc[: g.splits["train"][1]]
    assert np.isclose(ds["stats"].mean[TARGET], train_rows[TARGET].mean())
    assert [s for s in ds if s != "stats"] == ["train", "val", "test", "test2026"]


def check_task2_hourly():
    """Task 2, 1 h grid: origin 10:00 Hanoi → targets 11:00 .. 15:00, decoder calendar = those hours,
    the 49-input pool has no gaps (same windows as the 21-input set)."""
    hanoi = lambda s: utc(s) - pd.Timedelta(hours=7)
    d1 = clean(load_raw(GRIDS["1h"].path), GRIDS["1h"])
    ds = load_dataset(lookback=24, horizons=(1, 2, 3, 4, 5), features=FEATURES_EVERY, grid="1h")
    w = ds["test"]
    i = w.origin.get_loc(hanoi("2025-12-01 10:00"))
    stamps = [hanoi(f"2025-12-01 {h}:00") for h in range(11, 16)]
    assert np.allclose(w.y_ugm3[i], d1.loc[stamps, TARGET])
    assert np.allclose(w.time_future[i], calendar_features(pd.DatetimeIndex(stamps)))
    assert w.origin.max() <= hanoi("2025-12-31 23:00") - pd.Timedelta(hours=5)  # targets stay in test
    assert w.origin.equals(load_dataset(lookback=24, horizons=(1, 2, 3, 4, 5), grid="1h")["test"].origin)


def check_cams_fault():
    """The 60 faulty CAMS hours (data.CAMS_FAULT) are blank on both grids, PM2.5 is ≥ 3 µg/m³ at every other hour,
    and no hourly Task 2 window uses them as input, target or day lag, while its neighbours just outside remain."""
    a, b = CAMS_FAULT
    g = GRIDS["1h"]
    raw1 = load_raw(g.path)
    assert len(raw1.loc[a:b]) == 60 and (raw1.loc[a:b, TARGET] < 3).all()  # the fault as downloaded
    d1 = clean(raw1, g)
    assert d1.loc[a:b].isna().all().all() and df.loc[a:b].isna().all().all()
    assert (d1[TARGET].dropna() >= 3).all()
    o = load_dataset(lookback=24, horizons=(1, 2, 3, 4, 5), grid="1h")["train"].origin
    h = pd.Timedelta(hours=1)
    assert not ((o >= a - 5 * h) & (o <= b + 23 * h)).any()  # targets reach back 5 h, inputs and lag 23 h
    assert (a - 6 * h) in o and (b + 24 * h) in o


for check in [check_proposal_example, check_no_future_leak, check_stats_from_train_only, check_time_split,
              check_decoder_inputs_are_calendar_only, check_lag_rule, check_gap_filling, check_inverse_and_wind,
              check_stats_round_trip, check_hourly_grid, check_task2_hourly, check_cams_fault]:
    check()
    print("ok ", check.__name__)
print("data OK")
