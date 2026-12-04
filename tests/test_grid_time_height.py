"""grid_time_height: repeated times merged, heights kept on their lattice or
interpolated, the regular time axis, no bridging across gaps, data states,
the gridding record and like=, refusals; real ALOMAR files where present
(skipped otherwise: a skip is not a pass).

Synthetic series made by hand (valid native time_height Datasets).
Tolerances: values linear in time or height are reproduced to 1e-9 K
(a + w (b - a) in float64 rounds to about 1e-13 K near 250 K); values at a
grid time on a native time, averages of repeated rows and everything else:
exact.
"""

import json

import numpy as np
import pytest
from test_data_formats import example_time_height
from test_detrend import example_profile

from atmosgw.curate.data import states, validate
from atmosgw.curate.grid import grid_time_height
from atmosgw.curate.obs import load_time_height
from atmosgw.curate.paths import DataDirNotSetError, dataset_dir

T0 = np.datetime64("2007-01-23T13:00", "us")
TL = ("time", "level")
Z = np.array([1.0, 1.2, 1.4, 1.6])  # km
LINEAR = 1e-9  # K (see the module docstring)


def series(seconds, heights, temperature, flag=None):
    """A valid native time_height Dataset: rows at T0 + seconds, levels at
    heights (km); NaN temperatures 'missing' unless flag is given;
    uncertainty 2 K where there is a value."""
    temperature = np.array(temperature, dtype=float)
    ds = example_time_height(*temperature.shape)
    if flag is None:
        flag = states.new_flags(temperature.shape)
        states.set_state(flag, np.isnan(temperature), "missing")
    time = T0 + (np.asarray(seconds, dtype=float) * 1e6).astype(np.int64).astype(
        "timedelta64[us]")
    ds = ds.assign_coords(time=("time", time),
                          altitude=("level", np.asarray(heights, dtype=float),
                                    {"units": "km"}))
    ds["temperature"] = (TL, temperature, ds.temperature.attrs)
    ds["temperature_flag"] = (TL, flag, states.flag_attrs())
    ds["temperature_uncertainty"] = (TL, np.where(np.isnan(temperature), np.nan, 2.0),
                                     ds.temperature_uncertainty.attrs)
    validate(ds, "time_height")
    return ds


def linear(seconds, heights):
    """200 K + 0.01 K/s + 2 K/km: linear in time and height."""
    return 200 + 0.01 * np.asarray(seconds, float)[:, None] + 2 * np.asarray(heights)


def seconds_of(ds):
    return (ds.time.values - T0) / np.timedelta64(1, "s")


def has(ds, state):
    return states.has_state(ds.temperature_flag.values, state)


# ------------------------------------------------------------ the basics


def test_regular_time_axis_linear_in_time_and_the_record():
    t = [0.0, 60.0, 130.0, 180.0, 240.0]  # (steps 60, 70, 50, 60: the mode is 60)
    ds = series(t, Z, linear(t, Z))
    assert "gridding" not in ds.attrs
    out = grid_time_height(ds)
    validate(out, "time_height")
    np.testing.assert_array_equal(seconds_of(out), [0, 60, 120, 180, 240])
    np.testing.assert_array_equal(out.altitude.values, Z)  # (on a lattice: kept)
    np.testing.assert_allclose(out.temperature.values, linear(seconds_of(out), Z),
                               rtol=0, atol=LINEAR)
    record = json.loads(out.attrs["gridding"])
    assert record["gridder"] == "grid_time_height" and record["version"] == 1
    assert record["settings"] == {"time_step": 60.0, "max_gap": 120.0,
                                  "height_scale": None, "height_range": None}
    assert record["native"]["shape"] == [5]  # (time is hashed first)
    assert out.attrs["options"] == ds.attrs["options"]  # (the loader's call)


def test_time_step_and_max_gap_given():
    t = [0.0, 60.0, 120.0]
    out = grid_time_height(series(t, Z, linear(t, Z)),
                           time_step=np.timedelta64(30, "s"), max_gap=90)
    np.testing.assert_array_equal(seconds_of(out), [0, 30, 60, 90, 120])
    np.testing.assert_allclose(out.temperature.values, linear(seconds_of(out), Z),
                               rtol=0, atol=LINEAR)
    settings = json.loads(out.attrs["gridding"])["settings"]
    assert settings["time_step"] == 30.0 and settings["max_gap"] == 90.0
    with pytest.raises(ValueError, match="time_step"):
        grid_time_height(series(t, Z, linear(t, Z)), time_step=-5)


def test_repeated_times_averaged_states_ored():
    t = [0.0, 60.0, 60.0, 120.0]
    temp = linear(t, Z)
    temp[1] += 1.0
    temp[2] -= 1.0
    flag = states.new_flags(temp.shape)
    temp[2, 0] = np.nan  # removed as bad in row 2: row 1's value kept exactly
    states.set_state(flag[2], [True, False, False, False], "outside_physical_range")
    states.set_state(flag[1], [True, False, False, False], "a_priori_dominated")
    temp[1:3, 3] = np.nan  # NaN in both rows: NaN, with both rows' states
    states.set_state(flag[1], [False, False, False, True], "missing")
    states.set_state(flag[2], [False, False, False, True], "outside_physical_range")
    out = grid_time_height(series(t, Z, temp, flag))
    np.testing.assert_array_equal(seconds_of(out), [0, 60, 120])
    row = out.temperature.values[1]
    assert row[0] == temp[1, 0]  # (one value: exactly)
    np.testing.assert_array_equal(row[1:3], (temp[1, 1:3] + temp[2, 1:3]) / 2)
    assert np.isnan(row[3])
    assert has(out, "a_priori_dominated")[1, 0]
    assert not has(out, "outside_physical_range")[1, 0]
    assert has(out, "outside_physical_range")[1, 3] and has(out, "missing")[1, 3]
    np.testing.assert_array_equal(out.temperature_uncertainty.values[1],
                                  [2.0, 2.0, 2.0, np.nan])
    validate(out, "time_height")


def test_no_bridging_across_a_gap_longer_than_max_gap():
    t = [0.0, 60.0, 120.0, 600.0, 660.0]  # (the mode step 60, max_gap 120)
    ds = series(t, Z, linear(t, Z))
    out = grid_time_height(ds)
    s = seconds_of(out)
    np.testing.assert_array_equal(s, np.arange(0, 661, 60))
    gap = (s > 120) & (s < 600)
    assert np.isnan(out.temperature.values[gap]).all()
    assert has(out, "no_observation")[gap].all()  # (whole rows: no_observation)
    np.testing.assert_allclose(out.temperature.values[~gap], linear(s[~gap], Z),
                               rtol=0, atol=LINEAR)
    bridged = grid_time_height(ds, max_gap=480)  # (the gap is 480 s: bridged)
    np.testing.assert_allclose(bridged.temperature.values, linear(s, Z), rtol=0,
                               atol=LINEAR)


def test_not_across_a_missing_value_but_kept_on_a_native_time():
    t = [0.0, 60.0, 120.0]
    temp = linear(t, Z)
    temp[2, 1] = np.nan  # missing at 120 s, level 1
    out = grid_time_height(series(t, Z, temp), time_step=30)
    s = seconds_of(out)
    level = out.temperature.values[:, 1]
    np.testing.assert_allclose(level[s <= 60], linear(s[s <= 60], Z)[:, 1], rtol=0,
                               atol=LINEAR)  # (60 s: on a native time, kept)
    assert np.isnan(level[s > 60]).all()
    assert has(out, "missing")[s > 60, 1].all()


# --------------------------------------------------------------- heights


def test_lattice_from_the_data():
    t = [0.0, 60.0]
    heights = [1.0, 1.2, 1.6]  # (1.4 km not measured: added, no values)
    out = grid_time_height(series(t, heights, linear(t, heights)))
    np.testing.assert_allclose(out.altitude.values, Z, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(out.altitude.values[[0, 1, 3]], heights)
    assert np.isnan(out.temperature.values[:, 2]).all()
    assert has(out, "no_observation")[:, 2].all()
    # within the tolerance (1e-3 of a step): on the lattice, heights kept
    near = [1.0, 1.2 + 1e-6, 1.4]
    out = grid_time_height(series(t, near, linear(t, near)))
    np.testing.assert_array_equal(out.altitude.values, near)
    # not a lattice: refused, asking for height_scale
    off = [1.0, 1.2, 1.45]
    with pytest.raises(ValueError, match="lattice.*height_scale"):
        grid_time_height(series(t, off, linear(t, off)))


def test_height_scale_and_height_range():
    t = [0.0, 60.0]
    off = [1.0, 1.2, 1.45, 1.6]
    out = grid_time_height(series(t, off, linear(t, off)),
                           height_scale=[1.1, 1.3, 1.5, 1.7])
    np.testing.assert_array_equal(out.altitude.values, [1.1, 1.3, 1.5, 1.7])
    np.testing.assert_allclose(out.temperature.values[:, :3],
                               linear(t, [1.1, 1.3, 1.5]), rtol=0, atol=LINEAR)
    assert np.isnan(out.temperature.values[:, 3]).all()  # (no extrapolation)
    assert has(out, "no_observation")[:, 3].all()
    assert "interpolated" in out.altitude.attrs["comment"]
    clipped = grid_time_height(series(t, Z, linear(t, Z)), height_range=(1.1, 1.5))
    np.testing.assert_array_equal(clipped.altitude.values, [1.2, 1.4])
    with pytest.raises(ValueError, match="leaves no heights"):
        grid_time_height(series(t, Z, linear(t, Z)), height_range=(5, 6))


# ---------------------------------------------------------- like, refusals


def test_like_reuses_the_settings():
    t = [0.0, 60.0, 130.0]
    obs = series(t, Z, linear(t, Z))
    obs_g = grid_time_height(obs, time_step=20, height_range=(1.1, 2.0))
    model = obs.copy(deep=True)
    model["temperature"] = model.temperature + 5.0
    model_g = grid_time_height(model, like=obs_g)
    np.testing.assert_array_equal(model_g.time.values, obs_g.time.values)
    np.testing.assert_array_equal(model_g.altitude.values, obs_g.altitude.values)
    np.testing.assert_allclose(model_g.temperature.values,
                               obs_g.temperature.values + 5.0, rtol=0, atol=LINEAR)
    assert (json.loads(model_g.attrs["gridding"])["settings"]
            == json.loads(obs_g.attrs["gridding"])["settings"])
    with pytest.raises(TypeError, match="like="):
        grid_time_height(model, like=obs_g, time_step=20)
    moved = series([0.0, 60.0, 131.0], Z, linear(t, Z))
    with pytest.raises(ValueError, match="positions, times and heights"):
        grid_time_height(moved, like=obs_g)


def test_refusals():
    t = [0.0, 60.0]
    gridded = grid_time_height(series(t, Z, linear(t, Z)))
    with pytest.raises(ValueError, match="already gridded"):
        grid_time_height(gridded)
    with pytest.raises(ValueError, match="'time_height'"):
        grid_time_height(example_profile(linear(t, Z), Z))


# ------------------------------------------------------------- real data


def _alomar_or_skip():
    try:
        if dataset_dir("ALOMAR", must_exist=False).is_dir():
            return
    except DataDirNotSetError:
        pass
    pytest.skip("no ALOMAR data")


def test_real_alomar_2007_01_23():
    _alomar_or_skip()
    th = load_time_height("2007-01-23", "ALOMAR")
    out = grid_time_height(th, time_step=300)
    validate(out, "time_height")
    # 26 rows (13:02:30 to 14:02:30, in pairs a few seconds apart) on 13 times
    assert th.sizes["time"] == 26 and out.sizes["time"] == 13
    np.testing.assert_array_equal(out.altitude.values, th.altitude.values)
    # grid times on native times keep the native values exactly
    _, on_grid, native = np.intersect1d(out.time.values, th.time.values,
                                        return_indices=True)
    assert on_grid.size == 13
    np.testing.assert_array_equal(out.temperature.values[on_grid],
                                  th.temperature.values[native])
    # the default step: the most common step between distinct native times
    steps = np.diff(np.unique(th.time.values)) / np.timedelta64(1, "us")
    values, counts = np.unique(steps, return_counts=True)
    default = json.loads(grid_time_height(th).attrs["gridding"])["settings"]
    assert default["time_step"] == values[np.argmax(counts)] / 1e6


@pytest.mark.parametrize("time_range", ["2007-06-04", ["2005-12-30", "2006-01-14"]])
def test_real_alomar_repeats_merged_sessions_not_bridged(time_range):
    _alomar_or_skip()
    th = load_time_height(time_range, "ALOMAR")
    out = grid_time_height(th)
    validate(out, "time_height")
    settings = json.loads(out.attrs["gridding"])["settings"]
    native = th.time.values
    unique, counts = np.unique(native, return_counts=True)
    # a grid time on a repeated native time: the mean of its rows
    for time in unique[counts > 1][:20]:
        k = np.flatnonzero(out.time.values == time)
        if k.size:
            rows = th.temperature.values[native == time]
            some = np.isfinite(rows).any(axis=0)
            mean = np.full(rows.shape[1], np.nan)
            mean[some] = np.nansum(rows[:, some], axis=0) / np.isfinite(
                rows[:, some]).sum(axis=0)
            np.testing.assert_array_equal(out.temperature.values[k[0]], mean)
    # nothing inside a gap longer than max_gap
    gaps = np.flatnonzero(np.diff(unique) / np.timedelta64(1, "s")
                          > settings["max_gap"])
    for k in gaps:
        inside = (out.time.values > unique[k]) & (out.time.values < unique[k + 1])
        assert np.isnan(out.temperature.values[inside]).all()
