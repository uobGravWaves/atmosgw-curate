"""grid_time_height: rows averaged in regular time bins (half-open, paired and
repeated rows in one bin, empty bins NaN), the default step from the
acquisitions (the median, also under jitter), heights kept on their lattice
or interpolated, data states (one coverage state per value), whole-number
extras by nearest, integer variables as float64, coordinates, NaT refused,
the gridding record and like=, refusals; real ALOMAR files where present
(skipped otherwise: a skip is not a pass).

Synthetic series made by hand (valid native time_height Datasets).
Tolerances: values linear in height are reproduced to 1e-9 K (a + w (b - a)
in float64 rounds to about 1e-13 K near 250 K); bin means on the real files
to 1e-12 K (np.nanmean may add in another order); everything else, bin
means of synthetic rows included: exact.
"""

import json
import warnings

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
REAL = 1e-12  # K (see the module docstring)


def series(seconds, heights, temperature, flag=None):
    """A valid native time_height Dataset: rows at T0 + seconds, levels at
    heights (km); NaN temperatures 'missing' unless flag is given;
    uncertainty 2 K where there is a value."""
    temperature = np.array(temperature, dtype=float)
    ds = example_time_height(*temperature.shape)
    if flag is None:
        flag = states.new_flags(temperature.shape)
        states.set_state(flag, np.isnan(temperature), "missing")
    time = T0 + np.round(np.asarray(seconds, dtype=float) * 1e6).astype(
        np.int64).astype("timedelta64[us]")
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


def step_of(ds):
    return json.loads(ds.attrs["gridding"])["settings"]["time_step"]


# ------------------------------------------------------------ the bins


def test_bins_known_answers_empty_bin_and_the_record():
    t = [0.0, 20.0, 60.0, 85.0, 180.0]  # step 60: bins 0 | 1 | (2 empty) | 3
    temp = linear(t, Z)
    ds = series(t, Z, temp)
    assert "gridding" not in ds.attrs
    out = grid_time_height(ds, time_step=60)
    validate(out, "time_height")
    np.testing.assert_array_equal(seconds_of(out), [0, 60, 120, 180])
    np.testing.assert_array_equal(out.altitude.values, Z)  # (on a lattice: kept)
    want = np.array([(temp[0] + temp[1]) / 2, (temp[2] + temp[3]) / 2,
                     np.full(4, np.nan), temp[4]])
    np.testing.assert_array_equal(out.temperature.values, want)
    assert has(out, "no_observation")[2].all()  # (the empty bin: a whole row)
    assert not has(out, "no_observation")[[0, 1, 3]].any()
    # (independent errors: two rows averaged give 2 / sqrt(2))
    np.testing.assert_allclose(out.temperature_uncertainty.values[[0, 1]],
                               2.0 / np.sqrt(2))
    np.testing.assert_array_equal(out.temperature_uncertainty.values[3], 2.0)
    record = json.loads(out.attrs["gridding"])
    assert record["gridder"] == "grid_time_height" and record["version"] == 1
    assert record["settings"] == {"time_step": 60.0, "height_scale": None,
                                  "height_range": None}
    assert record["native"]["shape"] == [5]  # (time is hashed first)
    assert out.attrs["options"] == ds.attrs["options"]  # (the loader's call)


def test_bins_are_half_open():
    # step 60: bin 1 is [30, 90) s; 89.999999 s is in it, 90 s in bin 2
    t = [0.0, 29.999999, 30.0, 89.999999, 90.0]
    temp = np.array([[1.0], [2.0], [4.0], [8.0], [16.0]]) + 240
    out = grid_time_height(series(t, [1.0], temp), time_step=np.timedelta64(60, "s"))
    np.testing.assert_array_equal(seconds_of(out), [0, 60, 120])
    np.testing.assert_array_equal(out.temperature.values[:, 0],
                                  [241.5, 246.0, 256.0])
    with pytest.raises(ValueError, match="time_step"):
        grid_time_height(series(t, [1.0], temp), time_step=-5)


def test_repeated_times_in_one_bin_states_ored():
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
    # (the removed-as-bad state explains the NaN: missing, a coverage state,
    # is not carried; flags_on_grid sets one only where nothing explains it)
    assert has(out, "outside_physical_range")[1, 3] and not has(out, "missing")[1, 3]
    np.testing.assert_allclose(out.temperature_uncertainty.values[1],
                               [2.0, np.sqrt(2), np.sqrt(2), np.nan])
    validate(out, "time_height")


def one_coverage_state(flag):
    """True if no value has both missing and no_observation, nor
    no_observation with a state of a point removed as bad."""
    removed = np.zeros(np.shape(flag), dtype=bool)
    for s in states.STATES:
        if s.group == "removed as bad":
            removed |= states.has_state(flag, s.name)
    never = states.has_state(flag, "no_observation")
    return not (never & (states.has_state(flag, "missing") | removed)).any()


def test_one_coverage_state_per_value():
    # row 0 ends at level 2 (levels 3-5 no_observation); row 1 has a gap at
    # level 3 (missing) and a removed point at level 4, and a value at level 5
    heights = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
    t = [0.0, 10.0]
    temp = linear(t, heights)
    temp[0, 3:] = np.nan
    temp[1, 3:5] = np.nan
    flag = states.new_flags(temp.shape)
    states.set_state(flag[0], np.arange(6) >= 3, "no_observation")
    states.set_state(flag[1], np.arange(6) == 3, "missing")
    states.set_state(flag[1], np.arange(6) == 4, "outside_physical_range")
    out = grid_time_height(series(t, heights, temp, flag), time_step=60)
    validate(out, "time_height")
    fl = out.temperature_flag.values
    assert one_coverage_state(fl)
    # (level 3: a gap below the bin's value at level 5, so missing; level 4:
    # explained by the removed point)
    assert has(out, "missing")[0, 3] and not has(out, "no_observation")[0, 3]
    assert has(out, "outside_physical_range")[0, 4]
    assert not (has(out, "missing") | has(out, "no_observation"))[0, 4]


def test_whole_number_extras_take_the_row_nearest_the_bin_centre():
    # step 60: bins [0, 20] (centre 0), [50, 60] (centre 60), [110, 130]
    # (centre 120: 10 s either side, a tie, the earlier row)
    t = [0.0, 20.0, 50.0, 60.0, 110.0, 130.0]
    ds = series(t, Z, linear(t, Z))
    count = np.tile(np.arange(1.0, 7.0)[:, None], (1, Z.size))
    count[0, 0] = np.nan  # (no value: the next nearest row with one)
    ds["count"] = (TL, count, {"source_variable": "count"})
    ds["ratio"] = (TL, 0.5 * np.arange(1.0, 7.0)[:, None] * np.ones(Z.size),
                   {"source_variable": "ratio"})
    out = grid_time_height(ds, time_step=60)
    np.testing.assert_array_equal(out["count"].values,
                                  [[2, 1, 1, 1], [4, 4, 4, 4], [5, 5, 5, 5]])
    np.testing.assert_array_equal(out["ratio"].values[:, 0], [0.75, 1.75, 2.75])


def test_other_datetime64_variables_by_nearest():
    # a sampled model's model_time (datetime64[us], NaT where not sampled):
    # the row nearest the bin centre with a value (as whole-number extras),
    # by nearest in height too, kept as datetime64[us] to the microsecond
    t = [0.0, 20.0, 50.0, 60.0, 110.0, 130.0]  # (bins as the test above)
    ds = series(t, Z, linear(t, Z))
    rows = T0 + np.arange(6) * np.timedelta64(3600000001, "us")
    model_time = np.tile(rows[:, None], (1, Z.size))
    model_time[0, 0] = np.datetime64("NaT", "us")
    ds["model_time"] = (TL, model_time)
    out = grid_time_height(ds, time_step=60)
    assert out.model_time.dtype == np.dtype("datetime64[us]")
    want = rows[[[1, 0, 0, 0], [3, 3, 3, 3], [4, 4, 4, 4]]]
    np.testing.assert_array_equal(out.model_time.values, want)
    out = grid_time_height(ds, time_step=60, height_scale=[1.05, 1.35])
    np.testing.assert_array_equal(out.model_time.values, want[:, [0, 2]])
    gap = grid_time_height(ds, time_step=30)  # (empty bins: NaT)
    assert np.isnat(gap.model_time.values).any()
    validate(gap, "time_height")


def test_integer_variables_become_float64_with_nan():
    t = [0.0, 20.0, 180.0]  # (bins 1 and 2 empty)
    ds = series(t, Z, linear(t, Z))
    ds["count"] = (TL, np.full((3, Z.size), 3, dtype=np.int32),
                   {"source_variable": "count"})
    out = grid_time_height(ds, time_step=60)
    assert out["count"].dtype == np.float64
    np.testing.assert_array_equal(out["count"].values[[0, 3]], 3.0)
    assert np.isnan(out["count"].values[1:3]).all()
    assert out.temperature.dtype == ds.temperature.dtype  # (floating: own type)


def test_coordinates_are_gridded_as_variables():
    t = [0.0, 20.0, 60.0]
    ds = series(t, Z, linear(t, Z))
    ds["count"] = (TL, np.full((3, Z.size), 2.0), {"source_variable": "count"})
    want = grid_time_height(ds, time_step=60)
    got = grid_time_height(ds.set_coords("count"), time_step=60)
    np.testing.assert_array_equal(got["count"].values, want["count"].values)
    assert "count" in got.coords


def test_nat_times_refused():
    ds = series([0.0, 60.0, 120.0], Z, linear([0.0, 60.0, 120.0], Z))
    time = ds.time.values.copy()
    time[1] = np.datetime64("NaT", "us")
    with pytest.raises(ValueError, match="1 of 3 native times.*NaT"):
        grid_time_height(ds.assign_coords(time=("time", time)))


def test_paired_rows_in_one_bin_both_streams_kept():
    # two streams every 300 s, 8-25 s apart; the second starts one level higher
    t = [0.0, 8.0, 300.0, 311.0, 600.0, 622.0, 900.0, 925.0]
    temp = linear(t, Z)
    temp[1::2] += 3.0  # (the streams differ by 3 K)
    temp[1::2, 0] = np.nan
    out = grid_time_height(series(t, Z, temp))
    assert step_of(out) == 300.0  # (the pairs are one acquisition each)
    np.testing.assert_array_equal(seconds_of(out), [0, 300, 600, 900])
    np.testing.assert_array_equal(out.temperature.values[:, 0], temp[0::2, 0])
    np.testing.assert_array_equal(out.temperature.values[:, 1:],
                                  (temp[0::2, 1:] + temp[1::2, 1:]) / 2)


# ------------------------------------------------------ the default step


@pytest.mark.parametrize("t, step", [
    ([0.0, 60.0, 130.0, 180.0, 240.0], 60.0),  # (steps 60, 70, 50, 60)
    ([0.0, 0.0, 60.0, 120.0, 120.0, 180.0], 60.0),  # (exact repeats)
    ([0.0, 0.5, 1.0, 1.5, 2.5], 0.5),  # (sub-second steps stay their own)
    # ALOMAR 2007-01-23: pairs 8-25 s apart (a tenth of the median step, 111 s,
    # would join only some of them)
    ([0.0, 111.0, 300.0, 311.5, 600.0, 611.0, 900.0, 911.5, 1200.0, 1211.0, 1478.0,
      1500.0, 1800.0, 1825.0, 2091.5, 2100.0, 2392.0, 2400.0], 300.0),
    # sessions hours apart do not change the step
    ([0.0, 300.0, 600.0, 900.0, 36000.0, 36300.0, 36600.0], 300.0),
])
def test_default_step_from_the_acquisitions(t, step):
    out = grid_time_height(series(t, Z, linear(t, Z)))
    assert step_of(out) == step


def test_default_step_under_jitter_is_the_median():
    # 300 s +- 2 s (to the ms): the median step, not the smallest exact one
    # (the most common step of all-distinct steps was 296.704 s)
    t = np.round(np.arange(40) * 300.0 + np.random.default_rng(0).uniform(-2, 2, 40), 3)
    step = step_of(grid_time_height(series(t, Z, linear(t, Z))))
    assert step == np.median(np.diff(np.round(t * 1e6))) / 1e6
    assert abs(step - 300.0) < 1.0


def test_one_time_no_step():
    out = grid_time_height(series([0.0, 0.0], Z, linear([0.0, 0.0], Z)))
    assert step_of(out) is None
    np.testing.assert_array_equal(seconds_of(out), [0])


def test_empty_bins_in_a_gap_nothing_bridged():
    t = [0.0, 60.0, 120.0, 600.0, 660.0]  # (the mode step 60)
    out = grid_time_height(series(t, Z, linear(t, Z)))
    s = seconds_of(out)
    np.testing.assert_array_equal(s, np.arange(0, 661, 60))
    gap = (s > 120) & (s < 600)
    assert np.isnan(out.temperature.values[gap]).all()
    assert has(out, "no_observation")[gap].all()  # (whole rows: no_observation)
    np.testing.assert_array_equal(out.temperature.values[~gap], linear(t, Z))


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
    with pytest.raises(TypeError, match="max_gap"):
        grid_time_height(series(t, Z, linear(t, Z)), max_gap=120)  # (removed)


# ------------------------------------------------------------- real data


def _alomar_or_skip():
    try:
        if dataset_dir("ALOMAR", must_exist=False).is_dir():
            return
    except DataDirNotSetError:
        pass
    pytest.skip("no ALOMAR data")


@pytest.mark.parametrize("time_range, step", [
    # (2007-01-23: 15 acquisitions, the 7th and 8th of its 14 sorted steps
    # 299.5 s, so the median is 299.5 s; the most common step was 300 s)
    ("2007-01-23", 299.5), ("2007-06-04", 300.0), ("2007-07-02", 300.0),
    (["2005-12-30", "2006-01-14"], None)])
def test_real_alomar_every_value_in_its_bin(time_range, step):
    _alomar_or_skip()
    th = load_time_height(time_range, "ALOMAR")
    out = grid_time_height(th)
    validate(out, "time_height")
    np.testing.assert_array_equal(out.altitude.values, th.altitude.values)
    if step is not None:
        assert step_of(out) == step
    # each row's bin, found here independently: [centre - step/2, centre + step/2)
    seconds = (th.time.values - th.time.values.min()) / np.timedelta64(1, "s")
    k = np.floor(seconds / step_of(out) + 0.5).astype(int)
    assert out.sizes["time"] == k.max() + 1
    native, gridded = th.temperature.values, out.temperature.values
    want = np.full(gridded.shape, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # (all-NaN levels)
        for b in np.unique(k):
            want[b] = np.nanmean(native[k == b], axis=0)
    np.testing.assert_allclose(gridded, want, rtol=0, atol=REAL)
    # every native value counts: a gridded value wherever a row of its bin has one
    covered = np.zeros(gridded.shape, dtype=bool)
    np.logical_or.at(covered, k, np.isfinite(native))
    np.testing.assert_array_equal(np.isfinite(gridded), covered)


def test_height_scale_ends_on_native_levels_to_rounding():
    # height_scale k * 0.1 against native heights 0.1 ... 0.7: the top level is
    # the top native level, not outside (2026-12-11: NaN, no_observation)
    ds = example_time_height(n_time=4, n_level=7)
    ds = ds.assign_coords(altitude=("level", np.arange(1, 8) / 10, {"units": "km"}))
    ds["temperature"][:] = 250.0
    ds["temperature_uncertainty"][:] = 2.0
    ds["temperature_flag"][:] = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = grid_time_height(ds, time_step=300, height_scale=np.arange(1, 8) * 0.1)
    assert np.all(g.temperature.values[0] == 250.0)


def test_linear_plan_level_on_a_sample_to_rounding():
    # k * 0.1 differs from the file's 0.3 and 0.7 in the last bit: the level is
    # on the sample, so it takes that sample alone (as to_profiles), at the top
    # end too (2026-12-11: NaN beside a missing sample, the top outside)
    from atmosgw.curate.grid._common import interpolate, linear_plan
    x = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    v = np.array([1.0, np.nan, 3.0, np.nan, 5.0, np.nan, 7.0])
    np.testing.assert_array_equal(interpolate(v, linear_plan(x, np.arange(1, 8) * 0.1)),
                                  v)
    # just outside by more than rounding: still outside
    assert not linear_plan(x, np.array([0.7 + 1e-6]))[3][0]
