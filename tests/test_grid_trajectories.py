"""grid_trajectories: sondes on an altitude axis, aircraft on a distance axis
(stationary samples averaged; whole-number extras by nearest), the time
axis, the altitude axis ascent only, NaN outside each flight, bad positions
not used, data states (one coverage state per value), integer variables as
float64, dx, the gridding record and like=, refusals; real DWDsondes, IAGOS
and FAAM files where present (skipped otherwise: a skip is not a pass).

Synthetic flights from test_convert_trajectory.trajectory (valid native
trajectory Datasets). Tolerances: values linear along the axis are
reproduced to 1e-9 (K, m s-1, km; a + w (b - a) in float64 rounds to about
1e-13 near 300); pressure, exponential in height and interpolated in
log(pressure), to a relative 1e-12 (also on a sample: log and exp round);
other values on a sample, the axis variable and everything else: exact.
"""

import json

import netCDF4
import numpy as np
import pytest
from test_convert_trajectory import START, ascent, lapse, trajectory
from test_grid_time_height import one_coverage_state, series
from test_new_loaders import iagos_file

from atmosgw.curate.data import states, validate
from atmosgw.curate.geodesy import EARTH_RADIUS_KM, haversine
from atmosgw.curate.grid import grid_trajectories
from atmosgw.curate.grid._common import numbers_to_times, times_to_numbers
from atmosgw.curate.obs import load_trajectories
from atmosgw.curate.paths import DataDirNotSetError, dataset_dir

LINEAR = 1e-9  # (see the module docstring)
LOG = 1e-12  # relative
_FS = ("flight", "sample")


def padded(rows):
    """Rows of different lengths as a [flight x sample] array, NaN-padded."""
    out = np.full((len(rows), max(len(r) for r in rows)), np.nan)
    for k, row in enumerate(rows):
        out[k, :len(row)] = row
    return out


def sondes():
    """Two ascents with irregular steps (the second shorter), each followed
    by a descent with other temperatures, which the altitude axis leaves out."""
    rows, temps = [], []
    for top, seed in ((3.0, 0), (2.0, 1)):
        z = ascent(top=top, seed=seed)
        down = z[::-1][1:200]  # (the descent after burst)
        rows.append(np.r_[z, down])
        temps.append(np.r_[lapse(z), lapse(down) + 50.0])
    return trajectory(padded(rows), padded(temps))


def aircraft(n=400, seed=2):
    """One flight north along 10 E, irregular steps (0.5-1.5 km), standing
    still for its first 5 samples; temperature 250 K + 0.1 K/km of distance."""
    steps = np.random.default_rng(seed).uniform(0.5, 1.5, n - 1)
    steps[:4] = 0.0
    distance = np.r_[0, np.cumsum(steps)]  # km
    lat = 50.0 + np.rad2deg(distance / EARTH_RADIUS_KM)
    ds = trajectory(np.full((1, n), 10.0), 250 + 0.1 * distance[None, :], lat=lat,
                    instrument="IAGOS")
    return ds.assign_attrs(product="flight"), distance


def has(ds, state, name="temperature"):
    return states.has_state(ds[f"{name}_flag"].values, state)


# ------------------------------------------------------------- sondes


def test_sondes_on_an_altitude_axis():
    ds = sondes()
    assert "gridding" not in ds.attrs
    out = grid_trajectories(ds, spacing=0.05)
    validate(out, "trajectory")
    z = out.sample.values
    # k * 0.05 km from the lowest to the highest usable height (0.1 to < 3 km)
    np.testing.assert_array_equal(z, np.arange(2, 2 + z.size) * 0.05)
    assert z[-1] <= np.nanmax(ds.altitude.values) < z[-1] + 0.05
    assert out.sample.attrs["units"] == "km"
    top = (3.0, 2.0)
    for k in range(2):
        inside = (z >= ds.altitude.values[k, 0]) & (z <= np.nanmax(
            ds.altitude.values[k]))
        assert inside.sum() > 0 and z[inside].max() <= top[k]
        np.testing.assert_allclose(out.temperature.values[k, inside], lapse(z[inside]),
                                   rtol=0, atol=LINEAR)  # (descent left out)
        np.testing.assert_allclose(out.pressure.values[k, inside],
                                   1000 * np.exp(-z[inside] / 7), rtol=LOG, atol=0)
        np.testing.assert_array_equal(out.altitude.values[k, inside], z[inside])
        for name in ("temperature", "altitude", "latitude"):
            assert np.isnan(out[name].values[k, ~inside]).all()
        assert np.isnat(out.time.values[k, ~inside]).all()
        assert has(out, "no_observation")[k, ~inside].all()
    record = json.loads(out.attrs["gridding"])
    assert record["gridder"] == "grid_trajectories"
    assert record["settings"] == {"axis": "altitude", "spacing": 0.05, "dx": False}
    assert record["native"]["shape"] == list(ds.latitude.shape)
    np.testing.assert_array_equal(out.flight_id.values, ds.flight_id.values)


def test_default_spacing_is_the_median_native_step():
    ds = sondes()
    out = grid_trajectories(ds)
    steps = np.r_[np.diff(ascent(top=3.0, seed=0)), np.diff(ascent(top=2.0, seed=1))]
    assert json.loads(out.attrs["gridding"])["settings"]["spacing"] == np.median(steps)


def test_time_interpolated_along_the_axis():
    # samples 2 s apart, heights linear in time: the grid times are known
    n = 300
    alt = 0.1 + 0.01 * np.arange(n)  # km, 5 m/s
    out = grid_trajectories(trajectory(alt, lapse(alt)), spacing=0.025)
    z = out.sample.values
    seconds = (z - 0.1) / 0.01 * 2
    want = START + np.round(seconds * 1e6).astype(np.int64).astype("timedelta64[us]")
    got = out.time.values[0]
    finite = ~np.isnat(got)
    assert np.abs((got[finite] - want[finite]) / np.timedelta64(1, "us")).max() <= 1


# ----------------------------------------------------------- aircraft


def test_aircraft_on_a_distance_axis():
    ds, distance = aircraft()
    out = grid_trajectories(ds, spacing=10.0)  # (the default axis: distance)
    validate(out, "trajectory")
    d = out.sample.values
    np.testing.assert_array_equal(d, np.arange(0, distance[-1] // 10 + 1) * 10.0)
    np.testing.assert_allclose(out.temperature.values[0], 250 + 0.1 * d, rtol=0,
                               atol=LINEAR)
    np.testing.assert_allclose(out.latitude.values[0],
                               50.0 + np.rad2deg(d / EARTH_RADIUS_KM), rtol=0,
                               atol=LINEAR)
    assert json.loads(out.attrs["gridding"])["settings"]["axis"] == "distance"


def test_stationary_samples_averaged_on_the_distance_axis():
    # the first 5 samples stand still (distance 0): averaged, states ORed
    ds, distance = aircraft()
    temp = ds.temperature.values.copy()
    temp[0, :5] = [249.0, 251.0, np.nan, 250.5, 249.5]  # (mean 250 K)
    flag = ds.temperature_flag.values.copy()
    states.set_state(flag[0], np.arange(400) == 2, "outside_physical_range")
    states.set_state(flag[0], np.arange(400) == 3, "a_priori_dominated")
    ds["temperature"] = (ds.temperature.dims, temp, ds.temperature.attrs)
    ds["temperature_flag"] = (ds.temperature_flag.dims, flag, states.flag_attrs())
    out = grid_trajectories(ds, spacing=10.0)
    assert out.sample.values[0] == 0.0
    assert out.temperature.values[0, 0] == 250.0  # (the mean of the 4 values)
    assert has(out, "a_priori_dominated")[0, 0]
    assert not has(out, "outside_physical_range")[0, 0]  # (no value: not carried)
    # the default spacing ignores the zero steps (km to rounding: through
    # latitude and haversine)
    spacing = json.loads(grid_trajectories(ds).attrs["gridding"])["settings"]["spacing"]
    np.testing.assert_allclose(spacing, np.median(np.diff(distance[4:])), rtol=1e-9)


def test_altitude_axis_keeps_only_the_ascent_of_an_aircraft():
    # climb to 10 km, cruise, descend: on "altitude" only the climb is used
    alt = np.r_[np.linspace(0.1, 10.0, 100), np.full(50, 10.0),
                np.linspace(9.9, 0.1, 99)]
    temp = lapse(alt)
    temp[100:] += 20.0  # (cruise and descent warmer: must not appear)
    ds = trajectory(alt, temp, instrument="IAGOS").assign_attrs(product="flight")
    out = grid_trajectories(ds, axis="altitude", spacing=0.5)
    z = out.sample.values
    np.testing.assert_allclose(out.temperature.values[0], lapse(z), rtol=0,
                               atol=LINEAR)
    whole = grid_trajectories(ds, axis="time")  # (the whole flight)
    assert np.isfinite(whole.temperature.values).sum() == alt.size


def test_time_axis_on_the_samples_is_exact():
    ds, _ = aircraft()
    out = grid_trajectories(ds, axis="time")  # (default spacing: 2 s, the samples)
    assert json.loads(out.attrs["gridding"])["settings"]["spacing"] == 2.0
    np.testing.assert_array_equal(out.sample.values, np.arange(400) * 2.0)
    for name in ("temperature", "latitude"):
        np.testing.assert_array_equal(out[name].values, ds[name].values)
    np.testing.assert_array_equal(out.time.values, ds.time.values)
    # (pressure goes through log and exp: to rounding)
    np.testing.assert_allclose(out.pressure.values, ds.pressure.values, rtol=LOG,
                               atol=0)


def test_dx_is_the_distance_from_the_previous_grid_point():
    ds, _ = aircraft()
    out = grid_trajectories(ds, spacing=10.0, dx=True)
    lat, lon = out.latitude.values[0], out.longitude.values[0]
    np.testing.assert_array_equal(out.dx.values[0, 1:],
                                  haversine(lat[:-1], lon[:-1], lat[1:], lon[1:]))
    assert np.isnan(out.dx.values[0, 0]) and out.dx.attrs["units"] == "km"
    np.testing.assert_allclose(out.dx.values[0, 1:], 10.0, rtol=1e-9)


def test_dateline_crossing():
    n = 50
    lon = 179.0 + 0.05 * np.arange(n)  # (unwrapped: 179 to 181.45)
    alt = 0.1 + 0.01 * np.arange(n)
    ds = trajectory(alt, lapse(alt), lon=np.where(lon > 180, lon - 360, lon))
    out = grid_trajectories(ds, spacing=0.025)
    z = out.sample.values
    got = out.longitude.values[0]
    finite = np.isfinite(got)
    want = 179.0 + 0.05 * (z - 0.1) / 0.01
    want = np.where(want > 180, want - 360, want)
    np.testing.assert_allclose(got[finite], want[finite], rtol=0, atol=LINEAR)
    assert np.all(np.abs(got[finite]) <= 180)


# -------------------------------------------------------------- states


def test_states_of_the_samples_that_carry_weight():
    alt = 0.1 + 0.01 * np.arange(40)
    temp = lapse(alt)
    ds = trajectory(alt, temp)
    flag = ds.temperature_flag.values.copy()
    ds["temperature"].values[0, 20] = np.nan  # removed as bad
    states.set_state(flag[0], np.arange(40) == 20, "outside_physical_range")
    ds["temperature_flag"] = (ds.temperature_flag.dims, flag, states.flag_attrs())
    out = grid_trajectories(ds, spacing=0.005)  # (half the sample step)
    z = out.sample.values
    near = np.abs(z - alt[20]) < 0.01 - 1e-9  # (the grid points it carries weight in)
    assert np.isnan(out.temperature.values[0, near]).all()
    assert has(out, "outside_physical_range")[0, near].all()
    assert np.isfinite(out.temperature.values[0, ~near]).all()
    assert not has(out, "outside_physical_range")[0, ~near].any()
    validate(out, "trajectory")


def test_one_coverage_state_per_value():
    # two stationary samples sharing distance 0: one 'missing', one
    # 'no_observation' at a NaN temperature; the grid point has one of them
    ds, _ = aircraft()
    temp, flag = ds.temperature.values.copy(), ds.temperature_flag.values.copy()
    temp[0, :5] = np.nan
    states.set_state(flag[0], np.arange(400) < 3, "no_observation")
    states.set_state(flag[0], (np.arange(400) >= 3) & (np.arange(400) < 5), "missing")
    ds["temperature"] = (ds.temperature.dims, temp, ds.temperature.attrs)
    ds["temperature_flag"] = (ds.temperature_flag.dims, flag, states.flag_attrs())
    out = grid_trajectories(ds, spacing=10.0)
    assert np.isnan(out.temperature.values[0, 0])
    assert one_coverage_state(out.temperature_flag.values)
    assert has(out, "no_observation")[0, 0]  # (before the flight's first value)


def test_bad_positions_not_used():
    # a hand-made sonde with one latitude of 95 (the loader would set it NaN;
    # sampled or hand-made inputs may not): no gridded latitude comes from it
    z = ascent(top=3.0, seed=0)
    n = z.size
    ds = trajectory(z[None, :], lapse(z)[None, :], lat=np.full(n, 50.0))
    lat = ds.latitude.values.copy()
    lat[0, n // 2] = 95.0
    ds = ds.assign_coords(latitude=(_FS, lat, ds.latitude.attrs))
    out = grid_trajectories(ds, spacing=0.01)
    got = out.latitude.values[0]
    assert np.all(got[np.isfinite(got)] == 50.0)
    near = np.abs(out.sample.values - z[n // 2]) < np.max(np.diff(z))
    assert np.isnan(got[near]).any()  # (where it would carry weight: no position)
    # an in-range position marked bad_geolocation by the loader: not used either
    flag = ds.temperature_flag.values.copy()
    states.set_state(flag[0], np.arange(n) == n // 4, "bad_geolocation")
    lat[0, n // 2], lat[0, n // 4] = 50.0, 60.0
    marked = ds.assign_coords(latitude=(_FS, lat, ds.latitude.attrs))
    marked["temperature_flag"] = (_FS, flag, states.flag_attrs())
    got = grid_trajectories(marked, spacing=0.01).latitude.values[0]
    assert np.all(got[np.isfinite(got)] == 50.0)
    # an aircraft with one longitude of -999: the distance axis is not stretched
    ds, distance = aircraft()
    lon = ds.longitude.values.copy()
    lon[0, 200] = -999.0
    ds = ds.assign_coords(longitude=(_FS, lon, ds.longitude.attrs))
    out = grid_trajectories(ds, spacing=10.0)
    assert out.sample.values.max() <= distance[-1]
    assert np.nanmax(np.abs(out.longitude.values)) <= 180


def test_loader_bad_positions_are_nan_and_grid(tmp_path):
    # a synthetic IAGOS flight with a latitude of 95 and a longitude of -999:
    # the loader's output validates, NaN positions there with bad_geolocation,
    # and the distance axis is not stretched
    path = tmp_path / "IAGOS_timeseries_2019031816400001_L2_3.1.2.nc4"
    iagos_file(path)
    with netCDF4.Dataset(path, "a") as f:
        lat, lon = f["lat"][:], f["lon"][:]
        good = haversine(lat[:-1], lon[:-1], lat[1:], lon[1:]).sum()  # km
        lat[10], lon[20] = 95.0, -999.0
        f["lat"][:], f["lon"][:] = lat, lon
    ds = load_trajectories("2019-03-18", "IAGOS", file_path=tmp_path)
    validate(ds, "trajectory")
    for k in (10, 20):
        assert np.isnan(ds.latitude.values[0, k])
        assert np.isnan(ds.longitude.values[0, k])
        assert states.has_state(ds.temperature_flag.values[0, k], "bad_geolocation")
    assert np.isfinite(ds.altitude.values[0, [10, 20]]).all()  # (others unchanged)
    out = grid_trajectories(ds, spacing=5.0)
    validate(out, "trajectory")
    assert 0.9 * good < out.sample.values.max() <= good


def test_whole_number_extras_of_shared_axis_values_not_averaged():
    # the 5 stationary samples share distance 0: a count takes the first
    # sample's value with one (path order), a non-whole extra is averaged
    ds, _ = aircraft()
    count = np.ones((1, 400))
    count[0, :5] = [np.nan, 4.0, 7.0, 7.0, 7.0]
    ds["count"] = (_FS, count, {"source_variable": "count"})
    ds["ratio"] = (_FS, np.r_[[0.5, 1.0, 1.5, 2.0, 2.5], np.ones(395)][None, :],
                   {"source_variable": "ratio"})
    out = grid_trajectories(ds, spacing=10.0)
    assert out["count"].values[0, 0] == 4.0
    assert out["ratio"].values[0, 0] == 1.5


def test_other_datetime64_variables_by_nearest():
    # a sampled model's model_time (datetime64[us], NaT where not sampled):
    # of the stationary samples the first with a value (path order), then
    # by nearest along the axis (as a whole-number copy in microseconds),
    # kept as datetime64[us] to the microsecond
    ds, _ = aircraft()
    model_time = START + np.arange(400)[None, :] * np.timedelta64(60000001, "us")
    model_time[0, 0] = np.datetime64("NaT", "us")
    ds["model_time"] = (_FS, model_time)
    ds["model_us"] = (_FS, times_to_numbers(model_time))
    out = grid_trajectories(ds, spacing=10.0)
    validate(out, "trajectory")
    got = out.model_time.values
    assert got.dtype == np.dtype("datetime64[us]")
    assert got[0, 0] == model_time[0, 1]
    np.testing.assert_array_equal(got, numbers_to_times(out.model_us.values))
    assert np.all(np.isin(got[~np.isnat(got)], model_time))
    sondes_ds = sondes()  # (NaT beyond each flight)
    sondes_ds["model_time"] = (_FS, np.where(np.isnan(sondes_ds.altitude.values),
                                             np.datetime64("NaT", "us"), START))
    out = grid_trajectories(sondes_ds, spacing=0.05)
    np.testing.assert_array_equal(np.isnat(out.model_time.values),
                                  np.isnan(out.temperature.values))


def test_integer_variables_become_float64_with_nan():
    z1, z2 = ascent(top=3.0, seed=0), ascent(top=2.0, seed=1)
    alt = padded([z1, z2])
    ds = trajectory(alt, lapse(alt))
    ds["count"] = (_FS, np.where(np.isfinite(alt), 3, 0).astype(np.int32),
                   {"source_variable": "count"})
    out = grid_trajectories(ds, spacing=0.05)
    assert out["count"].dtype == np.float64
    values = out["count"].values
    assert np.all(values[np.isfinite(values)] == 3.0) and np.isnan(values).any()


# ------------------------------------------------------- like, refusals


def test_like_reuses_the_settings():
    obs = sondes()
    obs_g = grid_trajectories(obs, spacing=0.1, dx=True)
    model = obs.copy(deep=True)
    model["temperature"] = model.temperature + 1.0
    model_g = grid_trajectories(model, like=obs_g)
    np.testing.assert_array_equal(model_g.sample.values, obs_g.sample.values)
    np.testing.assert_allclose(model_g.temperature.values,
                               obs_g.temperature.values + 1.0, rtol=0, atol=LINEAR)
    assert "dx" in model_g
    with pytest.raises(TypeError, match="like="):
        grid_trajectories(model, like=obs_g, spacing=0.1)
    moved = obs.copy(deep=True)
    moved["altitude"] = moved.altitude + 0.001
    with pytest.raises(ValueError, match="positions, times and heights"):
        grid_trajectories(moved, like=obs_g)


def test_refusals():
    ds = sondes()
    with pytest.raises(ValueError, match="already gridded"):
        grid_trajectories(grid_trajectories(ds))
    with pytest.raises(ValueError, match="no default axis"):
        grid_trajectories(ds.assign_attrs(product="balloon"))
    grid_trajectories(ds.assign_attrs(product="balloon"), axis="time")
    with pytest.raises(ValueError, match="axis"):
        grid_trajectories(ds, axis="pressure")
    with pytest.raises(ValueError, match="spacing"):
        grid_trajectories(ds, spacing=0)
    with pytest.raises(ValueError, match="'trajectory'"):
        grid_trajectories(series([0.0, 60.0], [1.0, 1.2], np.full((2, 2), 250.0)))


# ------------------------------------------------------------ real data


def _data_or_skip(name):
    try:
        if dataset_dir(name, must_exist=False).is_dir():
            return
    except DataDirNotSetError:
        pass
    pytest.skip(f"no {name} data")


@pytest.mark.parametrize("day, instrument, axis", [("2020-01-02", "DWDsondes",
                                                    "altitude"),
                                                   ("2019-03-18", "IAGOS",
                                                    "distance"),
                                                   ("2025-07-09", "FAAM",
                                                    "distance")])
def test_real_flights(day, instrument, axis):
    _data_or_skip(instrument)
    ds = load_trajectories(day, instrument)
    out = grid_trajectories(ds)
    validate(out, "trajectory")
    assert json.loads(out.attrs["gridding"])["settings"]["axis"] == axis
    assert out.sizes["flight"] == ds.sizes["flight"]
    native, gridded = ds.temperature.values, out.temperature.values
    for k in range(ds.sizes["flight"]):  # (linear: within each flight's range)
        if np.isfinite(gridded[k]).any():
            assert np.nanmin(gridded[k]) >= np.nanmin(native[k])
            assert np.nanmax(gridded[k]) <= np.nanmax(native[k])
    if axis == "altitude":
        inside = np.isfinite(out.altitude.values)
        np.testing.assert_array_equal(
            out.altitude.values[inside],
            np.broadcast_to(out.sample.values, inside.shape)[inside])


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


def test_level_on_a_sample_with_missing_neighbours():
    z = np.array([100, 130, 150, 170, 200, 250, 320, 350]) / 1000
    t = lapse(z)
    t[[1, 3]] = np.nan
    g = grid_trajectories(trajectory(z, t), spacing=0.05)
    at = int(np.flatnonzero(np.isclose(g.sample.values, 0.15))[0])
    assert g.temperature.values[0, at] == t[2]
    assert not states.has_state(g.temperature_flag.values[0, at], "missing")
