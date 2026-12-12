"""grid_limb_sounders: the gridding record, like=, refusals and warnings, and
the gridding options (height_scale, height_range, interp_type, extrapolate,
dx); positions as coordinates; the public path (load, then grid) equal to
the private composition (_load_limb_arrays, then _grid_arrays) with bad
points, a_priori_dominated, "mixed" pressure and SABER line of sight.

Synthetic Misc, MLS and SABER files, so every test runs in CI. Tolerances:
exact, unless stated (the gridder is called twice on the same inputs, or on
inputs that differ only where stated).
"""

import inspect
import json
import warnings

import numpy as np
import pytest
import xarray as xr
from scipy.io import loadmat, savemat
from test_limb_selection import _mls
from test_saber_los import _synthetic_orbit

from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.data import states, validate
from atmosgw.curate.grid import grid_limb_sounders
from atmosgw.curate.grid.limb import _grid_arrays, _resolve
from atmosgw.curate.matlab_time import datenum, datenum_to_datetime
from atmosgw.curate.obs import load_limb_sounders
from atmosgw.curate.obs.limb import INSTRUMENTS, _load_limb_arrays
from atmosgw.curate.profiles import OUTPUT_NAMES, state_flags

LEVELS = np.arange(16.0, 41.0, 2.0)  # km


def _write(folder):
    """Two profiles on 16:2:40 km (the second 0.3 km higher), linear in height."""
    alt = LEVELS[None, :] + np.array([[0.0], [0.3]])
    shape = alt.shape
    savemat(folder / "mine_2007d001.mat", {
        "Alt": alt, "Temp": 200 + 1.5 * alt,
        "Lat": np.broadcast_to(np.array([[10.0], [20.0]]), shape).copy(),
        "Lon": np.broadcast_to(np.array([[30.0], [40.0]]), shape).copy(),
        "Time": np.full(shape, datenum(2007, 1, 1) + 0.5)})


def _native(folder, **options):
    _write(folder)
    return load_limb_sounders("2007-01-01", "Misc", misc_path=folder,
                              misc_identifier="mine", **options)


def test_native_output_has_no_gridding(tmp_path):
    ds = _native(tmp_path)
    assert "gridding" not in ds.attrs and "heights" not in ds.attrs
    np.testing.assert_array_equal(ds.altitude.values[0], LEVELS)  # native levels


def test_gridding_record(tmp_path):
    ds = grid_limb_sounders(_native(tmp_path), height_scale=[20.0, 21.0, 22.0],
                            interp_type="pchip", extrapolate=True, dx=True)
    record = json.loads(ds.attrs["gridding"])
    assert record["gridder"] == "grid_limb_sounders" and record["version"] == 1
    assert record["settings"] == {"height_scale": [20.0, 21.0, 22.0],
                                  "interp_type": "pchip", "extrapolate": True,
                                  "dx": True}
    assert record["native"]["shape"] == [2, LEVELS.size]
    assert record["native"]["keep_outliers"] is False
    assert len(record["native"]["geolocation_sha256"]) == 64
    validate(ds, "profile")


def test_height_range_clips_the_grid_and_is_resolved(tmp_path):
    ds = grid_limb_sounders(_native(tmp_path), height_range=(20, 30))
    np.testing.assert_array_equal(ds.altitude.values[0], np.arange(20, 30.5, 0.5))
    record = json.loads(ds.attrs["gridding"])
    assert record["settings"]["height_scale"] == list(np.arange(20, 30.5, 0.5))
    assert "height_range" not in record["settings"]  # (resolved into the grid)


def test_like_reuses_the_settings_exactly(tmp_path):
    obs = _native(tmp_path)
    obs_g = grid_limb_sounders(obs, height_scale=np.arange(19.0, 35.0, 0.7),
                               height_range=(20, 30), interp_type="pchip",
                               extrapolate=True, dx=True)
    model = obs.copy(deep=True)  # (a model sampled where the observations were)
    model["temperature"] = model.temperature + 5.0
    model_g = grid_limb_sounders(model, like=obs_g)
    assert model_g.attrs["gridding"] == obs_g.attrs["gridding"]
    np.testing.assert_array_equal(model_g.altitude.values, obs_g.altitude.values)
    # the same as giving the resolved settings (tolerance 1e-12 K: pchip of a
    # linear profile shifted by 5 K)
    np.testing.assert_allclose(model_g.temperature.values, obs_g.temperature.values + 5,
                               rtol=0, atol=1e-12)
    np.testing.assert_array_equal(model_g.dx.values, obs_g.dx.values)


def test_like_refuses_other_options(tmp_path):
    obs = _native(tmp_path)
    obs_g = grid_limb_sounders(obs)
    with pytest.raises(TypeError, match="no other gridding option.*interp_type"):
        grid_limb_sounders(obs, like=obs_g, interp_type="linear")
    with pytest.raises(TypeError, match="height_scale"):
        grid_limb_sounders(obs, like=obs_g, height_scale=np.arange(18, 60.5, 0.5))


def test_like_refuses_a_different_geolocation(tmp_path):
    obs = _native(tmp_path)
    obs_g = grid_limb_sounders(obs)
    for name, change in (("latitude", 1e-9), ("altitude", 0.01)):
        moved = obs.copy(deep=True)
        moved[name] = moved[name] + change
        with pytest.raises(ValueError, match="positions, times and heights"):
            grid_limb_sounders(moved, like=obs_g)
    moved = obs.copy(deep=True)
    moved["time"] = moved.time + np.timedelta64(1, "ms")
    with pytest.raises(ValueError, match="positions, times and heights"):
        grid_limb_sounders(moved, like=obs_g)


def test_like_needs_a_gridded_dataset(tmp_path):
    obs = _native(tmp_path)
    with pytest.raises(ValueError, match="needs a Dataset gridded by "
                                         "grid_limb_sounders; this one is not gridded"):
        grid_limb_sounders(obs, like=obs)


def test_like_refuses_an_unknown_record_version(tmp_path):
    obs = _native(tmp_path)
    obs_g = grid_limb_sounders(obs)
    record = json.loads(obs_g.attrs["gridding"])
    record["version"] = 2
    future = obs_g.copy()
    future.attrs["gridding"] = json.dumps(record)
    with pytest.raises(ValueError, match="version 1; this one is version 2"):
        grid_limb_sounders(obs, like=future)


def test_positions_as_coordinates(tmp_path):
    obs = _native(tmp_path)
    want = grid_limb_sounders(obs)
    got = grid_limb_sounders(obs.set_coords(["latitude", "longitude", "time"]))
    for name in ("temperature", "latitude", "longitude", "time", "temperature_flag"):
        np.testing.assert_array_equal(got[name].values, want[name].values)
    assert "latitude" in got.coords


def test_like_after_netcdf(tmp_path):
    # the hash survives a netCDF round trip (times read back as datetime64[ns])
    obs = _native(tmp_path)
    obs.to_netcdf(tmp_path / "native.nc")
    back = xr.open_dataset(tmp_path / "native.nc").load()
    obs_g = grid_limb_sounders(obs)
    again = grid_limb_sounders(back, like=obs_g)
    np.testing.assert_array_equal(again.temperature.values, obs_g.temperature.values)


def test_gridded_input_refused(tmp_path):
    ds = grid_limb_sounders(_native(tmp_path))
    with pytest.raises(ValueError, match="already gridded.*grid_limb_sounders"):
        grid_limb_sounders(ds)
    old = _native(tmp_path)
    old.attrs["heights"] = "interpolated"  # (gridded by a version before the split)
    with pytest.raises(ValueError, match="older version"):
        grid_limb_sounders(old)


def test_other_formats_refused(tmp_path):
    ds = _native(tmp_path)
    ds.attrs["format"] = "swath"
    with pytest.raises(ValueError, match="grids 'profile' Datasets, not 'swath'"):
        grid_limb_sounders(ds)


def test_warns_where_the_loader_dropped_heights(tmp_path):
    native = _native(tmp_path, height_range=(20, 30))
    with pytest.warns(UserWarning, match=r"reaches heights outside the loader's "
                                         r"height_range \(20, 30\)"):
        grid_limb_sounders(native)  # (18 to 60 km)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ds = grid_limb_sounders(native, height_range=(20, 30))
    # (profile 0 has levels at 20 and 30 km; profile 1's are 0.3 km higher)
    assert np.isfinite(ds.temperature.values[0]).all()


def test_follows_the_loaders_keep_outliers(tmp_path):
    _write(tmp_path)
    content = {k: v for k, v in loadmat(tmp_path / "mine_2007d001.mat").items()
               if not k.startswith("__")}
    content["Temp"][0, 5] = 50.0  # (26 km, profile 0)
    savemat(tmp_path / "mine_2007d001.mat", content)

    def grid(**options):
        native = load_limb_sounders("2007-01-01", "Misc", misc_path=tmp_path,
                                    misc_identifier="mine", **options)
        return grid_limb_sounders(native, height_scale=[25.0, 26.0, 27.0])

    removed, kept = grid(), grid(keep_outliers=True)
    assert np.isnan(removed.temperature.values[0]).all()
    assert np.isnan(removed.altitude.values[0]).all()  # (every variable)
    assert np.isfinite(kept.temperature.values[0]).all()
    assert json.loads(kept.attrs["gridding"])["native"]["keep_outliers"] is True
    np.testing.assert_array_equal(removed.temperature_flag.values,
                                  kept.temperature_flag.values)


@pytest.mark.parametrize("keep_outliers", [True, False])
def test_bad_positions_are_nan_and_both_outputs_validate(tmp_path, keep_outliers):
    # positions out of range (latitude 95, longitudes -999 and 400 at 24 km):
    # NaN with keep_outliers too, so native and gridded outputs validate
    shape = (3, LEVELS.size)
    lat, lon = np.full(shape, 10.0), np.full(shape, 20.0)
    lat[0, 4], lon[1, 4], lon[2, 4] = 95.0, -999.0, 400.0
    lon[:, 7] = 350.0  # (a valid 0-360 longitude: wrapped to -10)
    alt = np.broadcast_to(LEVELS, shape).copy()
    savemat(tmp_path / "mine_2007d001.mat", {
        "Alt": alt, "Temp": 200 + 1.5 * alt, "Lat": lat, "Lon": lon,
        "Time": np.full(shape, datenum(2007, 1, 1) + 0.5)})
    native = load_limb_sounders("2007-01-01", "Misc", misc_path=tmp_path,
                                misc_identifier="mine", keep_outliers=keep_outliers)
    validate(native, "profile")
    for k in range(3):
        assert np.isnan(native.latitude.values[k, 4])
        assert np.isnan(native.longitude.values[k, 4])
        assert states.has_state(native.temperature_flag.values[k, 4],
                                "bad_geolocation")
    assert np.isfinite(native.temperature.values[:, 4]).all() == keep_outliers
    np.testing.assert_array_equal(native.longitude.values[:, 7], -10.0)
    good = np.ones(shape, bool)
    good[:, 4] = False
    np.testing.assert_array_equal(native.latitude.values[good], 10.0)
    np.testing.assert_array_equal(native.temperature.values[good],
                                  200 + 1.5 * alt[good])

    gridded = grid_limb_sounders(native, height_scale=np.arange(18.0, 30.0, 1.0))
    validate(gridded, "profile")
    # (24 km is the bad level: no position there, kept temperature with keep_outliers)
    assert np.isnan(gridded.latitude.values[:, 6]).all()
    assert np.isfinite(gridded.temperature.values[:, 6]).all() == keep_outliers


@pytest.mark.parametrize("keep_outliers", [True, False])
def test_like_follows_like_keep_outliers_not_the_inputs_options(tmp_path,
                                                               keep_outliers):
    # a sampled model's options are the sampler's: with like= the gridder
    # follows the keep_outliers the observations were loaded with
    _write(tmp_path)
    content = {k: v for k, v in loadmat(tmp_path / "mine_2007d001.mat").items()
               if not k.startswith("__")}
    content["Temp"][0, 5] = 50.0  # (26 km, profile 0)
    savemat(tmp_path / "mine_2007d001.mat", content)
    obs = load_limb_sounders("2007-01-01", "Misc", misc_path=tmp_path,
                             misc_identifier="mine", keep_outliers=keep_outliers)
    obs_g = grid_limb_sounders(obs, height_scale=np.arange(20.0, 33.0, 0.5))
    model = obs.copy(deep=True)  # (identical geolocation)
    model["temperature"] = model.temperature + 5.0
    model.attrs["options"] = json.dumps({"keep_outliers": not keep_outliers,
                                         "sampler": "synthetic"})
    model_g = grid_limb_sounders(model, like=obs_g)
    assert json.loads(model_g.attrs["gridding"])["native"]["keep_outliers"] is \
        keep_outliers
    masked = np.isnan(obs_g.temperature.values)
    assert masked.any() != keep_outliers  # (the bad point: kept, or masked)
    np.testing.assert_array_equal(np.isnan(model_g.temperature.values), masked)
    np.testing.assert_array_equal(np.isnan(model_g.latitude.values),
                                  np.isnan(obs_g.latitude.values))
    np.testing.assert_array_equal(model_g.temperature_flag.values,
                                  obs_g.temperature_flag.values)


@pytest.mark.parametrize("interp_type", ["linear", "pchip"])
def test_other_datetime64_variables_by_nearest(tmp_path, interp_type):
    # a sampled model's model_time (datetime64[us], NaT where not sampled):
    # by nearest, kept as datetime64[us] to the microsecond, NaT kept
    native = _native(tmp_path)
    steps = (np.datetime64("2007-01-01T00:00", "us")
             + np.arange(LEVELS.size) * np.timedelta64(3600000001, "us"))
    model_time = np.tile(steps, (2, 1))
    model_time[:, 0] = np.datetime64("NaT", "us")
    native["model_time"] = (("profile", "level"), model_time)
    heights = np.array([16.4, 17.8, 27.2, 29.4, 50.0])  # (no ties)
    ds = grid_limb_sounders(native, height_scale=heights, interp_type=interp_type)
    assert ds.model_time.dtype == np.dtype("datetime64[us]")
    alt = native.altitude.values
    for k in range(2):  # (nearest native level; NaT beyond the profile)
        nearest = np.argmin(np.abs(alt[k][None, :] - heights[:, None]), axis=1)
        want = model_time[k, nearest]
        want[heights > alt[k].max()] = np.datetime64("NaT", "us")
        np.testing.assert_array_equal(ds.model_time.values[k], want)
    assert np.isnat(ds.model_time.values[:, 0]).all()  # (the NaT level)
    validate(ds, "profile")


# gridding options (moved from test_limb_known.py, test_limb_selection.py,
# test_states_conformance.py)

HS = np.arange(18, 60.5, 0.5)  # the default height scale, km
SYN_LEV = np.arange(10, 52, 2, dtype=float)  # levels of the syn fixture, km
SYN_TOP = 50 + 0.3 * np.arange(1, 9)  # top of each profile of the syn fixture, km
SYN_FINITE = np.tile(HS, (8, 1)) <= SYN_TOP[:, None]


def _syn(syn, identifier, **options):
    return load_limb_sounders("2007-01-01", "Misc", misc_path=syn,
                              misc_identifier=identifier, **options)


def _load(folder, **options):
    return load_limb_sounders("2007-01-01", "Misc", misc_path=folder,
                              misc_identifier="mine", **options)


def test_output_altitude_is_height_scale(syn):
    ds = grid_limb_sounders(_syn(syn, "synlin"))
    np.testing.assert_array_equal(ds.altitude.values, np.tile(HS, (8, 1)))


def test_column_height_scale(syn):
    # a column vector gives the default grid (the same settings are recorded)
    native = _syn(syn, "synlin")
    column = grid_limb_sounders(native, height_scale=HS[:, None])
    assert column.identical(grid_limb_sounders(native))


def test_q6_nearest_keeps_pressure_values(syn):
    # with 'nearest', pressure is not put through log/exp: values are exactly
    # those of the data
    ds = grid_limb_sounders(_syn(syn, "synlin"), interp_type="nearest")
    p = height_to_pressure(0.3 * 1 + SYN_LEV)
    got = ds.pressure.values[0]
    assert np.all(np.isin(got[np.isfinite(got)], p))


def test_extrapolated_points_flagged(syn):
    ds = grid_limb_sounders(_syn(syn, "synlin"), extrapolate=True)
    flag = ds.temperature_flag.values
    np.testing.assert_array_equal(states.has_state(flag, "extrapolated"), ~SYN_FINITE)
    assert np.all(np.isfinite(ds.temperature.values))  # values kept (qualified)
    validate(ds, "profile")
    # without extrapolate: those points are NaN and no_observation, not extrapolated
    flag = grid_limb_sounders(_syn(syn, "synlin")).temperature_flag.values
    assert not states.has_state(flag, "extrapolated").any()



@pytest.mark.parametrize("extrapolate", [False, True])
def test_native_extrapolated_state_kept_with_extrapolate(tmp_path, extrapolate):
    # (stress C2: the gridder's own extrapolation mask replaced the native one)
    ds = _native(tmp_path)
    where = np.zeros(ds.temperature.shape, dtype=bool)
    where[0, 3] = True  # (22 km)
    states.set_state(ds["temperature_flag"].values, where, "extrapolated")
    g = grid_limb_sounders(ds, height_scale=[21.0, 22.0, 23.0, 50.0],
                           extrapolate=extrapolate)
    got = states.has_state(g.temperature_flag.values[0], "extrapolated")
    np.testing.assert_array_equal(got, [True, True, True, extrapolate])



def test_heights_bridged_across_levels_with_no_height_are_filled(tmp_path):
    # (stress D1: values interpolated across native levels whose altitude is
    # NaN had no state)
    ds = _native(tmp_path)
    ds["altitude"].values[0, 4:6] = np.nan  # (24 and 26 km: 22 to 28 bridged)
    hs = [21.0, 22.0, 23.0, 25.0, 27.0, 28.0, 29.0]
    g = grid_limb_sounders(ds, height_scale=hs)
    for name in ("temperature", "pressure"):
        filled = states.has_state(g[f"{name}_flag"].values, "filled")
        np.testing.assert_array_equal(filled[0], [0, 0, 1, 1, 1, 0, 0])
        assert not filled[1].any()
    np.testing.assert_allclose(g.temperature.values[0], 200 + 1.5 * np.array(hs))


def test_dx_is_the_distance_from_the_previous_profile(syn):
    native = load_limb_sounders(["2007-01-01", "2007-01-02"], "Misc", misc_path=syn,
                                misc_identifier="synlin", file_source=True)
    ds = grid_limb_sounders(native, dx=True)
    assert np.all(np.isnan(ds.dx.values[0]))
    # neighbouring profiles: 17.14 degrees of latitude and 45 of longitude apart
    assert 1000 < np.nanmin(ds.dx.values[1:8]) < 6000


def test_arguments_checked(syn):
    native = _syn(syn, "synlin")
    with pytest.raises(TypeError, match="extrapolate"):
        grid_limb_sounders(native, extrapolate=1)
    with pytest.raises(TypeError, match="dx"):
        grid_limb_sounders(native, dx="yes")


@pytest.mark.parametrize("method", ["pchip", "spline", "makima"])
def test_q13_smooth_methods_with_bad_points_do_not_crash(tmp_path, write_mine, method):
    def grid(**options):
        return grid_limb_sounders(_load(tmp_path), interp_type=method, **options)

    write_mine(tmp_path, [250.0, 50.0, 50.0, 50.0], heights=(20, 22, 24, 26))
    ds = grid(height_scale=[21.0, 25.0])
    assert np.all(np.isnan(ds.temperature.values))
    # a bad point at the top: the heights it reaches are marked; beyond the
    # profile there is no value unless extrapolate (Q18), and then the heights
    # its extrapolation reaches are marked too
    write_mine(tmp_path, [250.0, 240.0, 230.0, 50.0], heights=(20, 22, 24, 26))
    ds = grid(height_scale=[21.0, 25.0, 27.0])
    assert np.isfinite(ds.temperature.values[0, 0])
    assert np.all(np.isnan(ds.temperature.values[0, 1:]))
    flag = ds.temperature_flag.values[0]
    assert states.has_state(flag[1], "outside_physical_range")
    assert states.has_state(flag[2], "no_observation")
    ds = grid(height_scale=[21.0, 25.0, 27.0], extrapolate=True)
    assert np.isfinite(ds.temperature.values[0, 0])
    assert np.all(states.has_state(ds.temperature_flag.values[0, 1:],
                                   "outside_physical_range"))


@pytest.mark.parametrize("method", ["pchip", "spline", "makima"])
def test_q18_smooth_methods_only_where_linear_gives_a_value(tmp_path, write_mine,
                                                            method):
    def grid(**options):
        return grid_limb_sounders(_load(tmp_path), interp_type=method, **options)

    # the reviewer's example: 220, 230, 240 K at 20, 22, 24 km gave 210 and
    # 250 K at 18 and 26 km with flag 0
    write_mine(tmp_path, [220.0, 230.0, 240.0])
    ds = grid(height_scale=[18.0, 21.0, 26.0])
    t, flag = ds.temperature.values[0], ds.temperature_flag.values[0]
    assert np.isnan(t[0]) and np.isnan(t[2]) and np.isfinite(t[1])
    assert np.all(states.has_state(flag[[0, 2]], "no_observation"))
    for name in ("pressure", "latitude", "longitude", "time"):  # (all variables)
        value = ds[name].values[0]
        missing = np.isnat(value) if value.dtype.kind == "M" else np.isnan(value)
        assert missing[0] and missing[2] and not missing[1], name
    # heights present, temperatures missing at the ends: not extrapolated
    # from the values that exist
    write_mine(tmp_path, [np.nan, 220.0, 230.0, 240.0, np.nan],
               heights=(18, 20, 22, 24, 26))
    ds = grid(height_scale=[19.0, 21.0, 25.0])
    t = ds.temperature.values[0]
    assert np.isnan(t[0]) and np.isfinite(t[1]) and np.isnan(t[2])
    # a level with a height but no temperature is not bridged
    write_mine(tmp_path, [220.0, 230.0, np.nan, 250.0, 260.0],
               heights=(20, 22, 24, 26, 28))
    ds = grid(height_scale=[21.0, 23.0, 25.0, 27.0])
    t, flag = ds.temperature.values[0], ds.temperature_flag.values[0]
    assert np.all(np.isfinite(t[[0, 3]])) and np.all(np.isnan(t[[1, 2]]))
    assert np.all(states.has_state(flag[[1, 2]], "missing"))
    # with extrapolate, values beyond the profile, marked extrapolated
    write_mine(tmp_path, [220.0, 230.0, 240.0])
    ds = grid(height_scale=[18.0, 21.0, 26.0], extrapolate=True)
    assert np.all(np.isfinite(ds.temperature.values))
    assert np.all(states.has_state(ds.temperature_flag.values[0, [0, 2]],
                                   "extrapolated"))


@pytest.mark.parametrize("method", ["next", "previous"])
def test_q13_whole_number_extras_are_nan_where_the_temperature_is(tmp_path, write_mine,
                                                                  method):
    # the loader masks a whole-number extra at a removed point (the 50 K at
    # 24 km), so with next/previous the extra is NaN wherever the temperature
    # is, and can be NaN where the temperature has a value: its nearest level
    # was removed while the temperature there was interpolated
    write_mine(tmp_path, [250.0, 240.0, 50.0, 230.0, 220.0],
               heights=(20, 22, 24, 26, 28), Flag=np.full((1, 5), 1.0))
    ds = grid_limb_sounders(_load(tmp_path, additional_vars=["Flag"]),
                            height_scale=np.arange(20.5, 28, 0.5), interp_type=method)
    t, f = ds.temperature.values, ds["Flag"].values
    assert np.isnan(t).any()
    assert np.all(np.isnan(f[np.isnan(t)]))


# the public path (load_limb_sounders, then grid_limb_sounders) against the
# private composition the MATLAB tests use (_load_limb_arrays, then
# _grid_arrays). Tolerances (docs/validation.md): time 1 ms
# (the loader rounds native times to the millisecond), longitude 1e-9 degree
# (wrapped in the native output, unwrapped again); everything else exact.

LOADER_DEFAULTS = {k: p.default for k, p in inspect.signature(load_limb_sounders)
                   .parameters.items() if p.default is not inspect.Parameter.empty}
MATLAB_NAMES = {out: name for name, out in OUTPUT_NAMES.items()}


def _public_and_private(time_range, instrument, load, grid):
    public = grid_limb_sounders(load_limb_sounders(time_range, instrument, **load),
                                **grid)
    data, settings = _load_limb_arrays(time_range, instrument,
                                       **{**LOADER_DEFAULTS, **load})
    per_profile = INSTRUMENTS[settings["instrument_name"]].get("per_profile", ())
    got, masks = _grid_arrays(data, settings["state_masks"], _resolve(grid),
                              settings["keep_outliers"], per_profile)
    return public, got, masks


def _assert_public_is_private(public, got, masks, main="temperature"):
    compared = []
    for name, var in public.variables.items():
        if var.dims[:2] != ("profile", "level") or name.endswith("_flag"):
            continue
        value = got[MATLAB_NAMES.get(name, name)]
        if name == "time":
            want = datenum_to_datetime(value, "ms")
            np.testing.assert_array_equal(np.isnat(var.values), np.isnat(want))
            both = ~np.isnat(want)
            assert np.all(np.abs(var.values[both] - want[both])
                          <= np.timedelta64(1, "ms"))
        elif name == "longitude":
            np.testing.assert_allclose(var.values, value, rtol=0, atol=1e-9)
        else:
            np.testing.assert_array_equal(var.values, value, err_msg=name)
        compared.append(name)
    flag = state_flags(got[MATLAB_NAMES.get(main, main)], np.shape(got["Lat"]), masks)
    np.testing.assert_array_equal(public[f"{main}_flag"].values, flag)
    if "PresEstimated" in got:  # (pressure of "mixed" origin: its derived points)
        estimated = (got["PresEstimated"] > 0.5) & np.isfinite(got["Pres"])
        np.testing.assert_array_equal(
            states.has_state(public.pressure_flag.values, "derived"), estimated)
    return compared


@pytest.mark.parametrize("keep_outliers", [False, True])
def test_public_path_is_the_private_composition_bad_points(syn, keep_outliers):
    # synbad: a latitude of 95 and a temperature of 50 K
    public, got, masks = _public_and_private(
        "2007-01-01", "Misc", {"misc_path": syn, "misc_identifier": "synbad",
                               "keep_outliers": keep_outliers}, {})
    assert states.has_state(public.temperature_flag.values, "bad_geolocation").any()
    assert states.has_state(public.temperature_flag.values,
                            "outside_physical_range").any()
    assert "temperature" in _assert_public_is_private(public, got, masks)


def test_public_path_is_the_private_composition_mixed_pressure(syn):
    # synpres: pressure in the first day's file, estimated from height in the second
    public, got, masks = _public_and_private(
        ["2007-01-01", "2007-01-02"], "Misc",
        {"misc_path": syn, "misc_identifier": "synpres"}, {"interp_type": "pchip"})
    assert public.pressure.attrs["origin"] == "mixed"
    assert "pressure" in _assert_public_is_private(public, got, masks)


def test_public_path_is_the_private_composition_a_priori(tmp_path):
    precision = np.ones((3, 7), np.float32)
    precision[0, 4] = -1.0  # (a_priori_dominated, kept)
    _mls(tmp_path, status=(0, 1, 0), precision=precision)  # (profile 1 removed)
    public, got, masks = _public_and_private(
        "2026-01-01", "MLS", {"file_path": tmp_path, "mls_height": "pressure"},
        {"height_scale": np.arange(0.0, 80.0, 2.0)})
    assert states.has_state(public.temperature_flag.values, "a_priori_dominated").any()
    assert states.has_state(public.temperature_flag.values, "instrument_flag").any()
    _assert_public_is_private(public, got, masks)


def test_public_path_is_the_private_composition_saber_los(tmp_path):
    _synthetic_orbit(tmp_path, np.arange(0.0, 7200.0, 60.0), 1)
    public, got, masks = _public_and_private(
        "2007-01-01", "SABER", {"saber_files": "orbit", "line_of_sight": True,
                                "file_path": tmp_path, "keep_outliers": True},
        {"height_scale": np.arange(30.0, 40.5, 1.0)})
    compared = _assert_public_is_private(public, got, masks)
    assert {"line_of_sight_azimuth", "yaw_mode"} <= set(compared)
