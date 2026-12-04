"""grid_limb_sounders: the gridding record, like=, refusals and warnings, and
the gridding options (height_scale, height_range, interp_type, extrapolate,
dx).

Synthetic Misc files, so every test runs in CI. Tolerances: exact, unless
stated (the gridder is called twice on the same inputs, or on inputs that
differ only where stated).
"""

import json
import warnings

import numpy as np
import pytest
import xarray as xr
from scipy.io import loadmat, savemat

from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.data import states, validate
from atmosgw.curate.grid import grid_limb_sounders
from atmosgw.curate.matlab_time import datenum
from atmosgw.curate.obs import load_limb_sounders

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
