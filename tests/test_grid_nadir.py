"""grid_nadir_sounders: the gridding record, like=, refusals and warnings, dx
and dy, along-track gap filling (fill_gaps, fill_max_scans), the public path
(load, then grid) equal to the private composition (_load_nadir_arrays,
then _grid_arrays) with bad points and the IASI gap fill, coordinates as
input, and the centred dx_cross axis (synthetic data).

Gap filling: linear and nearest fills, a segment's ends, the run limit,
segment breaks, bad_geolocation and the flags, on small arrays with exact
answers (_fill_along_track); then the gridder on synthetic IASI and AIRS
swaths (pixels without a valid time, the producer's 2-D variables, no
"filled" on NaN after regridding), and the filled state through
analysis.detrend. Centred axis: symmetric, a point on the middle, inside the
range, the n-point axis unchanged. Moved from tests/test_nadir_gapfill.py
when the gridding was split from the loader (2026-12-04).

Tolerances: exact (states, counts, values passed through, the gridder run
twice on the same inputs), except where stated: LINEAR (4 float64 spacings,
relative) for linear fills, which are computed as v0 + (v1 - v0) * k / n and
so are right only to rounding; 1e-9 km for axes built by floating-point steps
(their rounding is about 1e-13 km).
"""

import inspect
import json
import warnings

import netCDF4
import numpy as np
import pytest
from test_nadir_airs2d import DAY as DAY_2D
from test_nadir_airs2d import write as write_2d
from test_nadir_cris import write_cris
from test_nadir_iasi import DAY_SECONDS, Z, write_orbit
from test_nadir_known import D, seconds, write_granule

from atmosgw.curate import swath
from atmosgw.curate.analysis import detrend
from atmosgw.curate.data import problems, states, validate
from atmosgw.curate.geodesy import EARTH_RADIUS_KM
from atmosgw.curate.grid import grid_limb_sounders, grid_nadir_sounders
from atmosgw.curate.grid._common import numbers_to_times, times_to_numbers
from atmosgw.curate.grid.nadir import (
    _fill_along_track,
    _fixed_cross_axis,
    _grid_arrays,
    _resolve,
    _scan_cross_distances,
    _split_irregular_scans,
)
from atmosgw.curate.matlab_time import datenum_to_datetime
from atmosgw.curate.obs import load_nadir_sounders
from atmosgw.curate.obs.nadir import _load_nadir_arrays

NAN = np.nan
FILLED = states.state("filled").bit
LINEAR = {"rtol": 4 * np.finfo(float).eps, "atol": 0}  # (see the module docstring)
IASI_GRANULES = [("2007-11-07", k) for k in (1, 2, 3)]
LOADER_DEFAULTS = {k: p.default for k, p in inspect.signature(load_nadir_sounders)
                   .parameters.items() if p.default is not inspect.Parameter.empty}


def airs(root, granules=(53,), **options):
    """Native AIRS swath of synthetic granules (2007-01-01; every level unless
    height_range is given)."""
    for g in granules:
        write_granule(root, g, seconds(g))
    return load_nadir_sounders(None, "AIRS", granules=[(D, g) for g in granules],
                               file_path=root, **{"height_range": (0, np.inf),
                                                  **options})


def iasi(root, granules=IASI_GRANULES, **options):
    """Native IASI swath of the synthetic files in root (no screen; every
    level unless height_range is given)."""
    return load_nadir_sounders(None, "IASI", granules=granules, file_path=root,
                               screen="none", **{"height_range": (0, np.inf),
                                                 **options})


def fill(series, method, max_scans=5, segment=None, flags=None, placeable=None):
    """_fill_along_track on one series [1 cross x n scans x 1 level]."""
    v = np.array(series, dtype=float)[None, :, None]
    f = (states.new_flags(v.shape) if flags is None
         else np.array(flags, dtype=states.FLAG_DTYPE)[None, :, None])
    seg = np.ones(v.shape[1]) if segment is None else np.asarray(segment, float)
    ok = np.ones(v.shape[1], bool) if placeable is None else np.asarray(placeable)
    counts = _fill_along_track(v, f, seg, ok, method, max_scans)
    return v[0, :, 0], f[0, :, 0], counts


# ------------------------------------------------- the record, like=, refusals


def test_native_output_has_no_gridding(tmp_path):
    ds = airs(tmp_path)
    for name in ("gridding", "grid", "grid_spacing_km", "gap_fill", "heights"):
        assert name not in ds.attrs
    assert "distance_along" not in ds and ds.sizes["along_track"] == 135
    assert ds.attrs["spatial_dims"] == "along_track cross_track level"
    np.testing.assert_array_equal(ds.altitude.values, np.r_[0:61:3, 65:91:5])


def test_gridding_record(tmp_path):
    ds = grid_nadir_sounders(airs(tmp_path), dx_cross=50.0, dx=True)
    validate(ds, "swath")
    record = json.loads(ds.attrs["gridding"])
    assert record["gridder"] == "grid_nadir_sounders" and record["version"] == 1
    settings = record["settings"]
    # (dx_cross with the AIRS width, 1750 km: as many whole steps as fit, all
    # recorded as used)
    assert settings["n_cross"] == 35 and settings["dx_cross"] == 50.0
    assert (settings["cross_width_km"], settings["cross_centre_km"]) == (1700.0, 5.6)
    assert settings["n_along"] == "native" and settings["dx_along"] is None
    assert settings["cross_axis"] == list(ds.distance_cross.values)
    assert settings["height_scale"] == list(ds.altitude.values)
    assert (settings["interp_type"], settings["extrapolate"]) == ("linear", False)
    assert (settings["fill_gaps"], settings["fill_max_scans"]) == ("none", 5)
    assert (settings["dx"], settings["dy"]) == (True, False)
    assert record["native"]["shape"] == [135, 90]
    assert record["native"]["keep_outliers"] is False
    assert ds.attrs["gap_fill"] == "none"
    assert ds.attrs["grid_spacing_km"][1] == 50.0
    assert "dx" in ds and "dy" not in ds
    # an unlimited run is recorded as text, and read back
    ds = grid_nadir_sounders(airs(tmp_path), fill_gaps="nearest", fill_max_scans=np.inf)
    assert json.loads(ds.attrs["gridding"])["settings"]["fill_max_scans"] == "inf"
    assert ds.attrs["gap_fill"] == "nearest(max_scans=None)"


def test_like_reuses_the_cross_axis_and_spacings_exactly(tmp_path):
    obs = airs(tmp_path, granules=(53, 54))
    obs_g = grid_nadir_sounders(obs, dx_cross=40.0, n_along=100,
                                height_scale=np.arange(4.0, 50.0, 2.5),
                                extrapolate=True, dx=True, dy=True)
    model = obs.copy(deep=True)  # (a model sampled where the observations were)
    model["temperature"] = model.temperature + np.float32(5)
    model_g = grid_nadir_sounders(model, like=obs_g)
    record = json.loads(obs_g.attrs["gridding"])
    assert json.loads(model_g.attrs["gridding"]) == record
    for name in ("distance_cross", "distance_along", "altitude", "latitude",
                 "longitude", "time", "dx", "dy"):
        np.testing.assert_array_equal(model_g[name].values, obs_g[name].values)
    assert model_g.attrs["grid_spacing_km"] == obs_g.attrs["grid_spacing_km"]
    # (1e-4 K: 5 K added to float32 temperatures near 250 K, then interpolated)
    np.testing.assert_allclose(model_g.temperature.values,
                               obs_g.temperature.values + 5, rtol=0, atol=1e-4)
    # the recorded axis is used as it is, not computed again (here: a shifted
    # axis recorded in like's settings is reproduced exactly)
    shifted = obs_g.copy()
    record["settings"]["cross_axis"] = list(obs_g.distance_cross.values + 1.0)
    shifted.attrs["gridding"] = json.dumps(record)
    np.testing.assert_array_equal(grid_nadir_sounders(model, like=shifted)
                                  .distance_cross.values, obs_g.distance_cross + 1.0)


def test_like_refuses_other_options_and_other_geolocation(tmp_path):
    obs = airs(tmp_path)
    obs_g = grid_nadir_sounders(obs)
    with pytest.raises(TypeError, match="no other gridding option.*n_cross"):
        grid_nadir_sounders(obs, like=obs_g, n_cross=90)
    with pytest.raises(TypeError, match="fill_gaps"):
        grid_nadir_sounders(obs, like=obs_g, fill_gaps="none")
    for name, change in (("latitude", 1e-9), ("longitude", -1e-9)):
        moved = obs.copy(deep=True)
        moved[name] = moved[name] + change
        with pytest.raises(ValueError, match="positions, times and heights"):
            grid_nadir_sounders(moved, like=obs_g)
    moved = obs.copy(deep=True)
    moved["time"] = moved.time + np.timedelta64(1, "us")
    with pytest.raises(ValueError, match="positions, times and heights"):
        grid_nadir_sounders(moved, like=obs_g)
    moved = obs.assign_coords(altitude=obs.altitude + 0.5)
    with pytest.raises(ValueError, match="positions, times and heights"):
        grid_nadir_sounders(moved, like=obs_g)
    with pytest.raises(ValueError, match="needs a Dataset gridded by grid_nadir_"
                                         "sounders; this one is not gridded"):
        grid_nadir_sounders(obs, like=obs)


def test_like_follows_like_keep_outliers_not_the_inputs_options(tmp_path):
    # a sampled model's options are the sampler's: like='s record decides
    obs = airs(tmp_path, keep_outliers=True)
    obs_g = grid_nadir_sounders(obs)
    model = obs.copy(deep=True)
    model.attrs["options"] = json.dumps({"sampler": "synthetic"})
    model_g = grid_nadir_sounders(model, like=obs_g)
    assert json.loads(model_g.attrs["gridding"])["native"]["keep_outliers"] is True
    assert json.loads(grid_nadir_sounders(model).attrs["gridding"])["native"][
        "keep_outliers"] is False  # (without like: the input's options)


@pytest.mark.parametrize("instrument", ["AIRS", "CrIS"])
def test_other_datetime64_variables_by_nearest(tmp_path, instrument):
    # a sampled model's model_time (datetime64[us], NaT where not sampled):
    # by nearest whatever interp_type (the same values as a float copy
    # regridded with interp_type="nearest"), kept as datetime64[us]
    if instrument == "AIRS":
        native = airs(tmp_path)
    else:
        write_cris(tmp_path)
        native = load_nadir_sounders(None, "CrIS", product="2d", channels=["4mu"],
                                     granules=[("2019-01-01", 1)], file_path=tmp_path)
    shape = native.latitude.shape
    model_time = (np.datetime64("2007-01-01T00:00", "us") + np.arange(
        np.prod(shape)).reshape(shape) * np.timedelta64(1000001, "us"))
    model_time[10:20] = np.datetime64("NaT", "us")
    dims = ("along_track", "cross_track")
    native["model_time"] = (dims, model_time)
    native["model_us"] = (dims, times_to_numbers(model_time))
    linear = grid_nadir_sounders(native)
    nearest = grid_nadir_sounders(native, interp_type="nearest")
    assert linear.model_time.dtype == np.dtype("datetime64[us]")
    want = numbers_to_times(nearest.model_us.values)
    np.testing.assert_array_equal(linear.model_time.values, want)
    np.testing.assert_array_equal(nearest.model_time.values, want)
    got = linear.model_time.values
    assert np.isnat(got).any() and (~np.isnat(got)).any()
    assert np.all(np.isin(got[~np.isnat(got)], model_time))
    validate(linear, "swath")


def test_refusals(tmp_path):
    obs = airs(tmp_path)
    gridded = grid_nadir_sounders(obs)
    with pytest.raises(ValueError, match="already gridded"):
        grid_nadir_sounders(gridded)
    old = obs.copy()
    old.attrs["grid"] = "regular"  # (gridded by a version before the split)
    with pytest.raises(ValueError, match="older version"):
        grid_nadir_sounders(old)
    with pytest.raises(ValueError, match="grids 'profile' Datasets"):
        grid_limb_sounders(obs)
    other = obs.copy()
    other.attrs["instrument"] = "IASI-NG"
    with pytest.raises(ValueError, match="instrument"):
        grid_nadir_sounders(other)
    for bad in (dict(interp_type="cubic"), dict(n_cross=1), dict(dx_along=0),
                dict(extrapolate="yes")):
        with pytest.raises((TypeError, ValueError)):
            grid_nadir_sounders(obs, **bad)


def test_height_range_clips_the_grid_and_warns_where_the_loader_cut(tmp_path):
    obs = airs(tmp_path)
    ds = grid_nadir_sounders(obs, height_range=(10, 40))
    np.testing.assert_array_equal(ds.altitude.values, np.arange(12.0, 40.0, 3.0))
    assert json.loads(ds.attrs["gridding"])["settings"]["height_scale"] == list(
        np.arange(12.0, 40.0, 3.0))
    cut = airs(tmp_path, height_range=(10, 40))
    with pytest.warns(UserWarning, match=r"outside the loader's height_range \(10, 40"):
        grid_nadir_sounders(cut, height_scale=np.arange(4.0, 50.0, 2.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        grid_nadir_sounders(cut, height_scale=np.arange(10.0, 40.5, 2.0))


def test_dx_and_dy_against_a_hand_computation(tmp_path):
    ds = grid_nadir_sounders(airs(tmp_path, granules=(53, 55)), dx=True, dy=True,
                             n_cross=30, n_along=20)
    lat, lon = np.deg2rad(ds.latitude.values), np.deg2rad(ds.longitude.values)

    def great_circle(la1, lo1, la2, lo2):  # (spherical law of cosines, km)
        cos_c = (np.sin(la1) * np.sin(la2)
                 + np.cos(la1) * np.cos(la2) * np.cos(lo2 - lo1))
        return EARTH_RADIUS_KM * np.arccos(np.clip(cos_c, -1, 1))

    dx = np.full(lat.shape, np.nan)
    dx[1:] = great_circle(lat[:-1], lon[:-1], lat[1:], lon[1:])
    first = np.r_[True, np.diff(ds.segment.values) != 0]  # (two segments)
    assert first.sum() == 2
    dx[first] = np.nan
    dy = np.full(lat.shape, np.nan)
    dy[:, 1:] = great_circle(lat[:, :-1], lon[:, :-1], lat[:, 1:], lon[:, 1:])
    # (1e-6 km: the law of cosines loses digits for points ~20 km apart)
    np.testing.assert_allclose(ds.dx.values, dx, rtol=0, atol=1e-6)
    np.testing.assert_allclose(ds.dy.values, dy, rtol=0, atol=1e-6)
    assert np.isnan(ds.dx.values[first]).all() and np.isnan(ds.dy.values[:, 0]).all()
    assert ds.dx.attrs["units"] == "km" and ds.dy.dims == ("along_track", "cross_track")
    assert 20 < np.nanmedian(ds.dx.values) < 200  # (135 granule rows -> 20)
    validate(ds, "swath")


def test_no_placeable_scan_gives_an_empty_grid(tmp_path):
    write_granule(tmp_path, 54, seconds(54), cross_scale=0.01)  # (1 % of the width)
    native = load_nadir_sounders(None, "AIRS", granules=[(D, 54)], file_path=tmp_path)
    with pytest.warns(UserWarning, match="scan widths.*empty"):
        ds = grid_nadir_sounders(native)
    assert ds.sizes["along_track"] == 0 and ds.sizes["cross_track"] == 90
    validate(ds, "swath")


def test_two_d_takes_no_vertical_options(tmp_path):
    write_2d(tmp_path, 121)
    ds = load_nadir_sounders(None, "AIRS", product="2d", file_path=tmp_path,
                             granules=[(DAY_2D, 121)])
    with pytest.raises(TypeError, match="3-D products only"):
        grid_nadir_sounders(ds, height_range=(0, 50))
    gridded = grid_nadir_sounders(ds)
    assert json.loads(gridded.attrs["gridding"])["settings"]["height_scale"] is None
    assert np.isnan(gridded.attrs["grid_spacing_km"][2])


# ---------------------------------------------------------- filling, exact


def test_linear_interior_and_ends():
    v, f, (n, left, bad) = fill([NAN, 1, NAN, NAN, 4, NAN], "linear")
    np.testing.assert_allclose(v, [1, 1, 2, 3, 4, 4], **LINEAR)  # (ends: nearest)
    assert n == 4 and left == 0 and bad == 0
    np.testing.assert_array_equal(f, [FILLED, 0, FILLED, FILLED, 0, FILLED])


def test_nearest_with_ties_to_the_later_scan():
    v, _, _ = fill([1, NAN, NAN, NAN, 5], "nearest")
    np.testing.assert_array_equal(v, [1, 1, 5, 5, 5])  # (scan 2: a tie)
    v, _, _ = fill([1, NAN, 3], "nearest")
    np.testing.assert_array_equal(v, [1, 3, 3])
    v, _, _ = fill([NAN, NAN, 2, NAN], "nearest")
    np.testing.assert_array_equal(v, [2, 2, 2, 2])


def test_run_limit_leaves_long_runs_whole():
    five = [0] + [NAN] * 5 + [6]
    six = [0] + [NAN] * 6 + [7]
    v, _, (n, left, _) = fill(five, "linear", max_scans=5)
    np.testing.assert_allclose(v, np.arange(7.0), **LINEAR)
    assert (n, left) == (5, 0)
    v, f, (n, left, _) = fill(six, "linear", max_scans=5)
    assert np.isnan(v[1:7]).all() and not f.any() and (n, left) == (0, 6)
    v, _, (n, left, _) = fill(six, "linear", max_scans=None)
    np.testing.assert_allclose(v, np.arange(8.0), **LINEAR)
    # (at the ends too: a leading run of 3 with a limit of 2 stays)
    v, _, (n, left, _) = fill([NAN, NAN, NAN, 4, NAN], "linear", max_scans=2)
    assert np.isnan(v[:3]).all() and v[4] == 4 and (n, left) == (1, 3)


def test_never_across_a_segment_break_and_not_in_unplaceable_segments():
    v, _, _ = fill([1, NAN, NAN, NAN, 5, 6], "linear", segment=[1, 1, 1, 2, 2, 2])
    np.testing.assert_array_equal(v, [1, 1, 1, 5, 5, 6])  # (not 1 -> 5)
    v, _, (n, _, _) = fill([1, NAN, 3, 4, NAN, 6], "linear", segment=[1, 1, 1, 2, 2, 2],
                           placeable=[False] * 3 + [True] * 3)
    assert np.isnan(v[1]) and v[4] == 5 and n == 1
    v, _, (n, left, _) = fill([NAN, NAN], "linear")  # (nothing to fill from)
    assert np.isnan(v).all() and n == 0 and left == 2  # (counted as left)
    _, _, (n, left, _) = fill([NAN, NAN, NAN], "nearest", max_scans=None)
    assert (n, left) == (0, 3)


def test_bad_geolocation_never_filled_nor_counted():
    geo = states.state("bad_geolocation").bit
    v, f, (n, left, bad) = fill([1, NAN, 3, NAN, 5], "linear", flags=[0, geo, 0, 0, 0])
    assert np.isnan(v[1]) and f[1] == geo  # (its state stays)
    np.testing.assert_allclose(v[3], 4, **LINEAR)
    assert (n, left, bad) == (1, 0, 0)
    # (a run including it: the run's length still counts it, as a gap)
    v, f, (n, left, _) = fill([1, NAN, NAN, 4], "linear", max_scans=1,
                              flags=[0, geo, 0, 0])
    assert np.isnan(v[1:3]).all() and f[1] == geo and (n, left) == (0, 1)


def test_flags_lose_every_no_value_state_and_causes_are_counted():
    missing = states.state("missing").bit
    outlier = states.state("statistical_outlier").bit
    physical = states.state("outside_physical_range").bit
    v, f, (n, left, bad) = fill([1, NAN, NAN, NAN, 5], "linear",
                                flags=[0, missing, outlier, physical, 0])
    np.testing.assert_array_equal(f, [0, FILLED, FILLED, FILLED, 0])
    assert (n, left, bad) == (3, 0, 2)
    assert not states.no_value_mask(f).any()  # (masking by state keeps them)


def test_each_position_and_level_separately():
    v = np.full((2, 4, 2), 10.0)
    v[0, 1, 0], v[1, 2, 1] = NAN, NAN
    v[0, :, 1] = [1, NAN, NAN, 4]
    f = states.new_flags(v.shape)
    _fill_along_track(v, f, np.ones(4), np.ones(4, bool), "linear", 5)
    np.testing.assert_allclose(v[0, :, 1], [1, 2, 3, 4], **LINEAR)
    assert v[0, 1, 0] == 10 and v[1, 2, 1] == 10
    assert np.count_nonzero(f) == 4


# ------------------------------------------------------ filling, in the gridder


def iasi_with_gaps(root, n_rows=270):
    temp = np.broadcast_to(220 + Z, (n_rows, 60, Z.size)).astype(np.float32).copy()
    temp[:, 5, 3] += 0.25 * np.arange(n_rows, dtype=np.float32)  # (linear along track)
    temp[100:103, 5, 3] = np.nan                       # 3 scans: filled
    temp[150:160, 6, 4] = np.nan                       # 10 scans: left
    write_orbit(root, DAY_SECONDS, n_rows, temp)
    return temp


def test_iasi_default_fills_linearly_and_records_it(tmp_path):
    iasi_with_gaps(tmp_path)
    native = iasi(tmp_path)
    assert np.isnan(native.temperature.values[100:103, 5, 3]).all()  # (not filled)
    # (height_scale: the native levels, so each level's values are its own)
    # (the synthetic IASI swath is narrower than the real one: its own width)
    ds = grid_nadir_sounders(native, height_scale=Z, cross_width_km="data")
    validate(ds, "swath")
    t, flag = ds.temperature.values, ds.temperature_flag.values
    assert np.isfinite(t[..., 3]).all() and np.isnan(t[..., 4]).any()
    assert states.has_state(flag[..., 3], "filled").any()
    assert not states.has_state(flag[..., 4], "filled").any()
    assert ds.attrs["gap_fill"] == "linear(max_scans=5)"
    assert ("3 of 437400 values (0.00 %; 0 removed as bad, e.g. screened or out of "
            "range, 3 missing), state 'filled'; 10 NaN values in longer runs or at "
            "a position and level with no value in their segment left as they were"
            in ds.temperature.attrs["comment"])
    assert "runs of at most 5 along-track rows" in ds.temperature.attrs["comment"]
    none = grid_nadir_sounders(native, height_scale=Z, fill_gaps="none",
                               cross_width_km="data")
    assert np.isnan(none.temperature.values[..., 3]).any()
    assert none.attrs["gap_fill"] == "none"
    assert "filled" not in none.temperature.attrs.get("comment", "")
    nearest = grid_nadir_sounders(native, height_scale=Z, fill_gaps="nearest",
                                  fill_max_scans=np.inf, cross_width_km="data")
    assert np.isfinite(nearest.temperature.values).all()
    assert nearest.attrs["gap_fill"] == "nearest(max_scans=None)"


def test_detrend_keeps_filled_on_perturbation_and_background(tmp_path):
    iasi_with_gaps(tmp_path)
    ds = grid_nadir_sounders(iasi(tmp_path), height_scale=Z)
    out = detrend(ds)  # (cross-track polynomial)
    only_filled = ds.temperature_flag.values == FILLED
    assert only_filled.any()
    want = FILLED | states.state("derived").bit
    for name in ("temperature_perturbation", "temperature_background"):
        assert np.isfinite(out[name].values[only_filled]).all()
        np.testing.assert_array_equal(out[f"{name}_flag"].values[only_filled], want)


def test_warns_above_five_percent(tmp_path):
    temp = np.broadcast_to(220 + Z, (90, 60, Z.size)).astype(np.float32).copy()
    temp[1::3] = np.nan  # (a third of the scans)
    write_orbit(tmp_path, DAY_SECONDS, 90, temp)
    native = iasi(tmp_path, granules=[("2007-11-07", 1)])
    with pytest.warns(UserWarning, match="filled along track"):
        ds = grid_nadir_sounders(native, cross_width_km="data")  # (narrow synthetic)
    assert np.isfinite(ds.temperature.values).all()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        grid_nadir_sounders(native, fill_gaps="none")


def test_airs_default_does_not_fill_and_options_checked(tmp_path):
    temp = np.broadcast_to(220 + 0.5 * np.r_[0:61:3, 65:91:5],
                           (135, 90, 27)).astype(np.float32).copy()
    temp[60, 45, 8] = -999.0
    write_granule(tmp_path, 53, seconds(53), temp)
    native = load_nadir_sounders(None, "AIRS", granules=[(D, 53)], file_path=tmp_path,
                                 height_range=(0, np.inf))
    levels = native.altitude.values
    ds = grid_nadir_sounders(native, height_scale=levels)
    assert np.isnan(ds.temperature.values[..., 8]).any()
    assert ds.attrs["gap_fill"] == "none"
    ds = grid_nadir_sounders(native, height_scale=levels, fill_gaps="LINEAR")
    # (every level-8 value is 232 K, so the filled one and the grid's too; 1e-4 K:
    # float32 values interpolated in float64)
    np.testing.assert_allclose(ds.temperature.values[..., 8], 220 + 0.5 * 24,
                               rtol=0, atol=1e-4)
    for bad in (dict(fill_gaps="spline"), dict(fill_gaps=1), dict(fill_max_scans=0),
                dict(fill_max_scans=2.5), dict(fill_max_scans=True),
                dict(fill_max_scans="5")):
        with pytest.raises(ValueError):
            grid_nadir_sounders(native, **bad)


@pytest.mark.parametrize("bad_time", ["stray", "nan", "fill"])
def test_pixel_without_valid_time_is_not_filled(tmp_path, bad_time):
    path = write_orbit(tmp_path, DAY_SECONDS, 90)
    with netCDF4.Dataset(path, "a") as f:  # (one pixel's time: > 600 s off, NaN, -9999)
        t = f["l1_time"][:]
        t[50, 7] = {"stray": t[50, 7] + 5000.0, "nan": np.nan,
                    "fill": -9999.0}[bad_time]
        f["l1_time"][:] = t
    native = iasi(tmp_path, granules=[("2007-11-07", 1)])
    validate(native, "swath")
    assert np.isnan(native.temperature.values[50, 7]).all()
    assert states.has_state(native.temperature_flag.values[50, 7],
                            "bad_geolocation").all()
    grid = grid_nadir_sounders(native)
    validate(grid, "swath")
    assert not states.has_state(grid.temperature_flag.values, "filled").any()
    assert "0 of" in grid.temperature.attrs["comment"]  # (not counted)
    assert "left as they were" not in grid.temperature.attrs["comment"]


def test_producer_variables_not_filled(tmp_path):
    write_2d(tmp_path, 121, bt_value=500.0)  # (outside the physical range)
    native = load_nadir_sounders(None, "AIRS", product="2d", file_path=tmp_path,
                                 granules=[(DAY_2D, 121)])
    assert np.isnan(native.brightness_temperature.values[60, 45, 0])
    for name in ("brightness_temperature_perturbation",
                 "brightness_temperature_variance"):
        assert np.isnan(native[name].values[60, 45, 0])  # (the file's value removed)
    grid = grid_nadir_sounders(native, fill_gaps="linear")
    validate(grid, "swath")
    filled = states.has_state(grid.brightness_temperature_flag.values, "filled")
    assert filled.any()
    assert np.isfinite(grid.brightness_temperature.values[filled]).all()
    for name in ("brightness_temperature_perturbation",
                 "brightness_temperature_variance"):
        assert np.isnan(grid[name].values[filled]).all()
        assert not states.has_state(grid[f"{name}_flag"].values, "filled").any()


def test_no_nan_value_carries_filled_after_regridding(tmp_path):
    temp = np.broadcast_to(220 + Z, (270, 60, Z.size)).astype(np.float32).copy()
    temp[100:103, 30, 3] = np.nan  # (short run: filled)
    temp[95:110, 31, 3] = np.nan   # (long run beside it: left)
    write_orbit(tmp_path, DAY_SECONDS, 270, temp)
    ds = grid_nadir_sounders(iasi(tmp_path))
    validate(ds, "swath")
    t, flag = ds.temperature.values, ds.temperature_flag.values
    filled = states.has_state(flag, "filled")
    assert filled.any() and not (filled & np.isnan(t)).any()
    assert states.no_value_mask(flag)[np.isnan(t)].all()  # (still a no-value state)


# ----------------------------------------- the public path, coordinates


def test_public_path_is_the_private_composition(tmp_path):
    # load_nadir_sounders then grid_nadir_sounders against the private layers
    # _load_nadir_arrays then _grid_arrays, on IASI with the default gap fill
    # and bad points: a value outside the physical range (removed, then
    # filled), a fill value (missing), a pixel without a valid time
    # (bad_geolocation, never filled). Exact.
    temp = iasi_with_gaps(tmp_path)
    temp[40, 10, 2] = 50.0
    temp[60, 20, 5] = -999.0
    path = write_orbit(tmp_path, DAY_SECONDS, 270, temp)
    with netCDF4.Dataset(path, "a") as f:
        t = f["l1_time"][:]
        t[80, 30] = np.nan
        f["l1_time"][:] = t
    load = {"granules": IASI_GRANULES, "file_path": tmp_path, "screen": "none",
            "height_range": (0, np.inf)}
    public = grid_nadir_sounders(load_nadir_sounders(None, "IASI", **load))
    data, _ = _load_nadir_arrays(None, "IASI", **{**LOADER_DEFAULTS, **load})
    got, note = _grid_arrays(data, _resolve({}, "IASI", data["Alt"]), "IASI")
    flag = public.temperature_flag.values
    for state in ("filled", "bad_geolocation"):
        assert states.has_state(flag, state).any(), state
    assert "1 removed as bad" in note  # (the 50 K point: removed, then filled)
    np.testing.assert_array_equal(flag, np.swapaxes(got["Flags"]["Temp"], 0, 1))
    np.testing.assert_array_equal(public.temperature.values,
                                  np.swapaxes(got["Temp"], 0, 1).astype(np.float32))
    for name, key in (("latitude", "Lat"), ("longitude", "Lon")):
        np.testing.assert_array_equal(public[name].values, np.swapaxes(got[key], 0, 1))
    np.testing.assert_array_equal(
        public.time.values, datenum_to_datetime(np.swapaxes(got["Time"], 0, 1), "us"))
    np.testing.assert_array_equal(public.distance_along.values, got["DistAlong"])
    np.testing.assert_array_equal(public.distance_cross.values, got["DistCross"])
    np.testing.assert_array_equal(public.altitude.values, got["Alt"])
    assert note and note in public.temperature.attrs["comment"]


def test_coordinates_are_gridded_as_variables(tmp_path):
    native = airs(tmp_path)
    native["extra"] = (("along_track", "cross_track"),
                       np.ones(native.latitude.shape), {"source_variable": "extra"})
    want = grid_nadir_sounders(native)
    got = grid_nadir_sounders(native.set_coords(["latitude", "longitude", "time",
                                                 "extra"]))
    for name in ("temperature", "latitude", "longitude", "time", "extra"):
        np.testing.assert_array_equal(got[name].values, want[name].values)
    assert "extra" in got.coords


# ------------------------------------------------------------- centred axis


def test_centred_axis_symmetric_with_a_point_on_the_middle():
    for low, high, step in ((-1000.0, 1000.0, 30.0), (-1000.0, 1100.0, 30.0),
                            (-892.6, 893.1, 10.0), (-90.0, 90.0, 30.0)):
        axis = swath.regular_axis(np.array([high, 0.0, low]), spacing=step,
                                  centred=True)
        middle = (low + high) / 2
        # (+ 1e-12: a half-range of a whole number of steps that rounds just
        # below it still counts k, as in _centred_colon, whose allowance is
        # smaller; no case here lies within 1e-12 of a whole number otherwise)
        k = int(np.floor((high - low) / 2 / step + 1e-12))
        assert axis.size == 2 * k + 1
        assert axis[k] == middle  # (exact: middle + step * 0)
        # (1e-9 km: middle + step * j rounds at about 1e-13 km)
        np.testing.assert_allclose(axis - middle, step * np.arange(-k, k + 1),
                                   rtol=0, atol=1e-9)
        assert axis[0] >= low and axis[-1] <= high
    # a range of exactly 2k steps keeps its ends
    np.testing.assert_array_equal(
        swath.regular_axis([-90.0, 90.0], spacing=30.0, centred=True),
        [-90, -60, -30, 0, 30, 60, 90])


def test_n_point_and_edge_anchored_axes_unchanged():
    values = np.array([-892.6, 3.0, 893.1])
    np.testing.assert_array_equal(swath.regular_axis(values, 90, centred=True),
                                  swath.regular_axis(values, 90))
    np.testing.assert_array_equal(swath.regular_axis(values, 90),
                                  swath._matlab_linspace(-892.6, 893.1, 90))
    np.testing.assert_array_equal(swath.regular_axis(values, spacing=10.0),
                                  swath._matlab_colon(-892.6, 10.0, 893.1))


def test_dx_cross_axis_centred_first_scan_kept(tmp_path):
    native = airs(tmp_path)
    ds = grid_nadir_sounders(native, dx_cross=50)
    dc = ds.distance_cross.values
    # (1e-9 km: steps and sums of values near 1000 km round at about 1e-13 km)
    np.testing.assert_allclose(np.diff(dc), 50, rtol=0, atol=1e-9)
    assert dc.size % 2 == 1
    np.testing.assert_allclose(dc + dc[::-1], dc[0] + dc[-1], rtol=0, atol=1e-9)
    # the private MATLAB setting: min:step:max from the first scan's edge pixel
    options = {**LOADER_DEFAULTS, "granules": [(D, 53)], "file_path": tmp_path}
    data, _ = _load_nadir_arrays(None, "AIRS", **options)
    settings = {**_resolve({"dx_cross": 50}, "AIRS", data["Alt"]),
                "_cross_axis": "first_scan"}
    data, _ = _grid_arrays(data, settings, "AIRS")
    first = swath.swath_distances(native.latitude.values[:2].T,
                                  native.longitude.values[:2].T)["cross"]
    # (exact: the gridder runs the same arithmetic, swath_distances and then
    # _matlab_colon, on the same first scan's positions)
    np.testing.assert_array_equal(data["DistCross"],
                                  swath._matlab_colon(first.min(), 50.0, first.max()))
    # the default n_cross axis: edge to edge, as before
    assert grid_nadir_sounders(native).distance_cross.size == 90


def _wavy(root, granule, cross_scale):
    """An AIRS granule whose temperature varies in distance (300 km across,
    250 km along: not in pixel number, which a wider scan stretches)."""
    off = (cross_scale * np.sign(np.arange(90) - 44.5) * 13.5
           * np.abs(np.arange(90) - 44.5) ** 1.1)  # (write_granule's offsets)
    along = 18.0 * (np.arange(135) + 135 * (granule - 1))
    z = np.r_[0:61:3, 65:91:5]
    temp = (220 + 0.5 * z + 3 * np.sin(2 * np.pi * off[None, :, None] / 300)
            * np.cos(2 * np.pi * along[:, None, None] / 250) * z / 30)
    write_granule(root, granule, seconds(granule), temp.astype(np.float32),
                  cross_scale=cross_scale)


def test_a_scan_grids_the_same_alone_or_with_other_granules(tmp_path):
    # the fixed cross-track axis (cross_width_km) and each scan's own
    # distances: a granule's gridded values and positions do not depend on
    # the granules loaded with it, of other swath widths (here 2 and 5 %
    # wider; real AIRS swaths vary by about 3 % with latitude). Before
    # (median axis), granule 53 changed by up to 2.7 K when loaded with 55
    # and 57; exact
    names = ("temperature", "temperature_flag", "latitude", "longitude", "time",
             "distance_cross", "distance_along")
    scales = {53: 1.0, 55: 1.02, 57: 1.05, 54: 1.02}
    for g, scale in scales.items():
        _wavy(tmp_path, g, scale)

    def grid(granules, **options):
        native = load_nadir_sounders(None, "AIRS", granules=[(D, g) for g in granules],
                                     file_path=tmp_path, height_range=(0, np.inf))
        return grid_nadir_sounders(native, **options)

    # separate segments (granules 54 and 56 missing): every scan identical
    together = grid([53, 55, 57])
    seg, gran = together.segment.values, together.granule.values
    assert all(set(seg[gran == a]).isdisjoint(seg[gran == b])
               for a, b in ((53, 55), (55, 57)))
    for g in (53, 55, 57):
        alone = grid([g])
        part = together.isel(along_track=together.granule.values == g)
        assert not states.has_state(alone.temperature_flag.values,
                                    "no_observation").any()
        for name in names:
            np.testing.assert_array_equal(part[name].values, alone[name].values,
                                          err_msg=f"granule {g}: {name}")
    # one segment (53, 54, 55): the along-track grid runs over the whole
    # segment, so only the first granule's rows can be compared (dx_along: the
    # same points); identical up to the join, where the last rows also use
    # granule 54's first scan
    together = grid([53, 54, 55], dx_along=18.0)
    assert np.unique(together.segment.values).size == 1
    alone = grid([53], dx_along=18.0)
    n = alone.sizes["along_track"] - 1
    for name in names:
        np.testing.assert_array_equal(together[name].values[:n], alone[name].values[:n],
                                      err_msg=name)


def test_a_scan_grids_the_same_however_a_segment_is_cut_into_granules(tmp_path):
    # along track: AIRS with a fixed cross_width_km keeps one row per native
    # scan (n_along "native"), not interpolated, so consecutive granules (one
    # segment) grid the same whole, one at a time or two and one; every row
    # exact. Before, the rows were spread evenly over the whole segment and
    # moved with the cut (up to 9 km on real AIRS days)
    names = ("temperature", "temperature_flag", "latitude", "longitude", "time")
    for g, scale in {53: 1.0, 54: 1.02, 55: 1.05}.items():
        _wavy(tmp_path, g, scale)

    def grid(granules, **options):
        native = load_nadir_sounders(None, "AIRS", granules=[(D, g) for g in granules],
                                     file_path=tmp_path, height_range=(0, np.inf))
        return native, grid_nadir_sounders(native, **options)

    native, whole = grid([53, 54, 55])
    # (granule 55 of this fixture starts with a misplaced scan and crosses the pole,
    # where the step jumps from 18.7 to 23.6 km: 3 scans are left on their own there,
    # and a single row is not gridded, whatever is loaded with it)
    split = _split_irregular_scans(native.latitude.values.T, native.longitude.values.T,
                                   np.ones(3 * 135), np.ones(3 * 135, dtype=bool))
    _, piece, rows_in_piece = np.unique(split, return_inverse=True, return_counts=True)
    alone = np.flatnonzero(rows_in_piece[piece] == 1)
    assert alone[0] == 270 and alone.size == 3
    native = native.isel(along_track=np.setdiff1d(np.arange(3 * 135), alone))
    assert whole.sizes["along_track"] == 3 * 135 - 3
    assert json.loads(whole.attrs["gridding"])["settings"]["n_along"] == "native"
    # (this fixture's granules do not join smoothly, and its track crosses the
    # pole, where its steps alternate: native rows split there, at irregular
    # steps, into segments that are each evenly spaced)
    seg = whole.segment.values
    starts = np.r_[0, np.flatnonzero(np.diff(seg)) + 1]
    assert {135, 270} <= set(starts.tolist())
    # distance_along: the native scans' own from each segment start; the
    # spacing the median over segments of their mean (constant to the transform)
    for a, b in zip(starts, np.r_[starts[1:], seg.size]):
        along = swath.swath_distances(native.latitude.values[a:b].T,
                                      native.longitude.values[a:b].T)["along"]
        np.testing.assert_array_equal(whole.distance_along.values[a:b], along)
    np.testing.assert_array_equal(whole.granule.values, native.granule.values)
    for cut in ([[53], [54], [55]], [[53, 54], [55]], [[53], [54, 55]]):
        parts = [grid(granules)[1] for granules in cut]
        for name in names:
            np.testing.assert_array_equal(
                np.concatenate([p[name].values for p in parts]), whole[name].values,
                err_msg=f"{cut}: {name}")
        for p in parts:
            assert p.distance_cross.identical(whole.distance_cross)
    # n_along or dx_along given: evenly spaced over the segment, as before
    _, even = grid([53, 54, 55], n_along=100)
    assert even.sizes["along_track"] == 300
    steps = np.diff(even.distance_along.values)
    np.testing.assert_allclose(steps, steps[0], rtol=1e-9)
    # like= reuses "native"
    assert grid([53, 54, 55], like=whole)[1].identical(whole)
    # "data" (and so CrIS) as before: 135 rows per granule, evenly spaced
    _, data = grid([53, 54, 55], cross_width_km="data")
    assert json.loads(data.attrs["gridding"])["settings"]["n_along"] == 135
    steps = np.diff(data.distance_along.values)
    np.testing.assert_allclose(steps, steps[0], rtol=1e-9)
    assert _resolve({}, "CrIS", None)["n_along"] == 135
    # IASI (two rows per scan, likely unevenly spaced): evenly spaced unless
    # asked
    assert _resolve({}, "IASI", None)["n_along"] == 135
    assert _resolve({"n_along": "native"}, "IASI", None)["n_along"] == "native"
    with pytest.raises(ValueError, match="native"):
        _resolve({"n_along": "native", "cross_width_km": "data"}, "AIRS", None)


def test_cross_axis_from_any_two_of_width_n_and_dx(tmp_path):
    def axis(**options):
        settings = _resolve(options, "AIRS", None)
        cross = settings["cross_width_km"], settings["n_cross"], settings["dx_cross"]
        return cross, _fixed_cross_axis(settings)

    # width and n: edge to edge
    (width, n, dx), ax = axis(cross_width_km=1700.0, n_cross=35)
    assert (width, n, dx) == (1700.0, 35, 50.0)
    np.testing.assert_allclose(ax, swath._matlab_linspace(-850.0, 850.0, 35) + 5.6,
                               rtol=0, atol=1e-9)  # (AIRS centre +5.6 km)
    # width and dx: centred, whole steps (1750 km: 2 x 17 steps of 50 km)
    assert axis(cross_width_km=1750.0, dx_cross=50.0)[0] == (1700.0, 35, 50.0)
    # n and dx: their width; all three, if they agree
    assert axis(n_cross=35, dx_cross=50.0)[0] == (1700.0, 35, 50.0)
    assert axis(cross_width_km=1700, n_cross=35, dx_cross=50.0)[0] == (1700.0, 35, 50.0)
    with pytest.raises(ValueError, match="disagree"):
        axis(cross_width_km=1750.0, n_cross=35, dx_cross=50.0)
    # one of n, dx: with the instrument's width (AIRS 1755 km); neither: 90 points
    assert axis(n_cross=45)[0] == (1755.0, 45, 1755.0 / 44)
    assert axis(dx_cross=100.0)[0] == (1600.0, 17, 100.0)
    (width, n, dx), ax = axis()
    assert (width, n) == (1755.0, 90)
    assert ax[0] == pytest.approx(-877.5 + 5.6) and ax[-1] == pytest.approx(877.5 + 5.6)
    # centre: the axis moved (positive towards the scan's last pixel)
    shifted = axis(cross_centre_km=5.0, dx_cross=50.0)[1]
    np.testing.assert_allclose(shifted, axis(cross_centre_km=0.0, dx_cross=50.0)[1]
                               + 5.0, rtol=0, atol=1e-9)
    assert shifted[17] == pytest.approx(5.0, abs=1e-9)
    # "data": as before (dx_cross wins over n_cross); IASI and CrIS by default
    assert axis(cross_width_km="data", n_cross=35, dx_cross=50.0)[0] == (
        "data", None, 50.0)
    assert _resolve({}, "IASI", None)["cross_width_km"] == 2085.0
    assert _resolve({}, "CrIS", None)["cross_width_km"] == "data"
    for bad in ({"cross_width_km": "wide"}, {"cross_width_km": -5.0},
                {"cross_width_km": "data", "cross_centre_km": 3.0},
                {"cross_centre_km": np.nan}, {"dx_cross": 1000.0}):
        with pytest.raises(ValueError):
            axis(**bad)
    # in the gridder: the axis and the record
    ds = grid_nadir_sounders(airs(tmp_path), cross_width_km=1700.0, dx_cross=50.0,
                             cross_centre_km=5.0)
    np.testing.assert_allclose(ds.distance_cross.values,
                               np.arange(-850.0, 851.0, 50.0) + 5.0, rtol=0, atol=1e-9)
    settings = json.loads(ds.attrs["gridding"])["settings"]
    assert [settings[k] for k in ("cross_width_km", "cross_centre_km", "n_cross",
                                  "dx_cross")] == [1700.0, 5.0, 35, 50.0]


def test_cross_width_data_is_the_median_axis_as_before(tmp_path):
    # "data": the axis over the median scan loaded (the axis before
    # cross_width_km), n_cross edge to edge, dx_cross centred; exact (the same
    # arithmetic; the whole result was compared with the previous version,
    # 84a2b7e, and is identical)
    for g, scale in ((53, 1.0), (55, 1.03)):
        write_granule(tmp_path, g, seconds(g), cross_scale=scale)
    native = load_nadir_sounders(None, "AIRS", granules=[(D, 53), (D, 55)],
                                 file_path=tmp_path)
    cross = np.nanmedian(_scan_cross_distances(native.latitude.values.T,
                                               native.longitude.values.T), axis=1)
    for options, want in (({}, swath.regular_axis(cross, 90)),
                          ({"dx_cross": 50.0},
                           swath.regular_axis(cross, spacing=50.0, centred=True))):
        ds = grid_nadir_sounders(native, cross_width_km="data", **options)
        np.testing.assert_array_equal(ds.distance_cross.values, want)
        settings = json.loads(ds.attrs["gridding"])["settings"]
        assert settings["cross_width_km"] == "data"
        assert settings["cross_centre_km"] is None


def test_like_reuses_a_fixed_cross_axis_and_data(tmp_path):
    obs = airs(tmp_path, granules=(53, 54))
    model = obs.copy(deep=True)
    model["temperature"] = model.temperature + np.float32(5)
    for options in ({"cross_width_km": 1700.0, "cross_centre_km": 4.0, "n_cross": 60},
                    {"cross_width_km": "data", "dx_cross": 40.0}):
        obs_g = grid_nadir_sounders(obs, **options)
        model_g = grid_nadir_sounders(model, like=obs_g)
        assert model_g.attrs["gridding"] == obs_g.attrs["gridding"]
        for name in ("distance_cross", "distance_along", "latitude", "longitude",
                     "time"):
            np.testing.assert_array_equal(model_g[name].values, obs_g[name].values)
        # (as test_like_reuses_the_cross_axis_and_spacings_exactly: 1e-4 K)
        np.testing.assert_allclose(model_g.temperature.values,
                                   obs_g.temperature.values + 5, rtol=0, atol=1e-4)


# ------------------------------------- main variable, other level variables


def test_other_level_variables_interpolated_like_the_main_variable(tmp_path):
    # a float copy of temperature on the native levels (e.g. a sampled model's
    # temperature_simple) is regridded and interpolated to the height scale
    # exactly as temperature is (same weights, same function; float64, as
    # every other per-pixel variable the gridder regrids); exact
    native = airs(tmp_path)
    dims = ("along_track", "cross_track", "level")
    native["t_copy"] = (dims, native.temperature.values.copy())
    for options in ({}, {"height_scale": np.arange(4.0, 50.0, 2.0)}):
        ds = grid_nadir_sounders(native, **options)
        assert ds.t_copy.dims == dims
        assert ds.sizes["level"] != native.sizes["level"]
        np.testing.assert_array_equal(ds.t_copy.values.astype(np.float32),
                                      ds.temperature.values)
        validate(ds, "swath")


def test_two_d_main_variable_can_be_temperature(tmp_path):
    # a 2-D swath whose main variable is temperature per channel (a model
    # sampled as the instrument): gridded and detrended under that name, with
    # the values of the same swath named brightness_temperature; exact
    write_2d(tmp_path, 121)
    obs = load_nadir_sounders(None, "AIRS", product="2d", file_path=tmp_path,
                              granules=[(DAY_2D, 121)])
    renamed = obs.rename({"brightness_temperature": "temperature",
                          "brightness_temperature_flag": "temperature_flag"})
    renamed["temperature"].attrs["ancillary_variables"] = "temperature_flag"
    listed = states.parse_availability(renamed.attrs["availability"])
    listed["temperature_uncertainty"] = listed.pop("brightness_temperature_uncertainty")
    del listed["temperature"]
    renamed.attrs["availability"] = states.format_availability(listed)
    validate(renamed, "swath")
    a, b = grid_nadir_sounders(obs), grid_nadir_sounders(renamed)
    assert "temperature" in b and "brightness_temperature" not in b
    np.testing.assert_array_equal(b.temperature.values, a.brightness_temperature.values)
    np.testing.assert_array_equal(b.temperature_flag.values,
                                  a.brightness_temperature_flag.values)
    validate(b, "swath")
    out = detrend(b)
    assert "temperature_perturbation" in out
    np.testing.assert_array_equal(out.temperature_perturbation.values,
                                  detrend(a, overwrite=True)
                                  .brightness_temperature_perturbation.values)
    # a 3-D swath's temperature must still be on levels
    (tmp_path / "3d").mkdir()
    flat = airs(tmp_path / "3d").isel(level=0)
    assert any("'temperature' has dimensions" in p for p in problems(flat, "swath"))


@pytest.mark.slow
def test_native_rows_split_where_a_scan_step_is_irregular(tmp_path):
    # n_along "native": a scan step far from the others (here 25 km among 18 km,
    # as at a misplaced or missing AIRS scan, which the 180 s time rule does not
    # see) starts a new segment, so each segment stays evenly spaced and the
    # granule is analysed, not refused by the 1 % spacing check
    import atmosgw as gw
    _wavy(tmp_path, 53, 1.0)
    native = load_nadir_sounders(None, "AIRS", granules=[(D, 53)], file_path=tmp_path,
                                 height_range=(0, np.inf))
    lat, lon = native.latitude.values.copy(), native.longitude.values.copy()
    k = 70  # (scans from k on moved 7 km on along track)
    assert native.latitude.dims == ("along_track", "cross_track")
    native["latitude"].values[k:] += (7 / 18) * (lat[k] - lat[k - 1])
    native["longitude"].values[k:] += (7 / 18) * (lon[k] - lon[k - 1])
    grid = grid_nadir_sounders(native)
    seg = grid.segment.values
    assert np.unique(seg).size == 2
    assert np.flatnonzero(seg != seg[0])[0] == k
    assert grid.sizes["along_track"] == 135
    gw.analyse_waves(gw.detrend(grid), "swath_3d")  # (not refused)
    # regular scans: one segment, as before
    plain = grid_nadir_sounders(load_nadir_sounders(
        None, "AIRS", granules=[(D, 53)], file_path=tmp_path, height_range=(0, np.inf)))
    assert np.unique(plain.segment.values).size == 1


@pytest.mark.parametrize("missing", [1, 70, 133])
@pytest.mark.slow
def test_native_rows_split_at_a_missing_scan_anywhere(tmp_path, missing):
    # a missing scan leaves a 36 km step among 18 km ones; one next to the end of
    # the granule (scan 1 or 133 of 0-134) used to stay in one segment. The lone
    # scan then left at that end is not gridded (a single row has no along-track axis)
    import atmosgw as gw
    _wavy(tmp_path, 53, 1.0)
    native = load_nadir_sounders(None, "AIRS", granules=[(D, 53)], file_path=tmp_path,
                                 height_range=(0, np.inf))
    kept = np.flatnonzero(np.arange(135) != missing)
    grid = grid_nadir_sounders(native.isel(along_track=kept))
    _, rows_per_segment = np.unique(grid.segment.values, return_counts=True)
    expected = {1: [133], 70: [70, 64], 133: [133]}
    assert rows_per_segment.tolist() == expected[missing]
    gw.analyse_waves(gw.detrend(grid), "swath_3d")  # (not refused)
