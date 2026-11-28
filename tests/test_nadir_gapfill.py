"""Known-answer tests: along-track gap filling (fill_gaps, fill_max_scans), the
centred dx_cross axis, and the IASI file search chain (synthetic data).

Gap filling: linear and nearest fills, a segment's ends, the run limit,
segment breaks, bad_geolocation and the flags, on small arrays with exact
answers; then the loader on synthetic IASI and AIRS files (pixels without a
valid time, the producer's 2-D variables, no "filled" on NaN after
regridding), and the filled state through analysis.detrend. Centred axis:
symmetric, a point on the middle, inside the range, the n-point axis
unchanged. File search: a
temporary folder tree (pytest tmp_path), with the whole-tree walk watched
(run only for a requested day without a file, not a padding day).

Tolerances: exact (states, counts, values passed through), except where
stated: LINEAR (4 float64 spacings, relative) for linear fills, which are
computed as v0 + (v1 - v0) * k / n and so are right only to rounding; 1e-9 km
for axes built by floating-point steps (their rounding is about 1e-13 km).
"""

import inspect
import warnings

import netCDF4
import numpy as np
import pytest
from test_nadir_airs2d import DAY as DAY_2D
from test_nadir_airs2d import write as write_2d
from test_nadir_iasi import DAY_SECONDS, Z, write_orbit
from test_nadir_known import D, seconds, write_granule

from atmosgw.curate import readers, swath
from atmosgw.curate.analysis import detrend
from atmosgw.curate.data import states, validate
from atmosgw.curate.matlab_time import datenum
from atmosgw.curate.obs import load_nadir_sounders
from atmosgw.curate.obs._nadir_iasi import list_files
from atmosgw.curate.obs.nadir import _fill_along_track, _load_nadir_arrays

NAN = np.nan
FILLED = states.state("filled").bit
LINEAR = {"rtol": 4 * np.finfo(float).eps, "atol": 0}  # (see the module docstring)


def fill(series, method, max_scans=5, segment=None, flags=None, placeable=None):
    """_fill_along_track on one series [1 cross x n scans x 1 level]."""
    v = np.array(series, dtype=float)[None, :, None]
    f = (states.new_flags(v.shape) if flags is None
         else np.array(flags, dtype=states.FLAG_DTYPE)[None, :, None])
    seg = np.ones(v.shape[1]) if segment is None else np.asarray(segment, float)
    ok = np.ones(v.shape[1], bool) if placeable is None else np.asarray(placeable)
    counts = _fill_along_track(v, f, seg, ok, method, max_scans)
    return v[0, :, 0], f[0, :, 0], counts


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


# ------------------------------------------------------- filling, in the loader


def iasi_with_gaps(root, n_rows=270):
    temp = np.broadcast_to(220 + Z, (n_rows, 60, Z.size)).astype(np.float32).copy()
    temp[:, 5, 3] += 0.25 * np.arange(n_rows, dtype=np.float32)  # (linear along track)
    temp[100:103, 5, 3] = np.nan                       # 3 scans: filled
    temp[150:160, 6, 4] = np.nan                       # 10 scans: left
    write_orbit(root, DAY_SECONDS, n_rows, temp)
    return temp


def test_iasi_default_fills_linearly_and_records_it(tmp_path):
    temp = iasi_with_gaps(tmp_path)
    args = dict(granules=[("2007-11-07", k) for k in (1, 2, 3)], file_path=tmp_path,
                original_grid=True, screen="none")
    ds = load_nadir_sounders(None, "IASI", **args)
    validate(ds, "swath")
    t, flag = ds.temperature.values, ds.temperature_flag.values
    np.testing.assert_array_equal(t[100:103, 5, 3],
                                  temp[[99], 5, 3] + np.float32([0.25, 0.5, 0.75]))
    assert (flag[100:103, 5, 3] == FILLED).all()
    assert np.isnan(t[150:160, 6, 4]).all()
    assert states.has_state(flag[150:160, 6, 4], "missing").all()
    assert np.count_nonzero(states.has_state(flag, "filled")) == 3
    assert ds.attrs["gap_fill"] == "linear(max_scans=5)"
    assert ("3 of 437400 values (0.00 %; 0 removed as bad, e.g. screened or out of "
            "range, 3 missing), state 'filled'; 10 NaN values in longer runs or at "
            "a position and level with no value in their segment left as they were"
            in ds.temperature.attrs["comment"])
    assert "runs of at most 5 along-track rows" in ds.temperature.attrs["comment"]
    none = load_nadir_sounders(None, "IASI", fill_gaps="none", **args)
    assert np.isnan(none.temperature.values[100:103, 5, 3]).all()
    assert none.attrs["gap_fill"] == "none"
    assert "filled" not in none.temperature.attrs.get("comment", "")
    nearest = load_nadir_sounders(None, "IASI", fill_gaps="nearest",
                                  fill_max_scans=None, **args)
    np.testing.assert_array_equal(nearest.temperature.values[100:103, 5, 3],
                                  temp[[99, 103, 103], 5, 3])
    assert np.isfinite(nearest.temperature.values[150:160, 6, 4]).all()
    assert nearest.attrs["gap_fill"] == "nearest(max_scans=None)"
    # regridded: valid, and the filled points' neighbours carry "filled"
    grid = load_nadir_sounders(None, "IASI", **{**args, "original_grid": False})
    validate(grid, "swath")
    assert states.has_state(grid.temperature_flag.values, "filled").any()


def test_detrend_keeps_filled_on_perturbation_and_background(tmp_path):
    iasi_with_gaps(tmp_path)
    wanted = [("2007-11-07", k) for k in (1, 2, 3)]
    ds = load_nadir_sounders(None, "IASI", granules=wanted, file_path=tmp_path,
                             original_grid=True, screen="none")
    out = detrend(ds)  # (cross-track polynomial; native grid: no spacing check)
    want = FILLED | states.state("derived").bit
    for name in ("temperature_perturbation", "temperature_background"):
        assert np.isfinite(out[name].values[100:103, 5, 3]).all()
        np.testing.assert_array_equal(out[f"{name}_flag"].values[100:103, 5, 3], want)


def test_warns_above_five_percent(tmp_path):
    temp = np.broadcast_to(220 + Z, (90, 60, Z.size)).astype(np.float32).copy()
    temp[1::3] = np.nan  # (a third of the scans)
    write_orbit(tmp_path, DAY_SECONDS, 90, temp)
    with pytest.warns(UserWarning, match="filled along track"):
        ds = load_nadir_sounders(None, "IASI", granules=[("2007-11-07", 1)],
                                 file_path=tmp_path, screen="none", original_grid=True)
    assert np.isfinite(ds.temperature.values).all()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_nadir_sounders(None, "IASI", granules=[("2007-11-07", 1)],
                            file_path=tmp_path, screen="none", original_grid=True,
                            fill_gaps="none")


def test_airs_default_does_not_fill_and_options_checked(tmp_path):
    temp = np.broadcast_to(220 + 0.5 * np.r_[0:61:3, 65:91:5],
                           (135, 90, 27)).astype(np.float32).copy()
    temp[60, 45, 8] = -999.0
    write_granule(tmp_path, 53, seconds(53), temp)
    args = dict(granules=[(D, 53)], file_path=tmp_path, original_grid=True)
    ds = load_nadir_sounders(None, "AIRS", **args)
    assert np.isnan(ds.temperature.values[60, 45, 8]) and ds.attrs["gap_fill"] == "none"
    ds = load_nadir_sounders(None, "AIRS", fill_gaps="LINEAR", **args)
    assert ds.temperature.values[60, 45, 8] == np.float32(220 + 0.5 * 24)
    for bad in (dict(fill_gaps="spline"), dict(fill_gaps=1), dict(fill_max_scans=0),
                dict(fill_max_scans=2.5), dict(fill_max_scans=True),
                dict(fill_max_scans="5")):
        with pytest.raises(ValueError):
            load_nadir_sounders(None, "AIRS", **args, **bad)


@pytest.mark.parametrize("bad_time", ["stray", "nan", "fill"])
def test_pixel_without_valid_time_is_not_filled(tmp_path, bad_time):
    path = write_orbit(tmp_path, DAY_SECONDS, 90)
    with netCDF4.Dataset(path, "a") as f:  # (one pixel's time: > 600 s off, NaN, -9999)
        t = f["l1_time"][:]
        t[50, 7] = {"stray": t[50, 7] + 5000.0, "nan": np.nan,
                    "fill": -9999.0}[bad_time]
        f["l1_time"][:] = t
    args = dict(granules=[("2007-11-07", 1)], file_path=tmp_path, screen="none")
    ds = load_nadir_sounders(None, "IASI", original_grid=True, **args)
    validate(ds, "swath")
    flag = ds.temperature_flag.values
    assert np.isnan(ds.temperature.values[50, 7]).all()
    assert states.has_state(flag[50, 7], "bad_geolocation").all()
    assert not states.has_state(flag, "filled").any()
    assert "0 of" in ds.temperature.attrs["comment"]  # (not counted)
    assert "left as they were" not in ds.temperature.attrs["comment"]
    grid = load_nadir_sounders(None, "IASI", **args)
    validate(grid, "swath")
    filled = states.has_state(grid.temperature_flag.values, "filled")
    assert not np.isnat(grid.time.values)[filled.any(axis=-1)].any()


def test_producer_variables_not_filled(tmp_path):
    write_2d(tmp_path, 121, bt_value=500.0)  # (outside the physical range)
    args = dict(product="2d", file_path=tmp_path, granules=[(DAY_2D, 121)],
                fill_gaps="linear")
    ds = load_nadir_sounders(None, "AIRS", original_grid=True, **args)
    validate(ds, "swath")
    assert np.isfinite(ds.brightness_temperature.values[60, 45, 0])  # (filled)
    assert states.has_state(ds.brightness_temperature_flag.values[60, 45, 0], "filled")
    for name in ("brightness_temperature_perturbation",
                 "brightness_temperature_variance"):
        assert np.isnan(ds[name].values[60, 45, 0])  # (the file's value removed)
        assert not states.has_state(ds[f"{name}_flag"].values, "filled").any()
    grid = load_nadir_sounders(None, "AIRS", **args)
    validate(grid, "swath")
    assert not states.has_state(
        grid.brightness_temperature_perturbation_flag.values, "filled").any()


def test_no_nan_value_carries_filled_after_regridding(tmp_path):
    temp = np.broadcast_to(220 + Z, (270, 60, Z.size)).astype(np.float32).copy()
    temp[100:103, 30, 3] = np.nan  # (short run: filled)
    temp[95:110, 31, 3] = np.nan   # (long run beside it: left)
    write_orbit(tmp_path, DAY_SECONDS, 270, temp)
    ds = load_nadir_sounders(None, "IASI", file_path=tmp_path, screen="none",
                             granules=[("2007-11-07", k) for k in (1, 2, 3)])
    validate(ds, "swath")
    t, flag = ds.temperature.values, ds.temperature_flag.values
    filled = states.has_state(flag, "filled")
    assert filled.any() and not (filled & np.isnan(t)).any()
    assert states.no_value_mask(flag)[np.isnan(t)].all()  # (still a no-value state)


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


def test_loader_dx_cross_axis_centred_first_scan_kept(tmp_path):
    write_granule(tmp_path, 53, seconds(53))
    args = dict(granules=[(D, 53)], file_path=tmp_path)
    ds = load_nadir_sounders(None, "AIRS", dx_cross=50, **args)
    dc = ds.distance_cross.values
    # (1e-9 km: steps and sums of values near 1000 km round at about 1e-13 km)
    np.testing.assert_allclose(np.diff(dc), 50, rtol=0, atol=1e-9)
    assert dc.size % 2 == 1
    np.testing.assert_allclose(dc + dc[::-1], dc[0] + dc[-1], rtol=0, atol=1e-9)
    # the private MATLAB setting: min:step:max from the first scan's edge pixel
    defaults = {k: p.default for k, p in inspect.signature(load_nadir_sounders)
                .parameters.items() if p.default is not inspect.Parameter.empty}
    data, _ = _load_nadir_arrays(None, "AIRS", **{**defaults, **args, "dx_cross": 50,
                                                  "_cross_axis": "first_scan"})
    native = load_nadir_sounders(None, "AIRS", original_grid=True, **args)
    first = swath.swath_distances(native.latitude.values[:2].T,
                                  native.longitude.values[:2].T)["cross"]
    # (exact: the loader runs the same arithmetic, swath_distances and then
    # _matlab_colon, on the same first scan's positions)
    np.testing.assert_array_equal(data["DistCross"],
                                  swath._matlab_colon(first.min(), 50.0, first.max()))
    # the default n_cross axis: edge to edge, as before
    default = load_nadir_sounders(None, "AIRS", **args).distance_cross.values
    assert default.size == 90


# ------------------------------------------------------------ file search


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


DAY = datenum(2007, 11, 7)  # (day 311)


@pytest.fixture
def watched(monkeypatch):
    """Counts calls of readers.list_tree (the whole-tree walk)."""
    calls = []
    real = readers.list_tree

    def spy(root):
        calls.append(root)
        return real(root)

    monkeypatch.setattr(readers, "list_tree", spy)
    return calls


def names(out):
    return [str(p) for _, p, _ in out]


def test_search_chain_finds_every_layout_without_the_whole_walk(tmp_path, watched):
    usual = touch(tmp_path / "2007" / "311" / "iasi_20071107000000.nc")
    flat = touch(tmp_path / "flat" / "iasi_20071107010000.nc")
    nested = touch(tmp_path / "copy" / "2007" / "311" / "iasi_20071107020000.nc")
    touch(tmp_path / "2007" / "312" / "iasi_20071107030000.nc")  # (misfiled)
    touch(tmp_path / "2007" / "311" / "iasi_20071106230000.nc")  # (misfiled)
    copy = touch(tmp_path / "flat" / "iasi_20071107000000.nc")
    out = list_files(tmp_path, DAY, DAY, {})
    assert names(out) == [str(usual), str(flat), str(nested)]
    assert out[0][2] == [str(usual), str(copy)]
    assert watched == []


def test_search_chain_file_below_a_day_folder_only_as_backup(tmp_path, watched):
    touch(tmp_path / "2007" / "311" / "iasi_20071107000000.nc")
    deep = touch(tmp_path / "2007" / "311" / "sub" / "iasi_20071107050000.nc")
    out = list_files(tmp_path, DAY, DAY, {})
    assert str(deep) not in names(out) and watched == []  # (the accepted difference)
    # a day with no other file: found by the whole walk
    lone = touch(tmp_path / "2007" / "312" / "sub" / "iasi_20071108050000.nc")
    out = list_files(tmp_path, DAY, DAY + 1, {})
    assert str(lone) in names(out) and str(deep) in names(out)
    assert len(watched) == 1


def test_search_backup_only_for_a_requested_day(tmp_path, watched):
    # as the loader calls it: the requested day, padded by a day each side
    usual = touch(tmp_path / "2007" / "311" / "iasi_20071107000000.nc")
    deep = touch(tmp_path / "2007" / "311" / "sub" / "iasi_20071107120000.nc")
    out = list_files(tmp_path, DAY - 1, DAY + 1, {}, (DAY, DAY))
    assert names(out) == [str(usual)] and watched == []  # (padding days absent)
    # padding days present or not: the same files
    touch(tmp_path / "2007" / "310" / "iasi_20071106000000.nc")
    touch(tmp_path / "2007" / "312" / "iasi_20071108000000.nc")
    out = list_files(tmp_path, DAY - 1, DAY + 1, {}, (DAY, DAY))
    assert str(usual) in names(out) and str(deep) not in names(out) and watched == []
    # the requested day with no file of its own: the whole walk
    usual.unlink()
    out = list_files(tmp_path, DAY - 1, DAY + 1, {}, (DAY, DAY))
    assert str(deep) in names(out) and len(watched) == 1


def test_loader_passes_the_requested_days(tmp_path, watched):
    write_orbit(tmp_path, DAY_SECONDS, 90)  # (no file the day before or after)
    load_nadir_sounders(None, "IASI", granules=[("2007-11-07", 1)], file_path=tmp_path,
                        screen="none", original_grid=True)
    load_nadir_sounders(["2007-11-07T00:00", "2007-11-07T00:06"], "IASI",
                        file_path=tmp_path, screen="none", original_grid=True)
    assert watched == []
