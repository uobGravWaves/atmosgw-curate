"""The steps of the MATLAB-matching mode (``atmosgw.sample.matlab``), each
against a hand-worked or independently computed answer.

Tolerances (every one stated where used):

- float32 values near 250 have a spacing of 1.5e-5; interpolation and
  summation in float32 add a few units, so 5e-4 K is used for temperatures
  built from float32 model values;
- float32 coordinates near 100-200 km have a spacing of 1.5e-5 km; 1e-4 km (km)
  and 1e-4 degree (positions) are 7 spacings;
- float64 geometry: 1e-9 (the same formulas in a different order).
"""

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator
from scipy.io import savemat
from scipy.stats import norm

from atmosgw.curate.atmosphere import height_to_pressure, pressure_to_height
from atmosgw.sample._compat import colon
from atmosgw.sample.blob import offsets_to_east_north, place_nodes
from atmosgw.sample.matlab import (
    blob,
    combine,
    interpolate,
    nearest_time_step,
    place_blob,
    prepare_model,
    read_track,
    reconstruct,
    reconstruction_order,
    rotate_blob,
    thin,
)

F32 = np.float32
EPS32 = float(np.finfo(np.float32).eps)


# blob


def test_blob_shapes_classes_and_axes():
    wx, wy, wz = F32(63.6933), F32(8.49), F32(1.5)
    x, y, p, w = blob(F32(0.0), wx, wy, wz, (10.0, 2.0, 1 / 80))
    nx = colon(-3 * wx, 10.0, 3 * wx).size
    ny = colon(-3 * wy, 2.0, 3 * wy).size
    assert nx == 39 and ny == 26
    assert x.shape == y.shape == p.shape == w.shape == (nx, ny, p.shape[2])
    assert all(a.dtype == np.float32 for a in (x, y, p, w))
    # meshgrid: X varies along the first axis, Y the second, Prs the third
    np.testing.assert_array_equal(x[:, 0, 0], x[:, -1, -1])
    np.testing.assert_array_equal(y[0, :, 0], y[-1, :, -1])
    np.testing.assert_array_equal(p[0, 0, :], p[-1, -1, :])
    np.testing.assert_array_equal(x[:, 0, 0], colon(-3 * wx, 10.0, 3 * wx))
    # the grid starts at -3 sigma and has no node at 0 (not symmetric)
    assert x[0, 0, 0] == -3 * wx and not np.any(x == 0)


def test_blob_vertical_axis_is_even_in_log_pressure_between_3_sigma_heights():
    wz = F32(1.5)
    centre = F32(0.0)  # 1 hPa
    _, _, p, _ = blob(centre, F32(60.0), F32(8.0), wz, (10.0, 2.0, 1 / 80))
    prs = p[0, 0, :]
    z0 = float(pressure_to_height(1.0))
    # first node at the pressure of the height 3 sigma above the centre, to the
    # float32 rounding of the height (1e-5 km) and of log p
    top = pressure_to_height(10.0 ** float(prs[0]))
    assert abs(top - (z0 + 3 * 1.5)) < 1e-4
    np.testing.assert_allclose(np.diff(prs), 1 / 80, rtol=0, atol=2e-6)
    # the last node is within one step of the pressure of 3 sigma below
    bottom = float(np.log10(height_to_pressure(z0 - 3 * 1.5)))
    assert 0 <= bottom - float(prs[-1]) < 1 / 80 + 1e-6


def test_blob_weights_are_the_product_of_three_normal_densities():
    wx, wy, wz = F32(63.6933), F32(8.49), F32(1.5)
    x, y, p, w = blob(F32(0.0), wx, wy, wz, (10.0, 2.0, 1 / 80))
    z = pressure_to_height(10.0 ** p.astype(np.float64))
    z0 = float(pressure_to_height(1.0))
    want = norm.pdf(x, 0, wx) * norm.pdf(y, 0, wy) * norm.pdf(z, z0, wz)
    # float32 chain of three densities: the exponent reaches 13.5 at the corners
    # of the +-3 sigma box, so the relative error grows to a few 1e-5
    np.testing.assert_allclose(w, want, rtol=1e-4, atol=0)
    peak = np.unravel_index(np.argmax(w), w.shape)
    assert abs(x[peak]) <= 5 and abs(y[peak]) <= 1 and abs(p[peak]) < 1 / 160 + 1e-6


def test_blob_double_inputs_give_double_outputs():
    out = blob(0.0, 63.0, 8.0, 1.5, (10.0, 2.0, 1 / 80))
    assert out[0].dtype == out[1].dtype == out[3].dtype == np.float64
    assert out[2].dtype == np.float32  # Fine.Prs = single(...)


def test_blob_refuses_what_matlab_stops_on():
    with pytest.raises(ValueError):
        blob(F32(0), F32(0), F32(8), F32(1.5), (10.0, 2.0, 1 / 80))
    with pytest.raises(ValueError):
        blob(F32(0), F32(60), F32(np.nan), F32(1.5), (10.0, 2.0, 1 / 80))
    with pytest.raises(NotImplementedError):
        blob(F32(0), F32(60), F32(8), F32(-1), (10.0, 2.0, 1 / 80))


# thin


def test_thin_worked_example_with_ranking_and_cumulative_cut():
    # column-major flatten of [[0.1, 0.4], [0.2, 0.3]] is [0.1, 0.2, 0.4, 0.3];
    # ranked: 0.4 (2), 0.3 (3), 0.2 (1), 0.1 (0); cumulative 0.4, 0.7, 0.9, 1.0
    w = np.array([[0.1, 0.4], [0.2, 0.3]], dtype=np.float32)
    kept, weights = thin(w, 0.75)  # threshold 0.75: first reached by 0.9
    np.testing.assert_array_equal(kept, [2, 3, 1])
    np.testing.assert_array_equal(kept + 1, [3, 4, 2])  # MATLAB's Points
    np.testing.assert_allclose(weights, np.array([0.4, 0.3, 0.2]) / 0.9, rtol=4 * EPS32)
    assert weights.dtype == np.float32
    kept, weights = thin(w, 0.35)  # 0.4 alone
    np.testing.assert_array_equal(kept, [2])
    np.testing.assert_array_equal(weights, [1.0])
    kept, _ = thin(w, 1.0)  # the whole sum: every point
    np.testing.assert_array_equal(kept, [2, 3, 1, 0])


def test_thin_ties_keep_their_original_order():
    kept, weights = thin(np.full((2, 2), 0.25, dtype=np.float32), 0.7)
    np.testing.assert_array_equal(kept, [0, 1, 2])  # cumulative 0.25, 0.5, 0.75
    np.testing.assert_allclose(weights, 1 / 3, rtol=4 * EPS32)


def test_thin_nan_means_nothing_is_kept():
    w = np.array([0.1, np.nan, 0.5], dtype=np.float32)
    kept, weights = thin(w)
    assert kept.size == 0 and weights.size == 0


def test_thin_on_a_blob_keeps_97_percent_and_normalises():
    _, _, _, w = blob(F32(0.0), F32(63.0), F32(8.0), F32(1.5), (10.0, 2.0, 1 / 80))
    kept, weights = thin(w, 0.97)
    flat = w.reshape(-1, order="F")
    assert 0 < kept.size < flat.size
    share = flat[kept].astype(np.float64).sum() / flat.astype(np.float64).sum()
    # the cut is the first rank where the share reaches 0.97, so the share is at
    # least 0.97 (up to float32 rounding of a sequential sum of 4.7e4 terms, 1e-4)
    # was below it
    assert 0.97 - 1e-4 <= share < 0.97 + 1e-3
    assert abs(float(weights.astype(np.float64).sum()) - 1) < 1e-5
    assert np.all(np.diff(flat[kept]) <= 0)  # ranked, largest first


# prepare_model


def _labelled_model():
    """Unsorted axes and values that say where they belong: exact in float32."""
    lon = np.arange(170.0, -190.0, -10.0)
    lat = np.array([60.0, -30.0, 0.0, 30.0, -60.0])
    pressure = np.array([1000.0, 0.1, 100.0, 1200.0, 10.0, 1.0])
    time = np.array([2.0, 0.0, 1.0])
    label = np.round(np.log10(pressure)) + 2
    t = (time[:, None, None, None] * 1e6 + label[None, None, None, :] * 1e5
         + ((lat + 90) / 30)[None, None, :, None] * 100
         + ((lon + 180) / 10)[None, :, None, None])
    return lon, lat, pressure, time, t


def test_prepare_model_sorts_every_axis_with_the_values():
    lon, lat, pressure, time, t = _labelled_model()
    model = prepare_model(lon, lat, pressure, time, t)
    assert np.all(np.diff(model["Time"]) > 0) and np.all(np.diff(model["Lat"]) > 0)
    assert np.all(np.diff(model["Lon"]) > 0) and np.all(np.diff(model["Prs"]) > 0)
    # the 1200 hPa level is outside [0, 1100] and is dropped
    np.testing.assert_array_equal(model["Prs"], [-1, 0, 1, 2, 3])
    label = np.round(model["Prs"]) + 2
    lonidx = np.mod(model["Lon"].astype(np.float64) + 180, 360) / 10  # wrap columns
    expected = (model["Time"][:, None, None, None] * 1e6
                + label[None, None, None, :] * 1e5
                + ((model["Lat"] + 90) / 30)[None, None, :, None] * 100
                + lonidx[None, :, None, None])
    assert model["T"].dtype == np.float32
    np.testing.assert_array_equal(model["T"], expected.astype(np.float32))  # exact


def test_prepare_model_adds_a_wrap_column_at_each_end_for_a_global_grid():
    lon, lat, pressure, time, t = _labelled_model()  # -180..170 step 10: no column
    model = prepare_model(lon, lat, pressure, time, t)
    assert model["Lon"].size == lon.size + 2
    assert model["Lon"][0] == -190 and model["Lon"][-1] == 180
    np.testing.assert_array_equal(model["T"][:, 0], model["T"][:, -2])  # 170 east
    np.testing.assert_array_equal(model["T"][:, -1], model["T"][:, 1])  # -180
    # a grid that does not cover the globe gets none
    part = prepare_model(lon[lon >= 0], lat, pressure, time, t[:, lon >= 0])
    assert part["Lon"].size == (lon >= 0).sum()
    # 5 degree steps 0..355 do cover it
    lon5 = np.arange(0.0, 360.0, 5.0)
    full = prepare_model(lon5, lat, pressure, time, np.zeros(
        (3, lon5.size, 5, 6)))
    assert full["Lon"].size == 74 and full["Lon"][0] == -5 and full["Lon"][-1] == 360


def test_prepare_model_limits_follow_the_model_and_round_to_1e4():
    lon, lat, pressure, time, t = _labelled_model()
    model = prepare_model(lon, lat, pressure, time, t)
    assert model["MaxPrs"] == pytest.approx(1000.0, abs=1e-9)  # not 1100
    assert model["MinPrs"] == pytest.approx(0.1, abs=1e-9)  # zero -> model top
    # the model top is rounded to 1e-4 hPa: 0.00123456 -> 0.0012
    p = np.array([10.0, 0.00123456])
    small = prepare_model(lon[:4], lat, p, time, np.zeros((3, 4, 5, 2)))
    assert small["MinPrs"] == pytest.approx(0.0012, abs=1e-12)
    # user limits narrower than the model keep their levels, and the limits are
    # then set to the model's own extreme levels inside them
    model = prepare_model(lon, lat, pressure, time, t, min_prs=5.0, max_prs=500.0)
    np.testing.assert_array_equal(model["Prs"], [1.0, 2.0])
    assert model["MinPrs"] == pytest.approx(10.0, abs=1e-9)
    assert model["MaxPrs"] == pytest.approx(100.0, abs=1e-9)


def test_prepare_model_input_classes_and_errors():
    lon, lat, pressure, time, t = _labelled_model()
    model = prepare_model(lon.astype(np.float32), lat.astype(np.float32),
                          pressure.astype(np.float32), time, t)
    assert model["Lon"].dtype == model["Prs"].dtype == np.float32
    assert model["Time"].dtype == np.float64
    with pytest.raises(ValueError, match="shape"):
        prepare_model(lon, lat, pressure, time, t[:, :-1])
    with pytest.raises(ValueError, match="no model level"):
        prepare_model(lon, lat, pressure, time, t, min_prs=2000.0, max_prs=3000.0)


# rotation, placement, time


@pytest.mark.parametrize("angle", [0.0, 37.0, 90.0, 227.0, -170.0, 180.0])
def test_rotate_blob_double_matches_the_geometry_module(angle):
    x = np.array([100.0, 0.0, -30.0, 12.5])
    y = np.array([0.0, 100.0, 40.0, -7.0])
    east, north = rotate_blob(x, y, angle)
    want = offsets_to_east_north(x, y, angle)
    np.testing.assert_allclose(east, want[0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(north, want[1], rtol=0, atol=1e-12)
    east32, north32 = rotate_blob(x.astype(np.float32), y.astype(np.float32),
                                  F32(angle))
    assert east32.dtype == np.float32
    np.testing.assert_allclose(east32, want[0], rtol=0, atol=1e-4)
    np.testing.assert_allclose(north32, want[1], rtol=0, atol=1e-4)


def test_rotate_blob_cardinal_directions_are_exact():
    # +X points along the azimuth: 0 is north, 90 east; +Y is to the left of +X
    assert tuple(rotate_blob(100.0, 0.0, 0.0)) == (0.0, 100.0)
    assert tuple(rotate_blob(100.0, 0.0, 90.0)) == (100.0, 0.0)
    assert tuple(rotate_blob(0.0, 100.0, 0.0)) == (-100.0, 0.0)
    e, n = rotate_blob(F32(100.0), F32(0.0), F32(180.0))
    assert (float(e), float(n)) == (0.0, -100.0)


@pytest.mark.parametrize("angle", [0.0, 37.0, 227.0])
def test_place_blob_matches_the_geometry_module(angle):
    x = np.linspace(-190.0, 190.0, 9)
    y = np.linspace(-25.0, 25.0, 9)
    east, north = offsets_to_east_north(x, y, angle)
    want = place_nodes(52.3, -14.7, angle, x, y)
    lat, lon = place_blob(52.3, -14.7, east, north)
    np.testing.assert_allclose(lat, want[0], rtol=0, atol=1e-9)
    np.testing.assert_allclose(lon, want[1], rtol=0, atol=1e-9)
    lat32, lon32 = place_blob(F32(52.3), F32(-14.7), east.astype(np.float32),
                              north.astype(np.float32))
    assert lat32.dtype == np.float32
    np.testing.assert_allclose(lat32, want[0], rtol=0, atol=1e-4)
    np.testing.assert_allclose(lon32, want[1], rtol=0, atol=1e-4)
    lat64, _ = place_blob(F32(52.3), F32(-14.7), east.astype(np.float32),
                          north.astype(np.float32), placement_class="double")
    assert lat64.dtype == np.float64
    with pytest.raises(ValueError):
        place_blob(1.0, 2.0, east, north, placement_class="single")


def test_place_blob_zero_offset_is_the_centre():
    lat, lon = place_blob(45.0, 10.0, np.zeros(1), np.zeros(1))
    assert abs(lat[0] - 45.0) < 1e-12 and abs(lon[0] - 10.0) < 1e-12


def test_nearest_time_step_takes_the_first_of_a_tie():
    times = [10.0, 11.0, 12.0]
    assert nearest_time_step(times, 10.5) == 0  # tie: the earlier
    assert nearest_time_step(times, 11.5) == 1
    assert nearest_time_step(times, 11.4) == 1
    assert nearest_time_step(times, 99.0) == 2
    assert nearest_time_step(times, -5.0) == 0


# interpolation and combination


def _smooth_model(steps=1):
    lon = np.arange(-180.0, 180.0, 5.0)
    lat = np.arange(-90.0, 90.1, 5.0)
    pressure = np.array([1000.0, 100.0, 10.0, 1.0])
    time = np.arange(steps, dtype=float)
    lp = np.log10(pressure)
    t = (np.sin(np.deg2rad(lon))[None, :, None, None]
         * np.cos(np.deg2rad(lat) / 2)[None, None, :, None]
         + 0.7 * lp[None, None, None, :] + 10.0 * time[:, None, None, None])
    return prepare_model(lon, lat, pressure, time, t), (lon, lat, lp, t)


def test_interpolate_against_scipy_on_a_smooth_field():
    model, (lon, lat, lp, t) = _smooth_model()
    rng = np.random.default_rng(5)
    q = np.column_stack([rng.uniform(-179, 179, 400), rng.uniform(-89, 89, 400),
                         rng.uniform(0.01, 2.99, 400)])
    got = interpolate(model, 0, q[:, 0], q[:, 1], q[:, 2])
    assert got.dtype == np.float32
    ref = RegularGridInterpolator(
        (model["Lon"].astype(float), model["Lat"].astype(float),
         model["Prs"].astype(float)), model["T"][0].astype(float))
    # the same trilinear formula in float32 with values of order 1: 3e-6
    np.testing.assert_allclose(got, ref(q), rtol=0, atol=3e-6)


def test_interpolate_is_nan_outside_and_exact_on_the_edges():
    model, (lon, lat, lp, t) = _smooth_model()
    top = model["Lon"][-1]  # 180 after the wrap column
    out = interpolate(model, 0, [181.0, 0.0, 0.0, 0.0, np.nan, top],
                      [0.0, 91.0, 0.0, 0.0, 0.0, 0.0],
                      [1.0, 1.0, -0.001, 3.001, 1.0, 1.0])
    assert np.isnan(out[:5]).all() and np.isfinite(out[5])
    edge = interpolate(model, 0, 10.0, 90.0, 3.0)  # lat 90 and log p 3: corners
    assert np.isfinite(edge)


def test_interpolate_propagates_a_nan_corner_and_selects_the_time_step():
    model, _ = _smooth_model(steps=2)
    a = interpolate(model, 0, 12.0, 22.0, 1.3)
    b = interpolate(model, 1, 12.0, 22.0, 1.3)
    assert abs(float(b - a) - 10.0) < 1e-5  # step 1 is the field plus 10
    i = np.searchsorted(model["Lon"], 12.0, side="right") - 1
    j = np.searchsorted(model["Lat"], 22.0, side="right") - 1
    k = np.searchsorted(model["Prs"], 1.3, side="right") - 1
    model["T"][0, i + 1, j + 1, k + 1] = np.nan  # a corner of the cell
    assert np.isnan(interpolate(model, 0, 12.0, 22.0, 1.3))
    assert np.isfinite(interpolate(model, 0, 100.0, 22.0, 1.3))  # another cell
    assert np.isfinite(interpolate(model, 1, 12.0, 22.0, 1.3))  # another step
    # a corner whose weight is zero (a point exactly on a grid point) also gives
    # NaN: the rule assumed for MATLAB's interpolant, not checked
    # (docs/matlab_differences.md)
    model["T"][0, i, j, k] = np.float32(1.0)
    model["T"][0, i + 1, j, k] = np.nan
    assert np.isnan(interpolate(model, 0, float(model["Lon"][i]),
                                float(model["Lat"][j]), float(model["Prs"][k])))


def test_combine_with_and_without_nans():
    t = np.array([1.0, 2.0, np.nan, 4.0], dtype=np.float32)
    w = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    value, weight = combine(t, w)
    # (1 * 0.1 + 2 * 0.2 + 4 * 0.4) / 0.7 = 2.1 / 0.7 = 3
    assert value.dtype == np.float32 and abs(float(value) - 3.0) < 4 * EPS32 * 3
    assert abs(float(weight) - 0.7) < 4 * EPS32
    assert np.isnan(combine(t, w, include_nans=False)[0])
    nothing, none_weight = combine(np.full(3, np.nan, dtype=np.float32),
                                   np.full(3, 1 / 3, dtype=np.float32))
    assert np.isnan(nothing) and none_weight == 0
    assert np.isnan(combine(t[:0], w[:0])[0])


# reconstruction, track files


def test_reconstruction_order_puts_levels_first_and_sorts_by_profile():
    x = np.repeat([1, 2, 3], 2)  # profile
    z = np.tile([1, 2], 3)  # level
    order, shape = reconstruction_order({"x": x, "z": z})
    assert shape == (2, 3)  # [levels, profiles], as sorted by name descending
    np.testing.assert_array_equal(order, np.arange(6))
    # shuffled points are put back in order
    shuffle = np.array([4, 0, 5, 2, 1, 3])
    order, shape = reconstruction_order({"x": x[shuffle], "z": z[shuffle]})
    np.testing.assert_array_equal(x[shuffle][order], x)
    np.testing.assert_array_equal(z[shuffle][order], z)
    assert reconstruction_order({"x": x, "z": z, "PatternDay": 7.0})[1] == (2, 3)


def test_reconstruct_reshapes_results_and_track_fields_and_drops_angles():
    x = np.repeat([1, 2, 3], 2)
    z = np.tile([1, 2], 3)
    track = {"Lat": np.arange(6, dtype=np.float32), "ViewAngleH": np.zeros(6),
             "ViewAngleZ": np.zeros(6), "Time": np.arange(6, dtype=np.float64),
             "Other": np.arange(6, dtype=np.float64), "PatternDay": np.array([5.0])}
    result = {"T": np.arange(10.0, 16.0), "TSimple": np.arange(20.0, 26.0)}
    out = reconstruct(track, {"x": x, "z": z}, result)
    assert "ViewAngleH" not in out and "ViewAngleZ" not in out
    np.testing.assert_array_equal(out["T"], [[10, 12, 14], [11, 13, 15]])
    np.testing.assert_array_equal(out["Lat"], [[0, 2, 4], [1, 3, 5]])
    assert out["T"].dtype == np.float32 and out["Other"].dtype == np.float32
    assert out["Time"].dtype == np.float64  # MATLAB times stay double
    assert out["PatternDay"].shape == (1,)


def _write_track(path):
    n = 6
    col = lambda a, dt: np.asarray(a, dtype=dt).reshape(n, 1)  # noqa: E731
    savemat(path, {
        "Track": {"Lat": col(np.arange(n) + 0.5, np.float32),
                  "Lon": col(np.arange(n) * 2.0, np.float32),
                  "Prs": col(np.full(n, 1.0), np.float32),
                  "Time": col(np.arange(n) + 7.5e5, np.float64),
                  "ViewAngleH": col(np.full(n, 30.0), np.float32),
                  "ViewAngleZ": col(np.zeros(n), np.float32),
                  "PatternDay": 730000.0},
        "Weight": {"X": col(np.full(n, 60.0), np.float32),
                   "Y": col(np.full(n, 8.0), np.float32),
                   "Z": col(np.full(n, 1.5), np.float32),
                   "Format": np.array(["gaussian"] * n, dtype=object)},
        "Recon": {"x": col(np.repeat([1, 2, 3], 2), np.float32),
                  "z": col(np.tile([1, 2], 3), np.float32)}})


def test_read_track_keeps_classes_and_flattens(tmp_path):
    path = tmp_path / "track.mat"
    _write_track(path)
    track = read_track(path)
    assert set(track) == {"Track", "Weight", "Recon"}
    lat = track["Track"]["Lat"]
    assert lat.shape == (6,) and lat.dtype == np.float32
    assert track["Track"]["Time"].dtype == np.float64
    assert track["Weight"]["X"].dtype == np.float32
    assert list(track["Weight"]["Format"]) == ["gaussian"] * 6
    np.testing.assert_array_equal(track["Recon"]["x"], [1, 1, 2, 2, 3, 3])
    assert track["Track"]["PatternDay"].size == 1
    # a mapping (e.g. from read_mat) is accepted, and Format defaults to gaussian
    again = read_track({"Track": {k: v.reshape(2, 3) for k, v in track["Track"].items()
                                  if v.size == 6},
                        "Weight": {k: track["Weight"][k] for k in "XYZ"}})
    assert again["Track"]["Lat"].shape == (6,)
    assert list(again["Weight"]["Format"]) == ["gaussian"] * 6
    assert again["Recon"] == {}
    with pytest.raises(ValueError, match="Weight"):
        read_track({"Track": track["Track"]})
