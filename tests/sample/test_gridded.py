"""Gridded fields: stencils, interpolation, missing data, and the engine on
gridded model fields.

Tolerances:
- constant fields: 1e-12 K (a sum of weights that add to 1 within 1e-15,
  times a value near 250);
- interpolation against scipy's RegularGridInterpolator: 1e-9 K (the same
  bilinear / linear-in-log-p formula evaluated in a different order of
  floating-point operations; values near 250 K, rounding 1e-13);
- stencil weight sums: 1e-14.
"""

import numpy as np
import pytest
import xarray as xr
from builders import make_obs, small_grid
from scipy.interpolate import RegularGridInterpolator

from atmosgw.curate.atmosphere import height_to_pressure, pressure_to_height
from atmosgw.sample.blob import make_template, place_nodes
from atmosgw.sample.engine import nearest_time_index, sample_direct
from atmosgw.sample.fields import (
    GriddedField,
    PlaneWave,
    field_on_grid,
    synthetic_field,
)
from atmosgw.sample.plan import make_plan

CONST_TOL = 1e-12
INTERP_TOL = 1e-9
SUM_TOL = 1e-14


def characterisation(along=150.0, across=20.0, vertical=3.0):
    return {"id": "GRIDDED-test/1", "instrument": "GRIDDED", "product": "temperature",
            "kernel": "gaussian", "sha256": "",
            "widths_fwhm_km": {"along": along, "across": across, "vertical": vertical},
            "line_of_sight": {"rule": "saber_los"},
            "sources": {k: "test" for k in ("along", "across", "vertical",
                                            "line_of_sight")}}


def plan_at(lat, lon, height, azimuth=30.0, **widths):
    obs = make_obs(n_profiles=1, heights=np.array([height]))
    obs["latitude"] = (("profile", "level"), np.array([[lat]]))
    obs["longitude"] = (("profile", "level"), np.array([[lon]]))
    return make_plan(obs, characterisation(**widths), line_of_sight=[azimuth])


def template_of(plan, fine_grid):
    """The blob template of the plan's first measurement (extent 4 sigma)."""
    sigmas = [float(plan[n][0, 0]) for n in ("sigma_x", "sigma_y",
                                             "sigma_z")]
    return make_template(*sigmas, fine_grid, 4.0)


def linear_in_lon_field(lon, lat, pressure):
    values = np.broadcast_to(200.0 + lon[None, None, :],
                             (pressure.size, lat.size, lon.size)).copy()
    return GriddedField(lon, lat, pressure, values)


# stencils and interpolation


def test_stencils_sum_to_one_and_agree_with_scipy():
    rng = np.random.default_rng(1)
    lon, lat, p, _ = small_grid()
    values = rng.normal(250.0, 10.0, (p.size, lat.size, lon.size))
    field = GriddedField(lon, lat, p, values)
    q_lon = rng.uniform(-180, 360, 500)
    q_lat = rng.uniform(-89, 89, 500)
    q_p = np.exp(rng.uniform(np.log(0.31), np.log(99), 500))
    cols, wh, on_h = field.horizontal_stencil(q_lon, q_lat)
    levs, wv, on_v = field.vertical_stencil(q_p)
    assert on_h.all() and on_v.all()
    assert np.abs(wh.sum(axis=-1) - 1).max() < SUM_TOL
    assert np.abs(wv.sum(axis=-1) - 1).max() < SUM_TOL
    assert cols.shape == (500, 4) and levs.shape == (500, 2)
    got, on = field.evaluate(q_lon, q_lat, q_p)
    # reference: bilinear in (lat, lon) and linear in log p, periodic in lon
    lon_ext = np.append(lon, 360.0)
    ext = np.concatenate([values, values[:, :, :1]], axis=2)
    ref = RegularGridInterpolator((np.log(p), lat, lon_ext), ext)
    expected = ref(np.stack([np.log(q_p), q_lat, np.mod(q_lon, 360.0)], axis=1))
    assert on.all()
    np.testing.assert_allclose(got, expected, rtol=0, atol=INTERP_TOL)


def test_unsorted_levels_and_descending_latitude_give_the_same_field():
    rng = np.random.default_rng(2)
    lon, lat, p, _ = small_grid()
    values = rng.normal(250.0, 10.0, (p.size, lat.size, lon.size))
    ordered = GriddedField(lon, lat, p, values)
    mixed = GriddedField(lon, lat[::-1], p[[2, 0, 5, 1, 4, 3]],
                         values[[2, 0, 5, 1, 4, 3]][:, ::-1, :])
    q = (rng.uniform(0, 360, 50), rng.uniform(-80, 80, 50),
         np.exp(rng.uniform(np.log(0.4), np.log(90), 50)))
    a, _ = ordered.evaluate(*q)
    b, _ = mixed.evaluate(*q)
    assert np.array_equal(a, b)  # same values gathered in the same order: exact


def test_constant_field_returns_the_constant_through_the_engine():
    lon, lat, p, values = small_grid(constant=250.0)
    field = GriddedField(lon, lat, p, values)
    plan = plan_at(52.0, 13.0, 40.0)
    out = sample_direct(plan, field, fine_grid=(9, 5, 7))
    assert abs(out["temperature"][0, 0] - 250.0) < CONST_TOL
    assert abs(out["temperature_simple"][0, 0] - 250.0) < CONST_TOL
    assert abs(out["on_grid_fraction"][0, 0] - 1.0) < SUM_TOL
    assert abs(out["valid_weight_fraction"][0, 0] - 1.0) < SUM_TOL


def test_longitude_wraps_across_the_dateline_on_a_global_grid():
    lon = np.arange(0.0, 360.0, 2.5)
    lat = np.arange(-90.0, 90.1, 2.5)
    p = np.array([100.0, 10.0])
    values = np.broadcast_to(200.0 + 10 * np.cos(np.deg2rad(lon))[None, None, :],
                             (2, lat.size, lon.size)).copy()
    field = GriddedField(lon, lat, p, values)
    assert field.periodic
    # the same place named east and west of the dateline
    a, on_a = field.evaluate(179.9, 30.0, 50.0)
    b, on_b = field.evaluate(-180.1, 30.0, 50.0)
    c, _ = field.evaluate(179.9 + 360.0, 30.0, 50.0)
    assert on_a and on_b
    assert abs(a - b) < 1e-12 and abs(a - c) < 1e-12  # float64 rounding of mod
    # between the last column (357.5) and the first (0 = 360)
    mid, on = field.evaluate(358.75, 30.0, 100.0)
    expected = 0.5 * (values[0, 0, 143] + values[0, 0, 0])
    # (latitude 30 is on a grid line: no latitude blend)
    assert on and abs(mid - expected) < 1e-12
    # and a negative longitude equivalent
    neg, _ = field.evaluate(-1.25, 30.0, 100.0)
    assert abs(neg - expected) < 1e-12


def test_dateline_blob_is_sampled_all_round():
    lon = np.arange(0.0, 360.0, 2.5)
    lat = np.arange(-90.0, 90.1, 2.5)
    p = np.array([100.0, 1.0, 0.1])
    values = np.full((3, lat.size, lon.size), 250.0)
    field = GriddedField(lon, lat, p, values)
    for lon0 in (179.99, -179.99, 180.0):
        out = sample_direct(plan_at(30.0, lon0, 40.0, azimuth=90.0), field,
                            fine_grid=(9, 5, 5))
        assert abs(out["on_grid_fraction"][0, 0] - 1.0) < SUM_TOL
        assert abs(out["temperature"][0, 0] - 250.0) < CONST_TOL


def test_regional_grid_edge_gives_partial_support_and_renormalised_value():
    lon = np.arange(0.0, 20.0 + 0.1, 1.0)
    lat = np.arange(40.0, 60.0 + 0.1, 1.0)
    p = np.array([100.0, 1.0, 0.1])
    field = linear_in_lon_field(lon, lat, p)
    assert not field.periodic
    fine_grid = (21, 9, 5)
    plan = plan_at(50.0, 19.0, 40.0, azimuth=90.0)  # long axis due east
    out = sample_direct(plan, field, fine_grid=fine_grid, extent_sigma=4.0)
    on_fraction = out["on_grid_fraction"][0, 0]
    assert 0.0 < on_fraction < 1.0
    assert abs(out["valid_weight_fraction"][0, 0] - on_fraction) < SUM_TOL
    # independent expectation: place the nodes, keep those on the grid, and
    # average the (exactly bilinear) field 200 + longitude with the weights
    t = template_of(plan, fine_grid)
    lat_n, lon_n = place_nodes(50.0, 19.0, 90.0, t.x[:, None], t.y[None, :])
    on = (lon_n >= 0) & (lon_n <= 20) & (lat_n >= 40) & (lat_n <= 60)
    w = t.wx[:, None] * t.wy[None, :]  # (the vertical axis is wholly on the grid)
    expected = np.sum((200.0 + lon_n) * w * on) / np.sum(w * on)
    assert abs(np.sum(w * on) - on_fraction) < 1e-12
    # tolerance 1e-9 K: exact for a field linear in longitude, up to rounding
    assert abs(out["temperature"][0, 0] - expected) < INTERP_TOL


def test_nan_cell_drops_the_nodes_that_use_it():
    lon = np.arange(0.0, 40.0 + 0.1, 1.0)
    lat = np.arange(30.0, 70.0 + 0.1, 1.0)
    p = np.array([100.0, 1.0, 0.1])
    clean = linear_in_lon_field(lon, lat, p)
    values = np.asarray(clean._values).copy()
    values[:, 20, 20] = np.nan  # the grid point at lat 50, lon 20, every level
    holed = GriddedField(lon, lat, p, values)
    # a point exactly on the NaN grid point: weight 1 on it, so no value
    v, on = holed.evaluate(20.0, 50.0, 10.0)
    assert on and np.isnan(v)
    # a point with only zero weight on it (on a neighbouring grid line) still has one
    v, on = holed.evaluate(21.0, 50.0, 10.0)
    assert abs(v - 221.0) < 1e-12
    plan = plan_at(50.0, 20.0, 40.0, azimuth=90.0)
    fine_grid = (9, 5, 5)
    out = sample_direct(plan, holed, fine_grid=fine_grid)
    assert out["valid_weight_fraction"][0, 0] < out["on_grid_fraction"][0, 0] - 1e-6
    assert np.isfinite(out["temperature"][0, 0])
    # the same nodes against scipy: its NaN propagation matches the rule for
    # nodes with non-zero weight on the NaN point
    t = template_of(plan, fine_grid)
    lat_n, lon_n = place_nodes(50.0, 20.0, 90.0, t.x[:, None], t.y[None, :])
    z_c = float(pressure_to_height(plan["pressure"].values[0, 0]))
    p_n = height_to_pressure(z_c + t.z)
    ref = RegularGridInterpolator((np.log(p[::-1]), lat, lon), values[::-1],
                                  bounds_error=False, fill_value=np.nan)
    grid = np.stack(np.broadcast_arrays(np.log(p_n)[None, None, :], lat_n[:, :, None],
                                        lon_n[:, :, None]), axis=-1)
    expected_values = ref(grid)  # NaN where a neighbour is NaN
    w = t.weights()
    has = ~np.isnan(expected_values)
    expected = np.sum(np.where(has, expected_values, 0) * w) / np.sum(w * has)
    assert abs(np.sum(w * has) - out["valid_weight_fraction"][0, 0]) < 1e-12
    assert abs(out["temperature"][0, 0] - expected) < INTERP_TOL


def test_zero_support_gives_nan_and_zero_fractions():
    lon = np.arange(0.0, 20.0 + 0.1, 1.0)
    lat = np.arange(40.0, 60.0 + 0.1, 1.0)
    p = np.array([100.0, 1.0, 0.1])
    field = linear_in_lon_field(lon, lat, p)
    out = sample_direct(plan_at(50.0, 100.0, 40.0), field, fine_grid=(9, 5, 5))
    assert np.isnan(out["temperature"][0, 0])
    assert np.isnan(out["temperature_simple"][0, 0])
    assert out["on_grid_fraction"][0, 0] == 0.0
    assert out["valid_weight_fraction"][0, 0] == 0.0


def test_centre_outside_the_vertical_range_has_no_value_though_blob_is_inside():
    lon, lat, p, values = small_grid(constant=250.0, pressure=np.array(
        [100.0, 10.0, 1.0]))
    field = GriddedField(lon, lat, p, values)
    # centre at 0.9 hPa (just above the top level, 1 hPa): outside; with a 12 km
    # FWHM vertical blob (sigma 5 km), nodes below the centre are inside
    plan = plan_at(30.0, 10.0, float(pressure_to_height(0.9)), vertical=12.0)
    assert abs(plan["pressure"].values[0, 0] - 0.9) < 1e-9
    out = sample_direct(plan, field, fine_grid=(5, 3, 9))
    assert out["on_grid_fraction"][0, 0] > 0.3  # part of the blob is inside
    assert np.isnan(out["temperature"][0, 0])
    assert np.isnan(out["temperature_simple"][0, 0])
    assert out["valid_weight_fraction"][0, 0] == 0.0
    # the same blob centred inside the range has a value
    inside = plan_at(30.0, 10.0, float(pressure_to_height(1.5)), vertical=12.0)
    assert abs(sample_direct(inside, field, fine_grid=(5, 3, 9))["temperature"][0, 0]
               - 250.0) < CONST_TOL


# time


def test_nearest_time_index_ties_go_to_the_earlier_step():
    t0 = np.datetime64("2007-01-01T00:00:00", "us")
    model = t0 + np.array([0, 6, 12]) * np.timedelta64(1, "h")
    obs = np.array([t0 + np.timedelta64(3, "h"),  # exactly half way: earlier
                    t0 + np.timedelta64(3, "h") + np.timedelta64(1, "us"),
                    t0 - np.timedelta64(5, "h"), t0 + np.timedelta64(30, "h"),
                    np.datetime64("NaT", "us")])
    # 5 h before the first step and 18 h after the last are beyond half the
    # 6 h interval at either end: not sampled (-1)
    assert nearest_time_index(model, obs).tolist() == [0, 1, -1, -1, -1]


def test_model_time_outputs():
    lon, lat, p, _ = small_grid()
    t0 = np.datetime64("2007-01-01T12:00:00", "us")  # the observation's start time
    times = np.array([t0 - np.timedelta64(3, "h"), t0 + np.timedelta64(3, "h")])
    values = np.stack([np.full((p.size, lat.size, lon.size), 250.0),
                       np.full((p.size, lat.size, lon.size), 260.0)])
    field = GriddedField(lon, lat, p, values, times)
    obs = make_obs(n_profiles=2, heights=np.array([40.0]))
    # profile 0 at t0 exactly half way (tie -> earlier, 250 K); profile 1 15 s later
    plan = make_plan(obs, characterisation(), line_of_sight=[0.0, 0.0])
    out = sample_direct(plan, field, fine_grid=(5, 3, 3))
    assert out["temperature"][0, 0] == pytest.approx(250.0, abs=CONST_TOL)
    assert out["temperature"][1, 0] == pytest.approx(260.0, abs=CONST_TOL)
    assert out["model_time"][0, 0] == times[0] and out["model_time"][1, 0] == times[1]
    assert out["model_time"].dtype == np.dtype("datetime64[us]")
    # model minus observation, in seconds: -3 h, and +3 h - 15 s (exact in float64)
    assert out["model_time_offset_seconds"][0, 0] == -10800.0
    assert out["model_time_offset_seconds"][1, 0] == 10800.0 - 15.0


def test_from_dataset_and_lazy_values():
    lon, lat, p, _ = small_grid()
    rng = np.random.default_rng(3)
    values = rng.normal(250, 5, (2, p.size, lat.size, lon.size))
    times = np.array(["2007-01-01T00:00", "2007-01-01T06:00"], dtype="datetime64[us]")
    ds = xr.Dataset({"temperature": (("time", "latitude", "pressure", "longitude"),
                                     values.transpose(0, 2, 1, 3))},
                    coords={"time": times, "latitude": lat, "pressure": p,
                            "longitude": lon}, attrs={"title": "a test model"})
    field = GriddedField.from_dataset(ds)
    direct = GriddedField(lon, lat, p, values, times)
    q = (np.array([10.0, 200.0]), np.array([20.0, -40.0]), np.array([5.0, 2.0]))
    for step in (0, 1):
        a, _ = field.evaluate(*q, time_index=step)
        b, _ = direct.evaluate(*q, time_index=step)
        assert np.array_equal(a, b)  # same data, same arithmetic
    assert field.description == "a test model"
    with pytest.raises(IndexError):
        field.values(5)


def test_analytic_field_on_a_fine_grid_is_close_to_the_analytic_sample():
    # cross-check of grid interpolation against the exact field: a long, smooth
    # wave (800 km horizontal, 20 km vertical) on a 1 degree grid with 0.5
    # scale-height spacing. Tolerance 0.03 K on a 2 K wave: bilinear error
    # (k h)^2 / 8 = (0.0079 * 111)^2 / 8 = 0.1 of the amplitude is too crude, so
    # the grid is 0.25 degree: (0.0079 * 28)^2 / 8 = 6e-3, and log-p linear
    # interpolation over 1 km levels: (0.31 * 1)^2 / 8 = 1.2e-2 of 2 K.
    wave = PlaneWave(2.0, 2 * np.pi / 800.0, 0.0, 2 * np.pi / 20.0, 0.3, 50.0, 10.0,
                     40.0)
    exact = synthetic_field([wave], background=250.0)
    lon = np.arange(0.0, 30.0 + 1e-9, 0.25)
    lat = np.arange(40.0, 60.0 + 1e-9, 0.25)
    p = height_to_pressure(np.arange(25.0, 56.0, 1.0))
    grid = field_on_grid(exact, lon, lat, p)
    plan = plan_at(50.0, 10.0, 40.0, azimuth=75.0, vertical=3.0)
    a = sample_direct(plan, exact, fine_grid=(15, 7, 9))["temperature"][0, 0]
    b = sample_direct(plan, grid, fine_grid=(15, 7, 9))["temperature"][0, 0]
    assert abs(a - b) < 0.03


def test_a_point_on_a_grid_node_ignores_a_nan_neighbour_after_rounding():
    # a 0.2-degree latitude axis built by multiplication, stored north to south:
    # the fractional index of a node came out 1e-14 off, so the NaN in the next
    # row had a non-zero weight and the node had no value
    lon = np.arange(-90.0, -60.0, 0.25)
    lat = (round(-34.72415889222597 / 0.2) * 0.2 + np.arange(-66, 67) * 0.2)[::-1]
    j, i = int(np.argmin(np.abs(lat + 35.2))), int(np.argmin(np.abs(lon + 76.0)))
    for dj in (-1, 1):
        values = np.full((3, lat.size, lon.size), 250.0)
        values[:, j + dj, i] = np.nan
        field = GriddedField(lon, lat, [1.0, 3.0, 10.0], values)
        _, weights, _ = field.horizontal_stencil(lon[i], lat[j])
        assert np.count_nonzero(weights) == 1
        value, on = field.evaluate(lon[i], lat[j], 3.0)
        assert on and abs(float(value) - 250.0) < CONST_TOL
