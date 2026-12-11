"""The three methods (direct, factored, weight table) against each other.

They evaluate the same discrete sum, so they agree to rounding. Tolerances:

- temperature and temperature_simple: 1e-10 K. The values are about 250 K and
  each result is a sum of a few thousand products of weights (summing to 1)
  and values, accumulated in different orders by the methods; float64 rounding
  of such a sum is about 1e-13 K, so 1e-10 K is 1000 times rounding and far
  below any real error (a wrong node or weight changes results by 1e-3 K or
  more on these fields);
- fractions of weight: 1e-12 (sums of the same weights in different orders);
- weight sums of table rows: 1e-12.
"""

import json

import numpy as np
import pytest
import xarray as xr
from builders import make_obs

from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.sample.engine import sample_direct, sample_factored
from atmosgw.sample.fields import (
    GriddedField,
    PlaneWave,
    field_on_grid,
    synthetic_field,
)
from atmosgw.sample.output import sample_model
from atmosgw.sample.plan import make_plan
from atmosgw.sample.weights import apply_weights, build_weights, grid_hash

T_TOL = 1e-10  # K, see the module docstring
F_TOL = 1e-12
NODES = (11, 5, 9)
LOS = [0.0, 37.0, 90.0, 227.0]


def characterisation(vertical=3.0):
    return {"id": "METHODS-test/1", "instrument": "METHODS", "product": "temperature",
            "kernel": "gaussian", "sha256": "",
            "widths_fwhm_km": {"along": 150.0, "across": 20.0, "vertical": vertical},
            "line_of_sight": {"rule": "file_variable",
                              "variable": "ViewDirectionAtNominalAltitude"},
            "sources": {k: "test" for k in ("along", "across", "vertical",
                                            "line_of_sight")}}


def analytic():
    wave = PlaneWave(3.0, 2 * np.pi / 400.0 * 0.6, 2 * np.pi / 400.0 * 0.8,
                     2 * np.pi / 10.0, 0.5, 45.0, -10.0, 40.0)
    return synthetic_field([wave], background=lambda z: 250.0 - 0.5 * z)


def grid_field(lon, lat, top_km=65.0, times=None):
    p = height_to_pressure(np.arange(15.0, top_km + 0.1, 2.5))
    return field_on_grid(analytic(), lon, lat, p, times)


def global_field(**kw):
    return grid_field(np.arange(0.0, 360.0, 2.5), np.arange(-90.0, 90.1, 2.5), **kw)


def regional_field(**kw):
    return grid_field(np.arange(-30.0, 10.1, 2.5), np.arange(30.0, 70.1, 2.5), **kw)


def plan_for(start, bearing=60.0, heights=(25.0, 32.0, 40.0, 47.0), n=4,
             spacing=150.0, vertical=3.0, los=None):
    obs = make_obs(n_profiles=n, spacing_km=spacing, start=start, bearing=bearing,
                   heights=np.array(heights))
    return make_plan(obs, characterisation(vertical),
                     line_of_sight=LOS[:n] if los is None else los)


def assert_same(a, b):
    for key in ("temperature", "temperature_simple"):
        np.testing.assert_allclose(a[key], b[key], rtol=0, atol=T_TOL, equal_nan=True,
                                   err_msg=key)
    for key in ("on_grid_fraction", "valid_weight_fraction",
                "model_time_offset_seconds"):
        np.testing.assert_allclose(a[key], b[key], rtol=0, atol=F_TOL, equal_nan=True,
                                   err_msg=key)
    assert np.array_equal(a["model_time"].astype(np.int64),
                          b["model_time"].astype(np.int64))


def all_routes(plan, field, **kw):
    kw = {"fine_grid": NODES, **kw}
    direct = sample_direct(plan, field, **kw)
    factored = sample_factored(plan, field, **kw)
    table = build_weights(plan, field, **kw)
    return direct, factored, apply_weights(table, field), table


@pytest.mark.parametrize("make_field, start", [
    (global_field, (45.0, -10.0)), (global_field, (80.0, 170.0)),
    (regional_field, (50.0, -10.0)),
])
def test_routes_agree_on_a_non_constant_field(make_field, start):
    field = make_field()
    plan = plan_for(start, bearing=50.0)
    direct, factored, applied, table = all_routes(plan, field)
    assert_same(direct, factored)
    assert_same(direct, applied)
    # the test is not vacuous: the field varies by several K over the blobs and
    # every measurement has a value
    assert np.isfinite(direct["temperature"]).all()
    assert np.ptp(direct["temperature"]) > 5.0
    assert (np.abs(direct["temperature"] - direct["temperature_simple"]) > 1e-3).any()
    assert table.counts["separable"] == plan["valid"].values.sum()


def test_routes_agree_with_model_times():
    t0 = np.datetime64("2007-01-01T12:00:00", "us")
    times = np.array([t0 - np.timedelta64(2, "h"), t0 + np.timedelta64(2, "h")])
    base = global_field()
    values = np.stack([np.asarray(base._values), np.asarray(base._values) + 5.0])
    field = GriddedField(base.longitude, base.latitude, base.pressure, values, times)
    plan = plan_for((45.0, -10.0))
    # profile 0 is at t0, exactly half way between the two steps: the tie goes to
    # the earlier step; profiles 1-3 (15 s apart) are nearer the later one
    direct, factored, applied, _ = all_routes(plan, field)
    assert_same(direct, factored)
    assert_same(direct, applied)
    assert np.all(direct["model_time"][0] == times[0])
    assert np.all(direct["model_time"][1:] == times[1])
    assert np.all(direct["model_time_offset_seconds"][0] == -7200.0)
    assert np.ptp(direct["temperature"][0] - direct["temperature"][1]) > 0


def test_separable_clipping_stays_factored_and_equals_direct():
    # regional grid edge (south-east corner) and a blob reaching above the top
    # level (50 km): partial support in both directions
    field = regional_field(top_km=50.0)
    plan = plan_for((31.0, 8.5), bearing=45.0, spacing=100.0,
                    heights=(30.0, 44.0, 48.0, 49.5), n=4)
    direct, factored, applied, table = all_routes(plan, field)
    assert_same(direct, factored)
    assert_same(direct, applied)
    on = direct["on_grid_fraction"]
    assert np.nanmin(on) < 0.99 and np.nanmax(on) > 0.01  # partial support exists
    assert np.nanmin(direct["valid_weight_fraction"]) < 0.99
    # rows with support stay separable: no exception rows were needed
    assert table.counts["exception"] == 0
    assert table.counts["separable"] > 0
    # no NaN field values here: valid weight equals on-grid weight
    valid = direct["valid_weight_fraction"]
    np.testing.assert_allclose(valid[on > 0], on[on > 0], rtol=0, atol=F_TOL)


def test_zero_support_and_the_centre_rule_in_every_route():
    field = regional_field(top_km=50.0)
    plan = plan_for((50.0, 100.0), n=2)  # far east of the region: no support
    direct, factored, applied, table = all_routes(plan, field)
    for result in (direct, factored, applied):
        assert np.isnan(result["temperature"]).all()
        assert np.isnan(result["temperature_simple"]).all()
        assert np.all(result["on_grid_fraction"] == 0)
        assert np.all(result["valid_weight_fraction"] == 0)
    assert table.counts["unsupported"] == 8
    # centre pressure above the top level: no value, though part of the blob is in
    plan = plan_for((50.0, -10.0), heights=(51.0, 40.0, 30.0, 52.0), n=1, vertical=12.0)
    direct, factored, applied, table = all_routes(plan, field)
    assert np.isnan(direct["temperature"][0, [0, 3]]).all()
    assert np.isfinite(direct["temperature"][0, [1, 2]]).all()
    assert direct["on_grid_fraction"][0, 0] > 0.1
    assert_same(direct, factored)
    assert_same(direct, applied)
    assert table.counts["unsupported"] == 2


def test_table_rows_sum_to_one_and_are_non_negative():
    field = regional_field(top_km=50.0)
    plan = plan_for((31.0, 8.5), bearing=45.0, heights=(30.0, 44.0, 48.0), n=4,
                    spacing=100.0)
    table = build_weights(plan, field, fine_grid=NODES)
    assert table.counts["separable"] > 0
    for matrix in (table.h, table.v):
        assert np.abs(np.asarray(matrix.sum(axis=1)).ravel() - 1).max() < 1e-12
        assert matrix.data.min() > 0
    assert table.nnz > 0 and table.nbytes > 0
    assert table.grid_hash and table.plan_hash


def test_table_refuses_a_different_grid():
    plan = plan_for((45.0, -10.0))
    field = global_field()
    table = build_weights(plan, field, fine_grid=NODES)
    other = grid_field(np.arange(0.0, 360.0, 5.0), np.arange(-90.0, 90.1, 5.0))
    with pytest.raises(ValueError, match="grid"):
        apply_weights(table, other)
    shifted = grid_field(np.arange(1.0, 361.0, 2.5), np.arange(-90.0, 90.1, 2.5))
    with pytest.raises(ValueError, match="grid"):
        apply_weights(table, shifted)
    # a bare array is refused: its layout cannot be checked against the table
    with pytest.raises(TypeError, match="GriddedField"):
        apply_weights(table, np.asarray(field.values()).copy())


def test_factored_refuses_non_gridded_fields():
    plan = plan_for((45.0, -10.0))
    with pytest.raises(TypeError, match="GriddedField"):
        sample_factored(plan, analytic(), fine_grid=NODES)


def test_every_route_refuses_a_non_limb_vertical_viewing_angle(monkeypatch):
    plan = plan_for((45.0, -10.0))
    tilted = plan.copy()
    tilted["vertical_viewing_angle"] = tilted["vertical_viewing_angle"] + 10.0
    field = global_field()
    table = build_weights(plan, field, fine_grid=NODES)
    for call in (lambda: sample_direct(tilted, field, fine_grid=NODES),
                 lambda: sample_direct(tilted, analytic(), fine_grid=NODES),
                 lambda: sample_factored(tilted, field, fine_grid=NODES),
                 lambda: build_weights(tilted, field, fine_grid=NODES)):
        with pytest.raises(NotImplementedError, match="vertical_viewing_angle"):
            call()
    # sample_model too, whichever method: the plan it builds is given an angle
    import atmosgw.sample.output as output
    real_make_plan = output.make_plan

    def tilted_plan(*args, **kwargs):
        p = real_make_plan(*args, **kwargs)
        p["vertical_viewing_angle"] = p["vertical_viewing_angle"] + 10.0
        return p

    monkeypatch.setattr(output, "make_plan", tilted_plan)
    obs = make_obs(n_profiles=2, heights=np.array([30.0, 40.0]), start=(45.0, -10.0))
    for method in ("direct", "factored", "table", "auto"):
        with pytest.raises(NotImplementedError, match="vertical_viewing_angle"):
            sample_model(obs, field, characterisation(), method=method, fine_grid=NODES)
    assert table.counts["separable"] > 0  # the untilted plan still works


def test_nan_field_value_makes_factored_use_the_node_level_rule():
    field = global_field()
    values = np.asarray(field.values()).copy()
    plan = plan_for((45.0, -10.0))
    # a NaN at the grid cell nearest the second measurement's centre
    lat_i = int(np.argmin(np.abs(field.latitude - plan["latitude"].values[1, 1])))
    lon_now = plan["longitude"].values[1, 1] % 360
    lon_i = int(np.argmin(np.abs(field.longitude - lon_now)))
    k = int(np.argmin(np.abs(field.pressure - plan["pressure"].values[1, 1])))
    values[k, lat_i * field.longitude.size + lon_i] = np.nan
    holed = type(field)(field.longitude, field.latitude, field.pressure,
                        values.reshape(field.pressure.size, field.latitude.size,
                                       field.longitude.size))
    direct = sample_direct(plan, holed, fine_grid=NODES)
    factored = sample_factored(plan, holed, fine_grid=NODES)
    assert_same(direct, factored)
    on_grid, valid = direct["on_grid_fraction"], direct["valid_weight_fraction"]
    assert valid[1, 1] < on_grid[1, 1] - 1e-6
    assert np.isfinite(direct["temperature"]).all()


def test_sample_model_routes_give_the_same_dataset():
    obs = make_obs(n_profiles=3, heights=np.array([25.0, 35.0, 45.0]),
                   start=(45.0, -10.0))
    obs["ViewDirectionAtNominalAltitude"] = (("profile",), np.array([0.0, 37.0, 90.0]))
    field = global_field()
    results = {method: sample_model(obs, field, characterisation(), method=method,
                                   fine_grid=NODES)
               for method in ("direct", "factored", "table", "auto")}
    reference = results["direct"]
    for method, ds in results.items():
        options = json.loads(ds.attrs["options"])
        assert options["method"] == method
        assert options["method_used"] == ("factored" if method == "auto" else method)
        assert set(ds.variables) == set(reference.variables)
        for name in reference.variables:
            a, b = reference[name].values, ds[name].values
            if a.dtype == np.float32:
                # one float32 ulp at 250 K is 3.05e-5 K: methods differing by 1e-12 K
                # can round differently in rare cases
                np.testing.assert_allclose(a, b, rtol=0, atol=4e-5, equal_nan=True,
                                           err_msg=name)
            elif a.dtype.kind == "f":
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-10, equal_nan=True,
                                           err_msg=name)
            else:
                if a.dtype.kind == "M":
                    a, b = a.astype(np.int64), b.astype(np.int64)
                assert np.array_equal(a, b), name
        for key in reference.attrs:
            if key != "options":
                assert reference.attrs[key] == ds.attrs[key], key
    assert isinstance(results["auto"], xr.Dataset)
    with pytest.raises(ValueError, match="method"):
        sample_model(obs, field, characterisation(), method="weights")


def test_grids_that_trade_an_axis_value_have_different_identities():
    # 13 lon x 12 lat and 12 lon x 13 lat with the same axis values in sequence:
    # their concatenated axes hashed the same, so a table built on one was
    # applied to the other (1.2 K wrong, unflagged)
    a = grid_field(np.arange(0, 30.1, 2.5), np.arange(32.5, 60.1, 2.5))
    b = grid_field(np.arange(0, 27.6, 2.5), np.arange(30.0, 60.1, 2.5))
    assert grid_hash(a) != grid_hash(b)
    table = build_weights(plan_for((45.0, 12.0), n=2, bearing=50.0), a,
                          fine_grid=NODES)
    with pytest.raises(ValueError):
        apply_weights(table, b)
