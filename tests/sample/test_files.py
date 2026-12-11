"""Sampling plans and weight tables saved to netCDF and loaded back (files.py).

Round trips are exact: every array of a loaded plan or table equals the
original bit for bit, so results computed from them are identical (compared
with assert_array_equal, or to 1e-10 K where a different method is the
reference, as in test_methods.py).
"""

import netCDF4
import numpy as np
import pytest
import xarray as xr
from builders import make_obs
from test_hybrid import (
    II,
    JJ,
    PS,
    column_pressure,
    hybrid_field,
    linear_values,
    plan_at,
)
from test_methods import NODES, characterisation, global_field, plan_for
from test_time_linear import stepped_field

from atmosgw.sample.characterisation import read_characterisation
from atmosgw.sample.engine import sample_direct
from atmosgw.sample.fields import synthetic_field
from atmosgw.sample.files import (
    FILE_VERSION,
    WEIGHTS_VERSION,
    load_plan,
    load_weights,
    save_plan,
    save_weights,
)
from atmosgw.sample.output import sample_model
from atmosgw.sample.plan import make_plan
from atmosgw.sample.weights import apply_weights, build_weights


def assert_tables_equal(a, b):
    for name in ("kind", "separable_index", "exception_index", "dependent", "simple_on",
                 "simple_dependent", "on_grid_fraction",
                 "valid_weight_fraction", "step", "model_time",
                 "model_time_offset_seconds"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)
    for name in ("h", "v", "w", "simple_w"):
        x, y = getattr(a, name), getattr(b, name)
        assert x.shape == y.shape, name
        np.testing.assert_array_equal(x.toarray(), y.toarray(), err_msg=name)
    assert a.settings == b.settings and a.shape == b.shape
    assert a.grid_hash == b.grid_hash and a.plan_hash == b.plan_hash
    assert sorted(a.dependence) == sorted(b.dependence)
    for t in a.dependence:
        np.testing.assert_array_equal(a.dependence[t][0], b.dependence[t][0])
        assert a.dependence[t][1] == b.dependence[t][1]
    if a.fixed_mask is None:
        assert b.fixed_mask is None
    else:
        np.testing.assert_array_equal(a.fixed_mask, b.fixed_mask)
    xr.testing.assert_identical(a.plan, b.plan)


def assert_same_dtypes(a, b):
    """Identical (xarray) and every variable of the same dtype, which
    assert_identical does not check."""
    xr.testing.assert_identical(a, b)
    for name in a.variables:
        assert a[name].dtype == b[name].dtype, name


def test_nanosecond_times_strings_and_a_file_dimension_round_trip(tmp_path):
    """Observations read back from a file have datetime64[ns] times; the list
    of original files is a fixed-width string array on its own dimension.
    The plan keeps both dtypes, and the output from the plan equals the output
    from the observations; the recorded characterisation hash is the plan's."""
    obs = make_obs(n_profiles=3, heights=np.array([30.0, 40.0, 50.0]))
    obs["time"] = obs["time"].astype("datetime64[ns]")
    obs["original_files"] = (("file",), np.array(["a_2007d001.he5", "b.he5"]))
    hirdls = "HIRDLS-TEMPERATURE-gaussian/2"
    plan = make_plan(obs, hirdls)
    path = tmp_path / "plan.nc"
    save_plan(plan, path)
    loaded = load_plan(path)
    assert_same_dtypes(plan, loaded)
    assert loaded["observation_time"].dtype == np.dtype("datetime64[ns]")
    model = synthetic_field([], background=lambda z: 250.0 - 0.5 * z)
    from_obs = sample_model(obs, model, hirdls, fine_grid=(9, 5, 7))
    assert_same_dtypes(from_obs, sample_model(loaded, model, None, fine_grid=(9, 5, 7)))
    # a mapping with the same id (no file hash): the plan's hash is recorded
    mapping = dict(read_characterisation(hirdls), sha256="")
    out = sample_model(loaded, model, mapping, fine_grid=(9, 5, 7))
    assert out.attrs["characterisation_sha256"] == plan.attrs["characterisation_sha256"]
    assert out.attrs["characterisation_sha256"] != ""


def test_a_plan_round_trips_exactly(tmp_path):
    obs = make_obs(n_profiles=5)
    obs["time"][2, 3] = np.datetime64("NaT", "us")  # an invalid measurement survives
    plan = make_plan(obs, characterisation())
    path = tmp_path / "plan.nc"
    save_plan(plan, path)
    loaded = load_plan(path)
    assert_same_dtypes(plan, loaded)
    assert not loaded["valid"].values[2, 3]
    field = global_field()
    a = sample_direct(plan, field, fine_grid=NODES)["temperature"]
    b = sample_direct(loaded, field, fine_grid=NODES)["temperature"]
    np.testing.assert_array_equal(a, b)


def test_sample_model_from_a_saved_plan_equals_sampling_the_observations(tmp_path):
    obs = make_obs(n_profiles=4, heights=np.array([30.0, 40.0, 50.0]))
    char = characterisation()
    model = synthetic_field([], background=lambda z: 250.0 - 0.5 * z)
    path = tmp_path / "plan.nc"
    save_plan(make_plan(obs, char), path)
    plan = load_plan(path)
    from_obs = sample_model(obs, model, char, fine_grid=(9, 5, 7))
    from_plan = sample_model(plan, model, char, fine_grid=(9, 5, 7))
    assert_same_dtypes(from_obs, from_plan)
    # the characterisation may be left to the plan (found by its id: a file)
    hirdls = "HIRDLS-TEMPERATURE-gaussian/2"
    save_plan(make_plan(obs, hirdls), path)
    xr.testing.assert_identical(
        sample_model(obs, model, hirdls, fine_grid=(9, 5, 7)),
        sample_model(load_plan(path), model, None, fine_grid=(9, 5, 7)))
    # but a different one is refused, as is a plan without the observations
    other = characterisation()
    other["id"] = "OTHER-test/1"
    with pytest.raises(ValueError, match="made with characterisation"):
        sample_model(plan, model, other, fine_grid=(9, 5, 7))
    stripped = plan.drop_vars([v for v in plan.variables
                               if str(v).startswith("observation_")])
    with pytest.raises(ValueError, match="does not carry"):
        sample_model(stripped, model, char, fine_grid=(9, 5, 7))


def test_files_of_another_kind_or_version_are_refused(tmp_path):
    plan = make_plan(make_obs(n_profiles=2), characterisation())
    path = tmp_path / "plan.nc"
    save_plan(plan, path)
    with pytest.raises(ValueError, match="not a weight_table_file"):
        load_weights(path)
    with netCDF4.Dataset(path, "a") as ds:
        ds.file_version = FILE_VERSION + 1
    with pytest.raises(ValueError, match="file_version"):
        load_plan(path)


def test_a_table_with_a_non_separable_fixed_mask_round_trips_and_applies(tmp_path):
    """The test the plan asks for: a table built with a fixed mask whose rows
    are exception rows, saved, reloaded and applied to a non-constant field,
    equals the direct method on that field (hybrid levels: the rows depend on
    the surface pressure, so the dependence record is round-tripped too)."""
    values = linear_values(PS)
    plan = plan_at([28.0, 33.0, 40.0], n=1)
    clean = hybrid_field(values=values)
    from test_hybrid import stencil_of
    lat0, lon0 = (float(plan[n][0, 1]) for n in ("latitude", "longitude"))
    j, i = max(stencil_of(lon0, lat0), key=lambda s: s[2])[:2]
    p0 = float(plan["pressure"][0, 1])
    k = int(np.argmin(np.abs(column_pressure(PS)[:, j, i] - p0)))
    holed_values = values.copy()
    holed_values[k, j, i] = np.nan
    mask = ~np.isnan(holed_values.reshape(values.shape[0], -1))
    table = build_weights(plan, clean, fine_grid=NODES, fixed_mask=mask)
    assert table.counts["exception"] >= 1 and table.dependent.any()
    path = tmp_path / "table.nc"
    table.save(path)
    loaded = load_weights(path)
    assert_tables_equal(table, loaded)
    # a different, non-constant field on the same grid and surface pressure
    other = hybrid_field(values=values + 3.0 * np.sin(np.arange(values.size)
                                                       ).reshape(values.shape))
    other_holed = hybrid_field(values=np.where(np.isnan(holed_values), np.nan,
                                               other._values))
    np.testing.assert_array_equal(apply_weights(table, other)["temperature"],
                                  apply_weights(loaded, other)["temperature"])
    direct = sample_direct(plan, other_holed, fine_grid=NODES)
    np.testing.assert_allclose(apply_weights(loaded, other)["temperature"],
                               direct["temperature"], rtol=0, atol=1e-10,
                               equal_nan=True)
    # and the loaded table still refuses a different surface pressure
    moved = hybrid_field(900.0 + 120.0 * (-1.0) ** (II + JJ + 1), values=values)
    with pytest.raises(ValueError, match="surface pressure"):
        apply_weights(loaded, moved)


def test_a_linear_time_table_round_trips(tmp_path):
    field, values, p = stepped_field()
    plan = plan_for((45.0, -10.0), n=4, bearing=50.0)
    table = build_weights(plan, field, fine_grid=NODES, time="linear")
    path = tmp_path / "linear.nc"
    table.save(path)
    loaded = load_weights(path)
    assert_tables_equal(table, loaded)
    assert_tables_equal(table.after, loaded.after)
    for name in ("time_before", "time_after", "time_fraction"):
        np.testing.assert_array_equal(getattr(table, name), getattr(loaded, name))
    a, b = apply_weights(table, field), apply_weights(loaded, field)
    for name in a:
        np.testing.assert_array_equal(np.asarray(a[name]), np.asarray(b[name]),
                                      err_msg=name)


def test_a_table_whose_plan_does_not_match_its_hash_is_refused(tmp_path):
    plan = plan_for((45.0, -10.0), n=3, bearing=50.0)
    table = build_weights(plan, global_field(), fine_grid=NODES)
    table.plan_hash = "0" * 64  # as if the stored plan had been edited
    path = tmp_path / "bad.nc"
    table.save(path)
    with pytest.raises(ValueError, match="plan hash"):
        load_weights(path)


def test_old_weight_tables_are_refused_with_a_rebuild_message(tmp_path):
    table = build_weights(plan_for((45.0, 12.0), n=2), global_field(), fine_grid=NODES)
    path = tmp_path / "table.nc"
    save_weights(table, path)
    assert WEIGHTS_VERSION == 2
    with netCDF4.Dataset(path, "a") as ds:
        ds.file_version = 1
    with pytest.raises(ValueError, match="rebuild it"):
        load_weights(path)
