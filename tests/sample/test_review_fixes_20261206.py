"""Fixes from the 2026-12-06 review: the table route's memory settings, the
model's time coverage (nearest time), the gridding rules of the sampled
model's diagnostics, and the common-support recipe of docs/usage.md.
"""

import warnings

import numpy as np
import pytest
from builders import make_obs, make_swath, small_grid

import atmosgw.sample.output as output
from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.data import states, validate
from atmosgw.curate.grid import grid_limb_sounders, grid_nadir_sounders
from atmosgw.sample.engine import nearest_time_index
from atmosgw.sample.fields import synthetic_field
from atmosgw.sample.fields.gridded import GriddedField
from atmosgw.sample.output import sample_model

H = np.timedelta64(1, "h")
US = np.timedelta64(1, "us")


def characterisation():
    return {"id": "REVIEW-test/1", "instrument": "REVIEW", "product": "temperature",
            "kernel": "gaussian", "sha256": "ab" * 32,
            "widths_fwhm_km": {"along": 150.0, "across": 20.0, "vertical": 4.0},
            "line_of_sight": {"rule": "file_variable",
                              "variable": "ViewDirectionAtNominalAltitude"},
            "sources": {k: "test" for k in ("along", "across", "vertical",
                                            "line_of_sight")}}


def gridded(times=None, value=250.0):
    lon, lat, pressure, values = small_grid(
        pressure=height_to_pressure(np.arange(0.0, 81.0, 4.0)), constant=value)
    if times is not None:
        values = np.repeat(values[None], len(times), axis=0)
    return GriddedField(lon, lat, pressure, values, times)


# 1.1 the table route passes the memory settings to both stages


def test_table_route_passes_memory_settings_to_apply_weights(monkeypatch):
    seen = {}
    real = output.apply_weights

    def spy(table, field, **kwargs):
        seen.update(kwargs)
        return real(table, field, **kwargs)

    monkeypatch.setattr(output, "apply_weights", spy)
    sample_model(make_obs(n_profiles=3), gridded(), characterisation(),
                 method="table", fine_grid=(5, 3, 3), memory_budget=123_456_789,
                 batch_points=500)
    assert seen == {"memory_budget": 123_456_789, "batch_points": 500}


# 1.5 nearest time: half the local interval beyond each end


def test_nearest_time_coverage_uses_the_local_interval_at_each_end():
    t0 = np.datetime64("2007-01-01T00:00:00", "us")
    model = t0 + np.array([0, 6, 7]) * H  # (irregular: 6 h, then 1 h)
    obs = np.array([t0 - 3 * H, t0 - 3 * H - US,           # first half interval 3 h
                    t0 + 7 * H + 30 * 60 * 10**6 * US,     # last half interval 0.5 h
                    t0 + 7 * H + 30 * 60 * 10**6 * US + US,
                    t0 + 4 * H, np.datetime64("NaT", "us")])
    assert nearest_time_index(model, obs).tolist() == [0, -1, 2, -1, 1, -1]
    # one step: a snapshot, used for every time
    assert nearest_time_index(model[:1], obs[:4]).tolist() == [0, 0, 0, 0]


def test_measurements_outside_the_coverage_are_not_sampled():
    obs = make_obs(n_profiles=3)  # 12:00:00, 12:00:15, 12:00:30
    t = np.datetime64("2007-01-01T12:00:10", "us")
    field = gridded(np.array([t - 20 * US * 10**6, t]))  # 20 s apart: reach 10 s
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # (two steps: no snapshot warning)
        out = sample_model(obs, field, characterisation(), fine_grid=(5, 3, 3))
    value = out["temperature"].values
    # 12:00:30 is 20 s after the last step, beyond its 10 s: NaN
    assert np.isfinite(value[:2]).all() and np.isnan(value[2]).all()
    assert states.has_state(out["temperature_flag"].values[2], "not_computed").all()
    validate(out, "profile")
    # linear time already refused those; MATLAB mode keeps MATLAB's rule
    matlab = sample_model(obs, field, characterisation(), matlab_compat=True,
                          fine_spacing=(50.0, 10.0, 1 / 20))
    assert np.isfinite(matlab["temperature"].values[2]).any()


def test_a_single_step_model_warns_once_if_times_differ():
    obs = make_obs(n_profiles=3)
    char = characterisation()
    with pytest.warns(UserWarning, match="single time step") as caught:
        out = sample_model(obs, gridded(np.array(["2007-01-02T00:00"],
                                                 dtype="datetime64[us]")), char,
                           fine_grid="auto")
    assert sum("single time step" in str(w.message) for w in caught) == 1
    assert np.isfinite(out["temperature"].values).all()  # (a snapshot: sampled)
    same = np.array([obs["time"].values[0, 0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sample_model(obs.isel(profile=[0]), gridded(same), char, fine_grid=(5, 3, 3))


# 1.3 the sampled model's diagnostics, gridded by fixed rules


def test_limb_diagnostics_have_fixed_gridding_rules():
    """Native levels every 1 km (18-60 km); the default grid, every 0.5 km,
    has every other height on a native level and the rest half way."""
    obs = make_obs(n_profiles=2, heights=np.arange(18.0, 60.5, 1.0))
    obs_g = grid_limb_sounders(obs)
    sampled = sample_model(obs, synthetic_field([], background=250.0),
                           characterisation(), fine_grid=(5, 3, 3))
    n = obs.sizes["level"]
    fraction = np.where(np.arange(n) % 2 == 0, 1.0, 0.75)  # (not whole: 0.75)
    angle = np.where(np.arange(n) % 2 == 0, 359.5, 0.5)
    offset = np.where(np.arange(n) % 2 == 0, 1.5, 2.5)  # (not whole)
    for name, value in (("valid_weight_fraction", fraction),
                        ("on_grid_fraction", fraction),
                        ("horizontal_viewing_angle", angle),
                        ("model_time_offset_seconds", offset)):
        sampled[name].values[:] = np.broadcast_to(value, sampled[name].shape)
    model_g = grid_limb_sounders(sampled, like=obs_g)
    on_level = np.arange(model_g.sizes["level"]) % 2 == 0
    for name in ("valid_weight_fraction", "on_grid_fraction"):
        g = model_g[name].values
        np.testing.assert_array_equal(g[:, on_level], np.broadcast_to(
            fraction, (2, n)))  # (a native level: its own value)
        np.testing.assert_array_equal(g[:, ~on_level], 0.75)  # (the smaller)
    for name, value in (("horizontal_viewing_angle", angle),
                        ("model_time_offset_seconds", offset)):
        g = model_g[name].values
        assert np.isin(g, value).all(), name  # (native values only: nearest)
        np.testing.assert_array_equal(g[:, on_level], np.broadcast_to(value, (2, n)))


@pytest.mark.slow
def test_nadir_viewing_angles_and_time_offset_are_gridded_by_nearest():
    obs = make_swath(n_rows=6, product="3d")
    field = GriddedField(np.arange(0.0, 360.0, 0.5), np.arange(-90.0, 90.1, 0.5),
                         height_to_pressure(np.arange(0.0, 101.0, 2.0)),
                         np.full((51, 361, 720), 250.0))
    sampled = sample_model(obs, field, "airs-3d")
    model_g = grid_nadir_sounders(sampled, like=grid_nadir_sounders(obs))
    for name in ("horizontal_viewing_angle", "vertical_viewing_angle",
                 "model_time_offset_seconds"):
        g = model_g[name].values
        assert np.isin(g[np.isfinite(g)], sampled[name].values).all(), name


# 1.2 the common-support recipe (docs/usage.md)


def test_common_support_recipe_masks_both_and_still_validates():
    obs = make_obs(n_profiles=3)
    hole = np.zeros(obs["temperature"].shape, dtype=bool)
    hole[1, 5] = True  # observed NaN, geolocation valid
    obs["temperature"].values[hole] = np.nan
    states.set_state(obs["temperature_flag"].values, hole, "missing")
    obs_g = grid_limb_sounders(obs)
    sampled = sample_model(obs, synthetic_field([], background=250.0),
                           characterisation(), fine_grid=(5, 3, 3))
    sampled["temperature"].values[2, 30] = np.nan  # model NaN, observation valid
    model_g = grid_limb_sounders(sampled, like=obs_g)
    before_obs = np.isnan(obs_g["temperature"].values)
    before_model = np.isnan(model_g["temperature"].values)
    assert (before_obs != before_model).any()  # (like= alone: different support)

    # the recipe, as in docs/usage.md
    name = "temperature"
    gone = np.isnan(obs_g[name].values) | np.isnan(model_g["temperature"].values)
    no_value_bits = sum(s.bit for s in states.STATES if s.no_value)
    for ds, var in ((obs_g, name), (model_g, "temperature")):
        ds[var] = ds[var].where(~gone)
        flag = ds[f"{var}_flag"].values.copy()
        flag[gone] &= no_value_bits
        states.set_state(flag, gone & ~states.no_value_mask(flag), "missing")
        ds[f"{var}_flag"] = ds[f"{var}_flag"].copy(data=flag)
        if f"{var}_uncertainty" in ds:  # (the format: NaN where the value is)
            ds[f"{var}_uncertainty"] = ds[f"{var}_uncertainty"].where(~gone)

    assert np.array_equal(gone, before_obs | before_model)
    for ds in (obs_g, model_g):
        assert np.array_equal(np.isnan(ds["temperature"].values), gone)
        assert np.array_equal(states.no_value_mask(ds["temperature_flag"].values),
                              gone)
        assert not states.has_state(ds["temperature_flag"].values[gone],
                                    "derived").any()
        validate(ds, "profile")
