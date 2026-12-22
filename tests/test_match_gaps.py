"""match_gaps: the same gaps and flags in both Datasets, inputs unchanged,
refusals, the result equal to the masking recipe it replaced (docs/usage.md
before 2026-12-22), and a 2-D swath whose two variables have different names.
Synthetic data; all comparisons exact.
"""

import numpy as np
import pytest
import xarray as xr
from conftest import mark_gridded
from test_grid_limb import _native

import atmosgw as gw
from atmosgw.curate.data import states
from atmosgw.curate.grid import grid_limb_sounders

MISSING = states.state("missing").bit
NOT_COMPUTED = states.state("not_computed").bit
DERIVED = states.state("derived").bit


def _pair(folder):
    """Observations and a "model" on one grid (2 profiles), each with a gap the
    other lacks: obs [0, 3] (missing); model [1, 5] (not_computed, on a derived
    value). The observations have an uncertainty, the model temperature_simple."""
    obs = _native(folder)
    obs_g = grid_limb_sounders(obs)
    model = obs.copy(deep=True)
    model["temperature"] = model.temperature + 5.0
    model_g = grid_limb_sounders(model, like=obs_g)
    obs_g["temperature_uncertainty"] = obs_g.temperature * 0 + 1
    model_g["temperature_simple"] = model_g.temperature + 1
    model_g.temperature_flag.values[:] |= DERIVED
    obs_g.temperature.values[0, 3] = np.nan
    obs_g.temperature_flag.values[0, 3] = MISSING
    model_g.temperature.values[1, 5] = np.nan
    model_g.temperature_flag.values[1, 5] = NOT_COMPUTED | DERIVED
    return obs_g, model_g


def test_gaps_and_flags_match_and_inputs_are_unchanged(tmp_path):
    obs_g, model_g = _pair(tmp_path)
    before = obs_g.copy(deep=True), model_g.copy(deep=True)
    o, m = gw.match_gaps(obs_g, model_g)
    xr.testing.assert_identical(obs_g, before[0])
    xr.testing.assert_identical(model_g, before[1])

    gone = (np.isnan(before[0].temperature.values)
            | np.isnan(before[1].temperature.values))
    assert gone[0, 3] and gone[1, 5] and not gone.all()
    for new, old in zip((o, m), before):
        np.testing.assert_array_equal(np.isnan(new.temperature.values), gone)
        np.testing.assert_array_equal(new.temperature.values[~gone],
                                      old.temperature.values[~gone])
        np.testing.assert_array_equal(new.temperature_flag.values[~gone],
                                      old.temperature_flag.values[~gone])
        assert states.no_value_mask(new.temperature_flag.values[gone]).all()
    # a new gap is "missing"; a point with its own reason keeps it (and loses
    # "derived", which describes a value)
    assert o.temperature_flag.values[1, 5] == MISSING
    assert m.temperature_flag.values[0, 3] == MISSING
    assert o.temperature_flag.values[0, 3] == MISSING
    assert m.temperature_flag.values[1, 5] == NOT_COMPUTED
    assert np.isnan(o.temperature_uncertainty.values[1, 5])
    assert np.isnan(m.temperature_simple.values[0, 3])
    assert np.isfinite(m.temperature_simple.values[~gone]).all()

    n = int(np.isfinite(before[0].temperature.values).sum())
    assert o.attrs["gap_matching"].startswith(f"1 of {n} temperature values removed")
    assert "(it lost 1)" in m.attrs["gap_matching"]
    assert o.attrs["state_counts"] != obs_g.attrs["state_counts"]
    n_missing = int(states.has_state(o.temperature_flag.values, "missing").sum())
    assert f"missing {n_missing}" in o.attrs["state_counts"]
    assert o.attrs["gridding"] == obs_g.attrs["gridding"]


def test_equal_to_the_recipe(tmp_path):
    obs_g, model_g = _pair(tmp_path)
    o, m = gw.match_gaps(obs_g, model_g)
    # the recipe, as it was in docs/usage.md
    gone = (np.isnan(obs_g["temperature"].values)
            | np.isnan(model_g["temperature"].values))
    no_value_bits = sum(s.bit for s in states.STATES if s.no_value)
    for ds, new in ((obs_g, o), (model_g, m)):
        ds["temperature"] = ds["temperature"].where(~gone)
        flag = ds["temperature_flag"].values.copy()
        flag[gone] &= no_value_bits
        states.set_state(flag, gone & ~states.no_value_mask(flag), "missing")
        ds["temperature_flag"] = ds["temperature_flag"].copy(data=flag)
        for name in ("temperature", "temperature_flag"):
            assert new[name].dtype == ds[name].dtype
            assert new[name].values.tobytes() == ds[name].values.tobytes()


def test_refusals(tmp_path):
    obs = _native(tmp_path)
    obs_g = grid_limb_sounders(obs)
    with pytest.raises(ValueError, match="gridded"):
        gw.match_gaps(obs_g, obs)
    other = grid_limb_sounders(obs, height_scale=np.arange(18.0, 40.0, 1.0))
    with pytest.raises(ValueError, match="same grid"):
        gw.match_gaps(obs_g, other)


def test_swath_2d_names():
    """Observed brightness_temperature against sampled temperature."""
    dims = ("along_track", "cross_track", "channel")
    shape = (4, 3, 2)

    def swath(name, hole):
        value = np.full(shape, 230.0, dtype=np.float32)
        flag = states.new_flags(shape)
        value[hole] = np.nan
        flag[hole] = MISSING
        ds = xr.Dataset({name: (dims, value), f"{name}_flag": (dims, flag)},
                        attrs={"format": "swath", "product": "2d"})
        return mark_gridded(ds)

    o, m = gw.match_gaps(swath("brightness_temperature", (0, 1, 0)),
                         swath("temperature", (2, 2, 1)))
    for ds, name in ((o, "brightness_temperature"), (m, "temperature")):
        assert np.argwhere(np.isnan(ds[name].values)).tolist() == [[0, 1, 0], [2, 2, 1]]
        assert int(states.has_state(ds[f"{name}_flag"].values, "missing").sum()) == 2
