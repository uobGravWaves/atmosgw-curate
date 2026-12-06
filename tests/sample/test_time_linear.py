"""Linear interpolation in time (``time="linear"``).

Each of the two model steps that bracket an observation is sampled completely
with its own vertical geometry, and the two sampled values are blended with the
time fraction. Tolerances: the blend equals the same blend made by hand from two
single-step samplings to 1e-12 relative (the arithmetic is the same
(1 - f) a + f b on values near 250 K, so only the method's order of summation
differs: 1e-13 K, 4e-16 relative; 1e-12 is 2500 times that); between methods 1e-10 K
as in test_methods.py.
"""

import json

import numpy as np
import pytest
from builders import make_obs
from test_hybrid import II, JJ, LAT, LON, PS, A, B, hybrid_field, linear_values, plan_at
from test_methods import NODES, characterisation, global_field, plan_for

from atmosgw.sample.engine import (
    linear_time_index,
    nearest_time_index,
    sample_direct,
    sample_factored,
)
from atmosgw.sample.fields import GriddedField, HybridLevels
from atmosgw.sample.output import sample_model
from atmosgw.sample.weights import apply_weights, build_weights

REL = 1e-12
T0 = np.datetime64("2007-01-01T12:00:00", "us")


def us(seconds):
    return T0 + np.timedelta64(int(round(seconds * 1e6)), "us")


# model steps 60 s before, 30 s after and 100 s after the first observation; the
# profiles are observed at +0, 15, 30 and 45 s: fractions 2/3, 5/6, 0 (a step
# exactly, which then belongs to the later bracket) and 15/70
TIMES = np.array([us(-60), us(30), us(100)])


def stepped_field():
    base = global_field()
    values = np.stack([np.asarray(base._values) + 4.0 * s
                       + 0.01 * s * np.arange(base.latitude.size)[None, :, None]
                       for s in range(3)])
    from atmosgw.curate.atmosphere import height_to_pressure
    p = height_to_pressure(np.arange(15.0, 65.1, 2.5))  # as stored by global_field
    return GriddedField(base.longitude, base.latitude, p, values, TIMES), values, p


def single_step(field_values, p, s):
    base = global_field()
    return GriddedField(base.longitude, base.latitude, p, field_values[s])


def blend(a, b, f):
    return (1.0 - f) * a + f * b


def test_time_indices():
    model = np.array([us(0), us(10), us(30)])
    obs = np.array([us(-1), us(0), us(2.5), us(10), us(29.999999), us(30), us(31),
                    np.datetime64("NaT", "us")])
    before, after, f = linear_time_index(model, obs)
    assert before.tolist() == [-1, 0, 0, 1, 1, 1, -1, -1]
    assert after.tolist() == [-1, 1, 1, 2, 2, 2, -1, -1]
    np.testing.assert_allclose(f[[1, 2, 3, 4, 5]],
                               [0.0, 0.25, 0.0, 19.999999 / 20.0, 1.0], atol=1e-15)
    assert np.isnan(f[[0, 6, 7]]).all()
    one = linear_time_index(model[:1], np.array([us(0), us(1)]))
    assert one[0].tolist() == [0, -1] and one[2][0] == 0.0
    # the nearest-time rule is unchanged: a tie goes to the earlier step
    assert nearest_time_index(model, np.array([us(5), us(5.000001)])).tolist() == [0, 1]


def test_linear_time_is_the_blend_of_two_single_step_samplings_in_every_route():
    field, values, p = stepped_field()
    plan = plan_for((45.0, -10.0), n=4, bearing=50.0)
    kw = {"fine_grid": NODES, "time": "linear"}
    direct = sample_direct(plan, field, **kw)
    factored = sample_factored(plan, field, **kw)
    table = build_weights(plan, field, **kw)
    applied = apply_weights(table, field)
    # profile 2 (+30 s) is exactly step 1: the later bracket, fraction 0;
    # profile 3 (+45 s) is in the bracket (1, 2)
    obs = np.array([us(0), us(15), us(30), us(45)])
    b, a, f = linear_time_index(TIMES, obs)
    assert b.tolist() == [0, 0, 1, 1] and a.tolist() == [1, 1, 2, 2]
    np.testing.assert_allclose(f, [60 / 90, 75 / 90, 0.0, 15 / 70], rtol=1e-15)
    ref0, ref1, ref2 = (
        sample_direct(plan, single_step(values, p, step), fine_grid=NODES)
        for step in range(3))
    for result in (direct, factored, applied):
        for name in ("temperature", "temperature_simple"):
            for profile in range(4):
                lo, hi = (ref0, ref1) if b[profile] == 0 else (ref1, ref2)
                expected = blend(lo[name][profile], hi[name][profile], f[profile])
                np.testing.assert_allclose(result[name][profile], expected, rtol=REL,
                                           atol=0)
        # outputs of linear mode
        assert np.isnat(result["model_time"]).all()
        assert np.isnan(result["model_time_offset_seconds"]).all()
        assert (result["model_time_before"][:, 0] == TIMES[b]).all()
        assert (result["model_time_after"][:, 0] == TIMES[a]).all()
        np.testing.assert_allclose(result["model_time_fraction"][:, 0], f, rtol=1e-15)
        for name in ("on_grid_fraction", "valid_weight_fraction"):
            np.testing.assert_allclose(result[name], 1.0, atol=1e-12)
    assert_same_linear(direct, factored)
    assert_same_linear(direct, applied)
    # at a step exactly (profile 2): the later bracket's first step, fraction 0
    np.testing.assert_allclose(direct["temperature"][2], ref1["temperature"][2],
                               rtol=REL, atol=0)
    # the steps differ, so the test is not vacuous
    assert np.ptp([ref0["temperature"][0, 0], ref1["temperature"][0, 0],
                   ref2["temperature"][0, 0]]) > 4.0


def assert_same_linear(a, b):
    for key in ("temperature", "temperature_simple"):
        np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-10, equal_nan=True)
    for key in ("model_time_before", "model_time_after"):
        assert np.array_equal(a[key].astype(np.int64), b[key].astype(np.int64))
    np.testing.assert_allclose(a["model_time_fraction"], b["model_time_fraction"],
                               rtol=1e-15)


def test_outside_the_model_span_neither_time_rule_has_a_value():
    field, values, p = stepped_field()
    obs = make_obs(n_profiles=4, heights=np.array([30.0, 40.0]), start=(45.0, -10.0))
    # shift the observations: before the first step, inside, exactly at the last,
    # after the last
    shifts = np.array([-120, 0, 160, 200], dtype="timedelta64[s]")
    obs["time"] = obs["time"] + shifts[:, None] - (obs["time"].values[:, :1]
                                                   - np.datetime64(T0))
    from atmosgw.sample.plan import make_plan
    plan = make_plan(obs, characterisation(), line_of_sight=[0.0, 37.0, 90.0, 227.0])
    # observation times: T0 - 120 s, T0 (inside), T0 + 160 s, T0 + 200 s
    lin = sample_direct(plan, field, fine_grid=NODES, time="linear")
    near = sample_direct(plan, field, fine_grid=NODES, time="nearest")
    assert np.isnan(lin["temperature"][[0, 2, 3]]).all()
    assert np.isnan(lin["temperature_simple"][[0, 2, 3]]).all()
    assert np.isnan(lin["on_grid_fraction"][[0, 2, 3]]).all()
    assert np.isfinite(lin["temperature"][1]).all()
    assert np.isnat(lin["model_time_before"][[0, 2, 3]]).all()
    assert np.isnan(lin["model_time_fraction"][[0, 2, 3]]).all()
    # nearest: these are also beyond half the first (90 s) or last (70 s) model
    # interval from the first or last step (reach T0 - 105 s and T0 + 135 s), so
    # not sampled either (2026-12-06; before, the end steps were used)
    assert np.isnan(near["temperature"][[0, 2, 3]]).all()
    assert np.isfinite(near["temperature"][1]).all()
    assert np.isnat(near["model_time"][[0, 2, 3]]).all()
    assert (near["model_time"][1] == TIMES[1]).all()
    assert "model_time_before" not in near
    # every method agrees about the outside
    for result in (sample_factored(plan, field, fine_grid=NODES, time="linear"),
                   apply_weights(build_weights(plan, field, fine_grid=NODES,
                                               time="linear"), field)):
        assert np.isnan(result["temperature"][[0, 2, 3]]).all()
        assert_same_linear(lin, result)


def test_either_step_without_a_value_leaves_no_value():
    field, values, p = stepped_field()
    holed = values.copy()
    holed[0] = np.nan  # the earlier step of profiles 0 and 1 has no data
    other = GriddedField(field.longitude, field.latitude, p, holed, TIMES)
    plan = plan_for((45.0, -10.0), n=2, bearing=50.0)
    lin = sample_direct(plan, other, fine_grid=NODES, time="linear")
    assert np.isnan(lin["temperature"]).all()
    assert (lin["valid_weight_fraction"] == 0).all()
    # nearest: both profiles are nearer step 1 (30 s away, against 60 s)
    near = sample_direct(plan, other, fine_grid=NODES)
    assert np.isfinite(near["temperature"][0]).all()
    table = build_weights(plan, other, fine_grid=NODES, time="linear")
    assert np.isnan(apply_weights(table, other)["temperature"]).all()


def test_at_a_model_step_exactly_the_other_step_does_not_matter():
    field, values, p = stepped_field()
    holed = values.copy()
    holed[2] = np.nan  # the later step of the bracket (1, 2) has no data
    other = GriddedField(field.longitude, field.latitude, p, holed, TIMES)
    plan = plan_for((45.0, -10.0), n=4, bearing=50.0)  # profile 2: step 1, f = 0
    ref1 = sample_direct(plan, single_step(values, p, 1), fine_grid=NODES)
    kw = {"fine_grid": NODES, "time": "linear"}
    for result in (sample_direct(plan, other, **kw), sample_factored(plan, other, **kw),
                   apply_weights(build_weights(plan, other, **kw), other)):
        assert result["model_time_fraction"][2, 0] == 0.0
        for name in ("temperature", "temperature_simple", "valid_weight_fraction",
                     "on_grid_fraction"):
            np.testing.assert_allclose(result[name][2], ref1[name][2], rtol=REL, atol=0)
        assert np.isfinite(result["temperature"][2]).all()
        assert np.isnan(result["temperature"][3]).all()  # f = 15/70: needs step 2


def test_linear_time_with_hybrid_levels_uses_each_steps_own_surface_pressure():
    ps = np.stack([PS, 900.0 + 120.0 * (-1.0) ** (II + JJ + 1)])
    times = np.array([us(-60), us(60)])
    values = np.stack([linear_values(PS), linear_values(PS)])  # same temperatures
    field = GriddedField(LON, LAT, None, values, times, vertical=HybridLevels(A, B, ps))
    # steps with the same temperatures but different level pressures
    plan = plan_at([30.0, 36.0, 44.0], n=2, spacing=100.0, vertical=2.0)
    kw = {"fine_grid": NODES, "time": "linear"}
    direct = sample_direct(plan, field, **kw)
    factored = sample_factored(plan, field, **kw)
    applied = apply_weights(build_weights(plan, field, **kw), field)
    assert_same_linear(direct, factored)
    assert_same_linear(direct, applied)
    one = [sample_direct(plan, GriddedField(LON, LAT, None, values[s],
                                            vertical=HybridLevels(A, B, ps[s])),
                         fine_grid=NODES) for s in range(2)]
    f = np.array([0.5, 0.5 + 15 / 120])[:, None]
    expected = blend(one[0]["temperature"], one[1]["temperature"], f)
    np.testing.assert_allclose(direct["temperature"], expected, rtol=REL, atol=0)
    # the two steps' pressure fields give different values, so the test would
    # fail if one geometry were used for both
    gap = np.abs(one[0]["temperature"] - one[1]["temperature"]).max()
    wrong = hybrid_field(PS, values=values[0])
    print(f"the two steps' samplings differ by up to {gap:.3f} K")
    assert gap > 0.01
    only_first = sample_direct(plan, wrong, fine_grid=NODES)
    assert np.abs(only_first["temperature"] - expected).max() > 0.001


def test_sample_model_linear_time_outputs_and_options():
    field, values, p = stepped_field()
    obs = make_obs(n_profiles=3, heights=np.array([30.0, 40.0]), start=(45.0, -10.0))
    obs["ViewDirectionAtNominalAltitude"] = (("profile",), np.array([0.0, 37.0, 90.0]))
    results = {method: sample_model(obs, field, characterisation(), method=method,
                                   fine_grid=NODES, time="linear")
               for method in ("direct", "factored", "table")}
    for name in ("model_time_before", "model_time_after", "model_time_fraction"):
        assert name in results["direct"].variables
    assert np.isnat(results["direct"]["model_time"].values).all()
    assert json.loads(results["direct"].attrs["options"])["time"] == "linear"
    np.testing.assert_allclose(results["direct"]["temperature"].values,
                               results["table"]["temperature"].values, atol=4e-5,
                               equal_nan=True)
    near = sample_model(obs, field, characterisation(), fine_grid=NODES)
    assert "model_time_before" not in near.variables
    with pytest.raises(ValueError, match="time"):
        sample_model(obs, field, characterisation(), time="cubic")
    with pytest.raises(ValueError, match="needs a field with times"):
        sample_model(obs, global_field(), characterisation(), fine_grid=NODES,
                     time="linear")
