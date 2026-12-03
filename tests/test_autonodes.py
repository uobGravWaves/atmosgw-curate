"""Automatic node counts (``autonodes.choose_nodes``, the default nodes=None).

Known answer: a plane wave on an analytic field, whose exact blob response is
the Gaussian one (``gaussian_response``; the 4 sigma truncation changes it by
at most 1.1e-4 of the amplitude, ``docs/validation.md``). Starting from counts
that are too small, the choice must refine them, and the TRUE error of the
counts chosen (sampled minus exact) must be within the tolerance asked for.
"""

import json
import warnings

import numpy as np
import pytest
from builders import make_obs
from test_routes import characterisation

from atmosgw.sample import (
    PlaneWave,
    apply_weights,
    autonodes,
    build_weights,
    choose_nodes,
    gaussian_response,
    make_plan,
    sample_direct,
    sample_factored,
    sample_model,
    synthetic_field,
)
from atmosgw.sample.fields.analytic import field_on_grid

TOLERANCE = (0.01, 0.1)


def wave_case(start=(9, 3, 5)):
    obs = make_obs(n_profiles=12, heights=np.arange(25.0, 45.1, 2.5))
    char = characterisation(vertical=3.0)
    char["sampling"] = {"nodes": list(start), "extent_sigma": 4.0, "source": "test"}
    lat0 = float(obs["latitude"].values[6, 0])
    lon0 = float(obs["longitude"].values[6, 0])
    azimuth = float(obs["ViewDirectionAtNominalAltitude"].values[0, 0])
    a = np.deg2rad(azimuth + 30.0)
    k, m = 2 * np.pi / 400.0, 2 * np.pi / 6.0
    wave = PlaneWave(5.0, k * np.sin(a), k * np.cos(a), m, 0.2, lat0, lon0, 35.0)
    return obs, char, wave, azimuth


def test_counts_are_refined_until_the_true_error_is_within_the_tolerance():
    obs, char, wave, azimuth = wave_case()
    field = synthetic_field([wave], background=250.0)
    plan = make_plan(obs, char)
    nodes, report = choose_nodes(plan, field, tolerance=TOLERANCE)
    print("chosen", nodes, "report", {k: report[k] for k in
                                       ("start", "estimated_error", "subsample")})
    assert report["converged"] and report["check_route"] == "direct"
    verified = tuple(report["verified_nodes"])
    assert all(n >= s for n, s in zip(verified, report["start"]))
    assert verified != tuple(report["start"])  # the start was too small
    # the true error of the chosen counts at the reference measurement
    got = sample_direct(plan, field, nodes=nodes)
    sigmas = [float(plan[f"sigma_{n}"].values[6, 4]) for n in
              ("along", "across", "vertical")]
    exact = 250.0 + gaussian_response(wave, *sigmas, azimuth) * 5.0 * np.cos(0.2)
    assert abs(float(got["temperature"][6, 4]) - exact) < TOLERANCE[1] / 2
    # and over the whole plan, against counts refined far beyond
    fine = sample_direct(plan, field, nodes=tuple(4 * n - 3 for n in nodes))
    d = got["temperature"] - fine["temperature"]
    assert np.sqrt(np.nanmean(d * d)) < TOLERANCE[0]
    assert np.nanmax(np.abs(d)) < TOLERANCE[1]


def test_generous_start_counts_are_reduced_within_the_margin():
    """A long, smooth wave on an analytic field from large start counts: the
    counts come down, every count kept was tested, and the TRUE error of the
    reduced counts (against counts far beyond) is within the margin times the
    tolerance; coarsen_margin=0 keeps the verified counts."""
    obs, char, _, azimuth = wave_case(start=(65, 17, 61))
    a = np.deg2rad(azimuth + 30.0)
    k, m = 2 * np.pi / 2000.0, 2 * np.pi / 30.0
    wave = PlaneWave(5.0, k * np.sin(a), k * np.cos(a), m, 0.2,
                     float(obs["latitude"].values[6, 0]),
                     float(obs["longitude"].values[6, 0]), 35.0)
    field = synthetic_field([wave], background=250.0)
    plan = make_plan(obs, char)
    nodes, report = choose_nodes(plan, field)
    print("reduced", report["verified_nodes"], "->", nodes, report["estimated_error"])
    assert report["converged"] and tuple(report["verified_nodes"]) == (65, 17, 61)
    assert all(n <= v for n, v in zip(nodes, report["verified_nodes"]))
    assert np.prod(nodes) < np.prod(report["verified_nodes"]) / 4
    tested = [tuple(t["nodes"]) for t in report["coarsened"] if t["accepted"]]
    assert nodes in tested
    got = sample_direct(plan, field, nodes=nodes)["temperature"]
    fine = sample_direct(plan, field, nodes=(129, 33, 121))["temperature"]
    d = got - fine
    margin = report["coarsen_margin"]
    assert np.sqrt(np.nanmean(d * d)) <= margin * TOLERANCE[0]
    assert np.nanmax(np.abs(d)) <= margin * TOLERANCE[1]
    kept, report = choose_nodes(plan, field, coarsen_margin=0)
    assert kept == (65, 17, 61) and report["coarsened"] == []


def fake_sampler(error_of, n=100, value=250.0):
    """A sampler for _coarsen: the result differs from the verified one by
    error_of(counts) at every measurement (fully supported unless the error
    function returns None for some of them)."""
    calls = []

    def sample(counts):
        calls.append(tuple(counts))
        e = error_of(counts)
        t = np.full(n, value) + e
        return t, np.ones(n)

    return sample, calls


def test_the_reduction_search_keeps_a_tested_boundary_and_respects_the_floor():
    verified = (49, 9, 31)
    est = {"rms": 0.001, "max": 0.002, "n": 100, "partial": 0}

    def error(counts):  # an axis is fine down to (21, 5, 13), not below
        bad = counts[0] < 21 or counts[1] < 5 or counts[2] < 13
        return 0.1 if bad else 0.0

    sample, calls = fake_sampler(error)
    base = sample(verified)
    nodes, bound, tests = autonodes._coarsen(sample, base, verified, est, 0.005, 0.05)
    assert nodes == (21, 5, 13)
    assert list(nodes) in [t["nodes"] for t in tests if t["accepted"]]
    tried = [tuple(t["nodes"]) for t in tests]
    assert len(tried) == len(set(tried)) and all(n % 2 for t in tried for n in t)
    # the boundary: one below on each axis failed, tested with the axes before
    # it already reduced and those after it still verified
    assert (19, 9, 31) in tried and (21, 3, 31) in tried and (21, 5, 11) in tried
    assert bound["rms"] == pytest.approx(0.001)
    # everything passes: each axis stops at its floor, a quarter of the count
    sample, _ = fake_sampler(lambda c: 0.0)
    nodes, _, _ = autonodes._coarsen(sample, sample(verified), verified, est, 0.005,
                                     0.05)
    assert nodes == (13, 3, 9)  # ceil(49/4)=13, max(3, 3), ceil(31/4)=8 -> 9
    # a trial that loses whole blobs (fewer than 90 % compared) is refused
    def losing(counts):
        t = np.full(100, 250.0)
        v = np.ones(100)
        if counts != verified:
            v[:20] = 0.5  # 20 measurements no longer fully supported
        return t, v

    nodes, _, _ = autonodes._coarsen(losing, losing(verified), verified, est, 0.005,
                                     0.05)
    assert nodes == verified


def test_a_reduction_that_fails_on_fresh_profiles_is_undone(monkeypatch):
    """Force an aggressive reduction (3, 3, 3) on a wave it cannot resolve: the
    confirmation on a second, disjoint subsample rejects it and the verified
    counts are used."""
    obs = make_obs(n_profiles=80, spacing_km=50.0, heights=np.arange(25.0, 45.1, 2.5))
    _, char, wave, _ = wave_case(start=(33, 9, 31))
    field = synthetic_field([wave], background=250.0)
    plan = make_plan(obs, char)

    def aggressive(sample, base, verified, verified_error, limit_rms, limit_max):
        return (3, 3, 3), verified_error, [{"nodes": [3, 3, 3], "accepted": True}]

    monkeypatch.setattr(autonodes, "_coarsen", aggressive)
    nodes, report = choose_nodes(plan, field)
    assert report["confirmation"]["subsample"] > 0
    assert report["confirmation"]["accepted"] is False
    assert nodes == tuple(report["verified_nodes"])


def test_a_sound_reduction_is_confirmed_on_fresh_profiles():
    obs = make_obs(n_profiles=80, spacing_km=50.0, heights=np.arange(25.0, 45.1, 2.5))
    _, char, _, azimuth = wave_case(start=(65, 17, 61))
    a = np.deg2rad(azimuth + 30.0)
    k, m = 2 * np.pi / 2000.0, 2 * np.pi / 30.0
    wave = PlaneWave(5.0, k * np.sin(a), k * np.cos(a), m, 0.2,
                     float(obs["latitude"].values[40, 0]),
                     float(obs["longitude"].values[40, 0]), 35.0)
    plan = make_plan(obs, char)
    nodes, report = choose_nodes(plan, synthetic_field([wave], background=250.0))
    assert report["confirmation"]["accepted"] is True
    assert report["confirmation"]["subsample"] > 0
    assert nodes != tuple(report["verified_nodes"])
    floors = [autonodes._floor(v) for v in report["verified_nodes"]]
    assert all(n >= f for n, f in zip(nodes, floors))


def test_build_weights_checks_the_counts_through_the_fixed_mask():
    obs, char, wave, _ = wave_case(start=(33, 9, 31))
    lon, lat = np.arange(-40.0, 0.01, 0.5), np.arange(30.0, 60.01, 0.5)
    pressure = np.geomspace(100.0, 0.1, 81)
    grid = field_on_grid(synthetic_field([wave], background=250.0), lon, lat, pressure)
    mask = np.ones((pressure.size, lat.size * lon.size), dtype=bool)
    mask.reshape(pressure.size, lat.size, lon.size)[:, 16:20, :] = False
    plan = make_plan(obs, char)
    clean = build_weights(plan, grid).settings["node_choice"]
    masked = build_weights(plan, grid, fixed_mask=mask).settings["node_choice"]
    assert clean["partial_left_out"] == 0
    assert masked["partial_left_out"] > 0  # the check saw the mask


def test_every_route_gets_the_same_counts_and_agrees():
    obs, char, wave, _ = wave_case()
    grid = field_on_grid(synthetic_field([wave], background=250.0),
                         np.arange(-40.0, 0.01, 0.5), np.arange(30.0, 60.01, 0.5),
                         np.geomspace(100.0, 0.1, 81))
    plan = make_plan(obs, char)
    nodes, report = choose_nodes(plan, grid)
    assert report["check_route"] == "factored"
    direct = sample_direct(plan, grid)  # automatic
    factored = sample_factored(plan, grid)
    table = build_weights(plan, grid)
    assert table.settings["nodes"] == list(nodes)
    assert table.settings["node_choice"]["converged"]
    applied = apply_weights(table, grid)
    explicit = sample_direct(plan, grid, nodes=nodes)
    np.testing.assert_array_equal(direct["temperature"], explicit["temperature"])
    for other in (factored, applied):
        np.testing.assert_allclose(other["temperature"], direct["temperature"],
                                   rtol=0, atol=1e-10)


def test_given_counts_skip_the_check_and_are_recorded_as_given():
    obs, char, wave, _ = wave_case()
    field = synthetic_field([wave], background=250.0)
    out = sample_model(obs, field, char, nodes=(9, 3, 5))
    options = json.loads(out.attrs["options"])
    assert options["nodes"] == [9, 3, 5] and options["node_choice"] == "given"
    out = sample_model(obs, field, char)
    options = json.loads(out.attrs["options"])
    assert options["node_choice"]["start"] == [9, 3, 5]
    assert options["node_choice"]["verified"] != [9, 3, 5]
    assert options["node_choice"]["converged"]
    with pytest.raises(ValueError, match="nodes is 'fine'"):
        sample_direct(make_plan(obs, char), field, nodes="fine")
    with pytest.raises(ValueError, match="tolerance"):
        choose_nodes(make_plan(obs, char), field, tolerance=(0.0, 0.1))


def test_the_cap_and_the_budget_stop_the_refinement_with_a_warning(monkeypatch):
    obs, char, wave, _ = wave_case()
    field = synthetic_field([wave], background=250.0)
    plan = make_plan(obs, char)
    monkeypatch.setattr(autonodes, "MAX_NODES", 9)
    with pytest.warns(UserWarning, match="reached 9 "):
        nodes, report = choose_nodes(plan, field, tolerance=(1e-6, 1e-5))
    assert not report["converged"] and max(nodes) <= 9
    # an axis at the cap is neither checked nor refined
    assert "along" not in report["rounds"][0]["per_axis"]


def test_a_check_that_does_not_fit_keeps_the_counts_that_do():
    """The start counts fit in the budget but their all-axes check does not
    (direct route on an analytic field: (9, 3, 5) about 15 kB a measurement,
    (17, 5, 9) about 66 kB, work share 30 kB): the start is kept, with a
    warning, not an error."""
    obs, char, wave, _ = wave_case()
    field = synthetic_field([wave], background=250.0)
    plan = make_plan(obs, char)
    with pytest.warns(UserWarning, match="does not fit"):
        nodes, report = choose_nodes(plan, field, memory_budget=60_000)
    assert nodes == (9, 3, 5) and not report["converged"]
    out = sample_direct(plan, field, nodes=nodes, memory_budget=60_000)
    assert np.isfinite(out["temperature"]).any()  # the counts used do fit


def test_linear_time_uses_the_same_choice_and_records_it():
    obs, char, wave, _ = wave_case()
    t0 = obs["time"].values.min().astype("datetime64[us]")
    times = np.array([t0 - np.timedelta64(1, "h"), t0 + np.timedelta64(2, "h")])
    grid = field_on_grid(synthetic_field([wave], background=250.0),
                         np.arange(-40.0, 0.01, 0.5), np.arange(30.0, 60.01, 0.5),
                         np.geomspace(100.0, 0.1, 81), times)
    out = sample_model(obs, grid, char, route="auto", time="linear")
    options = json.loads(out.attrs["options"])
    assert options["node_choice"]["converged"] and options["time"] == "linear"
    again = sample_model(obs, grid, char, route="auto", time="linear",
                         nodes=tuple(options["nodes"]))
    np.testing.assert_array_equal(out["temperature"].values,
                                  again["temperature"].values)


def test_partly_supported_blobs_are_counted_but_do_not_choose_the_counts():
    obs, char, wave, _ = wave_case(start=(33, 9, 31))
    lon, lat = np.arange(-40.0, 0.01, 0.5), np.arange(30.0, 60.01, 0.5)
    pressure = np.geomspace(100.0, 0.1, 81)
    grid = field_on_grid(synthetic_field([wave], background=250.0), lon, lat, pressure)
    values = np.asarray(grid._values).copy()
    values[:, 16:20, :] = np.nan  # a band at 38-39.5 N: cuts the first blobs only
    holed = type(grid)(lon, lat, pressure, values)  # values in the order given
    plan = make_plan(obs, char)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no cap, budget or estimate warning
        nodes, report = choose_nodes(plan, holed, subsample=10_000)  # all of them
    assert report["converged"]
    assert report["estimated_error"]["partial"] > 0
    assert report["estimated_error"]["n"] >= autonodes.MIN_USED


def test_too_few_fully_supported_measurements_say_so():
    obs, char, wave, _ = wave_case()
    lon, lat = np.arange(-40.0, 0.01, 0.5), np.arange(30.0, 60.01, 0.5)
    pressure = np.geomspace(100.0, 0.1, 81)
    grid = field_on_grid(synthetic_field([wave], background=250.0), lon, lat, pressure)
    values = np.asarray(grid._values).copy()
    values[::5, :, ::3] = np.nan  # cuts every blob
    plan = make_plan(obs, char)
    with pytest.warns(UserWarning, match="could not be estimated"):
        nodes, report = choose_nodes(plan, type(grid)(lon, lat, pressure, values))
    assert not report["converged"] and nodes == (9, 3, 5)
