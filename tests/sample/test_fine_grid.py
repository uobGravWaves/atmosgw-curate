"""Automatic node counts (``auto_fine_grid.choose_fine_grid``, the default
fine_grid=None).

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
from test_methods import characterisation

from atmosgw.sample import auto_fine_grid
from atmosgw.sample.auto_fine_grid import choose_fine_grid
from atmosgw.sample.engine import sample_direct, sample_factored
from atmosgw.sample.fields import PlaneWave, gaussian_response, synthetic_field
from atmosgw.sample.fields.analytic import field_on_grid
from atmosgw.sample.output import sample_model
from atmosgw.sample.plan import make_plan
from atmosgw.sample.weights import apply_weights, build_weights

TOLERANCE = (0.01, 0.1)


def wave_case(start=(9, 3, 5)):
    obs = make_obs(n_profiles=12, heights=np.arange(25.0, 45.1, 2.5))
    char = characterisation(vertical=3.0)
    char["sampling"] = {"fine_grid": list(start), "extent_sigma": 4.0, "source": "test"}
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
    fine_grid, report = choose_fine_grid(plan, field, fine_grid_tolerance=TOLERANCE)
    print("chosen", fine_grid, "report", {k: report[k] for k in
                                       ("start", "estimated_error", "subsample")})
    assert report["converged"] and report["check_method"] == "direct"
    verified = tuple(report["verified_fine_grid"])
    assert all(n >= s for n, s in zip(verified, report["start"]))
    assert verified != tuple(report["start"])  # the start was too small
    # the true error of the chosen counts at the reference measurement
    got = sample_direct(plan, field, fine_grid=fine_grid)
    sigmas = [float(plan[f"sigma_{n}"].values[6, 4]) for n in "xyz"]
    exact = 250.0 + gaussian_response(wave, *sigmas, azimuth) * 5.0 * np.cos(0.2)
    assert abs(float(got["temperature"][6, 4]) - exact) < TOLERANCE[1] / 2
    # and over the whole plan, against counts refined far beyond
    fine = sample_direct(plan, field, fine_grid=tuple(4 * n - 3 for n in fine_grid))
    d = got["temperature"] - fine["temperature"]
    assert np.sqrt(np.nanmean(d * d)) < TOLERANCE[0]
    assert np.nanmax(np.abs(d)) < TOLERANCE[1]


@pytest.mark.slow  # CI runs it on one cell only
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
    fine_grid, report = choose_fine_grid(plan, field)
    print("reduced", report["verified_fine_grid"], "->", fine_grid,
          report["estimated_error"])
    assert report["converged"] and tuple(report["verified_fine_grid"]) == (65, 17, 61)
    assert all(n <= v for n, v in zip(fine_grid, report["verified_fine_grid"]))
    assert np.prod(fine_grid) < np.prod(report["verified_fine_grid"]) / 4
    tested = [tuple(t["fine_grid"]) for t in report["coarsened"] if t["accepted"]]
    assert fine_grid in tested
    got = sample_direct(plan, field, fine_grid=fine_grid)["temperature"]
    fine = sample_direct(plan, field, fine_grid=(129, 33, 121))["temperature"]
    d = got - fine
    margin = report["coarsen_margin"]
    assert np.sqrt(np.nanmean(d * d)) <= margin * TOLERANCE[0]
    assert np.nanmax(np.abs(d)) <= margin * TOLERANCE[1]
    kept, report = choose_fine_grid(plan, field, coarsen_margin=0)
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
    fine_grid, bound, tests = auto_fine_grid._coarsen(
        sample, base, verified, est, 0.005, 0.05)
    assert fine_grid == (21, 5, 13)
    assert list(fine_grid) in [t["fine_grid"] for t in tests if t["accepted"]]
    tried = [tuple(t["fine_grid"]) for t in tests]
    assert len(tried) == len(set(tried)) and all(n % 2 for t in tried for n in t)
    # the boundary: one below on each axis failed, tested with the axes before
    # it already reduced and those after it still verified
    assert (19, 9, 31) in tried and (21, 3, 31) in tried and (21, 5, 11) in tried
    assert bound["rms"] == pytest.approx(0.001)
    # everything passes: each axis stops at its floor, a quarter of the count
    sample, _ = fake_sampler(lambda c: 0.0)
    fine_grid, _, _ = auto_fine_grid._coarsen(
        sample, sample(verified), verified, est, 0.005, 0.05)
    assert fine_grid == (13, 3, 9)  # ceil(49/4)=13, max(3, 3), ceil(31/4)=8 -> 9
    # a trial that loses whole blobs (fewer than 90 % compared) is refused
    def losing(counts):
        t = np.full(100, 250.0)
        v = np.ones(100)
        if counts != verified:
            v[:20] = 0.5  # 20 measurements no longer fully supported
        return t, v

    fine_grid, _, _ = auto_fine_grid._coarsen(
        losing, losing(verified), verified, est, 0.005, 0.05)
    assert fine_grid == verified


@pytest.mark.slow  # CI runs it on one cell only
def test_a_reduction_that_fails_on_fresh_profiles_is_undone(monkeypatch):
    """Force an aggressive reduction (3, 3, 3) on a wave it cannot resolve: the
    confirmation on a second, disjoint subsample rejects it and the verified
    counts are used."""
    obs = make_obs(n_profiles=80, spacing_km=50.0, heights=np.arange(25.0, 45.1, 2.5))
    _, char, wave, _ = wave_case(start=(33, 9, 31))
    field = synthetic_field([wave], background=250.0)
    plan = make_plan(obs, char)

    def aggressive(sample, base, verified, verified_error, limit_rms, limit_max):
        return (3, 3, 3), verified_error, [{"fine_grid": [3, 3, 3], "accepted": True}]

    monkeypatch.setattr(auto_fine_grid, "_coarsen", aggressive)
    fine_grid, report = choose_fine_grid(plan, field)
    assert report["confirmation"]["subsample"] > 0
    assert report["confirmation"]["accepted"] is False
    assert fine_grid == tuple(report["verified_fine_grid"])


@pytest.mark.slow  # CI runs it on one cell only
def test_a_sound_reduction_is_confirmed_on_fresh_profiles():
    obs = make_obs(n_profiles=80, spacing_km=50.0, heights=np.arange(25.0, 45.1, 2.5))
    _, char, _, azimuth = wave_case(start=(65, 17, 61))
    a = np.deg2rad(azimuth + 30.0)
    k, m = 2 * np.pi / 2000.0, 2 * np.pi / 30.0
    wave = PlaneWave(5.0, k * np.sin(a), k * np.cos(a), m, 0.2,
                     float(obs["latitude"].values[40, 0]),
                     float(obs["longitude"].values[40, 0]), 35.0)
    plan = make_plan(obs, char)
    fine_grid, report = choose_fine_grid(
        plan, synthetic_field([wave], background=250.0))
    assert report["confirmation"]["accepted"] is True
    assert report["confirmation"]["subsample"] > 0
    assert fine_grid != tuple(report["verified_fine_grid"])
    floors = [auto_fine_grid._floor(v) for v in report["verified_fine_grid"]]
    assert all(n >= f for n, f in zip(fine_grid, floors))


def test_build_weights_checks_the_counts_through_the_fixed_mask():
    obs, char, wave, _ = wave_case(start=(33, 9, 31))
    lon, lat = np.arange(-40.0, 0.01, 0.5), np.arange(30.0, 60.01, 0.5)
    pressure = np.geomspace(100.0, 0.1, 81)
    grid = field_on_grid(synthetic_field([wave], background=250.0), lon, lat, pressure)
    mask = np.ones((pressure.size, lat.size * lon.size), dtype=bool)
    mask.reshape(pressure.size, lat.size, lon.size)[:, 16:20, :] = False
    plan = make_plan(obs, char)
    clean = build_weights(plan, grid).settings["fine_grid_choice"]
    masked = build_weights(plan, grid, fixed_mask=mask).settings["fine_grid_choice"]
    assert clean["partial_left_out"] == 0
    assert masked["partial_left_out"] > 0  # the check saw the mask


def test_every_route_gets_the_same_counts_and_agrees():
    obs, char, wave, _ = wave_case()
    grid = field_on_grid(synthetic_field([wave], background=250.0),
                         np.arange(-40.0, 0.01, 0.5), np.arange(30.0, 60.01, 0.5),
                         np.geomspace(100.0, 0.1, 81))
    plan = make_plan(obs, char)
    fine_grid, report = choose_fine_grid(plan, grid)
    assert report["check_method"] == "factored"
    direct = sample_direct(plan, grid)  # automatic
    factored = sample_factored(plan, grid)
    table = build_weights(plan, grid)
    assert table.settings["fine_grid"] == list(fine_grid)
    assert table.settings["fine_grid_choice"]["converged"]
    applied = apply_weights(table, grid)
    explicit = sample_direct(plan, grid, fine_grid=fine_grid)
    np.testing.assert_array_equal(direct["temperature"], explicit["temperature"])
    for other in (factored, applied):
        np.testing.assert_allclose(other["temperature"], direct["temperature"],
                                   rtol=0, atol=1e-10)


def test_given_counts_skip_the_check_and_are_recorded_as_given():
    obs, char, wave, _ = wave_case()
    field = synthetic_field([wave], background=250.0)
    out = sample_model(obs, field, char, fine_grid=(9, 3, 5))
    options = json.loads(out.attrs["options"])
    assert options["fine_grid"] == [9, 3, 5] and options["fine_grid_choice"] == "given"
    out = sample_model(obs, field, char)
    options = json.loads(out.attrs["options"])
    assert options["fine_grid_choice"]["start"] == [9, 3, 5]
    assert options["fine_grid_choice"]["verified"] != [9, 3, 5]
    assert options["fine_grid_choice"]["converged"]
    with pytest.raises(ValueError, match="fine_grid is 'fine'"):
        sample_direct(make_plan(obs, char), field, fine_grid="fine")
    with pytest.raises(ValueError, match="tolerance"):
        choose_fine_grid(make_plan(obs, char), field, fine_grid_tolerance=(0.0, 0.1))


def test_the_cap_and_the_budget_stop_the_refinement_with_a_warning(monkeypatch):
    obs, char, wave, _ = wave_case()
    field = synthetic_field([wave], background=250.0)
    plan = make_plan(obs, char)
    monkeypatch.setattr(auto_fine_grid, "MAX_NODES", 9)
    with pytest.warns(UserWarning, match="reached 9 "):
        fine_grid, report = choose_fine_grid(plan, field,
                                             fine_grid_tolerance=(1e-6, 1e-5))
    assert not report["converged"] and max(fine_grid) <= 9
    # an axis at the cap is neither checked nor refined
    assert "x" not in report["rounds"][0]["per_axis"]


def test_a_check_that_does_not_fit_keeps_the_counts_that_do():
    """The start counts fit in the budget but their all-axes check does not
    (direct method on an analytic field: (9, 3, 5) about 15 kB a measurement,
    (17, 5, 9) about 66 kB, work share 30 kB): the start is kept, with a
    warning, not an error."""
    obs, char, wave, _ = wave_case()
    field = synthetic_field([wave], background=250.0)
    plan = make_plan(obs, char)
    with pytest.warns(UserWarning, match="does not fit"):
        fine_grid, report = choose_fine_grid(plan, field, memory_budget=60_000)
    assert fine_grid == (9, 3, 5) and not report["converged"]
    out = sample_direct(plan, field, fine_grid=fine_grid, memory_budget=60_000)
    assert np.isfinite(out["temperature"]).any()  # the counts used do fit


def test_linear_time_uses_the_same_choice_and_records_it():
    obs, char, wave, _ = wave_case()
    t0 = obs["time"].values.min().astype("datetime64[us]")
    times = np.array([t0 - np.timedelta64(1, "h"), t0 + np.timedelta64(2, "h")])
    grid = field_on_grid(synthetic_field([wave], background=250.0),
                         np.arange(-40.0, 0.01, 0.5), np.arange(30.0, 60.01, 0.5),
                         np.geomspace(100.0, 0.1, 81), times)
    out = sample_model(obs, grid, char, method="auto", time="linear")
    options = json.loads(out.attrs["options"])
    assert options["fine_grid_choice"]["converged"] and options["time"] == "linear"
    again = sample_model(obs, grid, char, method="auto", time="linear",
                         fine_grid=tuple(options["fine_grid"]))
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
        # all of them
        fine_grid, report = choose_fine_grid(plan, holed, subsample=10_000)
    assert report["converged"]
    assert report["estimated_error"]["partial"] > 0
    assert report["estimated_error"]["n"] >= auto_fine_grid.MIN_USED


def test_too_few_fully_supported_measurements_say_so():
    obs, char, wave, _ = wave_case()
    lon, lat = np.arange(-40.0, 0.01, 0.5), np.arange(30.0, 60.01, 0.5)
    pressure = np.geomspace(100.0, 0.1, 81)
    grid = field_on_grid(synthetic_field([wave], background=250.0), lon, lat, pressure)
    values = np.asarray(grid._values).copy()
    values[::5, :, ::3] = np.nan  # cuts every blob
    plan = make_plan(obs, char)
    with pytest.warns(UserWarning, match="could not be estimated"):
        fine_grid, report = choose_fine_grid(
            plan, type(grid)(lon, lat, pressure, values))
    assert not report["converged"] and fine_grid == (9, 3, 5)
