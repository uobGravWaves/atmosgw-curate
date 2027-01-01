"""Per-point uncertainties: the providers' precisions at load, gridding with
independent errors, and exact propagation through detrend (checked against
Monte Carlo noise: N realisations as N profiles share one operator, so the
spread of the perturbation over profiles must match the propagated sd; the
relative standard error of an sd from N samples is about 1/sqrt(2N))."""

import json
import warnings

import numpy as np
import pytest
from test_data_formats import example_time_height
from test_detrend import Z, example_3d_swath, example_profile
from test_readers_synthetic import _hirdls

from atmosgw.curate.analysis import detrend
from atmosgw.curate.data import states, validate
from atmosgw.curate.grid import grid_limb_sounders, grid_time_height
from atmosgw.curate.obs import load_limb_sounders
from atmosgw.curate.obs._limb_mls import _precision

N = 4000  # realisations: sd known to about 1.1 %
TOL = 0.06  # per point (about 5 standard errors)


def with_uncertainty(ds, sd, var="temperature"):
    """ds with var_uncertainty = sd (NaN where var is), listed as present."""
    value = ds[var].values
    ds[f"{var}_uncertainty"] = (ds[var].dims, np.where(
        np.isnan(value), np.nan, np.broadcast_to(sd, value.shape)).astype(
            ds[var].dtype), {"units": "K", "comment": "test",
                             "uncertainty_kind": "random_1sigma"})
    ds[var].attrs["ancillary_variables"] += f" {var}_uncertainty"
    listed = states.parse_availability(ds.attrs["availability"])
    listed.pop(f"{var}_uncertainty", None)
    ds.attrs["availability"] = states.format_availability(listed)
    return ds


def noisy_profiles(altitude, gaps=(), seed=0):
    rng = np.random.default_rng(seed)
    truth = 250 + 0.02 * (altitude - 30) ** 2 + 2 * np.sin(2 * np.pi * altitude / 7)
    sd = 0.5 + 0.03 * altitude
    values = truth + sd * rng.standard_normal((N, altitude.size))
    values[:, list(gaps)] = np.nan
    return with_uncertainty(example_profile(values, altitude), sd)


def check_spread(out, name="temperature_perturbation"):
    values = out[name].values.astype(float)
    predicted = out[f"{name}_uncertainty"].values.astype(float)
    assert not (np.isfinite(predicted) & np.isnan(values)).any()
    ok = np.isfinite(predicted[0])
    assert ok.sum() > 10
    ratio = np.nanstd(values, axis=0)[ok] / predicted[0, ok]
    assert np.all(np.abs(ratio - 1) < TOL), (ratio.min(), ratio.max())
    assert abs(ratio.mean() - 1) < 0.01


Z_FINE = np.arange(0, 30.05, 0.1)  # (zink01 needs a short wavelength > 2 dz)


@pytest.mark.parametrize("case", [
    {"preset": "savgol"},
    {"preset": "polynomial"},
    {"preset": "wang05"},
    {"preset": "allen95"},
    {"preset": "savgol", "skip_nan": True, "gaps": (50, 51, 80)},
    {"preset": "polynomial", "skip_nan": True, "gaps": (50, 51, 80)},
    {"preset": "savgol", "fill_nan": "linear", "gaps": (50,)},
    {"steps": [("boxcar", {"window": 2.0}), "savgol"]},
    {"steps": ["savgol", ("gaussian", {"window": 2.0})]},
    {"steps": ["savgol", ("gaussian", {"window": 2.0, "sigma": 1.5})]},
    {"steps": [("smooth", {"window": 2.5, "filter": "highpass"})]},
    pytest.param({"preset": "zink01", "altitude": Z_FINE}, marks=pytest.mark.slow),
], ids=lambda c: str(c.get("preset") or c["steps"]) + str(c.get("gaps", "")))
def test_detrend_uncertainty_matches_monte_carlo(case):
    case = dict(case)
    ds = noisy_profiles(case.pop("altitude", Z), case.pop("gaps", ()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = detrend(ds, **case)
    check_spread(out)
    check_spread(out, "temperature_background")
    validate(out, "profile")
    record = json.loads(out.temperature_perturbation.attrs["detrending"])
    assert record["uncertainty"].startswith("propagated from")
    assert out.temperature_perturbation_uncertainty.attrs["uncertainty_kind"] == (
        "random_1sigma")
    if "fill_nan" in case:  # (filled values have no uncertainty)
        filled = states.has_state(out.temperature_perturbation_flag.values, "filled")
        assert filled.any()
        assert np.isnan(out.temperature_perturbation_uncertainty.values[filled]).all()


def test_boxcar_highpass_known_answer():
    # 5-point mean removed: interior sd^2 = s^2 ((4/5)^2 + 4/25) = 0.8 s^2
    ds = with_uncertainty(example_profile(np.full((1, Z.size), 250.0), Z), 2.0)
    out = detrend(ds, steps=[("smooth", {"window": 2.5, "filter": "highpass"})])
    sd = out.temperature_perturbation_uncertainty.values[0]
    np.testing.assert_allclose(sd[5:-5], 2.0 * np.sqrt(0.8), rtol=1e-6)


def test_swath_cross_track_polynomial_matches_monte_carlo():
    rng = np.random.default_rng(3)
    n_along, n_cross, n_level = N, 90, 2
    sd = 1.0 + 0.01 * np.arange(n_cross)[None, :, None]
    values = 250 + sd * rng.standard_normal((n_along, n_cross, n_level))
    values[:, 10, 1] = np.nan
    ds = with_uncertainty(example_3d_swath(values, altitude=[30.0, 33.0]), sd)
    for skip_nan in (False, True):
        out = detrend(ds, "polynomial", skip_nan=skip_nan)
        spread = np.nanstd(out.temperature_perturbation.values.astype(float), axis=0)
        predicted = out.temperature_perturbation_uncertainty.values[0].astype(float)
        ok = np.isfinite(predicted)
        assert np.all(np.abs(spread[ok] / predicted[ok] - 1) < TOL)
        validate(out, "swath")


def test_chain_across_dimensions_is_not_propagated():
    values = np.full((6, 9, 2), 250.0)
    ds = with_uncertainty(example_3d_swath(values, altitude=[30.0, 33.0]), 1.0)
    out = detrend(ds, steps=[("smooth", {"window": {"cross_track": 3,
                                                    "along_track": 3}}),
                             "polynomial"])
    assert "temperature_perturbation_uncertainty" not in out
    listed = states.parse_availability(out.attrs["availability"])
    assert listed["temperature_perturbation_uncertainty"] == "not_provided"
    record = json.loads(out.temperature_perturbation.attrs["detrending"])
    assert "several dimensions" in record["uncertainty"]


def test_no_input_uncertainty_changes_nothing():
    ds = example_profile(np.full((2, Z.size), 250.0), Z)
    out = detrend(ds, "savgol")
    assert "temperature_perturbation_uncertainty" not in out
    assert "uncertainty" not in json.loads(out.temperature_perturbation.attrs[
        "detrending"])


def test_time_height_bins_and_heights_use_independent_errors():
    th = example_time_height(n_time=4, n_level=5)  # sd 2 K; rows 1, 2 one time
    out = grid_time_height(th, time_step=300)
    sd = out.temperature_uncertainty.values
    np.testing.assert_allclose(sd[1], 2.0 / np.sqrt(2))  # two rows averaged
    np.testing.assert_allclose(sd[3], 2.0)
    mid = grid_time_height(th, time_step=300, height_scale=np.array([0.075]))
    np.testing.assert_allclose(mid.temperature_uncertainty.values[3, 0],
                               2.0 * np.sqrt(0.5))  # halfway: weights 1/2


def test_hirdls_precision_loaded_and_gridded(tmp_path):
    _hirdls(tmp_path, precision=1.0)  # [0, 0] negative (mostly a priori)
    ds = load_limb_sounders("2007-01-01", "HIRDLS", file_path=tmp_path)
    sd = ds.temperature_uncertainty
    assert np.isnan(sd.values[0, 0])  # (the value itself is kept, flagged)
    assert np.isfinite(ds.temperature.values[0, 0])
    np.testing.assert_array_equal(sd.values.ravel()[1:], 1.0)
    assert sd.attrs["uncertainty_kind"] == "total_1sigma"
    assert sd.attrs["uncertainty_source"] == "TemperaturePrecision"
    validate(ds, "profile")
    grid = grid_limb_sounders(ds, height_scale=np.array([22.5, 25.0]))
    g = grid.temperature_uncertainty.values
    assert np.isnan(g[0, 0])  # (uses the point without an uncertainty)
    np.testing.assert_allclose(g[1:, 0], np.sqrt(0.5))
    np.testing.assert_allclose(g[:, 1], 1.0)
    validate(grid, "profile")


def test_spline_gridding_drops_the_uncertainty(tmp_path):
    """Spline weights reach beyond the two neighbours (here sqrt(sum w^2) is
    1.127, not linear's 0.707): no uncertainty rather than a wrong one."""
    _hirdls(tmp_path, precision=1.0)
    ds = load_limb_sounders("2007-01-01", "HIRDLS", file_path=tmp_path)
    for method in ("spline", "pchip", "makima"):
        grid = grid_limb_sounders(ds, height_scale=np.array([22.5, 25.0]),
                                  interp_type=method)
        assert "temperature_uncertainty" not in grid
        assert "temperature_uncertainty" not in grid.temperature.attrs[
            "ancillary_variables"].split()
        assert "temperature_uncertainty dropped" in grid.temperature.attrs["comment"]
        listed = states.parse_availability(grid.attrs["availability"])
        assert listed["temperature_uncertainty"] == "not_provided"
        validate(grid, "profile")
    for method in ("linear", "nearest"):  # (kept)
        grid = grid_limb_sounders(ds, height_scale=np.array([22.5, 25.0]),
                                  interp_type=method)
        assert "temperature_uncertainty" in grid


def test_mls_precision_sentinels_are_nan():
    working = {"L2gpValue": np.full((1, 4), 220.0),
               "L2gpPrecision": np.array([[0.8, 0.0, -0.5, np.nan]])}
    np.testing.assert_array_equal(_precision(working),
                                  [[0.8, np.nan, np.nan, np.nan]])
    assert np.isnan(_precision({"L2gpValue": np.ones((2, 3)),
                                "L2gpPrecision": np.empty((0, 0))})).all()
