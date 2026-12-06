"""detrend's polynomial-fit family: band windows (wang05, allen95), the
general options (filter, order, dim, window, kernel) and their equivalence
with the older presets. Synthetic inputs only.

Tolerances: KNOWN = 1e-9 K for float64 known answers (a polynomial of degree
<= order is its own fit); F32 = 1e-4 K for the float32 Dataset outputs.
"""

import json

import numpy as np
import pytest
from test_detrend import F32, example_3d_swath, example_profile

from atmosgw.curate.analysis import detrend, smooth_array
from atmosgw.curate.data import validate

ZS = np.round(np.arange(0.0, 30.0001, 0.05), 6)  # km: the sonde grid, 50 m


def _record(out, var="temperature"):
    return json.loads(out[f"{var}_perturbation"].attrs["detrending"])


def _banded(rng, n=3):
    """Profiles: a different quadratic in each Wang band, plus a 2 km wave."""
    t = np.full((n, ZS.size), 250.0)
    for lo, hi in ((2.0, 8.9), (18.0, 24.9)):
        inside = (ZS >= lo) & (ZS <= hi)
        for p in range(n):
            a, b, c = rng.normal(size=3)
            t[p, inside] = 230 + a + b * ZS[inside] + 0.01 * c * ZS[inside] ** 2
    wave = 2.0 * np.sin(2 * np.pi * ZS / 2.0)
    return t, wave


def test_wang05_bands_known_answer():
    rng = np.random.default_rng(1)
    t, _ = _banded(rng)
    out = detrend(example_profile(t, ZS, converted_from="trajectory"), "wang05")
    bg = out["temperature_background"].values
    inside = ((ZS >= 2.0) & (ZS <= 8.9)) | ((ZS >= 18.0) & (ZS <= 24.9))
    np.testing.assert_allclose(bg[:, inside], t[:, inside], atol=F32)
    assert np.all(np.isnan(bg[:, ~inside]))
    assert np.all(np.isnan(out["temperature_perturbation"].values[:, ~inside]))
    step = _record(out)["steps"][0]
    assert step["preset"] == "wang05" and step["order"] == 2
    assert step["bands_km"] == [[2.0, 8.9], [18.0, 24.9]]
    assert step["profiles_fitted"] == [3, 3]
    validate(out, "profile")


def test_allen95_bands():
    out = detrend(example_profile(np.full((1, ZS.size), 250.0), ZS), "allen95")
    assert _record(out)["steps"][0]["bands_km"] == [[2.0, 9.0], [17.0, 24.0]]
    got = np.isfinite(out["temperature_perturbation"].values[0])
    np.testing.assert_array_equal(
        got, ((ZS >= 2.0) & (ZS <= 9.0)) | ((ZS >= 17.0) & (ZS <= 24.0)))


def test_band_fit_removes_only_the_quadratic():
    rng = np.random.default_rng(2)
    t, wave = _banded(rng, 1)
    out = detrend(example_profile(t + wave, ZS), "wang05")
    tp = out["temperature_perturbation"].values[0]
    inside = (ZS >= 18.0) & (ZS <= 24.9)
    # (3.45 cycles of a 2 km wave in a 6.9 km band: the quadratic takes some)
    assert np.corrcoef(tp[inside], wave[inside])[0, 1] > 0.95


def test_band_coverage_rule():
    rng = np.random.default_rng(3)
    t, _ = _banded(rng, 3)
    t[1, ZS > 23.0] = np.nan  # burst below the top of the upper band
    t[2, ZS < 2.5] = np.nan  # starts above the bottom of the lower band
    out = detrend(example_profile(t, ZS), "wang05")
    tp = out["temperature_perturbation"].values
    upper, lower = (ZS >= 18.0) & (ZS <= 24.9), (ZS >= 2.0) & (ZS <= 8.9)
    assert np.all(np.isnan(tp[1, upper])) and np.all(np.isfinite(tp[1, lower]))
    assert np.all(np.isnan(tp[2, lower])) and np.all(np.isfinite(tp[2, upper]))
    step = _record(out)["steps"][0]
    assert step["profiles_fitted"] == [2, 2]
    assert step["profiles_not_covered"] == [1, 1]


def test_band_gaps_skip_nan_and_fill_stay_inside_bands():
    rng = np.random.default_rng(4)
    t, _ = _banded(rng, 1)
    gap = (ZS > 5.0) & (ZS < 5.3)  # 5 levels
    t[0, gap] = np.nan
    plain = detrend(example_profile(t, ZS), "wang05")
    lower = (ZS >= 2.0) & (ZS <= 8.9)
    assert np.all(np.isnan(plain["temperature_perturbation"].values[0, lower]))
    out = detrend(example_profile(t, ZS), "wang05", skip_nan=True,
                  fill_nan="linear", fill_max_points=10)
    tp = out["temperature_perturbation"].values[0]
    inside = lower | ((ZS >= 18.0) & (ZS <= 24.9))
    assert np.all(np.isfinite(tp[inside]))  # the gap filled
    assert np.all(np.isnan(tp[~inside]))  # nothing filled between or beyond the bands
    np.testing.assert_allclose(out["temperature_background"].values[0, lower & ~gap],
                               t[0, lower & ~gap], atol=F32)


def test_polynomial_window_matches_savgol():
    rng = np.random.default_rng(5)
    t = 250 + np.cumsum(rng.normal(size=(4, 121)), axis=1)
    z = np.arange(0, 60.5, 0.5)
    ds = example_profile(t, z)
    a = detrend(ds, "savgol", mask_tropopause_kink=False)
    b = detrend(ds, "polynomial", order=2, dim="level", window=18.0,
                mask_tropopause_kink=False)
    np.testing.assert_array_equal(a["temperature_background"],
                                  b["temperature_background"])


def test_lowpass_keeps_the_fit():
    rng = np.random.default_rng(6)
    t = 250 + np.cumsum(rng.normal(size=(2, 121)), axis=1)
    ds = example_profile(t, np.arange(0, 60.5, 0.5))
    high = detrend(ds, "savgol", mask_tropopause_kink=False)
    low = detrend(ds, steps=[("savgol", {"filter": "lowpass"}), "polynomial"])
    # lowpass then a whole-profile polynomial: perturbation + background is the
    # smoothed input, i.e. the highpass background
    total = (low["temperature_perturbation"] + low["temperature_background"]).values
    np.testing.assert_allclose(total, high["temperature_background"].values,
                               atol=F32)


def test_order0_sliding_along_level_is_smoothing_in_km():
    rng = np.random.default_rng(7)
    t = 250 + rng.normal(size=(2, 121))
    ds = example_profile(t, np.arange(0, 60.5, 0.5))
    out = detrend(ds, steps=[("smooth", {"window": 2.5, "dim": "level"}),
                             "polynomial"])
    smooth = (out["temperature_perturbation"] + out["temperature_background"]).values
    np.testing.assert_allclose(smooth, smooth_array(t, (1, 5)), atol=F32)


def test_polynomial_preset_on_profiles_fits_along_level():
    z = np.arange(0, 60.5, 0.5)
    t = 250 + 0.01 * (z - 30) ** 4 / 1e3 + 0.2 * z
    out = detrend(example_profile(t[None, :], z), "polynomial")
    np.testing.assert_allclose(out["temperature_perturbation"].values, 0, atol=F32)
    assert _record(out)["steps"][0]["dim"] == "level"


@pytest.mark.parametrize("options, error, match", [
    ({"order": 1, "window": 3, "dim": "cross_track"}, ValueError, "along 'level'"),
    ({"order": 2, "window": {"cross_track": 3}}, ValueError, "order 0"),
    ({"order": 2, "window": 18.0, "kernel": "gaussian", "dim": "level"},
     ValueError, "Gaussian"),
    ({"window": [(2, 10), (9, 20)], "dim": "level"}, ValueError, "overlap"),
    ({"window": [(5, 2)], "dim": "level"}, ValueError, "low < high"),
    ({"order": 0, "window": 3, "min_points": 2}, TypeError, "min_points"),
    ({"filter": "bandpass"}, ValueError, "highpass"),
    ({"window": None}, TypeError, "needs window"),
    ({"order": -1}, ValueError, "order"),
])
def test_option_errors(options, error, match):
    ds = example_3d_swath(np.full((2, 9, 4), 250.0), altitude=np.arange(4.0))
    with pytest.raises(error, match=match):
        detrend(ds, "polynomial", **options)


def test_old_option_names_say_what_replaced_them():
    ds = example_profile(np.full((1, 121), 250.0), np.arange(0, 60.5, 0.5))
    for old in ("length_km", "size", "sigma", "abscissa"):
        with pytest.raises(TypeError, match="replaced by"):
            detrend(ds, "savgol", **{old: 1})


@pytest.mark.parametrize("fill", [{"fill_nan": "zero", "fill_ends": True},
                                  {"fill_nan": "linear"}])
def test_bands_not_fitted_are_never_filled(fill):
    rng = np.random.default_rng(8)
    t, _ = _banded(rng, 1)
    t[0, ZS > 20.0] = np.nan  # bursts inside the upper band
    out = detrend(example_profile(t, ZS), "wang05", **fill)
    upper = (ZS >= 18.0) & (ZS <= 24.9)
    assert np.all(np.isnan(out["temperature_perturbation"].values[0, upper]))
    assert np.all(np.isnan(out["temperature_background"].values[0, upper]))


def test_bands_need_ascending_heights():
    t = np.full((1, ZS.size), 250.0)
    with pytest.raises(ValueError, match="ascending"):
        detrend(example_profile(t, ZS[::-1]), "wang05")


def test_no_fill_warning_for_nan_between_bands():
    import warnings

    rng = np.random.default_rng(9)
    t, _ = _banded(rng, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = detrend(example_profile(t, ZS), "wang05", fill_nan="linear",
                      fill_max_points=10)
    assert _record(out)["fill_nan"]["perturbation_interior_nan_left"] == 0
