"""analysis.detrend and analysis.smooth: known answers and behaviour.

Synthetic inputs only (no files), so these run in CI. The comparison with
MATLAB is in tests/test_detrend_matlab.py.

Tolerances (each also stated where used):
- KNOWN = 1e-9 K: float64 known answers (a polynomial of degree <= order
  is its own background; a quadratic with gaps). The least-squares fits of
  values near 250 K round at about 1e-13 K; 1e-9 K is far above that and
  far below any real error (a wave of 0.1 K).
- F32 = 1e-4 K: Dataset-level outputs, which are float32 (spacing 1.5e-5 K
  near 250 K) and, for swaths, computed from float32 inputs (input rounding
  up to 7.6e-6 K, carried through the fit).
"""

import contextlib
import functools
import importlib
import json
import warnings

import numpy as np
import pytest
import xarray as xr
from conftest import mark_gridded
from test_data_formats import example_swath, example_time_height

from atmosgw.curate.analysis import (
    FilledValuesWarning,
    TropopauseKinkWarning,
    detrend,
    find_tropopause_kink,
    smooth_array,
)
from atmosgw.curate.data import FORMATS, load_netcdf, states, to_netcdf, validate
from atmosgw.curate.grid import grid_time_height

DT = importlib.import_module("atmosgw.curate.analysis.detrend")
KNOWN = 1e-9  # K (see the module docstring)
F32 = 1e-4  # K (see the module docstring)
Z = np.arange(0, 60.5, 0.5)  # km: 121 levels at 0.5 km
PL = ("profile", "level")
SG = {"order": 2, "length_km": 18.0, "min_points": None}
POLY = {"order": 4, "dim": "cross_track", "abscissa": "index", "min_points": None}
# the 0.7.0 default (tropopause kink mask on): the tests written for it
detrend_masked = functools.partial(detrend, mask_tropopause_kink=True)


# ------------------------------------------------------------- helpers


def example_profile(temperature, altitude, **attrs):
    """A valid profile Dataset of temperature [profile x level] (float64),
    marked as gridded (as the profile helpers below)."""
    temperature = np.array(temperature, dtype=np.float64)
    shape = temperature.shape
    altitude = np.broadcast_to(np.asarray(altitude, dtype=np.float64), shape).copy()
    flag = states.new_flags(shape)
    states.set_state(flag, np.isnan(temperature), "missing")
    ds = xr.Dataset({
        "latitude": (PL, np.zeros(shape), {"units": "degrees_north"}),
        "longitude": (PL, np.zeros(shape), {"units": "degrees_east"}),
        "time": (PL, np.full(shape, np.datetime64("2007-01-01T00:00", "us"))),
        "altitude": (PL, altitude, {"units": "km"}),
        "temperature": (PL, temperature, {
            "units": "K", "origin": "retrieved",
            "ancillary_variables": "temperature_flag"}),
        "temperature_flag": (PL, flag, states.flag_attrs()),
        "pressure": (PL, 1013.25 * np.exp(-np.nan_to_num(altitude) / 7.0), {
            "units": "hPa", "origin": "derived",
            "ancillary_variables": "pressure_flag"}),
        "pressure_flag": (PL, states.new_flags(shape), states.flag_attrs()),
    })
    _profile_attrs(ds, ["temperature_uncertainty", "pressure_uncertainty"])
    ds.attrs.update(attrs)
    return ds


def example_pw_profile(residual, waves, altitude, monkeypatch):
    """A profile Dataset whose temperature is residual + the sum of waves
    [profile x level x mode] (NaN modes count 0), with the planetary-wave fit
    (analysis._pw_fit.run) replaced by one returning waves: tests of what
    detrend does with a fit, not of the fit."""
    residual = np.array(residual, dtype=np.float64)
    waves = np.array(waves, dtype=np.float64)
    ds = example_profile(residual + np.nansum(waves, axis=-1), altitude)

    def run(ds, name, options, values, dims, say=print):
        out = np.where(np.isnan(values)[..., None], np.nan, waves)
        return (out, [f"mode {k}" for k in range(waves.shape[-1])],
                np.zeros(values.shape, dtype=bool), {})

    monkeypatch.setattr(DT._pw_fit, "run", run)
    return ds


def _profile_attrs(ds, uncertainties):
    tracked = [n for n, v in FORMATS["profile"]["variables"].items()
               if v.get("tracked") and n not in ds.variables]
    ds.attrs = {a: "" for a in FORMATS["profile"]["attrs"]}
    ds.attrs.update(format="profile", format_version=3, instrument="SYNTH",
                    product="temperature", characterisation="SYNTH-placeholder/0",
                    availability=states.format_availability(
                        {**{n: "not_requested" for n in tracked},
                         **{n: "not_provided" for n in uncertainties}}))
    mark_gridded(ds)


def gridded_series():
    """A time-height series (4 rows, two at the same time) with wave profiles
    on Z, through grid_time_height (3 merged rows on a 300 s axis of 4; the
    step given: the default, the median of the steps 300 and 600 s, is 450 s)."""
    th = example_time_height(n_time=4, n_level=Z.size)
    th = th.assign_coords(altitude=(("level",), Z, {"units": "km"}))
    th["temperature"].values[1:] = wave_profiles(3)
    return grid_time_height(th, time_step=300)


def example_3d_swath(temperature, altitude=None, segment=None):
    """A valid 3-D swath Dataset of temperature [along x cross x level]."""
    temperature = np.asarray(temperature, dtype=np.float32)
    ds = example_swath(*temperature.shape)
    flag = states.new_flags(temperature.shape)
    states.set_state(flag, np.isnan(temperature), "missing")
    dims = ds["temperature"].dims
    ds["temperature"] = (dims, temperature, ds["temperature"].attrs)
    ds["temperature_flag"] = (dims, flag, states.flag_attrs())
    if altitude is not None:
        ds["altitude"] = (("level",), np.asarray(altitude, dtype=np.float64),
                          {"units": "km"})
    if segment is not None:
        ds["segment"] = (("along_track",), np.asarray(segment, dtype=np.float64))
    return ds


def example_2d_swath(bt):
    """A valid 2-D swath Dataset of brightness_temperature [along x cross x
    channel]."""
    bt = np.asarray(bt, dtype=np.float32)
    ds = example_swath(bt.shape[0], bt.shape[1], 1).drop_vars(
        ["temperature", "temperature_flag", "altitude"])
    dims = ("along_track", "cross_track", "channel")
    flag = states.new_flags(bt.shape)
    states.set_state(flag, np.isnan(bt), "missing")
    ds["brightness_temperature"] = (dims, bt, {
        "units": "K", "origin": "measured",
        "ancillary_variables": "brightness_temperature_flag"})
    ds["brightness_temperature_flag"] = (dims, flag, states.flag_attrs())
    listed = states.parse_availability(ds.attrs["availability"])
    listed.pop("temperature_uncertainty")
    listed.update(temperature="not_in_files",
                  brightness_temperature_uncertainty="not_provided")
    ds.attrs.update(product="2d", availability=states.format_availability(listed))
    return ds


def wave_profiles(n_profile=3, altitude=Z):
    """Temperature that rises with height plus a 1 K, 6 km wave: its 2 km
    mean gradients change by at most 1.5 K/km, so it has no tropopause kink
    (no mask)."""
    phase = np.arange(n_profile)[:, None]
    return 220 + 0.5 * altitude + np.sin(2 * np.pi * altitude / 6 + phase)


def piecewise_profile(breaks, slopes, altitude=Z, t0=288.0):
    """t0 at breaks[0], then slopes[k] (K/km) from breaks[k] to breaks[k + 1]
    (the last one to the top)."""
    edges = list(breaks) + [np.inf]
    t = np.full(np.shape(altitude), t0)
    for k, slope in enumerate(slopes):
        t = t + slope * np.clip(np.asarray(altitude) - edges[k], 0,
                                edges[k + 1] - edges[k])
    return t


def kinked_profile(z0=11.0, altitude=Z):
    """-6.5 K/km from 288 K at 0 km up to z0, +2 K/km above: a tropopause
    kink of strength 2 - (-6.5) = 8.5 K/km at z0."""
    return piecewise_profile([0.0, z0], [-6.5, 2.0], altitude)


def record(out, var="temperature"):
    return json.loads(out[f"{var}_perturbation"].attrs["detrending"])


def polynomial_rows(shape, order, rng):
    """[along x cross x level] values, each cross-track row a different
    polynomial of degree `order` in the pixel number 1..N (about 250 K)."""
    x = np.arange(1, shape[1] + 1, dtype=np.float64)
    scale = (shape[1] / 2.0) ** np.arange(order + 1)
    coefficients = rng.normal(size=(shape[0], shape[2], order + 1)) / scale
    values = 250 + 5 * np.einsum("alk,ck->acl", coefficients,
                                 x[:, None] ** np.arange(order + 1))
    return values


# ---------------------------------------------------- Savitzky-Golay


@pytest.mark.parametrize("order", [2, 3])
def test_savgol_polynomial_is_its_own_background(order):
    # degree <= order: the fit is exact, edges included (they take the fit
    # to the first and last full frame)
    t = 200 + 3 * Z - 0.05 * Z ** 2 + (1e-3 * Z ** 3 if order == 3 else 0)
    t = np.vstack([t, t[::-1] + 10])
    alt = np.broadcast_to(Z, t.shape)
    bg, info = DT._savgol_step(alt, t, PL, {**SG, "order": order}, False)
    np.testing.assert_allclose(t - bg, 0, atol=KNOWN)  # (KNOWN: rounding)
    assert info["frame_levels"] == [37, 37] and info["regular_grid"]


@pytest.mark.parametrize("length, spacing, frame", [
    (18, 0.5, 37),  # 36, even: 37
    (18, -0.5, 35),  # descending: -36, even: -35 (MATLAB arithmetic)
    (7.5, 1.0, 9),  # 7.5 rounds away from zero to 8, even: 9
    (6.5, 1.0, 7),
    (-6.5, 1.0, 7),  # -6.5 rounds to -7
    (7.4, 1.0, 7),
    (7.6, 1.0, 9),
    (5, 0.5, 11),
])
def test_frame_arithmetic(length, spacing, frame):
    assert DT._frame_levels(length, spacing) == frame


def test_frame_from_the_grid():
    t = wave_profiles(2)
    _, info = DT._savgol_step(np.broadcast_to(Z, t.shape), t, PL, SG, False)
    assert info["frame_levels"] == [37, 37] and info["frame_km"] == 18.5
    down = Z[::-1]
    _, info = DT._savgol_step(np.broadcast_to(down, t.shape), t, PL, SG, False)
    assert info["frame_levels"] == [35, 35] and info["frame_km"] == 17.5


def test_irregular_grid_gets_a_frame_per_profile():
    alt = np.vstack([0.5 * np.arange(121), 0.25 * np.arange(121)])
    t = wave_profiles(2, alt)
    bg, info = DT._savgol_step(alt, t, PL, SG, False)
    assert not info["regular_grid"] and info["frame_levels"] == [37, 73]
    for p in range(2):  # each profile as if alone (then regular)
        alone, one = DT._savgol_step(alt[p:p + 1], t[p:p + 1], PL, SG, False)
        assert one["regular_grid"]
        # (4 float64 spacings of the largest value: the fit of one profile and
        # of a batch need not round identically, e.g. in the matrix products)
        np.testing.assert_allclose(bg[p], alone[0], rtol=0,
                                   atol=4 * np.spacing(np.nanmax(np.abs(alone))))


@pytest.mark.parametrize("n_levels, options", [
    (20, SG),  # 37 levels > 20
    (121, {**SG, "length_km": 1.0, "order": 3}),  # 3 levels, not > order 3
])
def test_unsuitable_frame_raises(n_levels, options):
    t = wave_profiles(1, Z[:n_levels])
    with pytest.raises(ValueError, match="frame"):
        DT._savgol_step(Z[None, :n_levels], t, PL, options, False)


def test_one_nan_removes_half_a_frame_either_side():
    t = wave_profiles(1)
    t[0, 60] = np.nan
    bg, _ = DT._savgol_step(Z[None, :], t, PL, SG, False)
    lost = np.abs(np.arange(121) - 60) <= 18  # half of 37
    np.testing.assert_array_equal(np.isnan(bg[0]), lost)


# ------------------------------------------------------ regular spacing


def _irregular_profiles():
    """Two profiles, 0.5 km and 0.25 km levels: spacing spread far above 1 %."""
    alt = np.vstack([0.5 * np.arange(121), 0.25 * np.arange(121)])
    return example_profile(wave_profiles(2, alt), alt), alt


def test_irregular_gridded_profiles_get_a_frame_per_profile():
    # (an uneven grid, e.g. an uneven height_scale given to a gridder: the
    # filter still works in index, with each profile's own mean spacing)
    ds, alt = _irregular_profiles()
    out = detrend(ds, mask_tropopause_kink=False)
    t = ds["temperature"].values
    bg, info = DT._savgol_step(alt, t, PL, SG, False)
    assert info["frame_levels"] == [37, 73]
    np.testing.assert_array_equal(out["temperature_background"],
                                  bg.astype(np.float32))
    np.testing.assert_array_equal(out["temperature_perturbation"],
                                  (t - bg).astype(np.float32))
    info = record(out)
    assert "require_regular" not in info
    assert info["steps"][0]["regular_grid"] is False


def test_regular_grid_threshold():
    # spacing spread (std / mean of the level steps) 0.9 %: one frame for
    # every profile; 1.1 %: a frame per profile (REGULAR_GRID_TOLERANCE)
    rng = np.random.default_rng(11)
    noise = rng.standard_normal(120)
    noise = (noise - noise.mean()) / noise.std(ddof=1)
    for spread, regular in ((0.009, True), (0.011, False)):
        alt = np.concatenate([[0.0], np.cumsum(0.5 * (1 + spread * noise))])
        np.testing.assert_allclose(DT._spread(np.diff(alt)), spread,
                                   rtol=1e-12)  # (float64 rounding of a cumsum)
        _, info = DT._savgol_step(alt[None, :], wave_profiles(1, alt), PL, SG, False)
        assert info["regular_grid"] is regular


def test_native_data_refused_naming_the_gridder():
    profile = example_profile(wave_profiles(), Z)
    swath = _random_swath()[0]
    series = gridded_series()
    for ds, gridder in ((profile, "grid_limb_sounders"),
                        (swath, "grid_nadir_sounders"),
                        (series, "grid_time_height")):
        detrend(ds, mask_tropopause_kink=False)  # (gridded: taken)
        native = ds.copy()
        del native.attrs["gridding"]
        with pytest.raises(ValueError, match=f"native.*grid\\.{gridder} first"):
            detrend(native)
    # the old mark of gridded output is not enough
    old = swath.copy()
    del old.attrs["gridding"]
    old.attrs["grid"] = "regular"
    with pytest.raises(ValueError, match="grid_nadir_sounders"):
        detrend(old)
    # converted profiles name the gridder of the format they came from
    native = profile.copy()
    del native.attrs["gridding"]
    with pytest.raises(ValueError, match="grid_time_height before data.to_profiles"):
        detrend(native.assign_attrs(converted_from="time_height"))
    with pytest.raises(ValueError, match="grid_trajectories"):
        detrend(native.assign_attrs(converted_from="trajectory"))


def test_altitude_in_metres_is_refused():
    # altitude in m used to run silently as km (wang05 bands: all NaN, no message)
    ds = example_profile(wave_profiles(), Z * 1000.0)
    with pytest.raises(ValueError, match="km.*metres.*check_units=False"):
        detrend(ds)
    detrend(example_profile(wave_profiles(), Z), mask_tropopause_kink=False)
    detrend(ds, preset="polynomial", mask_tropopause_kink=False,
            check_units=False)  # (not checked)


def test_gridded_time_height_series():
    # repeated times merged by grid_time_height; smoothing along time and the
    # vertical filter then run on the regular axis
    series = gridded_series()
    assert series.sizes == {"time": 4, "level": Z.size}
    out = detrend(series, steps=[("smooth", {"window": {"time": 3}}), "savgol"],
                  mask_tropopause_kink=False)
    validate(out, "time_height")


def test_profile_with_all_nan_heights():
    """On an otherwise regular grid a profile whose heights are all NaN gets
    NaN, not_computed where it has a value (it used to get the common frame)."""
    t = wave_profiles(3)
    alt = np.broadcast_to(Z, t.shape).copy()
    alt[1] = np.nan
    ds = example_profile(t, alt)
    out = detrend(ds)
    for name in ("temperature_perturbation", "temperature_background"):
        values, flag = out[name].values, out[f"{name}_flag"].values
        assert np.isnan(values[1]).all()
        assert states.has_state(flag, "not_computed")[1].all()
        assert np.isfinite(values[[0, 2]]).all()
    rest = detrend(example_profile(t[[0, 2]], Z))  # the others as if alone
    # (one float32 spacing of the largest value: float64 fits of different
    # batches may round differently, which can flip the float32 rounding)
    alone = rest["temperature_perturbation"].values
    np.testing.assert_allclose(out["temperature_perturbation"].values[[0, 2]], alone,
                               rtol=0, atol=np.spacing(np.nanmax(np.abs(alone))))
    assert record(out)["steps"][0]["regular_grid"] is True
    # the same in the array function, and with only one height left
    alt[1, 60] = 30.0
    bg, info = DT._savgol_step(alt, t, PL, SG, False)
    assert np.isnan(bg[1]).all() and info["frame_levels"] == [37, 37]


# ------------------------------------------------------------ skip_nan


def test_savgol_skip_nan_same_where_nothing_missing():
    t = wave_profiles(3)
    alt = np.broadcast_to(Z, t.shape)
    a, _ = DT._savgol_step(alt, t, PL, SG, False)
    b, _ = DT._savgol_step(alt, t, PL, SG, True)
    np.testing.assert_array_equal(a, b)


def test_savgol_skip_nan_only_the_missing_point():
    t = wave_profiles(2)
    t[0, 60] = np.nan
    alt = np.broadcast_to(Z, t.shape)
    bg, _ = DT._savgol_step(alt, t, PL, SG, True)
    expected = np.zeros(t.shape, bool)
    expected[0, 60] = True
    np.testing.assert_array_equal(np.isnan(bg), expected)
    plain, _ = DT._savgol_step(alt, t, PL, SG, False)
    np.testing.assert_array_equal(bg[1], plain[1])  # (the full profile untouched)


def test_savgol_skip_nan_recovers_a_quadratic_with_gaps():
    t = (200 + 3 * Z - 0.05 * Z ** 2)[None, :].copy()
    gaps = [0, 1, 17, 40, 41, 42, 60, 100, 119, 120]
    t[0, gaps] = np.nan
    bg, _ = DT._savgol_step(Z[None, :], t, PL, SG, True)
    np.testing.assert_array_equal(np.isnan(bg), np.isnan(t))
    np.testing.assert_allclose(bg, t, atol=KNOWN)  # (KNOWN: rounding)


def test_savgol_min_points():
    t = wave_profiles(1)
    t[0, 60] = np.nan
    alt = Z[None, :]
    plain, _ = DT._savgol_step(alt, t, PL, SG, False)
    # every frame point required: the same NaN as without skip_nan
    full, _ = DT._savgol_step(alt, t, PL, {**SG, "min_points": 37}, True)
    np.testing.assert_array_equal(np.isnan(full), np.isnan(plain))
    # 36 of 37 enough: only the missing point
    most, _ = DT._savgol_step(alt, t, PL, {**SG, "min_points": 36}, True)
    assert np.flatnonzero(np.isnan(most[0])).tolist() == [60]
    # default, 19 of 37 (just over half): beside a one-sided gap at most 18
    # are missing, so every value present is computed ...
    t[0, 51:70] = np.nan
    gap, _ = DT._savgol_step(alt, t, PL, SG, True)
    np.testing.assert_array_equal(np.isnan(gap), np.isnan(t))
    # ... but a lone value between two gaps (1 of 37 present) is not
    t[0, 30:51] = np.nan
    t[0, 48] = 230.0
    gap, _ = DT._savgol_step(alt, t, PL, SG, True)
    assert np.isnan(gap[0, 48])


def test_polynomial_skip_nan_rows():
    rng = np.random.default_rng(1)
    t = polynomial_rows((3, 11, 2), 4, rng)
    t[0, 4, 0] = np.nan  # one missing pixel
    t[1, :6, 1] = np.nan  # 6 of 11 missing: 5 left, fewer than the 6 needed
    dims = ("along_track", "cross_track", "level")
    plain, _ = DT._polynomial_step(None, t, dims, POLY, False)
    assert np.isnan(plain[0, :, 0]).all() and np.isnan(plain[1, :, 1]).all()
    assert np.isfinite(plain[2]).all()
    gappy, info = DT._polynomial_step(None, t, dims, POLY, True)
    assert np.flatnonzero(np.isnan(gappy[0, :, 0])).tolist() == [4]
    np.testing.assert_allclose(gappy[0, :, 0], t[0, :, 0], atol=KNOWN)
    assert np.isnan(gappy[1, :, 1]).all()  # too few points: stays NaN
    assert info["rows_with_gaps_fitted"] == 1
    finite = np.isfinite(plain)
    np.testing.assert_array_equal(gappy[finite], plain[finite])
    # min_points: 11 required, so the one-gap row stays NaN too
    strict, _ = DT._polynomial_step(None, t, dims, {**POLY, "min_points": 11}, True)
    assert np.isnan(strict[0, :, 0]).all()


# ---------------------------------------------------------- polynomial


def test_polynomial_rows_of_degree_up_to_order_are_their_own_background():
    rng = np.random.default_rng(2)
    dims = ("along_track", "cross_track", "level")
    for degree in range(5):
        t = polynomial_rows((4, 11, 3), degree, rng)
        bg, info = DT._polynomial_step(None, t, dims, POLY, False)
        np.testing.assert_allclose(t - bg, 0, atol=KNOWN)  # (KNOWN: rounding)
    assert info["points"] == 11


def test_polynomial_equals_a_least_squares_fit_per_row():
    rng = np.random.default_rng(3)
    t = 250 + rng.normal(size=(4, 11, 3))
    bg, _ = DT._polynomial_step(None, t, ("along_track", "cross_track", "level"),
                                POLY, False)
    x = np.arange(1, 12, dtype=float)
    for a in range(4):
        for level in range(3):
            c = np.polynomial.polynomial.polyfit(x, t[a, :, level], 4)
            np.testing.assert_allclose(bg[a, :, level],
                                       np.polynomial.polynomial.polyval(x, c),
                                       atol=KNOWN)


def test_polynomial_on_long_rows_and_high_orders():
    # powers of the raw pixel number lost rank here (order 6 from about 400
    # points, order 4 from about 7000): the background was not a fit at all
    dims = ("along_track", "cross_track", "level")
    for n, order in ((701, 6), (8000, 4)):
        x = np.linspace(-1, 1, n)
        wave = np.sin(2 * np.pi * np.arange(n) / 37.0)
        t = (250 + 30 * x - 20 * x ** 2 + 10 * x ** order + wave)[None, :, None]
        bg, _ = DT._polynomial_step(None, t, dims, {**POLY, "order": order}, False)
        c = np.polynomial.polynomial.polyfit(x, t[0, :, 0], order)
        np.testing.assert_allclose(bg[0, :, 0], np.polynomial.polynomial.polyval(x, c),
                                   atol=1e-7)


def test_polynomial_abscissa_coordinate():
    x = 10 * np.arange(11, dtype=float) ** 1.5  # km, not linear in pixel number
    t = (250 + 0.05 * x - 2e-4 * x ** 2)[None, :, None] * np.ones((2, 1, 3))
    dims = ("along_track", "cross_track", "level")
    coord = xr.Dataset({"distance_cross": (("cross_track",), x)})
    bg, _ = DT._polynomial_step(coord, t, dims,
                                {**POLY, "order": 2, "abscissa": "distance_cross"},
                                False)
    np.testing.assert_allclose(t - bg, 0, atol=KNOWN)
    bg, _ = DT._polynomial_step(coord, t, dims, {**POLY, "order": 2}, False)
    assert np.max(np.abs(t - bg)) > 0.01  # (in pixel number it is not quadratic)
    with pytest.raises(ValueError, match="abscissa"):
        DT._polynomial_step(coord, t, dims, {**POLY, "abscissa": "distance_along"},
                            False)


def test_polynomial_any_dim():
    rng = np.random.default_rng(4)
    t = np.moveaxis(polynomial_rows((3, 9, 2), 4, rng), 1, 0)  # degree 4 along axis 0
    dims = ("along_track", "cross_track", "level")
    bg, _ = DT._polynomial_step(None, t, dims, {**POLY, "dim": "along_track"}, False)
    np.testing.assert_allclose(t - bg, 0, atol=KNOWN)
    # the same as moving that dimension to cross_track
    s = 250 + rng.normal(size=(9, 3, 2))
    a, _ = DT._polynomial_step(None, s, dims, {**POLY, "dim": "along_track"}, False)
    b, _ = DT._polynomial_step(None, np.moveaxis(s, 0, 1), dims, POLY, False)
    np.testing.assert_allclose(a, np.moveaxis(b, 1, 0), atol=KNOWN)


def test_polynomial_per_channel_in_a_2d_swath():
    rng = np.random.default_rng(5)
    bt = polynomial_rows((5, 11, 3), 4, rng)  # [along x cross x channel]
    ds = example_2d_swath(bt)
    out = detrend(ds)
    assert record(out, "brightness_temperature")["steps"][0]["preset"] == "polynomial"
    # (F32: float32 input and output)
    np.testing.assert_allclose(out["brightness_temperature_perturbation"], 0,
                               atol=F32)
    validate(out, "swath")


def test_too_few_points_for_the_polynomial():
    ds = example_3d_swath(np.full((2, 4, 3), 250.0))
    with pytest.raises(ValueError, match="needs more than"):
        detrend(ds)


# ----------------------------------------------------------- hindley23


def _pw_inputs():
    rng = np.random.default_rng(6)
    residual = rng.normal(size=(3, 121))
    waves = 55 + rng.normal(size=(3, 121, 4))  # (four modes: about 220 K)
    waves[0, 5, :] = np.nan  # every mode missing: background NaN
    waves[1, 7, 1:] = np.nan  # some modes missing: the sum of the others
    residual[2, 9] = np.nan
    return residual, waves


def test_planetary_wave_step(monkeypatch):
    """A planetary-wave step subtracts the sum of the modes; where any mode is
    missing, perturbation and background are NaN (not_computed)."""
    residual, waves = _pw_inputs()
    ds = example_pw_profile(residual, waves, Z, monkeypatch)
    assert record(detrend(ds, window=18.0, mask_tropopause_kink=False))[
        "steps"][0]["preset"] == "savgol"  # (the default for profiles)
    out = detrend(ds, "hindley23", outlier_removal=False)
    all_modes = np.isfinite(waves).all(-1)
    want = np.where(all_modes, residual, np.nan)
    np.testing.assert_allclose(out["temperature_perturbation"], want, atol=F32)
    np.testing.assert_allclose(out["temperature_background"],
                               np.where(all_modes & np.isfinite(residual),
                                        waves.sum(-1), np.nan), atol=F32)
    flag = out["temperature_background_flag"].values
    assert states.has_state(flag, "not_computed")[0, 5]
    assert states.has_state(flag, "not_computed")[1, 7]
    assert states.has_state(out["temperature_perturbation_flag"].values,
                            "missing")[2, 9]
    np.testing.assert_allclose(out["temperature_background_modes"].values[1, 0],
                               waves[1, 0], atol=F32)
    assert "tropopause_kink_altitude" not in out  # (no vertical filter, no mask)
    validate(out, "profile")


def test_planetary_wave_outlier_removal(monkeypatch):
    """MATLAB's H23_OutRem (the default): no perturbation or background where
    the background is below 100 K, or above 400 K below 100 km."""
    residual, waves = _pw_inputs()
    waves[2, 20, :] = 110.0  # 440 K at Z[20] (below 100 km)
    waves[0, 30, :] = 20.0  # 80 K
    out = detrend(example_pw_profile(residual, waves, Z, monkeypatch), "ern18")
    pert, bg = (out[f"temperature_{n}"].values for n in ("perturbation", "background"))
    for where in ((2, 20), (0, 30)):
        assert np.isnan(pert[where]) and np.isnan(bg[where])
    assert record(out)["steps"][0]["values_removed_as_outliers"] == 2
    flag = out["temperature_perturbation_flag"].values
    assert states.has_state(flag, "outside_physical_range")[2, 20]
    assert states.has_state(flag, "outside_physical_range")[0, 30]
    validate(out, "profile")


def test_kept_outliers_keep_their_states():
    """A value loaded with keep_outliers=True carries its "removed as bad"
    state onto the outputs; "missing" does not stay on a value that exists."""
    ds = example_profile(wave_profiles(), Z)
    flag = ds["temperature_flag"].values.copy()
    states.set_state(flag, np.arange(flag.size).reshape(flag.shape) == 40,
                     "outside_physical_range")
    ds["temperature_flag"] = (ds["temperature_flag"].dims, flag,
                              ds["temperature_flag"].attrs)
    out = detrend(ds, mask_tropopause_kink=False)
    assert np.isfinite(out["temperature_perturbation"].values.ravel()[40])
    assert states.has_state(out["temperature_perturbation_flag"].values,
                            "outside_physical_range").ravel()[40]


def test_planetary_wave_step_in_a_chain(monkeypatch):
    residual, waves = _pw_inputs()
    ds = example_pw_profile(residual, waves, Z, monkeypatch)
    with pytest.raises(ValueError, match="one planetary-wave step"):
        detrend(ds, steps=["pwgrid", "hindley23"])
    out = detrend(ds, steps=[("pwgrid", {"outlier_removal": False}), "savgol"],
                  mask_tropopause_kink=False)
    # savgol on the residual; backgrounds add
    all_modes = np.isfinite(waves).all(-1)
    left = np.where(all_modes, residual, np.nan)
    bg, _ = DT._savgol_step(np.broadcast_to(Z, residual.shape), left, PL, SG,
                            False)
    np.testing.assert_allclose(out["temperature_perturbation"], left - bg,
                               atol=F32)
    np.testing.assert_allclose(out["temperature_background"],
                               waves.sum(-1) + bg, atol=F32)
    validate(out, "profile")


# ------------------------------------------------------------ smoothing


def test_smooth_constant_unchanged():
    x = np.full((6, 7, 5), 250.0)
    for kernel in ("box", "gaussian"):
        np.testing.assert_allclose(smooth_array(x, (3, 5, 1), kernel), x,
                                   rtol=0, atol=1e-12)  # (summing 1/3s: 1e-13)


def test_box_mean_known_answer():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    # edges repeated: (1 + 1 + 2) / 3 and (4 + 5 + 5) / 3
    # (1e-14: means of three values up to 11, float64 spacing 1.8e-15 there,
    # so a few roundings; any real error is far larger)
    np.testing.assert_allclose(smooth_array(x, 3), [4 / 3, 2, 3, 4, 14 / 3],
                               atol=1e-14)
    y = np.arange(12, dtype=float).reshape(3, 4)
    got = smooth_array(y, (3, 1))
    expected = np.vstack([(2 * y[0] + y[1]) / 3, y[1], (y[1] + 2 * y[2]) / 3])
    np.testing.assert_allclose(got, expected, atol=1e-14)  # (as above)
    np.testing.assert_array_equal(smooth_array(y, (1, 1)), y)


@pytest.mark.parametrize("size, sigma", [(5, 0.65), (5, 1.0), (7, 0.65), (3, 0.3)])
def test_gaussian_weights(size, sigma):
    half = (size - 1) // 2
    impulse = np.zeros(2 * size + 1)
    impulse[size] = 1.0
    got = smooth_array(impulse, size, "gaussian", sigma)[size - half:size + half + 1]
    k = np.arange(-half, half + 1)
    expected = np.exp(-k ** 2 / (2 * (sigma * half) ** 2))  # std: sigma * half
    # (weights below 1, float64 spacing at most 1.1e-16: 1e-15 is a few
    # roundings; their sum of up to 7 terms near 1, 1e-14)
    np.testing.assert_allclose(got, expected / expected.sum(), atol=1e-15)
    assert abs(got.sum() - 1) < 1e-14


@pytest.mark.parametrize("size", [2, (3, 4), 0, 1.5])
def test_bad_size_rejected(size):
    with pytest.raises(ValueError, match="odd"):
        smooth_array(np.zeros((5, 5)), size)


def test_smooth_nan():
    x = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0])
    np.testing.assert_array_equal(np.isnan(smooth_array(x, 3)),
                                  [False, True, True, True, False, False, False])
    got = smooth_array(x, 3, skip_nan=True)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(x))
    # (1e-14: means of up to three values below 8, as test_box_mean_known_answer)
    np.testing.assert_allclose(got[[0, 1, 3, 4]], [4 / 3, 1.5, 4.5, 5], atol=1e-14)


def test_swath_smoothing_stays_within_segments():
    t = np.where(np.arange(6)[:, None, None] < 3, 250.0, 260.0) * np.ones((6, 9, 2))
    steps = [("smooth", {"window": {"along_track": 3}}), "polynomial"]
    out = detrend(example_3d_swath(t, segment=[1, 1, 1, 2, 2, 2]), steps=steps,
                  keep_steps=True)
    np.testing.assert_allclose(out["temperature_perturbation_step1"], t, atol=F32)
    mixed = detrend(example_3d_swath(t), steps=steps, keep_steps=True)
    assert np.max(np.abs(mixed["temperature_perturbation_step1"] - t)) > 3


def test_smooth_needs_size():
    with pytest.raises(TypeError, match="needs window"):
        detrend(example_3d_swath(np.full((3, 9, 2), 250.0)),
                steps=["smooth", "polynomial"])


# --------------------------------------------------------------- chains


def _random_swath(seed=7, segment=None):
    rng = np.random.default_rng(seed)
    t = (250 + rng.normal(size=(8, 11, 4))).astype(np.float32)
    return example_3d_swath(t, segment=segment), t.astype(np.float64)


def test_chain_equals_steps_by_hand():
    ds, t = _random_swath()
    dims = ds["temperature"].dims
    out = detrend(ds, steps=[("smooth", {"window": {"cross_track": 3,
                                                  "along_track": 3}}),
                             "polynomial"], keep_steps=True)
    smoothed = smooth_array(t, (3, 3, 1))
    bg, _ = DT._polynomial_step(ds, smoothed, dims, POLY, False)
    # (F32: float32 outputs; here the input is the same float32 values)
    np.testing.assert_allclose(out["temperature_perturbation"], smoothed - bg,
                               atol=F32)
    np.testing.assert_allclose(out["temperature_background"], bg, atol=F32)
    np.testing.assert_allclose(out["temperature_perturbation_step1"], smoothed,
                               atol=F32)
    np.testing.assert_array_equal(out["temperature_perturbation_step2"],
                                  out["temperature_perturbation"])
    steps = record(out)["steps"]
    assert [s["preset"] for s in steps] == ["smooth", "polynomial"]
    assert steps[0]["size_by_dimension"] == {"along_track": 3, "cross_track": 3,
                                             "level": 1}


def test_chain_backgrounds_add():
    ds, t = _random_swath()
    dims = ds["temperature"].dims
    out = detrend(ds, steps=["polynomial", ("polynomial", {"dim": "along_track"})])
    bg1, _ = DT._polynomial_step(ds, t, dims, POLY, False)
    bg2, _ = DT._polynomial_step(ds, t - bg1, dims, {**POLY, "dim": "along_track"},
                                 False)
    np.testing.assert_allclose(out["temperature_background"], bg1 + bg2, atol=F32)
    np.testing.assert_allclose(out["temperature_perturbation"], t - bg1 - bg2,
                               atol=F32)
    assert "temperature_perturbation_step1" not in out  # (keep_steps False)


def test_chain_errors():
    ds, _ = _random_swath()
    with pytest.raises(ValueError, match="no background"):
        detrend(ds, steps=[("smooth", {"window": 3})])
    with pytest.raises(TypeError, match="not both"):
        detrend(ds, preset="polynomial", steps=["polynomial"])
    with pytest.raises(TypeError, match="not both"):
        detrend(ds, steps=["polynomial"], order=3)
    with pytest.raises(TypeError, match="no option"):
        detrend(ds, preset="polynomial", frame=3)
    with pytest.raises(TypeError, match="replaced by window"):
        detrend(ds, steps=[("polynomial", {"length_km": 3})])
    with pytest.raises(ValueError, match="Unknown preset"):
        detrend(ds, preset="fft")
    with pytest.raises(ValueError, match="empty"):
        detrend(ds, steps=[])


def test_aliases():
    ds, t = _random_swath()
    a = detrend(ds, steps=[("boxcar", {"window": {"cross_track": 3}}), "polynomial"])
    b = detrend(ds, steps=[("smooth", {"window": {"cross_track": 3}}), "polynomial"])
    np.testing.assert_array_equal(a["temperature_perturbation"],
                                  b["temperature_perturbation"])
    g = detrend(ds, steps=[("gaussian", {"window": {"cross_track": 5}}), "polynomial"])
    assert record(g)["steps"][0]["kernel"] == "gaussian"
    assert record(g)["steps"][0]["sigma"] == 0.65
    # sigma: the default is 0.65 (bit-identical); another value changes the fit
    same = detrend(ds, steps=[("gaussian", {"window": {"cross_track": 5},
                                            "sigma": 0.65}), "polynomial"])
    np.testing.assert_array_equal(same["temperature_perturbation"],
                                  g["temperature_perturbation"])
    wide = detrend(ds, steps=[("gaussian", {"window": {"cross_track": 5},
                                            "sigma": 2.0}), "polynomial"])
    assert record(wide)["steps"][0]["sigma"] == 2.0
    assert not np.allclose(wide["temperature_perturbation"],
                           g["temperature_perturbation"])
    with pytest.raises(ValueError, match="sigma"):
        detrend(ds, "gaussian", window={"cross_track": 5}, sigma=0)


# ------------------------------------------------------ defaults by format


def _method(out, var="temperature"):
    return record(out, var)["steps"][0]


def test_defaults_by_format():
    profile = detrend(example_profile(wave_profiles(), Z))
    step = _method(profile)
    assert step["preset"] == "savgol" and step["window"] == 18.0
    assert step["order"] == 2

    out = detrend(gridded_series())
    assert _method(out)["preset"] == "savgol" and _method(out)["window"] == 18.0
    validate(out, "time_height")

    swath = detrend(_random_swath()[0])
    step = _method(swath)
    assert step["preset"] == "polynomial" and step["order"] == 4
    assert step["dim"] == "cross_track" and step["window"] == "all"

    rng = np.random.default_rng(8)
    two_d = detrend(example_2d_swath(250 + rng.normal(size=(4, 11, 2))))
    assert "brightness_temperature_perturbation" in two_d
    assert _method(two_d, "brightness_temperature")["preset"] == "polynomial"

    sonde = detrend(example_profile(wave_profiles(), Z,
                                    converted_from="trajectory"))
    step = _method(sonde)
    assert step["window"] == 5.0 and step["frame_levels"] == [11, 11]
    # (an explicit length is kept)
    sonde = detrend(example_profile(wave_profiles(), Z, converted_from="trajectory"),
                    window=10.0)
    assert _method(sonde)["window"] == 10.0


def test_trajectory_refused():
    ds = xr.Dataset(attrs={"format": "trajectory", "instrument": "DWDsondes"})
    with pytest.raises(ValueError, match="grid_trajectories"):
        detrend(ds)
    with pytest.raises(ValueError, match="trajectory_wavelet"):
        detrend(ds.assign_attrs(instrument="FAAM"))
    with pytest.raises(ValueError, match="format"):
        detrend(xr.Dataset())


def test_hlos_wind_needs_var():
    ds = example_profile(wave_profiles(), Z, product="hlos_wind")
    ds = ds.rename({"temperature": "hlos_wind", "temperature_flag": "hlos_wind_flag"})
    ds["hlos_wind"].attrs.update(units="m s-1",
                                 ancillary_variables="hlos_wind_flag")
    with pytest.raises(ValueError, match="var="):
        detrend(ds)
    out = detrend(ds, var="hlos_wind", mask_tropopause_kink=False)
    assert out["hlos_wind_perturbation"].attrs["units"] == "m s-1"
    with pytest.raises(ValueError, match="not in the Dataset"):
        detrend(ds, var="eastward_wind")


# ---------------------------------------------------------------- outputs


def _flagged_profile():
    t = wave_profiles(3)
    t[0, 60] = np.nan
    ds = example_profile(t, Z)
    states.set_state(ds["temperature_flag"].values, np.eye(3, 121, 10, bool),
                     "a_priori_dominated")
    return ds


def test_outputs():
    ds = _flagged_profile()
    before = ds.copy(deep=True)
    out = detrend_masked(ds)
    xr.testing.assert_identical(ds, before)  # (the input is not altered)
    for name in ("temperature_perturbation", "temperature_background"):
        v = out[name]
        assert v.dims == PL and v.dtype == np.float32
        assert v.attrs["units"] == "K" and v.attrs["origin"] == "derived"
        assert v.attrs["ancillary_variables"] == f"{name}_flag"
        assert out[f"{name}_flag"].dtype == states.FLAG_DTYPE
    total = (out["temperature_perturbation"].values.astype(float)
             + out["temperature_background"].values)
    finite = np.isfinite(total)
    np.testing.assert_allclose(total[finite], ds["temperature"].values[finite],
                               atol=F32)
    info = record(out)
    assert info["variable"] == "temperature" and info["skip_nan"] is False
    step = info["steps"][0]
    assert set(DT.PRESETS["savgol"]) <= set(step)
    assert step["frame_levels"] == [37, 37] and step["frame_km"] == 18.5
    assert step["regular_grid"] is True
    assert info["tropopause_kink_mask"]["half_width_km"] == 2.0
    assert info["tropopause_kink_mask"]["values_masked"] == 0
    listed = states.parse_availability(out.attrs["availability"])
    assert listed["temperature_perturbation_uncertainty"] == "not_provided"
    assert listed["temperature_background_uncertainty"] == "not_provided"
    assert "temperature_perturbation" in out.attrs["state_counts"]
    validate(out, "profile")


def test_output_flags():
    ds = _flagged_profile()
    out = detrend_masked(ds)
    given = ds["temperature_flag"].values
    lost = np.zeros((3, 121), bool)
    lost[0] = np.abs(np.arange(121) - 60) <= 18
    for name in ("temperature_perturbation", "temperature_background"):
        values, flag = out[name].values, out[f"{name}_flag"].values
        np.testing.assert_array_equal(np.isnan(values), lost)
        # input states carried
        np.testing.assert_array_equal(flag & given, given)
        np.testing.assert_array_equal(states.has_state(flag, "derived"),
                                      np.isfinite(values))
        np.testing.assert_array_equal(
            states.has_state(flag, "not_computed"),
            np.isnan(values) & ~states.no_value_mask(given))
        assert not states.has_state(flag, "not_computed")[0, 60]  # (missing)
        assert states.has_state(flag, "a_priori_dominated")[1, 11]


def test_validate_each_format():
    validate(detrend_masked(_flagged_profile()), "profile")
    validate(detrend_masked(_random_swath()[0]), "swath")
    validate(detrend_masked(gridded_series()), "time_height")


def test_existing_outputs_need_overwrite():
    ds, _ = _random_swath()
    out = detrend_masked(ds)
    with pytest.raises(ValueError, match="overwrite=True"):
        detrend_masked(out)
    again = detrend_masked(out, steps=[("polynomial", {"order": 2})], overwrite=True)
    assert _method(again)["order"] == 2
    assert again.attrs["state_counts"].count("temperature_perturbation:") == 1
    validate(again, "swath")
    # the producer's own perturbation in a 2-D swath
    rng = np.random.default_rng(9)
    two_d = example_2d_swath(250 + rng.normal(size=(4, 11, 2)))
    first = detrend_masked(two_d)
    with pytest.raises(ValueError, match="already in the Dataset"):
        detrend_masked(first)
    validate(detrend_masked(first, overwrite=True), "swath")


def test_netcdf_round_trip(tmp_path):
    out = detrend_masked(_flagged_profile())
    to_netcdf(out, tmp_path / "detrended.nc")
    back = load_netcdf(tmp_path / "detrended.nc")
    for name in ("temperature_perturbation", "temperature_background",
                 "temperature_perturbation_flag", "tropopause_kink_altitude",
                 "tropopause_kink_strength"):
        np.testing.assert_array_equal(back[name].values, out[name].values)
        assert back[name].dtype == out[name].dtype
    assert (back["temperature_perturbation"].attrs["detrending"]
            == out["temperature_perturbation"].attrs["detrending"])


# ----------------------------------------------------- tropopause kink


@pytest.mark.parametrize("z0, level", [(11.0, 11.0), (11.3, 11.5), (16.7, 16.5)])
def test_find_tropopause_kink(z0, level):
    """-6.5 K/km below z0, +2 K/km above: found at the level nearest z0
    (within the 0.5 km spacing). At a distance d from z0 the 2 km mean
    gradient below is -6.5 + 8.5 d / 2, so the strength is 8.5 (1 - d / 2)
    K/km: 8.5 on the kink, 7.65 for d = 0.2 (KNOWN: float64 rounding)."""
    t = kinked_profile(z0)
    height, strength = find_tropopause_kink(Z, t)
    assert height.shape == strength.shape == (1,)
    assert height[0] == level and abs(height[0] - z0) <= 0.5
    np.testing.assert_allclose(strength, 8.5 * (1 - abs(level - z0) / 2),
                               atol=KNOWN)
    # descending level order: the same
    down = find_tropopause_kink(Z[::-1], t[::-1])
    assert down[0][0] == height[0]
    np.testing.assert_allclose(down[1], strength, atol=KNOWN)


def test_find_tropopause_kink_min_strength():
    weak = piecewise_profile([0.0, 11.0], [-1.0, 1.0])  # strength 2 K/km
    assert np.isnan(find_tropopause_kink(Z, weak)).all()  # (below 3 K/km)
    height, strength = find_tropopause_kink(Z, weak, min_strength=1.5)
    assert height[0] == 11.0
    np.testing.assert_allclose(strength, 2.0, atol=KNOWN)


def test_find_tropopause_kink_needs_a_sign_change():
    """Cooling then isothermal is no tropopause kink: the winter polar
    stratosphere (HIRDLS, 70 N, 2007-01-01: 3.2 K/km at 18-21 km, then
    nearly isothermal), which the rejected lapse-rate rule marked."""
    z = np.arange(18.0, 60.5, 0.5)
    t = np.where(z < 21, 209.5 - 3.2 * (z - 18.0), 199.9 + 0.0 * (z - 21.0))
    assert np.isnan(find_tropopause_kink(z, t)).all()
    # the same at 6.5 K/km from the ground
    assert np.isnan(find_tropopause_kink(Z, 288.0 - 6.5 * np.minimum(Z, 11.0))).all()
    # only warming, only cooling, or the wave profiles (no 3 K/km change)
    assert np.isnan(find_tropopause_kink(Z, 200.0 + 2.0 * Z)).all()
    assert np.isnan(find_tropopause_kink(Z, 288.0 - 6.5 * Z)).all()
    assert np.isnan(find_tropopause_kink(Z, wave_profiles(3))).all()


@pytest.mark.parametrize("slopes, level, expected", [
    ([-6.5, 1.0, -6.5, 3.0], 16.0, 9.5),  # 7.5 K/km at 8 km, 9.5 at 16 km
    ([-6.5, 4.0, -6.5, 1.0], 8.0, 10.5),  # 10.5 K/km at 8 km, 7.5 at 16 km
])
def test_find_tropopause_kink_strongest(slopes, level, expected):
    t = piecewise_profile([0.0, 8.0, 12.0, 16.0], slopes)
    height, strength = find_tropopause_kink(Z, t)
    assert height[0] == level
    np.testing.assert_allclose(strength, expected, atol=KNOWN)


def test_find_tropopause_kink_search_range():
    t = piecewise_profile([0.0, 24.0], [-3.0, 2.0])  # a kink at 24 km
    assert np.isnan(find_tropopause_kink(Z, t)).all()  # (above 22 km)
    height, strength = find_tropopause_kink(Z, t, search_km=(5.0, 30.0))
    assert height[0] == 24.0
    np.testing.assert_allclose(strength, 5.0, atol=KNOWN)


def test_find_tropopause_kink_needs_depth_on_both_sides():
    # each gradient must span at least 0.75 x 2 km = 1.5 km
    z = np.arange(0, 12.01, 0.5)  # 1 km above the kink at 11 km
    assert np.isnan(find_tropopause_kink(z, kinked_profile(11.0, z))).all()
    z = np.arange(0, 12.51, 0.5)  # 1.5 km: enough
    height, strength = find_tropopause_kink(z, kinked_profile(11.0, z))
    assert height[0] == 11.0
    np.testing.assert_allclose(strength, 8.5, atol=KNOWN)
    # 0.5 km below the kink at 11 km (from 12 km up, where 1.5 km lie below,
    # the gradient below has turned too weak: 2.8 K/km of change at most)
    z = np.arange(10.5, 30.01, 0.5)
    assert np.isnan(find_tropopause_kink(z, kinked_profile(11.0, z))).all()


def test_find_tropopause_kink_fine_noisy_profiles():
    """50 m levels with 0.05 K noise are averaged into 0.25 km layers first
    (layer centres 0.1 km above each multiple of 0.25 km): found within one
    layer of the kink (0.25 km, plus 0.05 km for the layer centre), strength
    8.5 (1 - d / 2) for d <= 0.15 km, at least 7.86 K/km, with up to 0.05
    K/km for the noise."""
    rng = np.random.default_rng(10)
    z = np.arange(0, 30.0001, 0.05)
    z0 = np.array([9.0, 12.4, 15.0])
    t = np.vstack([kinked_profile(k, z) for k in z0]) + rng.normal(
        0, 0.05, (3, z.size))
    height, strength = find_tropopause_kink(z, t)
    assert np.all(np.abs(height - z0) <= 0.25 + 0.05), height
    assert np.all((strength > 7.8) & (strength < 8.55)), strength


def test_find_tropopause_kink_no_values():
    found = find_tropopause_kink(np.full((2, 3), np.nan), np.full((2, 3), 250.0))
    assert np.isnan(found).all()
    t = np.vstack([kinked_profile(11.0), np.full(Z.size, np.nan)])
    height, strength = find_tropopause_kink(Z, t)
    np.testing.assert_array_equal(height, [11.0, np.nan])
    assert np.isnan(strength[1])


def _kinked_dataset():
    t = np.vstack([kinked_profile(11.0), wave_profiles(1)[0]])
    return example_profile(t, Z)


@contextlib.contextmanager
def _no_kink_warning():
    """A context in which a TropopauseKinkWarning is an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", TropopauseKinkWarning)
        yield


def test_tropopause_kink_mask():
    ds = _kinked_dataset()
    with pytest.warns(TropopauseKinkWarning, match="^detrend: TROPOPAUSE KINK MASK:"):
        out = detrend_masked(ds)
    free = detrend_masked(ds, mask_tropopause_kink=False)
    near = np.zeros((2, 121), bool)
    near[0] = np.abs(Z - 11.0) <= 2.0  # the default 2 km either side
    assert near.sum() == 9  # (9 to 13 km)
    pert, plain = out["temperature_perturbation"].values, free[
        "temperature_perturbation"].values
    np.testing.assert_array_equal(np.isnan(pert), near | np.isnan(plain))
    np.testing.assert_array_equal(pert[~near], plain[~near])
    bg = out["temperature_background"].values
    np.testing.assert_array_equal(np.isnan(bg), near)
    np.testing.assert_array_equal(bg[~near],
                                  free["temperature_background"].values[~near])
    for name in ("temperature_perturbation_flag", "temperature_background_flag"):
        flag = out[name].values
        np.testing.assert_array_equal(states.has_state(flag, "not_computed"), near)
    np.testing.assert_array_equal(out["tropopause_kink_altitude"].values,
                                  [11.0, np.nan])
    assert out["tropopause_kink_altitude"].dims == ("profile",)
    assert out["tropopause_kink_altitude"].attrs["units"] == "km"
    strength = out["tropopause_kink_strength"].values
    np.testing.assert_allclose(strength[0], 8.5, atol=KNOWN)  # (2 - (-6.5) K/km)
    assert np.isnan(strength[1])
    assert out["tropopause_kink_strength"].dims == ("profile",)
    assert out["tropopause_kink_strength"].attrs["units"] == "K km-1"
    note = record(out)["tropopause_kink_mask"]
    assert note == {"half_width_km": 2.0, "tropopause_kink": "found",
                    "profiles_masked": 1, "values_masked": 9,
                    "min_strength": 3.0, "depth_km": 2.0,
                    "search_km": [5.0, 22.0], "resolution_km": 0.25}
    assert "tropopause_kink_altitude" not in free
    assert "tropopause_kink_strength" not in free
    assert record(free)["tropopause_kink_mask"] is None
    validate(out, "profile")


def test_tropopause_kink_given_heights():
    ds = _kinked_dataset()
    with pytest.warns(TropopauseKinkWarning):
        given = detrend_masked(ds, tropopause_kink_km=15.0)
    expected = np.abs(Z - 15.0) <= 2.0
    np.testing.assert_array_equal(np.isnan(given["temperature_perturbation"][0]),
                                  expected)
    np.testing.assert_array_equal(np.isnan(given["temperature_perturbation"][1]),
                                  expected)  # (a number applies to every profile)
    np.testing.assert_array_equal(given["tropopause_kink_altitude"].values,
                                  [15.0, 15.0])
    assert "tropopause_kink_strength" not in given  # (given, not found)
    note = record(given)["tropopause_kink_mask"]
    assert note["tropopause_kink"] == "given" and "min_strength" not in note
    with pytest.warns(TropopauseKinkWarning):
        each = detrend_masked(ds, tropopause_kink_km=[15.0, np.nan])
    np.testing.assert_array_equal(np.isnan(each["temperature_perturbation"][0]),
                                  expected)
    assert not np.isnan(each["temperature_perturbation"][1]).any()
    np.testing.assert_array_equal(each["tropopause_kink_altitude"].values,
                                  [15.0, np.nan])
    assert "tropopause_kink_strength" not in each


def test_tropopause_kink_options():
    ds = _kinked_dataset()
    with pytest.warns(TropopauseKinkWarning):
        wide = detrend_masked(ds, mask_half_width_km=5.0)
    np.testing.assert_array_equal(np.isnan(wide["temperature_perturbation"][0]),
                                  np.abs(Z - 11.0) <= 5.0)
    assert record(wide)["tropopause_kink_mask"]["half_width_km"] == 5.0
    # detection options, passed to find_tropopause_kink and recorded
    with pytest.warns(TropopauseKinkWarning):
        shallow = detrend_masked(ds, tropopause_kink_options={"depth_km": 1.0})
    assert shallow["tropopause_kink_altitude"].values[0] == 11.0
    note = record(shallow)["tropopause_kink_mask"]
    assert note["depth_km"] == 1.0 and note["min_strength"] == 3.0
    # (8.5 K/km is below 9; from 13 km up the 2 km below lie in the warming
    # part, while at 12 km the change is still 4.25 K/km)
    for options in ({"min_strength": 9.0}, {"search_km": (13.0, 22.0)}):
        with _no_kink_warning():
            none = detrend_masked(ds, tropopause_kink_options=options)
        assert np.isnan(none["tropopause_kink_altitude"]).all()
        assert np.isfinite(none["temperature_perturbation"]).all()
    with _no_kink_warning():
        off = detrend_masked(ds, mask_tropopause_kink=False)
    assert np.isfinite(off["temperature_perturbation"]).all()


def test_no_warning_without_a_tropopause_kink():
    ds = example_profile(wave_profiles(), Z)
    with _no_kink_warning():
        out = detrend_masked(ds)
    assert np.isnan(out["tropopause_kink_altitude"]).all()
    assert np.isnan(out["tropopause_kink_strength"]).all()
    assert np.isfinite(out["temperature_perturbation"]).all()
    assert record(out)["tropopause_kink_mask"]["values_masked"] == 0


def test_tropopause_kink_only_searched_in_kelvin():
    t = np.vstack([kinked_profile(11.0), wave_profiles(1)[0]])
    ds = example_profile(t, Z, product="hlos_wind")
    ds = ds.rename({"temperature": "hlos_wind", "temperature_flag": "hlos_wind_flag"})
    ds["hlos_wind"].attrs.update(units="m s-1",
                                 ancillary_variables="hlos_wind_flag")
    with _no_kink_warning():
        out = detrend_masked(ds, var="hlos_wind")
    assert (record(out, "hlos_wind")["tropopause_kink_mask"]
            == "not applied: the variable is not in K")
    assert "tropopause_kink_altitude" not in out
    assert np.isfinite(out["hlos_wind_perturbation"]).all()
    # (given heights are applied whatever the units)
    with pytest.warns(TropopauseKinkWarning):
        given = detrend_masked(ds, var="hlos_wind", tropopause_kink_km=11.0)
    np.testing.assert_array_equal(np.isnan(given["hlos_wind_perturbation"][1]),
                                  np.abs(Z - 11.0) <= 2.0)


def test_profile_without_values():
    # (e.g. a padding profile, or one removed entirely by quality control)
    t = np.vstack([kinked_profile(11.0), np.full(Z.size, np.nan)])
    ds = example_profile(t, Z)
    with pytest.warns(TropopauseKinkWarning):
        out = detrend_masked(ds)
    np.testing.assert_array_equal(out["tropopause_kink_altitude"].values,
                                  [11.0, np.nan])
    assert np.isnan(out["temperature_perturbation"][1]).all()
    flag = out["temperature_perturbation_flag"].values[1]
    assert not states.has_state(flag, "not_computed").any()
    validate(out, "profile")


def test_tropopause_kink_mask_time_height():
    th = example_time_height(n_time=3, n_level=Z.size)
    th = th.assign_coords(altitude=(("level",), Z, {"units": "km"}),
                          time=th.time.values[0] + np.arange(3) * np.timedelta64(
                              300, "s"))  # (distinct times: the grid is the rows)
    th["temperature"].values[1] = kinked_profile(11.0)
    th["temperature"].values[2] = wave_profiles(1)[0]
    th = grid_time_height(th)
    with pytest.warns(TropopauseKinkWarning):
        out = detrend_masked(th)
    assert out["tropopause_kink_altitude"].dims == ("time",)
    np.testing.assert_array_equal(out["tropopause_kink_altitude"].values,
                                  [np.nan, 11.0, np.nan])
    np.testing.assert_array_equal(np.isnan(out["temperature_perturbation"][1]),
                                  np.abs(Z - 11.0) <= 2.0)
    assert np.isfinite(out["temperature_perturbation"][2]).all()
    assert record(out)["tropopause_kink_mask"]["profiles_masked"] == 1
    validate(out, "time_height")


def test_tropopause_kink_mask_swath():
    t = wave_profiles(6).reshape(2, 3, Z.size)
    t[0, 1] = kinked_profile(11.0)
    ds = example_3d_swath(t, altitude=Z)
    with pytest.warns(TropopauseKinkWarning):
        out = detrend_masked(ds, preset="savgol")
    assert out["tropopause_kink_altitude"].dims == ("along_track", "cross_track")
    expected = np.full((2, 3), np.nan)
    expected[0, 1] = 11.0
    np.testing.assert_array_equal(out["tropopause_kink_altitude"].values, expected)
    # (float32 input: strength to 1e-4 K/km, from float32 rounding of about
    # 1e-5 K in temperatures over 2 km)
    np.testing.assert_allclose(out["tropopause_kink_strength"].values[0, 1], 8.5,
                               atol=1e-4)
    lost = np.isnan(out["temperature_perturbation"].values)
    np.testing.assert_array_equal(lost[0, 1], np.abs(Z - 11.0) <= 2.0)
    lost[0, 1] = False
    assert not lost.any()
    validate(out, "swath")


def test_tropopause_kink_mask_only_for_vertical_filters():
    with _no_kink_warning():
        out = detrend_masked(_random_swath()[0])
    assert "tropopause_kink_altitude" not in out
    assert record(out)["tropopause_kink_mask"] is None


def test_tropopause_kink_searched_in_the_residual(monkeypatch):
    """hindley23 -> savgol: the tropopause kink is looked for in what the
    Savitzky-Golay step is given (the residual), not in the temperature.
    Profile 0: a kink in the residual, cancelled by the waves (their sum
    plus the residual is 220 K at every height)."""
    shape = (2, Z.size)
    residual = np.vstack([kinked_profile(11.0) - 288.0, wave_profiles(1)[0] - 220])
    waves = np.full(shape + (4,), 55.0)
    waves[0] -= residual[0][:, None] / 4  # (sums 193.5 to 291.5 K: not outliers)
    total = residual + waves.sum(axis=-1)
    np.testing.assert_allclose(total[0], 220.0, atol=KNOWN)
    assert np.isnan(find_tropopause_kink(Z, total[0])[0]).all()
    ds = example_pw_profile(residual, waves, Z, monkeypatch)
    with pytest.warns(TropopauseKinkWarning):
        out = detrend_masked(ds, steps=["hindley23", "savgol"])
    np.testing.assert_array_equal(out["tropopause_kink_altitude"].values,
                                  [11.0, np.nan])
    np.testing.assert_array_equal(np.isnan(out["temperature_perturbation"][0]),
                                  np.abs(Z - 11.0) <= 2.0)
    validate(out, "profile")


def test_mask_off_by_default():
    """Default (None): nothing masked, the same output as False, and a warning
    that the data reach the tropopause region unmasked."""
    ds = _kinked_dataset()
    with pytest.warns(TropopauseKinkWarning) as caught:
        out = detrend(ds)
    assert [str(w.message)[:30] for w in caught] == ["detrend: the data reach 0 km, "]
    assert "tropopause kink mask is off" in str(caught[0].message)
    with _no_kink_warning():
        free = detrend(ds, mask_tropopause_kink=False)
    xr.testing.assert_identical(out, free)
    assert np.isfinite(out["temperature_perturbation"]).all()
    assert "tropopause_kink_altitude" not in out
    assert record(out)["tropopause_kink_mask"] is None


def test_given_heights_mask_by_default():
    """Default (None) with tropopause_kink_km: masked as with True, and no
    warning about unmasked data."""
    ds = _kinked_dataset()
    with pytest.warns(TropopauseKinkWarning) as caught:
        given = detrend(ds, tropopause_kink_km=15.0)
    assert [str(w.message)[:31] for w in caught] == ["detrend: TROPOPAUSE KINK MASK: "]
    with pytest.warns(TropopauseKinkWarning):
        on = detrend(ds, mask_tropopause_kink=True, tropopause_kink_km=15.0)
    xr.testing.assert_identical(given, on)
    assert record(given)["tropopause_kink_mask"]["tropopause_kink"] == "given"


@pytest.mark.parametrize("bottom, warns", [(0.0, True), (14.5, True), (15.0, False),
                                           (18.0, False)])
def test_unmasked_warning_by_lowest_data(bottom, warns):
    """The warning depends on the lowest height with a value (below 15 km),
    not on the grid: here the grid is 0-60 km and values below `bottom` are
    NaN."""
    t = wave_profiles(2)
    t[:, Z < bottom] = np.nan
    ds = example_profile(t, Z)
    if warns:
        with pytest.warns(TropopauseKinkWarning, match=f"reach {bottom:g} km"):
            detrend(ds)
    else:
        with _no_kink_warning():
            detrend(ds)


def test_unmasked_warning_not_when_chosen_or_not_applicable():
    ds = example_profile(wave_profiles(2), Z)
    with _no_kink_warning():
        detrend(ds, mask_tropopause_kink=False)  # (chosen)
        detrend(_random_swath()[0])  # (no vertical filter)
        wind = ds.rename({"temperature": "hlos_wind",
                          "temperature_flag": "hlos_wind_flag"})
        wind["hlos_wind"].attrs.update(units="m s-1",
                                       ancillary_variables="hlos_wind_flag")
        detrend(wind, var="hlos_wind")  # (not in K)


@pytest.mark.parametrize("options", [
    {"tropopause_kink_options": {"min_strength": 5.0}},
    {"mask_tropopause_kink": False, "tropopause_kink_km": 11.0},
    {"mask_tropopause_kink": False, "tropopause_kink_options": {"depth_km": 1.0}},
])
def test_kink_options_need_the_mask(options):
    with pytest.raises(ValueError, match="need the tropopause kink mask"):
        detrend(_kinked_dataset(), **options)


# ------------------------------------------------------------- fill_nan


def _no_flags(shape):
    return states.new_flags(shape)


def test_fill_gaps_known_answers():
    x = np.array([[np.nan, 1.0, np.nan, np.nan, 4.0, np.nan, 6.0, np.nan]])
    got, filled, left, *_ = DT._fill_gaps(x, _no_flags(x.shape), 1, "linear", None)
    # (KNOWN: 1 + 3 * (1/3) and 1 + 3 * (2/3) round at 1e-16)
    np.testing.assert_allclose(got, [[np.nan, 1, 2, 3, 4, 5, 6, np.nan]], atol=KNOWN)
    np.testing.assert_array_equal(filled[0], [0, 0, 1, 1, 0, 1, 0, 0])
    assert left == 0
    assert np.isnan(x[0, 2])  # (the input is not altered)
    # zero: 0 at the same points, ends NaN (exact: 0 is assigned)
    got, filled_zero, *_ = DT._fill_gaps(x, _no_flags(x.shape), 1, "zero", None)
    np.testing.assert_array_equal(got, [[np.nan, 1, 0, 0, 4, 0, 6, np.nan]])
    np.testing.assert_array_equal(filled_zero, filled)
    # along the other axis of a 2-D array (rows are columns here)
    got, filled_t, *_ = DT._fill_gaps(x.T, _no_flags(x.T.shape), 0, "linear", None)
    np.testing.assert_array_equal(filled_t, filled.T)


def test_fill_gaps_run_limit():
    x = np.array([[1.0, np.nan, 3.0, np.nan, np.nan, 6.0]])
    got, filled, left, *_ = DT._fill_gaps(x, _no_flags(x.shape), 1, "linear", 1)
    np.testing.assert_array_equal(filled[0], [0, 1, 0, 0, 0, 0])
    assert left == 2  # (the run of 2, all of it)
    assert np.isnan(got[0, 3:5]).all()
    got, filled, left, *_ = DT._fill_gaps(x, _no_flags(x.shape), 1, "linear", 2)
    assert filled[0].sum() == 3 and left == 0


def test_fill_gaps_segments_and_bad_geolocation():
    x = np.array([[1.0, 2.0, np.nan, np.nan, 5.0, 6.0]])
    segment = np.array([1, 1, 1, 2, 2, 2])
    _, filled, left, *_ = DT._fill_gaps(x, _no_flags(x.shape), 1, "linear", None,
                                        segment)
    assert not filled.any() and left == 0  # (both are at a segment's end)
    _, filled, *_ = DT._fill_gaps(x, _no_flags(x.shape), 1, "linear", None)
    assert filled.sum() == 2  # (without segments: bridged)
    flags = _no_flags(x.shape)
    states.set_state(flags, np.array([[0, 0, 1, 0, 0, 0]], bool), "bad_geolocation")
    got, filled, left, *_ = DT._fill_gaps(x, flags, 1, "linear", None)
    np.testing.assert_array_equal(filled[0], [0, 0, 0, 1, 0, 0])
    assert left == 1 and np.isnan(got[0, 2])
    np.testing.assert_allclose(got[0, 3], 4.0, atol=KNOWN)  # (across the bad point)


def test_fill_bridges_the_tropopause_kink_mask():
    ds = _kinked_dataset()
    near = np.zeros((2, 121), bool)
    near[0] = np.abs(Z - 11.0) <= 2.0
    with pytest.warns(TropopauseKinkWarning):
        with pytest.warns(FilledValuesWarning, match=(
                r"^detrend: FILLED VALUES: 9 NaN in the perturbation "
                r"\(3\.72 % of its values now present\)")):
            out = detrend_masked(ds, fill_nan="linear")
    for name in ("temperature_perturbation", "temperature_background"):
        values, flag = out[name].values, out[f"{name}_flag"].values
        assert np.isfinite(values).all()
        np.testing.assert_array_equal(states.has_state(flag, "filled"), near)
        assert states.has_state(flag, "derived").all()
        assert not states.no_value_mask(flag).any()
        assert "9 NaN between two values along level filled (linear)" in out[
            name].attrs["comment"]
    # linear in index between the values either side (float32 output: 1e-4 K)
    pert = out["temperature_perturbation"].values[0].astype(float)
    k = np.flatnonzero(near[0])
    a, b = k[0] - 1, k[-1] + 1
    expected = pert[a] + (pert[b] - pert[a]) * (k - a) / (b - a)
    np.testing.assert_allclose(pert[k], expected, atol=F32)
    info = record(out)["fill_nan"]
    assert info == {"method": "linear", "dim": "level", "max_points": None,
                    "within_segments": False, "perturbation_values_filled": 9,
                    "background_values_filled": 9,
                    "perturbation_interior_nan_left": 0}
    validate(out, "profile")


def test_fill_zero():
    ds = _kinked_dataset()
    near = np.zeros((2, 121), bool)
    near[0] = np.abs(Z - 11.0) <= 2.0
    with pytest.warns(TropopauseKinkWarning), pytest.warns(
            FilledValuesWarning, match="background not filled"):
        out = detrend_masked(ds, fill_nan="zero")
    with pytest.warns(TropopauseKinkWarning):
        plain = detrend_masked(ds)
    pert = out["temperature_perturbation"].values
    np.testing.assert_array_equal(pert[near], 0.0)  # (exact: 0 is assigned)
    np.testing.assert_array_equal(pert[~near],
                                  plain["temperature_perturbation"].values[~near])
    np.testing.assert_array_equal(
        states.has_state(out["temperature_perturbation_flag"].values, "filled"), near)
    bg, bg_flag = (out["temperature_background"].values,
                   out["temperature_background_flag"].values)
    np.testing.assert_array_equal(np.isnan(bg), near)
    np.testing.assert_array_equal(bg_flag, plain["temperature_background_flag"].values)
    assert not states.has_state(bg_flag, "filled").any()
    assert record(out)["fill_nan"]["background_values_filled"] == 0
    assert out["temperature_background"].attrs["comment"].endswith(
        "; background not filled (fill_nan='zero')")
    validate(out, "profile")
    # nothing filled: no such sentence
    out = detrend_masked(example_profile(wave_profiles(2), Z), fill_nan="zero")
    assert "not filled" not in out["temperature_background"].attrs["comment"]


def test_fill_leaves_the_ends():
    t = wave_profiles(2)
    t[0, :3] = np.nan  # (the savgol frame then removes levels 0-20 of profile 0)
    with _no_kink_warning(), warnings.catch_warnings():
        warnings.simplefilter("error", FilledValuesWarning)  # (nothing filled)
        out = detrend_masked(example_profile(t, Z), fill_nan="linear")
    plain = detrend_masked(example_profile(t, Z))
    for name in ("temperature_perturbation", "temperature_background"):
        np.testing.assert_array_equal(out[name].values, plain[name].values)
        np.testing.assert_array_equal(out[f"{name}_flag"].values,
                                      plain[f"{name}_flag"].values)
    assert np.isnan(out["temperature_perturbation"].values[0, :21]).all()
    assert record(out)["fill_nan"]["perturbation_values_filled"] == 0
    validate(out, "profile")


def test_fill_keep_steps_not_filled():
    t = wave_profiles(2)
    t[0, 60] = np.nan  # (the savgol frame then removes the levels around it)
    with _no_kink_warning(), pytest.warns(FilledValuesWarning):
        out = detrend_masked(example_profile(t, Z), fill_nan="linear", keep_steps=True)
    with _no_kink_warning():
        plain = detrend_masked(example_profile(t, Z), keep_steps=True)
    step = out["temperature_perturbation_step1"].values
    gap = np.isnan(plain["temperature_perturbation_step1"].values)
    assert gap[0].sum() > 1 and not gap[1].any()
    # filled in the final perturbation, still NaN in the step output
    np.testing.assert_array_equal(
        states.has_state(out["temperature_perturbation_flag"].values, "filled"), gap)
    assert np.isnan(step[gap]).all()
    np.testing.assert_array_equal(step, plain["temperature_perturbation_step1"].values)
    assert "temperature_perturbation_step1_flag" not in out  # (no flags, no 'filled')


def test_no_filled_on_nan_outputs():
    # an input value filled by the nadir loader (finite, state filled) in a
    # cross-track row with a NaN: the polynomial gives NaN all along the row
    ds, _ = _random_swath()
    ds["temperature"].values[3, 6, 2] = np.nan
    flag = ds["temperature_flag"].values
    states.set_state(flag, np.isnan(ds["temperature"].values), "missing")
    loader_filled = np.zeros(flag.shape, bool)
    loader_filled[3, 5, 2] = True
    states.set_state(flag, loader_filled, "filled")
    names = ("temperature_perturbation", "temperature_background")

    def check(out, nan_names):
        for name in names:
            values, f = out[name].values, out[f"{name}_flag"].values
            assert not (np.isnan(values) & states.has_state(f, "filled")).any()
            if name in nan_names:
                assert np.isnan(values[3, 5, 2])
                assert states.has_state(f, "not_computed")[3, 5, 2]
                assert states.no_value_mask(f)[3, 5, 2]
        validate(out, "swath")

    # default (no fill_nan): both outputs NaN there
    check(detrend_masked(ds), names)
    # linear along track, the row at the end of a segment: not fillable
    at_end = ds.copy()
    at_end["segment"] = (("along_track",), np.array([1, 1, 1, 1, 2, 2, 2, 2.0]))
    with warnings.catch_warnings():
        warnings.simplefilter("error", FilledValuesWarning)  # (nothing filled)
        check(detrend_masked(at_end, fill_nan="linear"), names)
    # zero: the perturbation is filled (0, 'filled'), the background stays NaN
    with pytest.warns(FilledValuesWarning):
        out = detrend_masked(ds, fill_nan="zero")
    check(out, names[1:])
    assert out["temperature_perturbation"].values[3, 5, 2] == 0.0  # (assigned)
    assert states.has_state(out["temperature_perturbation_flag"].values,
                            "filled")[3, 5, 2]


def test_fill_run_limit_only():
    # a 10-point gap, wider still after the savgol frame, with fill_max_points
    # 2 (np.int64): nothing filled, the run left, and a warning saying so
    t = wave_profiles(2)
    t[0, 60:70] = np.nan
    with _no_kink_warning(), pytest.warns(FilledValuesWarning, match=(
            r"^detrend: FILLED VALUES: 0 NaN in the perturbation")):
        out = detrend_masked(example_profile(t, Z), fill_nan="linear",
                      fill_max_points=np.int64(2))
    info = record(out)["fill_nan"]
    assert info["max_points"] == 2 and type(info["max_points"]) is int
    assert info["perturbation_values_filled"] == 0
    assert info["perturbation_interior_nan_left"] > 10
    assert not states.has_state(out["temperature_perturbation_flag"].values,
                                "filled").any()
    validate(out, "profile")


def test_fill_gaps_empty_axis():
    v = np.zeros((3, 0))
    got, filled, left, ends, end_left = DT._fill_gaps(v, _no_flags(v.shape), 1,
                                                      "linear", None, ends=True)
    assert got.shape == (3, 0) and filled.shape == (3, 0) and left == 0
    assert ends.shape == (3, 0) and end_left == 0


def test_fill_swath_along_track_within_segments():
    ds, _ = _random_swath()
    ds["temperature"].values[3, 5, 2] = np.nan  # (the polynomial row goes NaN)
    states.set_state(ds["temperature_flag"].values, np.isnan(ds["temperature"].values),
                     "missing")
    with pytest.warns(FilledValuesWarning, match="11 NaN in the perturbation"):
        out = detrend_masked(ds, fill_nan="linear")
    plain = detrend_masked(ds)
    pert = plain["temperature_perturbation"].values.astype(float)
    got = out["temperature_perturbation"].values
    assert np.isfinite(got).all()
    # (1e-6 K: the mean of two float32 values near 1 K, spacing 1.2e-7 K)
    np.testing.assert_allclose(got[3, :, 2], 0.5 * (pert[2, :, 2] + pert[4, :, 2]),
                               atol=1e-6)
    flag = out["temperature_perturbation_flag"].values
    assert states.has_state(flag, "filled")[3, :, 2].all()
    assert states.has_state(flag, "filled").sum() == 11
    assert not states.has_state(flag, "missing")[3, 5, 2]
    assert record(out)["fill_nan"]["within_segments"] is True
    validate(out, "swath")
    # the same row at the end of a segment: not filled
    ds["segment"] = (("along_track",), np.array([1, 1, 1, 1, 2, 2, 2, 2.0]))
    with warnings.catch_warnings():
        warnings.simplefilter("error", FilledValuesWarning)
        out = detrend_masked(ds, fill_nan="linear")
    assert np.isnan(out["temperature_perturbation"].values[3, :, 2]).all()
    validate(out, "swath")
    # across track instead: the row has no value, so nothing to fill
    with warnings.catch_warnings():
        warnings.simplefilter("error", FilledValuesWarning)
        out = detrend_masked(ds, fill_nan="linear", fill_dim="cross_track")
    assert record(out)["fill_nan"]["dim"] == "cross_track"


def test_fill_off_by_default():
    with pytest.warns(TropopauseKinkWarning):
        out = detrend_masked(_kinked_dataset())
    assert "fill_nan" not in record(out)
    assert "filled" not in out["temperature_perturbation"].attrs["comment"]
    assert not states.has_state(out["temperature_perturbation_flag"].values,
                                "filled").any()


@pytest.mark.parametrize("options, match", [
    ({"fill_nan": "cubic"}, "fill_nan is 'cubic'"),
    ({"fill_dim": "level"}, "need fill_nan"),
    ({"fill_max_points": 3}, "need fill_nan"),
    ({"fill_nan": "linear", "fill_max_points": 0}, "at least 1"),
    ({"fill_nan": "linear", "fill_max_points": 2.5}, "whole number"),
    ({"fill_nan": "linear", "fill_dim": "profile"}, "valid: 'level'"),
    ({"fill_ends": True}, "need fill_nan"),
    ({"fill_nan": "zero", "fill_ends": 1}, "True or False"),
])
def test_fill_options_checked(options, match):
    with pytest.raises(ValueError, match=match):
        detrend_masked(_flagged_profile(), **options)


def test_fill_dim_for_swaths():
    ds, _ = _random_swath()
    with pytest.raises(ValueError, match="'along_track', 'cross_track', 'level'"):
        detrend_masked(ds, fill_nan="linear", fill_dim="time")
    rng = np.random.default_rng(9)
    two_d = example_2d_swath(250 + rng.normal(size=(4, 11, 2)))
    with pytest.raises(ValueError, match="valid: 'along_track', 'cross_track'.$"):
        detrend_masked(two_d, fill_nan="linear", fill_dim="level")


# ------------------------------------------------------------- fill_ends


def _ends_of(values):
    """NaN beyond the first or last finite value of each row ([row x
    point]) that has one (a plain loop, independent of _fill_gaps)."""
    ends = np.zeros(values.shape, bool)
    for r in range(values.shape[0]):
        ok = np.flatnonzero(np.isfinite(values[r]))
        if ok.size:
            ends[r, :ok[0]] = True
            ends[r, ok[-1] + 1:] = True
    return ends


def test_fill_gaps_ends_known_answers():
    x = np.array([[np.nan, 1.0, np.nan, np.nan, 4.0, np.nan, 6.0, np.nan, np.nan],
                  [np.nan] * 9])
    flags = _no_flags(x.shape)
    got, filled, left, ends, end_left = DT._fill_gaps(x, flags, 1, "linear", None,
                                                      ends=True)
    # (KNOWN: 1 + 3 * (1/3) and 1 + 3 * (2/3) round at 1e-16; the ends are 0)
    np.testing.assert_allclose(got[0], [0, 1, 2, 3, 4, 5, 6, 0, 0], atol=KNOWN)
    np.testing.assert_array_equal(ends[0], [1, 0, 0, 0, 0, 0, 0, 1, 1])
    np.testing.assert_array_equal(filled[0], [1, 0, 1, 1, 0, 1, 0, 1, 1])
    assert left == 0 and end_left == 0
    # a row with no value: left NaN, not filled, not counted as left
    assert np.isnan(got[1]).all() and not filled[1].any() and not ends[1].any()
    # zero: 0 at the same points (exact: 0 is assigned)
    got, filled_zero, _, ends_zero, _ = DT._fill_gaps(x, flags, 1, "zero", None,
                                                      ends=True)
    np.testing.assert_array_equal(got[0], [0, 1, 0, 0, 4, 0, 6, 0, 0])
    np.testing.assert_array_equal(filled_zero, filled)
    np.testing.assert_array_equal(ends_zero, ends)
    # ends=False (the default): the ends stay NaN, the result as before
    got, filled, left, ends, end_left = DT._fill_gaps(x, flags, 1, "linear", None)
    assert np.isnan(got[0, [0, 7, 8]]).all() and not ends.any() and end_left == 0
    assert filled[0].sum() == 3


def test_fill_gaps_ends_run_limit_segments_and_bad_geolocation():
    # run limit: the end run of 1 is filled, the end run of 2 left whole
    x = np.array([[np.nan, 1.0, 2.0, np.nan, np.nan]])
    got, filled, _, ends, end_left = DT._fill_gaps(x, _no_flags(x.shape), 1, "zero",
                                                   1, ends=True)
    np.testing.assert_array_equal(filled[0], [1, 0, 0, 0, 0])
    assert end_left == 2 and np.isnan(got[0, 3:]).all()
    # segments: each run's own ends; a run with no value is left
    x = np.array([[np.nan, 1.0, 2.0, np.nan, np.nan, 5.0, 6.0, np.nan],
                  [np.nan, 1.0, 2.0, np.nan, np.nan, np.nan, np.nan, np.nan]])
    segment = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    got, filled, left, ends, end_left = DT._fill_gaps(
        x, _no_flags(x.shape), 1, "linear", None, segment, ends=True)
    np.testing.assert_array_equal(ends[0], [1, 0, 0, 1, 1, 0, 0, 1])
    np.testing.assert_array_equal(got[0], [0, 1, 2, 0, 0, 5, 6, 0])  # (exact)
    np.testing.assert_array_equal(ends[1], [1, 0, 0, 1, 0, 0, 0, 0])
    assert np.isnan(got[1, 4:]).all() and left == 0 and end_left == 0
    # bad_geolocation: never filled (counted as left); the rest of its run is
    flags = _no_flags(x.shape)
    states.set_state(flags, np.array([[1, 0, 0, 0, 0, 0, 0, 1],
                                      [0] * 8], bool), "bad_geolocation")
    got, filled, _, ends, end_left = DT._fill_gaps(x, flags, 1, "zero", None,
                                                   segment, ends=True)
    np.testing.assert_array_equal(ends[0], [0, 0, 0, 1, 1, 0, 0, 0])
    assert end_left == 2 and np.isnan(got[0, [0, 7]]).all()


def _ends_dataset():
    """Profile 0: a tropopause kink (masked: interior NaN) and the top 2
    levels NaN (the frame then removes the top 20); profile 1: a wave with
    the bottom 3 levels NaN (the bottom 21 removed); profile 2: no value."""
    t = np.vstack([kinked_profile(11.0), wave_profiles(1)[0], np.full(Z.size, np.nan)])
    t[0, -2:] = np.nan
    t[1, :3] = np.nan
    return example_profile(t, Z)


@pytest.mark.parametrize("method", ["linear", "zero"])
def test_fill_ends(method):
    ds = _ends_dataset()
    with pytest.warns(TropopauseKinkWarning):
        plain = detrend_masked(ds)
    with pytest.warns(TropopauseKinkWarning), pytest.warns(
            FilledValuesWarning, match=r"fill_ends: 41 NaN of the perturbation"):
        out = detrend_masked(ds, fill_nan=method, fill_ends=True)
    with pytest.warns(TropopauseKinkWarning), pytest.warns(FilledValuesWarning):
        interior = detrend_masked(ds, fill_nan=method)
    p0 = plain["temperature_perturbation"].values
    ends = _ends_of(p0)
    assert ends[0].sum() == 20 and ends[1].sum() == 21 and not ends[2].any()
    pert = out["temperature_perturbation"].values
    flag = out["temperature_perturbation_flag"].values
    # the ends are 0 (exact: assigned); elsewhere as the interior fill alone
    np.testing.assert_array_equal(pert[ends], 0.0)
    np.testing.assert_array_equal(pert[~ends],
                                  interior["temperature_perturbation"].values[~ends])
    # no NaN left in a profile with a value (no run limit); profile 2 left
    assert np.isfinite(pert[:2]).all() and np.isnan(pert[2]).all()
    # flags: filled (and derived, no "no value" state) at interior and ends
    filled = states.has_state(flag, "filled")
    np.testing.assert_array_equal(filled, np.isnan(p0) & ~np.isnan(pert))
    assert states.has_state(flag[filled], "derived").all()
    assert not states.no_value_mask(flag[filled]).any()
    assert not (np.isnan(pert) & filled).any()
    # the background: untouched at the ends (values and flags)
    bg, bg0 = (out["temperature_background"].values,
               interior["temperature_background"].values)
    np.testing.assert_array_equal(bg, bg0)
    np.testing.assert_array_equal(out["temperature_background_flag"].values,
                                  interior["temperature_background_flag"].values)
    assert np.isnan(bg[ends]).all()
    # the record and the comments
    info = record(out)["fill_nan"]
    assert info["fill_ends"] is True
    assert info["perturbation_end_values_filled"] == 41
    assert info["perturbation_end_nan_left"] == 0
    assert info["perturbation_values_filled"] == 9  # (the interior only)
    assert ("; 41 NaN beyond the first or last value along level set to 0 "
            "(fill_ends), state 'filled', 0 left") in out[
        "temperature_perturbation"].attrs["comment"]
    validate(out, "profile")


def test_fill_ends_equals_matlab_zeroed_profiles():
    # gwanalyse_limb.m lines 400-401: every NaN of a profile set to 0
    ds = _ends_dataset()
    with pytest.warns(TropopauseKinkWarning):
        p0 = detrend_masked(ds)["temperature_perturbation"].values
    with pytest.warns(TropopauseKinkWarning), pytest.warns(FilledValuesWarning):
        out = detrend_masked(ds, fill_nan="zero", fill_ends=True)
    some = np.any(np.isfinite(p0), axis=1)
    np.testing.assert_array_equal(out["temperature_perturbation"].values[some],
                                  np.where(np.isnan(p0), 0.0, p0)[some])  # (exact)
    assert np.isnan(out["temperature_perturbation"].values[~some]).all()


def test_fill_ends_run_limit_and_bad_geolocation():
    t = wave_profiles(2)
    t[1, :3] = np.nan  # (the bottom 21 levels of profile 1 removed)
    ds = example_profile(t, Z)
    # an end run longer than fill_max_points is left whole
    with _no_kink_warning(), pytest.warns(FilledValuesWarning,
                                          match="21 were left"):
        out = detrend_masked(ds, fill_nan="zero", fill_ends=True, fill_max_points=20)
    assert np.isnan(out["temperature_perturbation"].values[1, :21]).all()
    assert not states.has_state(out["temperature_perturbation_flag"].values,
                                "filled").any()
    assert record(out)["fill_nan"]["perturbation_end_nan_left"] == 21
    validate(out, "profile")
    with _no_kink_warning(), pytest.warns(FilledValuesWarning):
        out = detrend_masked(ds, fill_nan="zero", fill_ends=True, fill_max_points=21)
    assert record(out)["fill_nan"]["perturbation_end_values_filled"] == 21
    # bad_geolocation at the bottom: that point left, the rest of the run filled
    states.set_state(ds["temperature_flag"].values,
                     np.array([[False] * Z.size, [True] + [False] * (Z.size - 1)]),
                     "bad_geolocation")
    with _no_kink_warning(), pytest.warns(FilledValuesWarning):
        out = detrend_masked(ds, fill_nan="linear", fill_ends=True)
    pert = out["temperature_perturbation"].values
    assert np.isnan(pert[1, 0]) and (pert[1, 1:21] == 0).all()
    assert not states.has_state(out["temperature_perturbation_flag"].values[1, 0],
                                "filled")
    info = record(out)["fill_nan"]
    assert info["perturbation_end_values_filled"] == 20
    assert info["perturbation_end_nan_left"] == 1
    validate(out, "profile")


def test_polynomial_fits_rows_missing_only_their_ends():
    # (edge columns outside a narrower granule's data are not gaps: a row
    # missing only its first or last values is fitted over the rest)
    ds, t = _random_swath()
    ds["temperature"].values[:, 0, :] = np.nan
    ds["temperature"].values[2, 5, 1] = np.nan  # (an interior gap: row NaN)
    states.set_state(ds["temperature_flag"].values, np.isnan(ds["temperature"].values),
                     "missing")
    out = detrend(ds, "polynomial")
    pert = out["temperature_perturbation"].values
    assert np.isnan(pert[:, 0, :]).all()
    assert np.isnan(pert[2, :, 1]).all()
    assert ds["temperature"].dims[1] == "cross_track"
    design = np.arange(2, 12.0)[:, None] ** np.arange(5)[None, :]  # (1-based index)
    for a in range(8):
        for z in range(4):
            if (a, z) != (2, 1):
                fit = design @ np.linalg.lstsq(design, t[a, 1:, z], rcond=None)[0]
                np.testing.assert_allclose(pert[a, 1:, z], t[a, 1:, z] - fit,
                                           atol=2e-4)


def test_fill_ends_swath_segments():
    ds, _ = _random_swath()
    ds["temperature"].values[3, 5, 2] = np.nan  # (cross-track rows go NaN:
    ds["temperature"].values[4:, 1, 2] = np.nan  # along-track 3 to 7, level 2)
    states.set_state(ds["temperature_flag"].values, np.isnan(ds["temperature"].values),
                     "missing")
    # one segment: along-track 3-7 are an end run, set to 0
    with pytest.warns(FilledValuesWarning, match="fill_ends: 55 NaN"):
        out = detrend_masked(ds, fill_nan="zero", fill_ends=True)
    assert (out["temperature_perturbation"].values[3:, :, 2] == 0).all()
    assert np.isnan(out["temperature_background"].values[3:, :, 2]).all()
    validate(out, "swath")
    # two segments: row 3 ends segment 1 (filled); segment 2 has no value
    # at level 2 (left NaN)
    ds["segment"] = (("along_track",), np.array([1, 1, 1, 1, 2, 2, 2, 2.0]))
    with pytest.warns(FilledValuesWarning, match="fill_ends: 11 NaN"):
        out = detrend_masked(ds, fill_nan="linear", fill_ends=True)
    pert = out["temperature_perturbation"].values
    flag = out["temperature_perturbation_flag"].values
    assert (pert[3, :, 2] == 0).all() and np.isnan(pert[4:, :, 2]).all()
    assert not (np.isnan(pert) & states.has_state(flag, "filled")).any()
    assert record(out)["fill_nan"]["perturbation_end_nan_left"] == 0
    validate(out, "swath")


@pytest.mark.parametrize("method", ["linear", "zero"])
def test_fill_ends_false_as_before(method):
    ds = _ends_dataset()
    with pytest.warns(TropopauseKinkWarning), pytest.warns(FilledValuesWarning):
        before = detrend_masked(ds, fill_nan=method)
    with pytest.warns(TropopauseKinkWarning), pytest.warns(FilledValuesWarning):
        out = detrend_masked(ds, fill_nan=method, fill_ends=False)
    xr.testing.assert_identical(out, before)  # (values, flags and attributes)
    assert "fill_ends" not in record(out)["fill_nan"]
    assert _ends_of(out["temperature_perturbation"].values).sum() == 41  # (left)


# ------------------------------------------------------------- verbose


def _verbose_profile():
    t = wave_profiles(12)
    t[3, 20:23] = np.nan  # (a profile with a gap: the skip_nan loop)
    return example_profile(t, Z), {"skip_nan": True, "mask_tropopause_kink": False}


def _verbose_swath():
    rng = np.random.default_rng(5)
    t = (250 + rng.normal(size=(12, 11, 4))).astype(np.float32)
    t[2, 4, 1] = np.nan  # (a row with a gap: the skip_nan loop)
    ds = example_3d_swath(t, segment=[1] * 6 + [2] * 6)
    return ds, {"steps": [("smooth", {"window": {"cross_track": 3, "along_track": 3}}),
                          "polynomial"], "skip_nan": True,
                "fill_nan": "linear"}


@pytest.mark.parametrize("case", [_verbose_profile, _verbose_swath])
def test_verbose_prints_and_changes_nothing(case, capsys):
    ds, options = case()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        quiet = detrend(ds, **options)
        assert capsys.readouterr().out == ""  # (silent by default)
        loud = detrend(ds, verbose=True, **options)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) >= 3
    assert lines[0].startswith("--> Detrending temperature")
    assert lines[-1].startswith("--> Detrending done in ")
    assert any("with gaps" in line for line in lines)
    xr.testing.assert_identical(loud, quiet)  # (values, flags and attributes)
    assert "verbose" not in record(loud)["steps"][0]


def test_verbose_is_not_a_method_option(capsys):
    ds = example_profile(wave_profiles(2), Z)
    detrend(ds, mask_tropopause_kink=False, verbose=False, order=3)
    with pytest.raises(TypeError, match="no option"):
        detrend(ds, mask_tropopause_kink=False, verbos=True)
    assert capsys.readouterr().out == ""


def _savgol_quiet(ds):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return detrend(ds, "savgol", mask_tropopause_kink=False)


def test_savgol_profile_does_not_depend_on_other_profiles():
    # a profile's frame comes from its own heights: another profile on its own
    # regular heights 2 % finer leaves it unchanged (2026-12-11: 17 levels
    # instead of 19 from the mean step of both, up to 0.28 K)
    n = 60
    t = 230 + np.random.default_rng(0).standard_normal(n)
    za, zb = 5 + 1.02 * np.arange(n), 5 + 1.04 * np.arange(n)
    alone = _savgol_quiet(example_profile(t[None], za))
    both = _savgol_quiet(example_profile(np.vstack([t, t]), np.vstack([za, zb])))
    np.testing.assert_array_equal(both["temperature_perturbation"].values[0],
                                  alone["temperature_perturbation"].values[0])


def test_savgol_uncertainty_is_that_of_the_operator_applied():
    # the propagated sd is sqrt(sum_k M_ik^2) for detrend's own operator M
    # (unit impulses through detrend), also with profiles on their own heights
    n = 60
    alt = np.array([5.0 + s * np.arange(n) for s in [1.025] * 10 + [1.035]])
    temp = 230 + np.random.default_rng(0).standard_normal(alt.shape)
    ds = example_profile(temp, alt)
    ds["temperature_uncertainty"] = (("profile", "level"), np.ones(alt.shape),
                                     {"units": "K"})
    sd = _savgol_quiet(ds)["temperature_perturbation_uncertainty"].values[0]
    m = np.zeros((n, n))
    for k in range(n):
        x = temp.copy()
        x[0] = 0.0
        x[0, k] = 1.0
        m[:, k] = _savgol_quiet(example_profile(x, alt))[
            "temperature_perturbation"].values[0]
    np.testing.assert_allclose(sd, np.sqrt((m ** 2).sum(1)), atol=1e-5)  # K (float32)


def test_warning_when_nothing_could_be_detrended():
    temperature = np.tile(250 - Z / 10, (2, 1))
    temperature[:, ::2] = np.nan  # (a gap in every 18 km window)
    with pytest.warns(UserWarning, match="NaN everywhere"):
        out = detrend(example_profile(temperature, Z), "savgol")
    assert np.isnan(out["temperature_perturbation"]).all()
