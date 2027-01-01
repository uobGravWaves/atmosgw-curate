"""analysis.waves: known answers on synthetic profiles (no data files needed).

Setup: 101 levels every 0.5 km (zero-padded to 141 by the transform, so scale
s has wavelength 70.5 / s km); Lz = 5.875 km is scale 12 exactly. Profiles are
detrended-perturbation Datasets made by hand (the input of ``analyse_waves``).

Tolerances (measured 2026-11-30, then rounded up):
- exact scale: the wavenumber of a plane wave on a scale is that scale's
  frequency, 12 / 70.5 km^-1, to float32 rounding, RTOL_EXACT = 1e-6.
- amplitude: the transform retains 99.4-100 % of a plane wave away from the
  ends (observed 0.9944-1.0000; boosted up to 1.021): RETAIN = (0.985, 1.0001),
  boosted (0.985, 1.04).
- phase difference of two plane waves: observed 0.7993-0.8016 rad for 0.8 (the
  edges of the profile, where the windows differ, change it): PHASE_ATOL = 3e-3.
- localised packet (Gaussian envelope, sigma 3 km, amplitude 2 K): the peak is
  within 1 km of the envelope centre and below the full amplitude (observed
  0.94 K, k off by one scale); only the bounds are tested.
"""

import json
import warnings

import numpy as np
import pytest
import xarray as xr
from ndst import nph_hilbertmask

from atmosgw.curate.analysis import _waves_limb, _waves_swath, analyse_waves
from atmosgw.curate.analysis import waves as waves_module
from atmosgw.curate.data import states
from atmosgw.curate.parameters import wave_parameters

PL = ("profile", "level")
N_LEV = 101
DZ = 0.5
Z = 15 + DZ * np.arange(N_LEV)
LZ = (N_LEV + 40) * DZ / 12  # km, scale 12 of the padded profile
K_EXACT = 12 / ((N_LEV + 40) * DZ)  # km^-1
RTOL_EXACT = 1e-6
RETAIN = (0.985, 1.0001)
RETAIN_BOOSTED = (0.985, 1.04)
PHASE_ATOL = 3e-3
MID = slice(30, 70)  # levels away from the ends
KM_PER_DEG = 6371.0 * np.pi / 180


def make(pert, dlat=1.0, dt=60.0, altitude=None, filled=None):
    """A detrended profile Dataset: perturbation [profile x level], profiles
    dlat degrees of latitude and dt seconds apart."""
    pert = np.asarray(pert, dtype=float)
    n_prof, n_lev = pert.shape
    if altitude is None:
        altitude = np.broadcast_to(15 + DZ * np.arange(n_lev), pert.shape).copy()
    flag = states.new_flags(pert.shape)
    states.set_state(flag, np.isnan(pert), "missing")
    if filled is not None:
        states.set_state(flag, filled, "filled")
    t0 = np.datetime64("2007-01-01T00:00:00", "us")
    step = (np.arange(n_prof)[:, None] * dt * 1e6).astype("timedelta64[us]")
    ds = xr.Dataset({
        "latitude": (PL, np.broadcast_to(dlat * np.arange(n_prof)[:, None],
                                         pert.shape).copy()),
        "longitude": (PL, np.zeros(pert.shape)),
        "time": (PL, t0 + step + np.zeros((1, n_lev), "timedelta64[us]")),
        "altitude": (PL, altitude),
        "temperature_perturbation": (PL, pert, {
            "units": "K", "detrending": json.dumps({"variable": "temperature"})}),
        "temperature_perturbation_flag": (PL, flag, states.flag_attrs()),
    })
    ds.attrs["format"] = "profile"
    return ds


def waves(phases, amplitude=2.0, lz=LZ):
    return np.stack([amplitude * np.cos(2 * np.pi * Z / lz + p) for p in phases])


def test_limb_1d_returns_position_and_time():
    ds = make(waves([0.3, 0.5]))
    w = analyse_waves(ds, "limb_1d")
    for n in ("latitude", "longitude", "time", "altitude"):
        assert n in w
        assert w[n].dims == ds[n].dims
        assert np.array_equal(w[n].values, ds[n].values)
    assert w["time"].dtype == ds["time"].dtype


def test_plane_wave_exact_wavenumber_and_amplitude():
    ds = make(waves([0.3]))
    w = analyse_waves(ds, "limb_1d")
    k = w["wavenumber_level"].values[0, MID]
    a = w["amplitude_voice"].values[0, MID] / 2.0
    assert np.allclose(k, K_EXACT, rtol=RTOL_EXACT, atol=0)
    assert RETAIN[0] < a.min() and a.max() < RETAIN[1]
    assert w["amplitude_voice"].attrs["amplitude_kind"] == "voice"
    assert w["wave_flag"].values.max() == 0
    assert w["amplitude_boosted"].attrs["amplitude_kind"] == "boosted"  # boost is on
    a = w["amplitude_boosted"].values[0, MID] / 2.0
    assert RETAIN_BOOSTED[0] < a.min() and a.max() < RETAIN_BOOSTED[1]
    wm = analyse_waves(ds, "limb_1d", matlab_compat=True)
    a = wm["amplitude_voice"].values[0, MID] / 2.0  # unboosted in every set
    assert RETAIN[0] < a.min() and a.max() < RETAIN[1]
    a = wm["amplitude_boosted"].values[0, MID] / 2.0
    assert RETAIN_BOOSTED[0] < a.min() and a.max() < RETAIN_BOOSTED[1]
    assert wm["amplitude_voice"].attrs["amplitude_kind"] == "voice"
    assert wm["amplitude_boosted"].attrs["amplitude_kind"] == "boosted"
    assert np.allclose(wm["wavenumber_level"].values[0, MID], K_EXACT,
                       rtol=RTOL_EXACT, atol=0)


def test_phase_increases_with_height_for_positive_wavenumber():
    """ndst's 1-D voice is not conjugated: dphase/dz = +2 pi k."""
    w = analyse_waves(make(waves([0.3])), "limb_1d")
    phase = np.unwrap(w["phase"].values[0, MID].astype(float))
    slope = np.polyfit(Z[MID], phase, 1)[0]
    assert slope == pytest.approx(2 * np.pi * K_EXACT, rel=1e-4)


def test_localised_packet():
    env = np.exp(-0.5 * ((Z - 40) / 3.0) ** 2)
    pert = (2 * env * np.cos(2 * np.pi * Z / LZ))[None]
    w = analyse_waves(make(pert), "limb_1d")
    a = w["amplitude_voice"].values[0]
    assert abs(Z[a.argmax()] - 40) <= 1.0
    assert 0.3 < a.max() < 2.0
    assert a[Z < 21].max() < 0.1 * a.max()  # (0.04 at 20 km, 0.098 at 25 km)
    assert w["wavenumber_level"].values[0, a.argmax()] == pytest.approx(
        K_EXACT, abs=2 * 1 / ((N_LEV + 40) * DZ))  # within two scales


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("options", [False, True])
def test_pair_horizontal_wavenumber_and_sign(sign, options):
    """Phase advancing by 0.8 rad from each profile to the next, 1 degree of
    latitude apart: k_link = +-0.8 / (2 pi separation), positive when the
    phase increases from member a to member b."""
    dphi = sign * 0.8
    ds = make(waves([0.3, 0.3 + dphi, 0.3 + 2 * dphi]), dlat=1.0)
    w = analyse_waves(ds, "limb_pairs", matlab_compat=options)
    assert w["wave_flag"].values[:, MID].max() == 0
    sep = KM_PER_DEG
    assert np.allclose(w["separation"].values, sep, rtol=1e-12)
    assert np.allclose(w["phase_difference"].values[:, MID], dphi, atol=PHASE_ATOL)
    assert np.allclose(w["wavenumber_link"].values[:, MID],
                       dphi / (2 * np.pi * sep), rtol=PHASE_ATOL / 0.8)
    assert np.allclose(w["wavenumber_level"].values[:, MID], K_EXACT,
                       rtol=RTOL_EXACT)
    cov = w["amplitude_covarying"].values[:, MID] / 2.0
    assert RETAIN[0] < cov.min() and cov.max() < RETAIN[1]
    assert w.sizes["pair"] == 2
    assert w["profile_a"].values.tolist() == [1, 2]
    assert w["profile_b"].values.tolist() == [2, 3]
    assert np.allclose(w["time_difference"].values, 60.0)
    assert np.allclose(w["latitude"].values, [[0.5], [1.5]])  # midpoints
    assert w["time"].dims == ("pair", "level")


def test_pair_unknown_geometry_is_a_bad_link():
    """NaN time or position, or zero separation, where both profiles have data
    flags the link (NaN fails every comparison, so it used to pass)."""
    ds = make(waves([0.3, 1.1, 1.9, 2.7]), dlat=1.0)
    ds["time"].values[1, :] = np.datetime64("NaT")  # pairs 0, 1: no time
    ds["latitude"].values[3, :N_LEV // 4] = 2.0  # pair 2: 1/4 zero separation
    flag = analyse_waves(ds, "limb_pairs")["wave_flag"].values
    link, few = waves_module._BIT["link_too_far_or_late"], waves_module._BIT[
        "too_few_linked_levels"]
    assert (flag[:2] & link).all() and (flag[:2] & few).all()
    quarter = N_LEV // 4
    assert (flag[2, :quarter] & link).all() and not (flag[2, quarter:] & link).any()
    assert not (flag[2] & few).any()


def test_pair_unknown_geometry_without_data_is_not_counted():
    """Partly overlapping heights: geometry NaN only where a profile has no data
    (as the gridder gives) flags no link and does not fail min_fraction."""
    pert = waves([0.3, 1.1])
    top = 3 * N_LEV // 5  # profile b reaches only the lower 60 %
    pert[1, top:] = np.nan
    ds = make(pert, dlat=1.0)
    ds["latitude"].values[1, top:] = np.nan
    ds["time"].values[1, top:] = np.datetime64("NaT")
    flag = analyse_waves(ds, "limb_pairs")["wave_flag"].values
    link, few = waves_module._BIT["link_too_far_or_late"], waves_module._BIT[
        "too_few_linked_levels"]
    assert not (flag & (link | few)).any()
    assert (flag[0, top:] & waves_module._BIT["input_missing_or_filled"]).all()


@pytest.mark.slow
def test_noise_only_runs_and_flags_are_sensible():
    rng = np.random.default_rng(1)
    ds = make(rng.normal(0, 1, (200, N_LEV)), dlat=0.9)
    w1 = analyse_waves(ds, "limb_1d")
    assert w1["wave_flag"].values.max() == 0
    assert np.isfinite(w1["amplitude_voice"].values).all()
    wp = analyse_waves(ds, "limb_pairs")
    flag = wp["wave_flag"].values
    assert np.isfinite(wp["wavenumber_link"].values).all()
    # random phase differences are uniform over +-0.5 cycle, so |dphi| < 0.025
    # cycles for about 5 %; observed 4.8 % for this seed
    small = ((flag & 4) > 0).mean()
    assert 0.02 < small < 0.10
    assert ((flag & (1 | 2 | 8 | 16 | 32)) > 0).sum() == 0


def test_irregular_and_descending_levels_raise():
    alt = np.broadcast_to(15 + DZ * np.arange(N_LEV), (2, N_LEV)).copy()
    alt[:, 50:] += 0.3 * np.sin(np.arange(51))  # spacing varies by far more than 1 %
    with pytest.raises(ValueError, match="evenly spaced"):
        analyse_waves(make(waves([0, 0]), altitude=alt), "limb_1d")
    alt = np.broadcast_to(65 - DZ * np.arange(N_LEV), (2, N_LEV)).copy()
    with pytest.raises(ValueError, match="descending"):
        analyse_waves(make(waves([0, 0]), altitude=alt), "limb_1d")


@pytest.mark.parametrize("preset",
                         ["limb_1d", "limb_pairs", "sonde_bands", "grid_3dp1"])
def test_altitude_in_metres_is_refused(preset):
    # altitude in m used to run silently as km (wavelengths x1000, or all NaN);
    # the check comes before each preset's own input checks; 120 km passes
    alt = np.broadcast_to(1000.0 * (15 + DZ * np.arange(N_LEV)), (2, N_LEV)).copy()
    with pytest.raises(ValueError, match="km.*metres"):
        analyse_waves(make(waves([0, 0]), altitude=alt), preset)
    analyse_waves(make(waves([0, 0]), altitude=alt / 1000.0 + 70.0), "limb_1d")
    if preset == "limb_1d":  # (check_units=False: not checked)
        analyse_waves(make(waves([0, 0]), altitude=alt), preset, check_units=False)


def test_pairs_need_one_height_grid():
    """Regular but offset grids: pairs would read the offset as a phase."""
    alt = np.broadcast_to(15 + DZ * np.arange(N_LEV), (2, N_LEV)).copy()
    alt[1] += DZ / 2
    ds = make(waves([0, 0]), altitude=alt)
    analyse_waves(ds, "limb_1d")  # fine for single profiles
    with pytest.raises(ValueError, match="same heights"):
        analyse_waves(ds, "limb_pairs")


def test_linear_fill_enters_the_transform_and_zero_fill_does_not():
    """A nonzero linear fill is transformed (and flagged); a zero fill is 0 in
    the transform, as MATLAB."""
    from test_detrend import example_profile

    from atmosgw.curate.analysis import detrend
    z = np.arange(18.0, 60.001, 0.5)
    temp = 250 - 0.5 * (z - 18) + 3 * np.sin(2 * np.pi * z / 6.0)
    temp[z == 38.0] = np.nan
    ds = example_profile(temp[None, :], z)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # (FilledValuesWarning)
        for fill in ("linear", "zero"):
            d = detrend(ds, "polynomial", skip_nan=True, fill_nan=fill)
            gap = d["temperature_perturbation"].values[0, z == 38.0]
            assert (gap != 0) == (fill == "linear")
            out[fill] = analyse_waves(d, "limb_1d")
    for w in out.values():
        assert w["wave_flag"].values[0, z == 38.0] & 8
    lin, zero = (out[f]["amplitude_voice"].values for f in ("linear", "zero"))
    assert not np.allclose(lin, zero)
    # the linear fill restores the wave: closer to the profile without a gap
    full = analyse_waves(detrend(example_profile(
        np.where(np.isnan(temp), 3 * np.sin(2 * np.pi * 38 / 6.0)
                 + 250 - 0.5 * 20, temp)[None, :], z), "polynomial"),
        "limb_1d")["amplitude_voice"].values
    assert np.abs(lin - full).max() < np.abs(zero - full).max()


def test_missing_and_filled_levels_are_flagged_not_removed():
    pert = waves([0.3, 0.3, 0.3, 0.3])
    pert[1, 40] = np.nan  # a NaN
    filled = np.zeros(pert.shape, bool)
    filled[2, 45] = True  # a zero put there by detrend
    pert[2, 45] = 0.0
    pert[3, :] = np.nan
    pert[3, :3] = 1.0  # fewer than 5 valid levels: profile 4 not analysed
    w = analyse_waves(make(pert, filled=filled), "limb_1d")
    flag = w["wave_flag"].values
    assert flag[1, 40] & 8 and flag[2, 45] & 8
    assert np.isfinite(w["amplitude_voice"].values[1, 40])  # kept
    assert np.isfinite(w["amplitude_voice"].values[2, 45])
    assert (flag[3] & 32).all() and np.isnan(w["amplitude_voice"].values[3]).all()
    assert (flag[3, 3:] & 8).all()  # and its NaN levels say so too
    assert not (flag[0] & 32).any()
    wp = analyse_waves(make(pert, filled=filled), "limb_pairs")
    pf = wp["wave_flag"].values
    assert pf[0, 40] & 8 and pf[1, 40] & 8  # the pairs holding profile 2
    assert pf[1, 45] & 8 and pf[2, 45] & 8
    assert (pf[2] & 32).all() and np.isnan(wp["wavenumber_link"].values[2]).all()
    assert not (pf[0] & 32).any() and not (pf[1] & 32).any()


def test_pairs_beyond_distance_or_time_are_flagged_not_nan():
    pert = waves([0.3, 1.1, 1.9])
    for kwargs, kept in (({"dlat": 4.0}, False), ({"dt": 1000.0}, False)):
        w = analyse_waves(make(pert, **kwargs), "limb_pairs")
        flag = w["wave_flag"].values
        assert ((flag & 1) > 0).all() and ((flag & 2) > 0).all()
        assert np.isfinite(w["wavenumber_link"].values).all()
        assert np.isfinite(w["amplitude_covarying"].values).all()
        off = analyse_waves(make(pert, **kwargs), "limb_pairs", check_link=False)
        assert not (off["wave_flag"].values & 3).any()
    # some levels bad: only those are flagged 1, and the pair is not flagged 2
    ds = make(pert, dlat=1.0)
    ds["time"].values[1, :20] += np.timedelta64(2000, "s")  # levels 0-19 of profile 2
    w = analyse_waves(ds, "limb_pairs")
    flag = w["wave_flag"].values
    assert ((flag[0, :20] & 1) > 0).all() and not (flag[0, 20:] & 1).any()
    assert not (flag[0] & 2).any()  # 20 of 101 levels: below the 50 % limit
    assert ((flag[1, :20] & 1) > 0).all()


def test_small_phase_difference_is_flagged_not_nan():
    w = analyse_waves(make(waves([0.3, 0.35])), "limb_pairs")  # 0.008 cycles
    flag = w["wave_flag"].values
    assert ((flag[:, MID] & 4) > 0).all()
    assert np.isfinite(w["wavenumber_link"].values[:, MID]).all()


def test_options_attributes_and_errors():
    ds = make(waves([0.3, 1.1]))
    w = analyse_waves(ds, "limb_pairs", matlab_compat=True, c=0.5)
    info = json.loads(w.attrs["analysis"])
    assert info["preset"] == "limb_pairs" and info["matlab_compat"]
    assert info["options"]["c"] == 0.5 and info["options"]["drop_first_scale"]
    assert info["options"]["scales"] == "unpadded"
    assert info["ndst_version"] and info["atmosgw_curate_version"]
    assert info["waves_per_point"] == 1
    assert json.loads(w.attrs["detrending"]) == {"variable": "temperature"}
    clean = json.loads(analyse_waves(ds, "limb_pairs").attrs["analysis"])
    assert not clean["matlab_compat"] and clean["options"]["boost"]
    off = analyse_waves(ds, "limb_pairs", boost=False)
    assert clean["boost"] and json.loads(off.attrs["analysis"])["boost"] is False
    assert w["wave_flag"].dtype == np.uint16
    assert list(w["wave_flag"].attrs["flag_masks"]) == [1, 2, 4, 8, 16, 32]
    with pytest.raises(ValueError, match="preset"):
        analyse_waves(ds, "limb_3d")
    with pytest.raises(ValueError, match="swath"):
        analyse_waves(ds, "swath_3d")  # a profile Dataset is not a swath
    with pytest.raises(ValueError, match="unknown option"):
        analyse_waves(ds, "limb_1d", nonsense=1)
    with pytest.raises(TypeError, match="matlab_compat"):
        analyse_waves(ds, "limb_1d", options="legacy")
    with pytest.raises(TypeError, match="matlab_compat"):
        analyse_waves(ds, "limb_1d", matlab_compat="yes")
    with pytest.raises(ValueError, match="scales"):
        analyse_waves(ds, "limb_1d", scales="matlab")  # now "unpadded"
    with pytest.raises(ValueError, match="detrend"):
        analyse_waves(ds.drop_vars("temperature_perturbation"), "limb_1d")


def test_input_unchanged_and_one_profile():
    ds = make(waves([0.3]))
    before = ds.copy(deep=True)
    w = analyse_waves(ds, "limb_pairs")
    assert w.sizes["pair"] == 0
    xr.testing.assert_identical(ds, before)


# ------------------------------------------- several waves, taper, full spectrum
#
# Two plane waves on exact scales 8 (2 K) and 20 (1 K) of the padded profile:
# each wave's wavenumber is its scale's frequency to float32 rounding where both
# are present (RTOL_EXACT); amplitudes within TWO_WAVE_RETAIN of the true ones
# (observed 0.956-1.003 at MID, measured 2026-12-04: the other wave's window
# leaks into each voice); phase differences of the pair to TWO_WAVE_PHASE_ATOL
# (observed up to 6.2e-3 rad for the 2 K wave, 2.0e-3 for the 1 K one: the
# leakage again, larger than for one wave). Taper: Z 15-65 km every 0.5 km
# with the default limits 0-100 km gives 30 levels below, 70 above and a ramp of
# round(5 / 0.5) = 10, made odd, 11 levels.
K_8, K_20 = 8 / ((N_LEV + 40) * DZ), 20 / ((N_LEV + 40) * DZ)
TWO_WAVE_RETAIN = (0.94, 1.02)
TWO_WAVE_PHASE_ATOL = 1e-2


def two_waves(dphi_8=0.0, dphi_20=0.0, n_prof=1):
    p = np.arange(n_prof)[:, None]
    return (2 * np.cos(2 * np.pi * K_8 * Z + p * dphi_8)
            + np.cos(2 * np.pi * K_20 * Z + p * dphi_20))


def test_findpeaks_follows_matlab():
    fp = _waves_limb._findpeaks
    assert fp(np.array([1.0, 3, 2, 5, 4])).tolist() == [1, 3]
    assert fp(np.array([5.0, 1, 2, 1, 5])).tolist() == [2]  # never an end point
    assert fp(np.array([1.0, 3, 3, 2])).tolist() == [1]  # a flat peak: its first point
    assert fp(np.array([np.nan, 3, 1, 4, 2])).tolist() == [3]  # not next to a NaN
    assert fp(np.array([1.0, 2, 2, 3])).tolist() == []  # a shelf is not a peak
    size = np.array([[9.0, 1], [1, 2], [4, 3], [1, 2], [6, 1]])  # [scale x level]
    assert _waves_limb._choose_peaks(size, 1, "findpeaks").tolist() == [[0, 2]]
    assert _waves_limb._choose_peaks(size, 3, "consistent").tolist() == [
        [0, 2], [2, -1], [-1, -1]]
    assert _waves_limb._choose_peaks(size, 3, "findpeaks").tolist() == [
        [2, 2], [-1, -1], [-1, -1]]


@pytest.mark.parametrize("options", [False, True])
def test_two_waves_are_both_found(options):
    w = analyse_waves(make(two_waves()), "limb_1d", n_waves=2, matlab_compat=options)
    assert w["wavenumber_level"].dims == ("profile", "level", "wave")
    assert w["wave"].values.tolist() == [1, 2]
    k = w["wavenumber_level"].values[0, MID]
    assert np.allclose(k[:, 0], K_8, rtol=RTOL_EXACT, atol=0)
    assert np.allclose(k[:, 1], K_20, rtol=RTOL_EXACT, atol=0)
    a = w["amplitude_voice"].values[0, MID] / np.array([2.0, 1.0])
    assert TWO_WAVE_RETAIN[0] < a.min() and a.max() < TWO_WAVE_RETAIN[1]
    assert w["amplitude_boosted"].dims == PL  # the dominant voice only
    assert json.loads(w.attrs["analysis"])["waves_per_point"] == 2
    # pairs: each wave's own phase difference
    p = analyse_waves(make(two_waves(0.8, -0.5, n_prof=2)), "limb_pairs", n_waves=2,
                      matlab_compat=options)
    dphi = p["phase_difference"].values[0, MID]
    assert np.allclose(dphi[:, 0], 0.8, atol=TWO_WAVE_PHASE_ATOL)
    assert np.allclose(dphi[:, 1], -0.5, atol=TWO_WAVE_PHASE_ATOL)
    assert p["separation"].dims == ("pair", "level")  # geometry has no wave dimension


def test_first_wave_of_the_clean_set_is_the_single_wave_result():
    rng = np.random.default_rng(3)
    ds = make(two_waves(0.8, -0.5, n_prof=4) + rng.normal(0, 0.7, (4, N_LEV)))
    for preset in ("limb_1d", "limb_pairs"):
        one = analyse_waves(ds, preset)
        three = analyse_waves(ds, preset, n_waves=3)
        for name in one.data_vars:
            if "wave" in three[name].dims:
                assert np.array_equal(three[name].isel(wave=0).values,
                                      one[name].values, equal_nan=True), name
            else:
                assert np.array_equal(three[name].values, one[name].values,
                                      equal_nan=True), name


def test_missing_waves_are_nan_and_flagged():
    w = analyse_waves(make(waves([0.3])), "limb_1d", n_waves=40)
    amp = w["amplitude_voice"].values
    missing = np.isnan(amp)
    assert missing.any() and np.isfinite(amp[..., 0]).all()
    assert ((w["wave_flag"].values[missing] & 16) > 0).all()
    assert np.isnan(w["wavenumber_level"].values[missing]).all()
    assert np.isnan(w["phase"].values[missing]).all()


def test_taper_levels_and_wave():
    ds = make(waves([0.3]))
    w = analyse_waves(ds, "limb_1d", taper=True)
    info = json.loads(w.attrs["analysis"])
    assert info["taper_levels_below_above_ramp"] == [30, 70, 11]
    assert w.sizes["level"] == N_LEV
    k = w["wavenumber_level"].values[0, MID]  # scales of the tapered length
    assert np.all(np.abs(k - 1 / LZ) < 1 / ((N_LEV + 100 + 40) * DZ))
    assert info["scales_used"][-1] == (N_LEV + 100 + 40) // 2
    limited = json.loads(analyse_waves(ds, "limb_1d", taper=(10, 80),
                                       taper_length_km=2).attrs["analysis"])
    assert limited["taper_levels_below_above_ramp"] == [10, 30, 5]
    inside = json.loads(analyse_waves(ds, "limb_1d", taper=(20, 100)).attrs["analysis"])
    assert inside["taper_levels_below_above_ramp"] == [0, 70, 11]  # 20 km: widened
    assert json.loads(analyse_waves(ds, "limb_1d").attrs["analysis"])[
        "taper_levels_below_above_ramp"] is None


@pytest.mark.parametrize("dz, range_a, range_b", [
    (0.5, (15, 60), (20, 100)), (0.1, (18, 60), (15, 80)), (0.3, (18, 60), (15, 80)),
    (0.5, (15.25, 60.25), (20, 100))])  # (the last off the limits' lattice)
def test_taper_to_the_same_limits_gives_the_same_voices(dz, range_a, range_b):
    """Two height ranges of one wave, tapered to the same limits: the same voices
    (spectrum_wavenumber) in both option sets."""
    def run(z0, z1, taper, **options):
        z = z0 + dz * np.arange(round((z1 - z0) / dz) + 1)
        pert = 2 * np.cos(2 * np.pi * z / 6.0)[None]
        return analyse_waves(make(pert, altitude=z[None].copy()), "limb_1d",
                             taper=taper, full_spectrum=True, **options)
    for options in ({}, {"matlab_compat": True}):
        a = run(*range_a, (0, 120), **options)["spectrum_wavenumber"].values
        b = run(*range_b, (0, 120), **options)["spectrum_wavenumber"].values
        assert np.array_equal(a, b)
    # the default limits widen to data above 100 km, so the voices then differ
    a = run(15, 60, True)["spectrum_wavenumber"].values
    b = run(20, 110, True)["spectrum_wavenumber"].values
    assert a.size != b.size


def test_taper_ramp_counts_towards_valid_levels_in_the_legacy_set_only():
    pert = np.zeros((1, N_LEV))
    pert[0, -3:] = 1.0  # three valid levels at the top edge
    ds = make(pert)
    clean = analyse_waves(ds, "limb_1d", taper=True)
    legacy = analyse_waves(ds, "limb_1d", taper=True, matlab_compat=True)
    assert ((clean["wave_flag"].values & 32) > 0).all()  # not analysed
    assert ((legacy["wave_flag"].values & 32) == 0).all()  # the ramp levels count


def test_full_spectrum():
    ds = make(waves([0.3, 1.1]))
    w = analyse_waves(ds, "limb_1d", full_spectrum=True)
    re, im = w["spectrum_real"], w["spectrum_imag"]
    assert re.dims == ("profile", "level", "scale") and re.dtype == np.float32
    assert w["spectrum_wavenumber"].dims == ("scale",)
    spectrum = re.values + 1j * im.values
    peak = np.abs(spectrum[:, MID]).argmax(axis=2)
    assert np.allclose(w["spectrum_wavenumber"].values[peak],
                       w["wavenumber_level"].values[:, MID], rtol=RTOL_EXACT, atol=0)
    chosen = np.take_along_axis(spectrum[:, MID], peak[..., None], axis=2)[..., 0]
    assert np.allclose(np.abs(chosen), w["amplitude_voice"].values[:, MID], rtol=1e-6)
    assert np.allclose(np.angle(chosen), w["phase"].values[:, MID], atol=1e-6)
    # pairs: per profile; a profile that is not analysed is NaN
    pert = waves([0.3, 1.1, 1.9])
    pert[1] = 0.0
    p = analyse_waves(make(pert), "limb_pairs", full_spectrum=True)
    assert p["spectrum_real"].sizes["profile"] == 3 and p.sizes["pair"] == 2
    assert np.isnan(p["spectrum_real"].values[1]).all()
    assert np.isnan(p["spectrum_imag"].values[1]).all()
    assert np.isfinite(p["spectrum_real"].values[[0, 2]]).all()
    assert "spectrum_real" not in analyse_waves(ds, "limb_1d")
    # wavelength limits: ndst keeps fewer scales, and only those are returned
    limited = analyse_waves(ds, "limb_1d", full_spectrum=True, min_wavelength_km=4,
                            max_wavelength_km=20)
    k = limited["spectrum_wavenumber"].values
    assert 0 < k.size < w.sizes["scale"]
    assert (k >= 1 / 20 - 1e-12).all() and (k <= 1 / 4 + 1e-12).all()
    assert limited["spectrum_real"].shape[2] == k.size


def test_full_spectrum_record_saves_to_netcdf(tmp_path):
    w = analyse_waves(make(waves([0.3, 1.1])), "limb_pairs", full_spectrum=True,
                      n_waves=2)
    file = tmp_path / "w.nc"
    w.to_netcdf(file, engine="netcdf4")
    back = xr.load_dataset(file, engine="netcdf4")
    assert np.array_equal(back["spectrum_imag"].values, w["spectrum_imag"].values,
                          equal_nan=True)


def test_wave_taper_and_spectrum_options_and_errors():
    ds = make(waves([0.3, 1.1]))
    info = json.loads(analyse_waves(ds, "limb_1d", matlab_compat=True,
                                    n_waves=2).attrs["analysis"])["options"]
    assert info["peak_rule"] == "findpeaks" and info["drop_first_scale"]
    info = json.loads(analyse_waves(ds, "limb_1d", matlab_compat=True).attrs[
        "analysis"])["options"]
    assert not info["drop_first_scale"]  # MATLAB drops it only with NPeaks above 1
    info = json.loads(analyse_waves(ds, "limb_1d", n_waves=2).attrs["analysis"])
    assert info["options"]["peak_rule"] == "consistent"
    for bad in (0, 1.5, True):
        with pytest.raises(ValueError, match="n_waves"):
            analyse_waves(ds, "limb_1d", n_waves=bad)
    with pytest.raises(ValueError, match="peak_rule"):
        analyse_waves(ds, "limb_1d", peak_rule="other")
    for bad in ((50, 40), (10,), "yes"):
        with pytest.raises(ValueError, match="taper"):
            analyse_waves(ds, "limb_1d", taper=bad)
    with pytest.raises(ValueError, match="taper_length_km"):
        analyse_waves(ds, "limb_1d", taper=True, taper_length_km=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # (all-NaN altitudes)
        with pytest.raises(ValueError, match="finite altitudes"):
            analyse_waves(ds.assign(altitude=ds["altitude"] * np.nan), "limb_1d",
                          taper=True)


# ------------------------------------------------------------------ swaths
#
# Setup: 24 along-track rows 18 km apart, 20 cross-track pixels 20 km apart,
# 12 levels 3 km apart (20 ... 53 km). Scale s along a dimension is s cycles
# over its length (432, 400 and 36 km), so (ka, kc, kz) below are exact scales.
#
# Tolerances (measured 2026-11-30, then rounded up):
# - plane wave on exact scales, periodic over the box: wavenumbers to float32
#   rounding (RTOL_EXACT) and amplitude to 1e-3 (observed 2.0000-2.0001 for 2):
#   AMP_ATOL = 1e-3 of the amplitude.
# - the boosted amplitude of a plane wave is 1 +- 2e-7 times the amplitude in the
#   clean set; in the legacy set (height scaling on the 3-D route, which turns a
#   constant wave into a decaying one) neither amplitude is exact: only bounds,
#   VOICE_3D_SCALED (observed 0.86-1.56 over both tilts) and BOOSTED_3D (0.65-1.72,
#   as MATLAB).
# - 2D+1 phase difference of that wave: 2 pi kz 2 dz = 2.0944 rad to float32.
# - localised packet: only bounds (peak within 2 points of the centre, below the
#   full amplitude, wavenumber within two scales).

NA, NC, NL = 24, 20, 12
DXA, DXC, DZS = 18.0, 20.0, 3.0
KA, KC, KZ = 3 / (NA * DXA), 2 / (NC * DXC), 2 / (NL * DZS)
ALT = 20 + DZS * np.arange(NL)
P2 = ("along_track", "cross_track")
P3 = ("along_track", "cross_track", "level")
AMP_ATOL = 1e-3
BOOSTED_3D = (0.6, 1.8)
VOICE_3D_SCALED = (0.8, 1.7)
SWATH_PRESETS = ("swath_3d", "swath_2dp1", "swath_2d")
INTERIOR = (slice(4, 20), slice(3, 17), slice(2, 10))


def make_swath(pert, altitude=ALT, dxa=DXA, dxc=DXC, segment=None, filled=None):
    """A detrended swath Dataset: perturbation [along x cross x level]; the
    along-track distance restarts at each segment."""
    pert = np.asarray(pert, dtype=float)
    n_a, n_c, _ = pert.shape
    flag = states.new_flags(pert.shape)
    states.set_state(flag, np.isnan(pert), "missing")
    if filled is not None:
        states.set_state(flag, filled, "filled")
    seg = np.ones(n_a) if segment is None else np.asarray(segment, dtype=float)
    along = np.zeros(n_a)
    for s in np.unique(seg):
        index = np.flatnonzero(seg == s)
        along[index] = dxa * np.arange(index.size)
    ds = xr.Dataset({
        "latitude": (P2, 10 + 0.1 * np.arange(n_a)[:, None] + np.zeros((1, n_c))),
        "longitude": (P2, 20 + 0.1 * np.arange(n_c)[None, :] + np.zeros((n_a, 1))),
        "time": (P2, np.datetime64("2007-01-01T00:00", "us")
                 + (np.arange(n_a)[:, None] * 1_000_000).astype("timedelta64[us]")
                 + np.zeros((1, n_c), "timedelta64[us]")),
        "altitude": (("level",), np.asarray(altitude, float), {"units": "km"}),
        "temperature_perturbation": (P3, pert, {
            "units": "K", "detrending": json.dumps({"variable": "temperature"})}),
        "temperature_perturbation_flag": (P3, flag, states.flag_attrs()),
        "segment": (("along_track",), seg),
        "distance_along": (("along_track",), along, {"units": "km"}),
        "distance_cross": (("cross_track",), dxc * np.arange(n_c), {"units": "km"}),
    })
    ds.attrs["format"] = "swath"
    return ds


def plane(tilt=1, amplitude=2.0, phase=0.3, growth_km=None):
    """amplitude cos(2 pi (ka a + kc c + tilt kz z) + phase) on the grid, with
    amplitude growing as exp((z - 20) / (2 growth_km)) if growth_km is given."""
    a, c, z = np.meshgrid(DXA * np.arange(NA), DXC * np.arange(NC),
                          DZS * np.arange(NL), indexing="ij")
    wave = np.cos(2 * np.pi * (KA * a + KC * c + tilt * KZ * z) + phase)
    if growth_km:
        wave = wave * np.exp(z / (2 * growth_km))
    return amplitude * wave


def inside(w, name):
    return w[name].values[INTERIOR].astype(float)


@pytest.mark.parametrize("options", [False, True])
@pytest.mark.parametrize("tilt", [1, -1])
def test_swath_3d_plane_wave_signs_and_amplitude(tilt, options):
    """cos(ka a + kc c + tilt kz z): ndst keeps the member with a positive
    vertical wavenumber, so tilt -1 is reported as (-ka, -kc, +kz): signed as
    measured, vertical positive by construction."""
    ds = make_swath(plane(tilt))
    w = analyse_waves(ds, "swath_3d", matlab_compat=options, n_scales=50)
    assert w["wave_flag"].values.max() == 0
    for name, want in (("wavenumber_along_track", tilt * KA),
                       ("wavenumber_cross_track", tilt * KC),
                       ("wavenumber_level", KZ)):
        assert np.allclose(inside(w, name), want, rtol=RTOL_EXACT, atol=0), name
    amp = inside(w, "amplitude_voice") / 2.0  # unboosted in both sets
    boosted = inside(w, "amplitude_boosted") / 2.0  # boosting is on in both
    if options == "default":
        assert np.allclose(amp, 1.0, atol=AMP_ATOL)
        assert np.allclose(boosted, 1.0, atol=AMP_ATOL)  # (observed 1 +- 2e-7)
    else:  # the height scaling of the legacy set makes the plane wave a decaying one
        assert VOICE_3D_SCALED[0] < amp.min() and amp.max() < VOICE_3D_SCALED[1]
        assert BOOSTED_3D[0] < boosted.min() and boosted.max() < BOOSTED_3D[1]
    assert w["amplitude_voice"].attrs["amplitude_kind"] == "voice"
    assert w["amplitude_boosted"].attrs["amplitude_kind"] == "boosted"
    assert w["wavenumber_level"].dims == P3 and w["phase"].dtype == np.float32
    assert np.isfinite(w["phase"].values).all()


def test_swath_3d_phase_increases_along_positive_wavenumbers():
    """The phase of the voice advances by 2 pi k d between neighbours."""
    w = analyse_waves(make_swath(plane(1)), "swath_3d", n_scales=50)
    ph = w["phase"].values.astype(float)
    for axis, k, d in ((0, KA, DXA), (1, KC, DXC), (2, KZ, DZS)):
        step = np.angle(np.exp(1j * np.diff(ph, axis=axis)))
        mid = [slice(4, 20), slice(3, 17), slice(2, 10)]
        mid[axis] = slice(2, 8)
        assert np.allclose(step[tuple(mid)], 2 * np.pi * k * d, atol=2e-3), axis


@pytest.mark.parametrize("tilt", [1, -1])
def test_swath_2dp1_vertical_sign_is_measured(tilt):
    """The same two waves in 2D+1. The horizontal wavevector is the one with a
    positive along-track component, so the vertical sign carries the tilt:
    cos(..., -kz z) is measured as (kc, ka, -kz), phase of b minus a negative."""
    w = analyse_waves(make_swath(plane(tilt)), "swath_2dp1", n_scales=50)
    assert w["wave_flag"].values.max() == 0
    for name, want in (("wavenumber_along_track", KA), ("wavenumber_cross_track", KC),
                       ("wavenumber_level", tilt * KZ)):
        assert np.allclose(inside(w, name), want, rtol=RTOL_EXACT, atol=0), name
    assert np.allclose(inside(w, "phase_difference"),
                       tilt * 2 * np.pi * KZ * 2 * DZS, atol=1e-5)
    for name in ("amplitude_voice", "amplitude_voice_a", "amplitude_voice_b",
                 "amplitude_covarying"):
        assert np.allclose(inside(w, name), 2.0, atol=2 * AMP_ATOL), name
    assert w["amplitude_covarying"].attrs["amplitude_scaled_back"] == "no"


@pytest.mark.parametrize("tilt", [1, -1])
def test_swath_2dp1_fft_sign_follows_the_fourier_scale(tilt):
    """vertical_sign="fft" (MATLAB): wavenumber_level is |k| with the sign of
    the 3-D Fourier scale, always positive (ndst keeps positive vertical
    scales), and the horizontal wavevector is that scale's, so tilt -1 gives
    (-kc, -ka, +kz). phase_difference stays as measured."""
    ds = make_swath(plane(tilt))
    w = analyse_waves(ds, "swath_2dp1", n_scales=50, vertical_sign="fft")
    for name, want in (("wavenumber_along_track", tilt * KA),
                       ("wavenumber_cross_track", tilt * KC),
                       ("wavenumber_level", KZ)):
        assert np.allclose(inside(w, name), want, rtol=RTOL_EXACT, atol=0), name
    assert np.allclose(inside(w, "phase_difference"),
                       tilt * 2 * np.pi * KZ * 2 * DZS, atol=1e-5)
    wm = analyse_waves(ds, "swath_2dp1", matlab_compat=True, n_scales=50)
    assert np.array_equal(wm["wavenumber_level"].values[INTERIOR],
                          w["wavenumber_level"].values[INTERIOR])
    assert json.loads(wm.attrs["analysis"])["options"]["vertical_sign"] == "fft"


@pytest.mark.parametrize("tilt", [1, -1])
def test_swath_2d_has_no_vertical_information(tilt):
    w = analyse_waves(make_swath(plane(tilt)), "swath_2d", n_scales=50)
    assert not any("level" in n for n in w.data_vars if n.startswith("wavenumber"))
    assert np.allclose(inside(w, "wavenumber_along_track"), KA, rtol=RTOL_EXACT)
    assert np.allclose(inside(w, "wavenumber_cross_track"), KC, rtol=RTOL_EXACT)
    assert np.allclose(inside(w, "amplitude_voice"), 2.0, atol=2 * AMP_ATOL)
    assert w["wave_flag"].values.max() == 0


def brightness_swath(pert):
    """make_swath as a 2-D brightness-temperature swath: no level, the third
    dimension (if any) a channel."""
    cube = pert if pert.ndim == 3 else pert[..., None]
    ds = make_swath(cube, altitude=ALT[:cube.shape[2]]).drop_vars("altitude")
    ds = ds.rename({"temperature_perturbation": "brightness_temperature_perturbation",
                    "temperature_perturbation_flag":
                    "brightness_temperature_perturbation_flag"})
    if pert.ndim == 2:
        return ds.isel(level=0)
    ds = ds.rename({"level": "channel"})
    ds["channel_wavenumber"] = (("channel",), 600.0 + np.arange(pert.shape[2]))
    return ds


def test_swath_2d_takes_brightness_temperature_with_and_without_channels():
    """A 2-D field is one level; each channel is one level; the same values as
    the 3-D input, on the input's dimensions, labelled preliminary."""
    field = plane(1)
    want = analyse_waves(make_swath(field), "swath_2d", n_scales=50)
    by_channel = analyse_waves(brightness_swath(field), "swath_2d", n_scales=50)
    one = analyse_waves(brightness_swath(field[:, :, 3]), "swath_2d", n_scales=50)
    assert one["amplitude_voice"].dims == ("along_track", "cross_track")
    assert by_channel["amplitude_voice"].dims == ("along_track", "cross_track",
                                                  "channel")
    np.testing.assert_array_equal(by_channel.channel_wavenumber.values,
                                  600.0 + np.arange(NL))
    for name in _SWATH_2D_NAMES:
        np.testing.assert_array_equal(by_channel[name].values, want[name].values)
        np.testing.assert_array_equal(one[name].values, want[name].values[:, :, 3])
    assert np.allclose(one["wavenumber_along_track"].values[INTERIOR[:2]], KA,
                       rtol=RTOL_EXACT)
    for w in (one, by_channel):
        assert w.attrs["status"].startswith("PRELIMINARY")
        record = json.loads(w.attrs["analysis"])
        assert record["variable"] == "brightness_temperature"
        assert record["spacing_order"] == ["along_track", "cross_track"]
    for w in (one, by_channel):  # no background needed: horizontal only
        with pytest.warns(UserWarning, match="potential energy"):
            p = wave_parameters(w)
        assert "potential_energy" not in p and "background_temperature" not in p
        assert p["direction"].dims == w["amplitude_voice"].dims
        inner = p["horizontal_wavelength"].values[INTERIOR[:2]]
        assert np.isfinite(inner).all()
    for preset in ("swath_3d", "swath_2dp1"):
        with pytest.raises(ValueError, match="swath_2d also takes"):
            analyse_waves(brightness_swath(field), preset)


_SWATH_2D_NAMES = ("amplitude_voice", "amplitude_boosted", "wavenumber_along_track",
                   "wavenumber_cross_track", "phase", "wave_flag")


def test_outputs_keep_the_inputs_coordinates_and_geolocation():
    ds = make_swath(plane(1))
    ds = ds.assign_coords(along_track=np.arange(NA) + 100)
    before = ds.copy(deep=True)
    for preset in SWATH_PRESETS:
        w = analyse_waves(ds, preset, n_scales=20)
        for name in ("latitude", "longitude", "time", "altitude", "segment",
                     "distance_along", "distance_cross"):
            assert w[name].dims == ds[name].dims
            assert np.array_equal(w[name].values, ds[name].values)
        assert w["time"].dtype == ds["time"].dtype
        assert np.array_equal(w["along_track"].values, ds["along_track"].values)
        assert w.attrs["format"] == "wave_record_swath"
        assert w["wave_flag"].dtype == np.uint16
        assert all(w[n].dims == P3 for n in w.data_vars
                   if n.startswith(("amplitude", "wavenumber", "phase", "wave_flag")))
    xr.testing.assert_identical(ds, before)


def test_localised_packet_swath_3d():
    a, c, z = np.meshgrid(np.arange(NA), np.arange(NC), np.arange(NL), indexing="ij")
    envelope = np.exp(-0.5 * (((a - 12) / 3) ** 2 + ((c - 10) / 3) ** 2
                              + ((z - 6) / 2) ** 2))
    ds = make_swath(plane(1) * envelope)
    w = analyse_waves(ds, "swath_3d", n_scales=300)
    amp = w["amplitude_voice"].values
    peak = np.unravel_index(np.argmax(amp), amp.shape)
    assert all(abs(p - q) <= 2 for p, q in zip(peak, (12, 10, 6)))
    assert 0.3 < amp.max() < 2.0
    # far from the packet: observed 0.03 (first row) and 0.14 (bottom level, the
    # vertical window is wide) of the peak 1.06
    assert amp[0].max() < 0.1 * amp.max() and amp[:, :, 0].max() < 0.2 * amp.max()
    assert abs(w["wavenumber_level"].values[peak] - KZ) <= 2 / (NL * DZS)
    assert abs(w["wavenumber_along_track"].values[peak] - KA) <= 2 / (NA * DXA)
    assert abs(w["wavenumber_cross_track"].values[peak] - KC) <= 2 / (NC * DXC)


@pytest.mark.parametrize("options", [False, True])
@pytest.mark.parametrize("preset", SWATH_PRESETS)
def test_segments_are_analysed_separately(preset, options):
    """Two segments in one Dataset give exactly what each gives alone."""
    rng = np.random.default_rng(3)
    first, second = rng.normal(0, 1, (14, NC, NL)), rng.normal(0, 1, (18, NC, NL))
    both = make_swath(np.concatenate([first, second]),
                      segment=[1] * 14 + [2] * 18)
    w = analyse_waves(both, preset, matlab_compat=options, n_scales=40)
    w1 = analyse_waves(make_swath(first), preset, matlab_compat=options, n_scales=40)
    w2 = analyse_waves(make_swath(second), preset, matlab_compat=options, n_scales=40)
    for name in w.data_vars:
        if name not in w1 or w[name].dims != P3:
            continue
        joined = np.concatenate([w1[name].values, w2[name].values])
        assert np.array_equal(w[name].values, joined, equal_nan=True), name
    info = json.loads(w.attrs["analysis"])
    assert [s["rows"] for s in info["segments"]] == [[1, 14], [15, 32]]
    # a different pair of segments is not the same thing as one long one
    one = analyse_waves(make_swath(np.concatenate([first, second])), preset,
                        matlab_compat=options, n_scales=40)
    assert not np.array_equal(one["amplitude_voice"].values,
                              w["amplitude_voice"].values)


def test_short_segments_are_not_analysed_and_flagged():
    rng = np.random.default_rng(4)
    ds = make_swath(rng.normal(0, 1, (13, NC, NL)), segment=[1] * 10 + [2] * 3)
    for preset in SWATH_PRESETS:
        w = analyse_waves(ds, preset, n_scales=20)
        flag = w["wave_flag"].values
        assert (flag[10:] & 32).all() and not (flag[:10] & 32).any()
        assert np.isnan(w["amplitude_voice"].values[10:]).all()
        assert np.isfinite(w["amplitude_voice"].values[:10]).all()
    # the limit is an option
    w = analyse_waves(ds, "swath_2d", n_scales=20, min_segment_rows=3)
    assert not (w["wave_flag"].values & 32).any()
    with pytest.raises(ValueError, match="min_segment_rows"):
        analyse_waves(ds, "swath_2d", min_segment_rows=1)


def test_noise_only_swaths():
    rng = np.random.default_rng(1)
    ds = make_swath(rng.normal(0, 1, (NA, NC, NL)))
    for preset in SWATH_PRESETS:
        w = analyse_waves(ds, preset, n_scales=100)
        assert w["wave_flag"].values.max() == 0, preset
        assert np.isfinite(w["amplitude_voice"].values).all()
        assert (w["amplitude_voice"].values > 0).all()
        assert np.abs(w["wavenumber_along_track"].values).max() <= 0.5 / DXA + 1e-9
        assert np.abs(w["wavenumber_cross_track"].values).max() <= 0.5 / DXC + 1e-9
    w = analyse_waves(ds, "swath_2dp1", n_scales=100)
    assert np.abs(w["wavenumber_level"].values).max() <= 0.5 / (2 * DZS) + 1e-9
    # random phases: both signs of the vertical wavenumber occur
    k = w["wavenumber_level"].values
    assert 0.3 < (k > 0).mean() < 0.7
    assert np.abs(analyse_waves(ds, "swath_3d", n_scales=100)[
        "wavenumber_level"].values).max() <= 0.5 / DZS + 1e-9


def test_irregular_descending_and_missing_spacing_raise():
    ds = make_swath(plane(1))
    alt = ALT.copy()
    alt[6:] += 0.4 * np.sin(np.arange(NL - 6))
    bad = ds.assign(altitude=("level", alt))
    for preset in ("swath_3d", "swath_2dp1"):
        with pytest.raises(ValueError, match="evenly spaced"):
            analyse_waves(bad, preset)
    analyse_waves(bad, "swath_2d", n_scales=20)  # the levels are not used
    cross = ds["distance_cross"].values.copy()
    cross[5:] += 3.0
    along = ds["distance_along"].values.copy()
    along[8:] += 4.0
    for fault in (ds.assign(distance_cross=("cross_track", cross)),
                  ds.assign(distance_along=("along_track", along))):
        for preset in SWATH_PRESETS:
            with pytest.raises(ValueError, match="evenly spaced"):
                analyse_waves(fault, preset)
    # a restart at a change of segment is not irregular
    analyse_waves(make_swath(plane(1), segment=[1] * 10 + [2] * 14), "swath_2d",
                  n_scales=20)
    with pytest.raises(ValueError, match="descending"):
        analyse_waves(ds.assign(altitude=("level", ALT[::-1])), "swath_3d")
    with pytest.raises(ValueError, match="cannot find"):
        analyse_waves(ds.drop_vars("distance_cross"), "swath_2d")
    with pytest.raises(ValueError, match="detrend"):
        analyse_waves(ds.drop_vars("temperature_perturbation"), "swath_3d")
    with pytest.raises(ValueError, match="at least"):
        analyse_waves(make_swath(plane(1)[:, :, :2], altitude=ALT[:2]), "swath_2dp1")


def test_missing_and_filled_values_are_flagged_not_removed():
    pert = plane(1)
    pert[5, 4, 3] = np.nan
    filled = np.zeros(pert.shape, bool)
    filled[6, 6, 6] = True
    pert[6, 6, 6] = 0.0
    ds = make_swath(pert, filled=filled)
    for preset in SWATH_PRESETS:
        w = analyse_waves(ds, preset, n_scales=40)
        flag = w["wave_flag"].values
        assert flag[5, 4, 3] & 8 and flag[6, 6, 6] & 8
        assert ((flag & 8) > 0).sum() == 2
        assert np.isfinite(w["amplitude_voice"].values[5, 4, 3])  # kept
        assert np.isfinite(w["amplitude_voice"].values[6, 6, 6])
        assert not (flag & ~np.uint16(8)).any()
    # a segment with nothing in it: amplitude 0, no peak, wavenumbers NaN
    quiet = make_swath(np.zeros((NA, NC, NL)))
    for preset in SWATH_PRESETS:
        w = analyse_waves(quiet, preset, n_scales=20)
        assert ((w["wave_flag"].values & 16) > 0).all()
        assert (w["amplitude_voice"].values == 0).all()
        assert np.isnan(w["wavenumber_along_track"].values).all()


@pytest.mark.parametrize("preset", ["swath_3d", "swath_2dp1"])
def test_height_scaling_options(preset):
    """Amplitude growing as exp(z / 2H): scaling by the same exponential makes
    the wave a plane wave, and the amplitudes are scaled back to the true ones."""
    scale_height = 7.0
    true = 2.0 * np.exp((ALT - 20) / (2 * scale_height))  # amplitude at each level
    ds = make_swath(plane(1, growth_km=scale_height))
    off = analyse_waves(ds, preset, n_scales=50)
    assert off["amplitude_voice"].attrs["amplitude_scaled_back"] == "no"
    assert off.attrs["amplitude_scaled_back"] == "no"
    on = analyse_waves(ds, preset, n_scales=50, height_scaling=scale_height,
                       height_reference_km=20.0)
    assert on["amplitude_voice"].attrs["amplitude_scaled_back"] == "yes"
    assert on.attrs["amplitude_scaled_back"] == "yes"
    got = on["amplitude_voice"].values[INTERIOR[0], INTERIOR[1], :].mean(axis=(0, 1))
    assert np.allclose(got, true, rtol=2e-3)  # the true amplitude at every level
    if preset == "swath_3d":  # (a level's own 2-D voice does not depend on the others)
        err_off = np.abs(off["amplitude_voice"].values.mean(axis=(0, 1)) / true - 1)
        assert err_off[2:10].max() > 0.05  # not so without the scaling
    if preset == "swath_2dp1":
        for name in ("amplitude_voice_a", "amplitude_voice_b", "amplitude_covarying"):
            got = on[name].values[INTERIOR[0], INTERIOR[1], 3:9].mean(axis=(0, 1))
            lower, upper = true[2:8], true[4:10]
            want = {"amplitude_voice_a": lower, "amplitude_voice_b": upper,
                    "amplitude_covarying": true[3:9]}[name]
            assert np.allclose(got, want, rtol=2e-3), name
    # wavenumbers do not depend on the scaling
    assert np.allclose(inside(on, "wavenumber_level"), inside(off, "wavenumber_level"))
    # an array of weights = the same factors; "piecewise" = its scale height
    weights = np.exp(-(ALT - 20.0) / (2 * scale_height))
    arr = analyse_waves(ds, preset, n_scales=50, height_scaling=weights)
    assert np.array_equal(arr["amplitude_voice"].values, on["amplitude_voice"].values)
    info = json.loads(arr.attrs["analysis"])
    assert info["height_scaling"]["mode"] == "weights" and info["amplitude_scaled_back"]
    h42 = 15 / np.log(8.6802 / 1.1091)  # H at 42 km, gwanalyse_airs_3d.m scale_height
    m = analyse_waves(ds, preset, n_scales=50, height_scaling="piecewise")
    g = analyse_waves(ds, preset, n_scales=50, height_scaling=h42)
    assert np.allclose(m["amplitude_voice"].values, g["amplitude_voice"].values,
                       rtol=1e-6)
    assert json.loads(m.attrs["analysis"])["height_scaling"]["scale_height_km"] == \
        pytest.approx(h42, rel=1e-12)


def test_height_scaling_errors_and_legacy_defaults():
    ds = make_swath(plane(1))
    with pytest.raises(ValueError, match="swath_3d and swath_2dp1"):
        analyse_waves(ds, "swath_2d", height_scaling=7.0)
    with pytest.raises(ValueError, match="one per level"):
        analyse_waves(ds, "swath_3d", height_scaling=np.ones(NL - 1))
    with pytest.raises(ValueError, match="positive"):
        analyse_waves(ds, "swath_3d", height_scaling=-3.0)
    for old in ("other", "matlab"):  # ("matlab": the name before 'piecewise')
        with pytest.raises(ValueError, match="height_scaling"):
            analyse_waves(ds, "swath_3d", height_scaling=old)
    with pytest.raises(TypeError, match="matlab_compat"):
        analyse_waves(ds, "swath_3d", options="legacy")
    # gwanalyse_airs_3d.m scales on the 3-D route only
    kinds = {p: json.loads(analyse_waves(ds, p, matlab_compat=True, n_scales=20)
                           .attrs["analysis"])["height_scaling"]["mode"]
             for p in SWATH_PRESETS}
    assert kinds == {"swath_3d": "scale_height", "swath_2dp1": "off", "swath_2d": "off"}
    clean = json.loads(analyse_waves(ds, "swath_3d", n_scales=20).attrs["analysis"])
    assert clean["height_scaling"]["mode"] == "off"
    assert not clean["amplitude_scaled_back"]


def test_legacy_set_copies_the_top_level_clean_does_not():
    rng = np.random.default_rng(5)
    ds = make_swath(rng.normal(0, 1, (NA, NC, NL)))
    m = analyse_waves(ds, "swath_2dp1", matlab_compat=True, n_scales=60)
    c = analyse_waves(ds, "swath_2dp1", n_scales=60)
    for name in ("amplitude_voice", "wavenumber_level", "wavenumber_cross_track",
                 "amplitude_covarying"):
        assert np.array_equal(m[name].values[:, :, -1], m[name].values[:, :, -2])
        assert not np.array_equal(c[name].values[:, :, -1], c[name].values[:, :, -2])
    assert not np.array_equal(m["phase_difference"].values[:, :, -1],
                              m["phase_difference"].values[:, :, -2])  # MATLAB's Ph


def test_wavelength_limits_c_and_scales_options():
    ds = make_swath(plane(1))
    base = analyse_waves(ds, "swath_3d", n_scales=50)
    kept = analyse_waves(ds, "swath_3d", n_scales=50, min_wavelength_km=10,
                         max_wavelength_km=[1000, 1000, 100])  # vertical 18 km: kept
    assert np.array_equal(base["wavenumber_level"].values,
                          kept["wavenumber_level"].values)
    gone = analyse_waves(ds, "swath_3d", n_scales=50,
                         max_wavelength_km=[1e4, 1e4, 10])
    # the 18 km wave's scale is excluded: only vertical wavelengths up to 10 km are
    # used (the wave is still seen, through the wide window of another scale)
    assert gone["wavenumber_level"].values.min() >= 0.1 - 1e-9
    wide = analyse_waves(ds, "swath_3d", n_scales=50, c=[0.25, 0.25, 0.5])
    assert json.loads(wide.attrs["analysis"])["options"]["c"] == [0.25, 0.25, 0.5]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        analyse_waves(ds, "swath_3d", n_scales=10_000)  # too many: no warning
    with pytest.raises(ValueError, match="one number or three"):
        analyse_waves(ds, "swath_3d", c=[1, 2])


def test_swath_options_attributes_and_errors():
    ds = make_swath(plane(1))
    w = analyse_waves(ds, "swath_2dp1", matlab_compat=True, n_scales=30, c=0.5)
    info = json.loads(w.attrs["analysis"])
    assert info["preset"] == "swath_2dp1" and info["matlab_compat"]
    assert info["options"]["boost"] and info["options"]["copy_top_level"]
    assert info["options"]["c"] == 0.5 and info["waves_per_point"] == 1
    assert info["spacing_km"] == pytest.approx([DXA, DXC, DZS])
    assert info["spacing_order"] == list(P3)
    assert info["segments"] == [{"rows": [1, NA], "analysed": True,
                                 "scales": info["segments"][0]["scales"],
                                 "along_track_spacing_km": DXA}]
    assert info["ndst_version"] and info["atmosgw_curate_version"]
    assert w.attrs["status"] == "established; interfaces may change"
    assert json.loads(w.attrs["detrending"]) == {"variable": "temperature"}
    clean = json.loads(analyse_waves(ds, "swath_2dp1", n_scales=30).attrs["analysis"])
    assert not clean["matlab_compat"] and clean["options"]["boost"]
    assert clean["boost"] and info["boost"]
    assert clean["options"]["vertical_sign"] == "phase"
    assert w["wave_flag"].attrs["flag_masks"].tolist() == [1, 2, 4, 8, 16, 32]
    with pytest.raises(ValueError, match="unknown option"):
        analyse_waves(ds, "swath_3d", pad=3)  # a limb option
    with pytest.raises(ValueError, match="unknown option"):
        analyse_waves(make_swath(plane(1)), "limb_1d", n_scales=3)
    with pytest.raises(ValueError, match="vertical_sign"):
        analyse_waves(ds, "swath_2dp1", vertical_sign="up")
    with pytest.raises(TypeError, match="matlab_compat"):
        analyse_waves(ds, "swath_3d", options="other")
    with pytest.raises(ValueError, match="swath"):
        analyse_waves(make(waves([0.3])), "swath_3d")


def signed_plane(sk, sl, sm, amplitude=2.0, phase=0.3):
    """amplitude cos(2 pi (sk ka a + sl kc c + sm kz z) + phase) on the grid."""
    a, c, z = np.meshgrid(DXA * np.arange(NA), DXC * np.arange(NC),
                          DZS * np.arange(NL), indexing="ij")
    return amplitude * np.cos(2 * np.pi * (sk * KA * a + sl * KC * c
                                           + sm * KZ * z) + phase)


def is_triple_or_negative(w, sk, sl, sm):
    """True if every interior (along, cross, level) wavenumber is the input
    triple, or every one is its exact negative (to float32 rounding)."""
    got = [inside(w, n) for n in ("wavenumber_along_track",
                                  "wavenumber_cross_track", "wavenumber_level")]
    want = (sk * KA, sl * KC, sm * KZ)
    same = all(np.allclose(g, v, rtol=RTOL_EXACT, atol=0) for g, v in zip(got, want))
    flipped = all(np.allclose(g, -v, rtol=RTOL_EXACT, atol=0)
                  for g, v in zip(got, want))
    return same or flipped


@pytest.mark.parametrize("sm", [1, -1])
@pytest.mark.parametrize("sl", [1, -1])
@pytest.mark.parametrize("sk", [1, -1])
def test_swath_signs_of_all_eight_plane_waves(sk, sl, sm):
    ds = make_swath(signed_plane(sk, sl, sm))
    w3 = analyse_waves(ds, "swath_3d", n_scales=50)
    assert is_triple_or_negative(w3, sk, sl, sm)
    assert (inside(w3, "wavenumber_level") > 0).all()
    wp = analyse_waves(ds, "swath_2dp1", n_scales=50)  # clean: measured signs
    assert is_triple_or_negative(wp, sk, sl, sm)
    assert (inside(wp, "wavenumber_along_track") > 0).all()
    wm = analyse_waves(ds, "swath_2dp1", matlab_compat=True, n_scales=50)
    assert is_triple_or_negative(wm, sk, sl, sm)
    assert (inside(wm, "wavenumber_level") > 0).all()
    if sm == 1:  # the 2-D voice has no vertical sign: test each (sk, sl) once
        w2 = analyse_waves(ds, "swath_2d", n_scales=50)
        pair = [inside(w2, "wavenumber_along_track"),
                inside(w2, "wavenumber_cross_track")]
        want = (sk * KA, sl * KC)
        assert (all(np.allclose(g, v, rtol=RTOL_EXACT, atol=0)
                    for g, v in zip(pair, want))
                or all(np.allclose(g, -v, rtol=RTOL_EXACT, atol=0)
                       for g, v in zip(pair, want)))
        assert (pair[0] > 0).all()


def test_top_level_copy_with_height_scaling_keeps_the_scaling_of_its_source():
    """copy_top_level with a scale height: the top level's amplitudes are those
    of the level below, scaled back with that level's weights (wave growing as
    exp(z / 2H))."""
    scale_height = 7.0
    ds = make_swath(plane(1, growth_km=scale_height))
    w = analyse_waves(ds, "swath_2dp1", n_scales=50, copy_top_level=True,
                      height_scaling=scale_height, height_reference_km=20.0)
    for name in ("amplitude_voice", "amplitude_voice_a", "amplitude_voice_b",
                 "amplitude_covarying"):
        top, below = (w[name].values[INTERIOR[0], INTERIOR[1], k].astype(float)
                      for k in (-1, -2))
        assert np.isfinite(top).all() and np.array_equal(top, below), name
    true = 2.0 * np.exp((ALT[-2] - 20) / (2 * scale_height))
    assert np.allclose(w["amplitude_voice"].values[INTERIOR[0], INTERIOR[1], -1],
                       true, rtol=2e-3)


def test_amplitude_kind_is_boosted_for_amplitude_boosted_only():
    ds = make_swath(plane(1))
    for options in (False, True):
        w = analyse_waves(ds, "swath_2dp1", matlab_compat=options, n_scales=30)
        assert w["amplitude_boosted"].attrs["amplitude_kind"] == "boosted"
        for name in ("amplitude_voice", "amplitude_voice_a", "amplitude_voice_b",
                     "amplitude_covarying"):
            assert w[name].attrs["amplitude_kind"] == "voice", (options, name)
            assert w[name].attrs["comment"]


@pytest.mark.parametrize("preset", SWATH_PRESETS)
def test_every_nan_amplitude_is_flagged_with_boosting_and_a_zero_level(preset):
    pert = plane(1)
    pert[:, :, 5] = 0.0
    w = analyse_waves(make_swath(pert), preset, boost=True, n_scales=50)
    flag = w["wave_flag"].values
    names = [n for n in w.data_vars if n.startswith("amplitude")]
    assert names
    for name in names:
        nan = np.isnan(w[name].values)
        assert ((flag[nan] & (16 | 32)) > 0).all(), (preset, name)
    if preset == "swath_2dp1":  # the zero level itself: boosted amplitude NaN, flag 16
        assert np.isnan(w["amplitude_boosted"].values[:, :, 5]).any()
        assert (w["amplitude_voice"].values[:, :, 5] == 0).all()
        assert ((flag[:, :, 5] & 16) > 0).all()


def test_zero_phase_difference_becomes_nan_only_with_zero_phase_nan(monkeypatch):
    """nph_2dst_plus1.m line 341: a phase difference of exactly 0 becomes NaN,
    and so does the vertical wavenumber (legacy set); the clean default keeps 0.
    The transform of identical levels is not exactly in phase through ndst
    (rounding of the complex products leaves about 1e-8 rad), so the transform is
    replaced here by its modulus (real spectra): the phase difference is then
    exactly 0 at every peak. The rule itself is also tested on its helper."""
    def real_ndst(*args, **kwargs):
        st = real_ndst.original(*args, **kwargs)
        if "ST" in st:
            st["ST"] = np.abs(st["ST"]).astype(np.complex64)
        return st

    real_ndst.original = _waves_swath.ndst
    monkeypatch.setattr(_waves_swath, "ndst", real_ndst)
    ds = make_swath(signed_plane(1, 1, 1))
    keep = analyse_waves(ds, "swath_2dp1", n_scales=50)
    assert (inside(keep, "phase_difference") == 0).all()
    assert (inside(keep, "wavenumber_level") == 0).all()
    assert (keep["wave_flag"].values & 16).max() == 0
    nan = analyse_waves(ds, "swath_2dp1", n_scales=50, zero_phase_nan=True)
    assert np.isnan(inside(nan, "phase_difference")).all()
    assert np.isnan(inside(nan, "wavenumber_level")).all()
    assert np.isfinite(inside(nan, "wavenumber_along_track")).all()  # kept, as MATLAB
    assert (nan["wave_flag"].values[:, :, :] & 16).all()  # every NaN point is flagged
    assert json.loads(nan.attrs["analysis"])["options"]["zero_phase_nan"] is True
    m = analyse_waves(ds, "swath_2dp1", matlab_compat=True, n_scales=50)
    assert json.loads(m.attrs["analysis"])["options"]["zero_phase_nan"] is True
    assert np.isnan(inside(m, "wavenumber_level")).all()
    # the helper alone: exact zeros only
    ph, k = _waves_swath._zero_phase_to_nan(np.array([0.0, 1e-12, -0.5]),
                                            np.array([0.0, 2.0, 3.0]))
    assert np.isnan(ph[0]) and np.isnan(k[0])
    assert ph[1] == 1e-12 and k[1] == 2.0 and ph[2] == -0.5 and k[2] == 3.0


# ------------------------------------------------- the two amplitudes
#
# amplitude_voice is always the unboosted amplitude of the chosen voice;
# amplitude_boosted (with boost, on by default) is ndst's Hilbert-boosted amplitude
# of the same voice. Measured 2026-12-01, then rounded:
# - plane wave filling the domain (amplitude 2): limb voice 0.994-1.000, boosted
#   0.994-1.021 of the true amplitude (limb_pairs has no boosted amplitude); swaths
#   in the clean set voice 1.00005 (2D+1, 2-D; 1.0000004 in 3-D), boosted 1 +- 2e-7.
# - compact packet (Gaussian envelope, FWHM 1.5 cycles): the voice reads 0.55
#   (limb_1d), 0.53 (swath_3d), 0.66 (2D+1, 2-D) of the true peak amplitude, the
#   boosted 0.72, 0.69, 0.78: PACKET_VOICE_MAX, PACKET_GAIN_MIN.
# - noise: boosted / voice has median 1.4 (limb_1d), 2.4 (3-D), 1.5
#   (2D+1, 2-D), above 1 at 86-98 % of the points (NOISE_*).
# - the same wave with and without a second strong wave elsewhere in the array: the
#   voice amplitude changes by at most 1.2e-3 (limb_1d) and 2.1e-3 (swath_3d), the
#   boosted by up to 0.12 (limb_1d) and 0.045 (swath_3d, median): SURROUND_*. (swath_2d
#   and swath_2dp1: the second wave changes the Fourier scales chosen, and with them
#   the voice itself; not used.)
# - boost off vs on: wavenumbers, flags and amplitude_voice bit for bit in the
#   clean set; in the legacy set the phase is that of the boosted voice, within
#   PHASE_BOOST_ATOL (observed 4.8e-7 rad, float32 rounding).

PACKET_VOICE_MAX = 0.7
PACKET_GAIN_MIN = 0.08
NOISE_RATIO_MEDIAN = 1.2
NOISE_ABOVE_ONE = 0.7
SURROUND_VOICE_RTOL = 3e-3
SURROUND_LIMB_BOOSTED = 0.05
SURROUND_SWATH_BOOSTED = 0.03
PHASE_BOOST_ATOL = 2e-6
LIMB =("limb_1d", "limb_pairs")
ALL_PRESETS = LIMB + SWATH_PRESETS
VARIABLES = {
    "limb_1d": {"amplitude_voice", "wavenumber_level", "phase", "wave_flag"},
    "limb_pairs": {"amplitude_voice", "amplitude_voice_b", "amplitude_covarying",
                   "wavenumber_level", "phase_difference", "wavenumber_link"},
    "swath_3d": {"amplitude_voice", "wavenumber_along_track",
                 "wavenumber_cross_track", "wavenumber_level", "phase", "wave_flag"},
    "swath_2dp1": {"amplitude_voice", "amplitude_voice_a", "amplitude_voice_b",
                   "amplitude_covarying", "wavenumber_along_track",
                   "wavenumber_cross_track", "wavenumber_level", "phase_difference",
                   "wave_flag"},
    "swath_2d": {"amplitude_voice", "wavenumber_along_track",
                 "wavenumber_cross_track", "phase", "wave_flag"},
}
BOOST_PRESETS = ("limb_1d",) + SWATH_PRESETS  # limb_pairs has no boosted amplitude


def run(preset, pert, **kwargs):
    """analyse_waves on a synthetic limb array [profile x level] or swath array."""
    if preset in SWATH_PRESETS:
        kwargs.setdefault("n_scales", 100)
        return analyse_waves(make_swath(pert), preset, **kwargs)
    return analyse_waves(make(pert), preset, **kwargs)


def test_plane_wave_both_amplitudes_in_every_preset():
    """A plane wave filling the domain: both amplitudes close to the true one."""
    w = analyse_waves(make(waves([0.3])), "limb_1d")
    voice, boosted = (w[n].values[0, MID] / 2.0 for n in
                      ("amplitude_voice", "amplitude_boosted"))
    assert RETAIN[0] < voice.min() and voice.max() < RETAIN[1]
    assert RETAIN_BOOSTED[0] < boosted.min() and boosted.max() < RETAIN_BOOSTED[1]
    # the two are told apart: the voice never exceeds the true amplitude here, the
    # boosted one does at most levels (observed medians 0.9997 and 1.0078); a swap fails
    assert np.median(voice) < 1.0 < np.median(boosted)
    w = analyse_waves(make(waves([0.3, 1.1, 1.9])), "limb_pairs")
    for name in ("amplitude_voice", "amplitude_voice_b", "amplitude_covarying"):
        a = w[name].values[:, MID] / 2.0
        assert RETAIN[0] < a.min() and a.max() < RETAIN[1], name
    for preset in SWATH_PRESETS:
        w = analyse_waves(make_swath(plane(1)), preset, n_scales=50)
        for name in ("amplitude_voice", "amplitude_boosted"):
            assert np.allclose(inside(w, name), 2.0, atol=2 * AMP_ATOL), (preset, name)


@pytest.mark.parametrize("preset", ["limb_1d", *SWATH_PRESETS])
def test_compact_packet_unboosted_reads_low_boosted_closer(preset):
    """A packet of about 1.5 cycles: the unboosted amplitude is clearly below the true
    peak amplitude (2 K), the boosted one closer to it. This is why both are kept."""
    if preset == "limb_1d":
        envelope = np.exp(-0.5 * ((Z - 40) / 3.74) ** 2)  # FWHM 8.8 km = 1.5 Lz
        w = run(preset, (2 * envelope * np.cos(2 * np.pi * Z / LZ))[None])
        voice, boosted = (w[n].values.max() / 2.0 for n in
                          ("amplitude_voice", "amplitude_boosted"))
    else:
        a, c, z = np.meshgrid(np.arange(NA), np.arange(NC), np.arange(NL),
                              indexing="ij")
        envelope = np.exp(-0.5 * (((a - 12) / 3) ** 2 + ((c - 10) / 3) ** 2
                                  + ((z - 6) / 2) ** 2))
        w = run(preset, plane(1) * envelope, n_scales=300)
        voice, boosted = (w[n].values[12, 10, 6] / 2.0 for n in
                          ("amplitude_voice", "amplitude_boosted"))
    assert 0.3 < voice < PACKET_VOICE_MAX, voice  # (observed 0.53-0.66)
    assert voice + PACKET_GAIN_MIN < boosted < 1.0, (voice, boosted)  # (0.69-0.78)


@pytest.mark.parametrize("preset", [pytest.param("limb_1d", marks=pytest.mark.slow),
                                    *SWATH_PRESETS])
def test_noise_boosted_exceeds_unboosted(preset):
    """Noise only (fixed seed): boosting raises the amplitude of nothing, so a
    detection must use amplitude_voice."""
    rng = np.random.default_rng(1)
    pert = rng.normal(0, 1, (200, N_LEV) if preset in LIMB else (NA, NC, NL))
    w = run(preset, pert)
    voice, boosted = (w[n].values.astype(float) for n in
                      ("amplitude_voice", "amplitude_boosted"))
    ratio = boosted / voice
    assert np.median(ratio) > NOISE_RATIO_MEDIAN, np.median(ratio)
    assert (ratio > 1).mean() > NOISE_ABOVE_ONE
    assert np.median(boosted) > np.median(voice)
    assert np.allclose(w["boost_factor"].values, ratio, rtol=1e-6)


def test_boosted_amplitude_depends_on_the_rest_of_the_array_the_voice_does_not():
    """The same compact wave alone and with a second strong wave elsewhere in the
    array: amplitude_voice at the wave is unchanged (SURROUND_VOICE_RTOL), the
    boosted amplitude is not."""
    wave = np.exp(-0.5 * ((Z - 45) / 3.74) ** 2) * 2 * np.cos(2 * np.pi * Z / LZ)
    other = np.exp(-0.5 * ((Z - 20) / 1.5) ** 2) * 20 * np.cos(2 * np.pi * Z / LZ + 1)
    near = (Z > 43) & (Z < 47)
    quiet, loud = (analyse_waves(make(p[None]), "limb_1d")
                   for p in (wave, wave + other))
    assert np.array_equal(quiet["wavenumber_level"].values[0, near],
                          loud["wavenumber_level"].values[0, near])  # the same voice
    change = lambda n: np.abs(loud[n].values[0, near] / quiet[n].values[0, near] - 1)  # noqa: E731
    assert change("amplitude_voice").max() < SURROUND_VOICE_RTOL  # (observed 1.2e-3)
    assert change("amplitude_boosted").max() > SURROUND_LIMB_BOOSTED  # (0.12)

    a, c, z = np.meshgrid(np.arange(NA), np.arange(NC), np.arange(NL), indexing="ij")

    def blob(a0):
        return np.exp(-0.5 * (((a - a0) / 3) ** 2 + ((c - 10) / 4) ** 2
                              + ((z - 6) / 3) ** 2))

    swath_quiet = plane(1) * blob(6)
    swath_loud = swath_quiet + 3 * signed_plane(1, -1, 1, phase=1.0) * blob(18)
    region = (slice(4, 9), slice(7, 14), slice(4, 8))
    quiet, loud = (analyse_waves(make_swath(p), "swath_3d", n_scales=300)
                   for p in (swath_quiet, swath_loud))
    for name in ("wavenumber_along_track", "wavenumber_cross_track",
                 "wavenumber_level"):
        assert np.array_equal(quiet[name].values[region], loud[name].values[region])
    change = lambda n: np.abs(loud[n].values[region].astype(float)  # noqa: E731
                              / quiet[n].values[region] - 1)
    assert change("amplitude_voice").max() < SURROUND_VOICE_RTOL  # (observed 2.1e-3)
    assert np.median(change("amplitude_boosted")) > SURROUND_SWATH_BOOSTED  # (0.045)


@pytest.mark.parametrize("options", [False, True])
@pytest.mark.parametrize("preset", BOOST_PRESETS)
def test_boost_off_removes_boosted_amplitude_and_changes_nothing_else(preset, options):
    """boost=False: no amplitude_boosted or boost_factor; the voice, its wavenumbers,
    flags and amplitude_voice are those of the boosted run (amplitude_voice and the
    wavenumbers bit for bit; the phase of the legacy set is the boosted voice's, so
    within PHASE_BOOST_ATOL)."""
    rng = np.random.default_rng(7)
    shape = (4, N_LEV) if preset in LIMB else (NA, NC, NL)
    pert = (plane(1) + rng.normal(0, 0.5, shape)) if preset in SWATH_PRESETS else \
        (waves([0.3, 1.1, 1.9, 2.7]) + rng.normal(0, 0.5, shape))
    if preset in LIMB:
        pert[:, 5:7] = 0.0  # a gap, to exercise the flags
    on = run(preset, pert, matlab_compat=options, boost=True)
    off = run(preset, pert, matlab_compat=options, boost=False)
    boosted_names = {"amplitude_boosted", "boost_factor"}
    assert boosted_names <= set(on.data_vars)
    assert not (boosted_names & set(off.data_vars))
    assert VARIABLES[preset] <= set(on.data_vars) & set(off.data_vars)
    assert on.attrs["analysis"] != off.attrs["analysis"]
    assert json.loads(on.attrs["analysis"])["boost"] is True
    assert json.loads(off.attrs["analysis"])["boost"] is False
    for name in VARIABLES[preset]:
        if name.startswith("phase") and options:
            assert np.allclose(on[name].values, off[name].values, rtol=0,
                               atol=PHASE_BOOST_ATOL, equal_nan=True), name
        else:
            assert np.array_equal(on[name].values, off[name].values,
                                  equal_nan=True), name
    assert off["amplitude_voice"].attrs["amplitude_kind"] == "voice"


@pytest.mark.parametrize("preset", BOOST_PRESETS)
def test_every_preset_variables_dtypes_and_flags(preset):
    """Variables present with their dtypes; the flag is uint16 and set where an
    amplitude is NaN or 0."""
    pert = (plane(1) if preset in SWATH_PRESETS else waves([0.3, 1.1, 1.9]))
    pert = np.array(pert)
    pert[..., 5:8] = 0.0  # levels without signal
    w = run(preset, pert)
    expected = VARIABLES[preset] | {"amplitude_boosted", "boost_factor"}
    assert expected <= set(w.data_vars)
    for name in expected:
        want = np.uint16 if name == "wave_flag" else np.float32
        assert w[name].dtype == want, name
    assert w["boost_factor"].attrs["comment"]
    for name in ("amplitude_voice", "amplitude_boosted"):
        assert w[name].attrs["long_name"] and w[name].attrs["comment"]
    flag = w["wave_flag"].values
    for name in [n for n in w.data_vars if n.startswith("amplitude")]:
        values = w[name].values
        bad = np.isnan(values)
        if name in ("amplitude_voice", "amplitude_boosted"):  # and 0, as before
            bad |= values == 0
        assert ((flag[bad] & (16 | 32)) > 0).all(), name


def test_limb_pairs_has_no_boosted_amplitude_whatever_boost_is():
    """Boosting is defined for a profile's own dominant voice only; the voice a
    cospectrum chooses is often not that. limb_pairs returns the same variables, bit
    for bit, with boost on, off, and in either option set; dtypes as before."""
    rng = np.random.default_rng(7)
    pert = waves([0.3, 1.1, 1.9, 2.7]) + rng.normal(0, 0.5, (4, N_LEV))
    pert[:, 5:8] = 0.0
    for options in (False, True):
        runs = [run("limb_pairs", pert, matlab_compat=options, **kw)
                for kw in ({}, {"boost": True}, {"boost": False})]
        names = set(runs[0].data_vars)
        assert not [n for n in names if "boost" in n]
        assert VARIABLES["limb_pairs"] <= names
        for other in runs[1:]:
            assert set(other.data_vars) == names
            for name in names:
                assert np.array_equal(runs[0][name].values, other[name].values,
                                      equal_nan=True), (options, name)
        w = runs[0]
        for name in VARIABLES["limb_pairs"]:
            assert w[name].dtype == np.float32, name
        assert w["wave_flag"].dtype == np.uint16
        flag = w["wave_flag"].values
        for name in ("amplitude_voice", "amplitude_voice_b", "amplitude_covarying"):
            assert ((flag[np.isnan(w[name].values)] & (16 | 32)) > 0).all(), name


@pytest.mark.parametrize("preset", ["swath_2dp1", "swath_2d"])
def test_boost_factor_is_nan_and_flagged_where_the_voice_amplitude_is_zero(preset):
    pert = plane(1)
    pert[:, :, 5] = 0.0  # a level without signal: the voice amplitude is 0 there
    w = run(preset, pert, n_scales=50)
    voice = w["amplitude_voice"].values[:, :, 5]
    assert (voice == 0).all()
    assert np.isnan(w["boost_factor"].values[:, :, 5]).all()
    assert ((w["wave_flag"].values[:, :, 5] & 16) > 0).all()
    ok = w["amplitude_voice"].values > 0
    assert np.isfinite(w["boost_factor"].values[ok]).all()


@pytest.mark.parametrize("shape", [(20, 30, 12), (21, 25)])
def test_batches_and_boosting_are_those_of_one_ndst_run(shape):
    """Scales in 1, 3 or 8 batches, then _boost: bit for bit a single ndst call without
    and with boosting (the boosting lines are repeated from ndst)."""
    x = np.random.default_rng(3).standard_normal(shape)
    spacing, c = [20.0, 18.0, 3.0][:x.ndim], [0.25] * x.ndim
    scales, _ = _waves_swath.guided_fourier_scales(x, 100, spacing)
    plain = _waves_swath.ndst(x, scales, spacing, c, "noboost")
    boosted = _waves_swath.ndst(x, scales, spacing, c)
    for n_batches in (None, 1, 3, 8):
        got = _waves_swath._batched_ndst(x, scales, spacing, c, n_batches)
        got_boosted = _waves_swath._boost(x, got)
        for key in got:  # (HA too: the largest window over all batches)
            assert np.array_equal(got[key], plain[key]), (n_batches, key)
            if key != "HA":
                assert np.array_equal(got_boosted[key], boosted[key]), (n_batches,
                                                                        key)
                assert got_boosted[key].dtype == boosted[key].dtype, key


@pytest.mark.parametrize("preset", ["limb_1d", *SWATH_PRESETS])
def test_amplitude_hilbert_is_ndst_ha_and_the_envelope_of_all_waves(preset):
    """amplitude_hilbert is ndst's HA of the transformed input (limb_1d: the padded
    profile, cut back); for a single plane wave it is its amplitude (2 K); and
    wave_parameters takes it with amplitude="hilbert" (flux scales as A^2)."""
    if preset == "limb_1d":
        pert = waves([0.3, 1.1, 1.9])
        w = run(preset, pert)
        opt = dict(waves_module.CLEAN)
        pad = opt["pad"]
        scales = waves_module._choose_voices(opt, N_LEV)
        st = _waves_limb.ndst(np.pad(pert[1], pad), scales, [DZ], [opt["c"]])
        assert np.allclose(w["amplitude_hilbert"].values[1],
                           st["HA"][0, pad:pad + N_LEV], rtol=1e-6)
    else:
        w = run(preset, plane(1), n_scales=50)
        # (observed 1.986-2.0: the windows weight the wave's bin by about 0.993)
        assert np.allclose(inside(w, "amplitude_hilbert"), 2.0, rtol=0.01, atol=0)
    assert w["amplitude_hilbert"].dtype == np.float32
    assert w["amplitude_hilbert"].attrs["amplitude_kind"] == "hilbert"
    if preset in ("swath_3d", "swath_2dp1"):  # (no energy without a vertical k)
        p = {k: wave_parameters(w, amplitude=k, buoyancy_frequency=0.02,
                                background_temperature=250.0)
             for k in ("voice", "hilbert")}
        name = "amplitude_hilbert"
        ratio = (w[name] / w["amplitude_voice"]) ** 2
        assert np.allclose(p["hilbert"]["potential_energy"],
                           p["voice"]["potential_energy"] * ratio, rtol=1e-4,
                           equal_nan=True)
    with pytest.raises(ValueError, match="amplitude_hilbert"):
        wave_parameters(run("limb_pairs", waves([0.3, 1.1, 1.9])), amplitude="hilbert",
                        buoyancy_frequency=0.02, background_temperature=250.0)


def test_n_batches_option():
    ds = make_swath(plane(1) + np.random.default_rng(4).normal(0, 1, (NA, NC, NL)))
    for preset in ("swath_3d", "swath_2d"):
        runs = [analyse_waves(ds, preset, n_scales=60, n_batches=n) for n in (1, 4)]
        for name in runs[0].data_vars:
            assert np.array_equal(runs[0][name], runs[1][name]), (preset, name)
    with pytest.raises(ValueError, match="n_batches"):
        analyse_waves(ds, "swath_3d", n_batches=0)


def test_long_segment_warns():
    """Over 10,000 km in one pass (per 1000 scales), not for the same rows in pieces."""
    rows = 600  # 10,800 km
    pert = np.random.default_rng(5).standard_normal((rows, 4, 3))
    with pytest.warns(UserWarning, match="600 rows .* looping over granules"):
        analyse_waves(make_swath(pert, ALT[:3]), "swath_3d", n_scales=5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pieces = np.repeat([1, 2], rows // 2)
        analyse_waves(make_swath(pert, ALT[:3], segment=pieces), "swath_3d", n_scales=5)


def _verbose_limb_1d():
    return make(waves(np.linspace(0, 3, 12))), "limb_1d", {}


def _verbose_limb_pairs():
    return make(waves(np.linspace(0, 3, 12))), "limb_pairs", {}


def _verbose_swath(preset):
    rng = np.random.default_rng(6)
    ds = make_swath(rng.normal(0, 1, (14, NC, NL)), segment=[1] * 7 + [2] * 7)
    return ds, preset, {"n_scales": 40}


@pytest.mark.parametrize("case", [
    _verbose_limb_1d, _verbose_limb_pairs,
    lambda: _verbose_swath("swath_3d"), lambda: _verbose_swath("swath_2dp1"),
    lambda: _verbose_swath("swath_2d")])
def test_verbose_prints_and_changes_nothing(case, capsys):
    ds, preset, options = case()
    quiet = analyse_waves(ds, preset, **options)
    assert capsys.readouterr().out == ""  # (silent by default)
    loud = analyse_waves(ds, preset, verbose=True, **options)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) >= 3
    assert lines[0].startswith(f"--> Analysing waves: {preset}")
    assert lines[-1].startswith("--> Wave analysis done in ")
    assert any(" of " in line for line in lines[1:-1])  # (loop progress)
    if preset in ("swath_2d", "swath_2dp1"):  # (few segments: the levels too)
        assert any("> levels" in line for line in lines)
    else:
        assert not any("> levels" in line for line in lines)
    xr.testing.assert_identical(loud, quiet)  # (values, flags and attributes)
    assert "verbose" not in json.loads(loud.attrs["analysis"])["options"]


def test_swath_2dp1_link_weight_min():
    """0.2 by default (recorded); a higher value averages fewer levels."""
    ds = make_swath(plane(1) + 0.3 * np.random.default_rng(1).standard_normal(
        (NA, NC, NL)))
    w = analyse_waves(ds, "swath_2dp1", n_scales=40)
    same = analyse_waves(ds, "swath_2dp1", n_scales=40, link_weight_min=0.2)
    np.testing.assert_array_equal(w["amplitude_covarying"], same["amplitude_covarying"])
    assert json.loads(w.attrs["analysis"])["options"]["link_weight_min"] == 0.2
    narrow = analyse_waves(ds, "swath_2dp1", n_scales=40, link_weight_min=0.99)
    assert not np.allclose(narrow["amplitude_covarying"], w["amplitude_covarying"])
    with pytest.raises(ValueError, match="link_weight_min"):
        analyse_waves(ds, "swath_2dp1", link_weight_min=1.0)


def test_swath_2dp1_amplitude_is_that_of_the_chosen_wavevector():
    """A stronger wave with random phase from level to level (3 K) and a weaker
    plane wave (2 K): the averaged cospectrum chooses the plane wave, and the clean
    amplitude is its own (2); MATLAB's strongest voice of the level is the other
    wave's (about 3)."""
    rng = np.random.default_rng(1)
    a, c, _ = np.meshgrid(DXA * np.arange(NA), DXC * np.arange(NC),
                          DZS * np.arange(NL), indexing="ij")
    jumble = 3 * np.cos(2 * np.pi * (2 * KA * a - 2 * KC * c)
                        + rng.uniform(0, 2 * np.pi, NL))
    ds = make_swath(plane(1) + jumble)
    new = analyse_waves(ds, "swath_2dp1", n_scales=50)
    old = analyse_waves(ds, "swath_2dp1", n_scales=50, amplitude_at_peak=False)
    for w in (new, old):
        assert np.allclose(inside(w, "wavenumber_along_track"), KA, rtol=RTOL_EXACT)
        assert np.allclose(inside(w, "wavenumber_level"), KZ, rtol=1e-5)
    assert np.allclose(inside(new, "amplitude_voice"), 2.0, atol=0.01)
    assert np.median(inside(old, "amplitude_voice")) > 2.9
    # boosted: ndst's Hilbert boost applied to the chosen voice, rebuilt here from
    # the outputs: sqrt(abs(voice) k abs(h)), h the level's Hilbert transform and
    # k = mean abs(h) / mean strongest-voice amplitude (the old amplitude_voice)
    x = ds["temperature_perturbation"].values.transpose(1, 0, 2)  # (cross, along)
    want = np.empty((NA, NC, NL))
    for z in range(NL):
        lev = x[:, :, z] - x[:, :, z].mean()
        h = np.abs(np.fft.ifftn(np.fft.fftn(lev) * nph_hilbertmask(lev.shape))).T
        k = h.mean() / old["amplitude_voice"].values[:, :, z].astype(float).mean()
        want[:, :, z] = np.sqrt(new["amplitude_voice"].values[:, :, z] * k * h)
    assert np.allclose(new["amplitude_boosted"].values, want, rtol=1e-4)
    assert (np.median(inside(new, "amplitude_boosted"))
            < np.median(inside(old, "amplitude_boosted")))
    assert json.loads(new.attrs["analysis"])["options"]["amplitude_at_peak"]
    assert "chosen" in new["amplitude_boosted"].attrs["long_name"]
    assert "strongest" in old["amplitude_voice"].attrs["long_name"]
    assert "chosen" in new["amplitude_boosted"].attrs["long_name"]


@pytest.mark.parametrize("tilt", [1, -1])
@pytest.mark.parametrize("ka, kc", [(KA, 0.0), (-KA, 0.0), (0.0, KC), (0.0, -KC)])
def test_axis_aligned_wave_is_one_plane_wave_in_2dp1_and_3d(ka, kc, tilt):
    """A wave along either horizontal axis, either way, with either vertical
    tilt: swath_2dp1 and swath_3d both report the plane wave (all three signs,
    or all reversed) and the same momentum-flux direction. swath_2dp1 gave the
    cross-track sign of the 3-D scale with the phase of the opposite 2-D voice
    when the along-track wavenumber was 0 (reversed flux; 2026-12-11)."""
    a, c, z = np.meshgrid(DXA * np.arange(NA), DXC * np.arange(NC),
                          DZS * np.arange(NL), indexing="ij")
    ds = make_swath(2.0 * np.cos(2 * np.pi * (ka * a + kc * c + tilt * KZ * z) + 0.3))
    want = np.array([ka, kc, tilt * KZ])
    flux = {}
    for preset in ("swath_2dp1", "swath_3d"):
        w = analyse_waves(ds, preset, n_scales=50, boost=False)
        got = np.array([np.median(inside(w, n)) for n in (
            "wavenumber_along_track", "wavenumber_cross_track", "wavenumber_level")])
        assert (np.allclose(got, want, rtol=1e-5, atol=1e-12)
                or np.allclose(got, -want, rtol=1e-5, atol=1e-12)), (preset, got)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = wave_parameters(w, background_temperature=240.0, pressure=10.0,
                                buoyancy_frequency=0.02)
        flux[preset] = np.array([np.median(inside(p, n)) for n in (
            "momentum_flux_zonal", "momentum_flux_meridional")])
    lead = np.argmax(np.abs(flux["swath_3d"]))  # the wave's own direction
    assert abs(flux["swath_3d"][lead]) > 0
    assert np.sign(flux["swath_2dp1"][lead]) == np.sign(flux["swath_3d"][lead])


@pytest.mark.parametrize("preset", SWATH_PRESETS)
@pytest.mark.parametrize("ka, kc", [(KA, 0.0), (0.0, KC)])
def test_axis_aligned_swath_wave(preset, ka, kc):
    """A wave with zero cross- or along-track wavenumber: found by default (ndst
    'zeroscales'); matlab_compat drops zero scales, as MATLAB, and puts it on a
    neighbouring bin."""
    a, c, z = np.meshgrid(DXA * np.arange(NA), DXC * np.arange(NC),
                          DZS * np.arange(NL), indexing="ij")
    ds = make_swath(2.0 * np.cos(2 * np.pi * (ka * a + kc * c + KZ * z) + 0.3))
    w = analyse_waves(ds, preset, n_scales=50, boost=False)
    for name, want in (("wavenumber_along_track", ka),
                       ("wavenumber_cross_track", kc)):
        assert np.allclose(inside(w, name), want, rtol=RTOL_EXACT, atol=1e-12), name
    amp = "amplitude_voice_a" if preset == "swath_2dp1" else "amplitude_voice"
    if amp not in w:
        amp = "amplitude_voice"
    assert np.allclose(np.median(inside(w, amp)), 2.0, rtol=0.02)
    assert json.loads(w.attrs["analysis"])["options"][
        "zero_horizontal_wavenumbers"] is True
    old = analyse_waves(ds, preset, n_scales=50, matlab_compat=True)
    assert np.all(inside(old, "wavenumber_along_track") != 0)
    assert np.all(inside(old, "wavenumber_cross_track") != 0)
    assert json.loads(old.attrs["analysis"])["options"][
        "zero_horizontal_wavenumbers"] is False


def _granule(dxa, n=24):
    a, c, z = np.meshgrid(dxa * np.arange(n), DXC * np.arange(NC),
                          DZS * np.arange(NL), indexing="ij")
    return 2 * np.cos(2 * np.pi * (a / 144.0 + KC * c + KZ * z))


@pytest.mark.parametrize("preset", ["swath_3d", "swath_2dp1"])
def test_each_segment_uses_its_own_along_track_spacing(preset):
    """Granules 18 and 19 km apart along track carrying one 144 km wave: each
    gives its own FFT bin, not that of the mean step 18.5 km (2.7 % off,
    2026-12-11)."""
    n = 24
    ds = make_swath(np.concatenate([_granule(18.0), _granule(19.0)]),
                    segment=np.repeat([1, 2], n))
    ds["distance_along"].values[:] = np.r_[18.0 * np.arange(n), 19.0 * np.arange(n)]
    k = analyse_waves(ds, preset, n_scales=50, boost=False)[
        "wavenumber_along_track"].values
    for rows, dxa in ((slice(4, 20), 18.0), (slice(28, 44), 19.0)):
        want = round(n * dxa / 144.0) / (n * dxa)
        assert np.allclose(np.nanmedian(np.abs(k[rows, 3:17, 2:10])), want, rtol=1e-5)


def test_a_granule_does_not_depend_on_the_others_alongside():
    """A granule analysed alone and with another granule (other spacing, other
    wave) alongside: identical results."""
    n = 24
    alone = make_swath(_granule(18.0))
    alone["distance_along"].values[:] = 18.0 * np.arange(n)
    other = 3 * np.cos(2 * np.pi * np.meshgrid(
        19.0 * np.arange(n), DXC * np.arange(NC), DZS * np.arange(NL),
        indexing="ij")[1] * 3 / (NC * DXC))
    both = make_swath(np.concatenate([_granule(18.0), other]),
                      segment=np.repeat([1, 2], n))
    both["distance_along"].values[:] = np.r_[18.0 * np.arange(n), 19.0 * np.arange(n)]
    for preset in SWATH_PRESETS:
        one = analyse_waves(alone, preset, n_scales=50, boost=False)
        two = analyse_waves(both, preset, n_scales=50, boost=False).isel(
            along_track=slice(0, n))
        for name in one.data_vars:
            if one[name].dims[:1] == ("along_track",):
                np.testing.assert_array_equal(one[name].values, two[name].values,
                                              err_msg=f"{preset} {name}")


def test_limb_1d_drop_first_scale_applies_with_one_wave():
    # drop_first_scale never reports scale 1, also with n_waves=1 (2026-12-11:
    # honoured only for n_waves > 1 and limb_pairs): the same wave as wave 1 of
    # n_waves = 2 here
    l1 = (N_LEV + 40) * DZ
    k12 = 12 / l1
    x = 3.0 * np.cos(2 * np.pi * Z / l1 + 0.4) + np.cos(2 * np.pi * Z * k12 + 0.1)
    one = analyse_waves(make(x[None]), "limb_1d", drop_first_scale=True)
    assert np.allclose(np.median(one["wavenumber_level"].values[0, MID]), k12,
                       rtol=1e-6)
    two = analyse_waves(make(x[None]), "limb_1d", drop_first_scale=True, n_waves=2,
                        peak_rule="consistent")
    np.testing.assert_allclose(one["wavenumber_level"].values[0, MID],
                               two["wavenumber_level"].values[0, MID, 0])
    np.testing.assert_allclose(one["amplitude_voice"].values[0, MID],
                               two["amplitude_voice"].values[0, MID, 0])


# swath_2dp1 link="along_track" / "cross_track": the linked dimension's wavenumber
# from adjacent-step cospectra (references: the analytic plane wave)

LINK_AXIS = {"along_track": 0, "cross_track": 1}


def link_swath(link, n_steps, k_link, amplitude=2.0, gap=None):
    """A plane wave on a swath whose linked dimension has n_steps steps (along:
    DXA, cross: DXC); the other two as NA/NC, NL. k_link (km^-1) off the Fourier
    grid; the transformed components KA or KC and KZ on it. gap: a linked step
    without any value. Returns (ds, the wave's (along, cross, level) triple)."""
    shape = [NA, NC, NL]
    shape[LINK_AXIS[link]] = n_steps
    a, c, z = np.meshgrid(DXA * np.arange(shape[0]), DXC * np.arange(shape[1]),
                          DZS * np.arange(shape[2]), indexing="ij")
    want = [KA, KC, KZ]
    want[LINK_AXIS[link]] = k_link
    pert = amplitude * np.cos(2 * np.pi * (want[0] * a + want[1] * c + want[2] * z)
                              + 0.3)
    if gap is not None:
        np.moveaxis(pert, LINK_AXIS[link], 0)[gap] = np.nan
    return make_swath(pert, altitude=ALT[:shape[2]]), np.array(want)


def link_triple(w, keep=(slice(None),) * 3):
    """The (along, cross, level) wavenumbers at the points keep, NaN dropped."""
    return [w[n].values[keep].astype(float).ravel() for n in (
        "wavenumber_along_track", "wavenumber_cross_track", "wavenumber_level")]


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("link, n_steps", [("cross_track", 3), ("cross_track", 6),
                                           ("along_track", 4), ("along_track", 7)])
def test_swath_2dp1_link_recovers_plane_waves(link, n_steps, sign):
    """Every component of a plane wave, with the linked one off the Fourier grid,
    from as few as 3 steps (the parallel-plane case), the linked one either way:
    the reported vector is the wave (no overall flip: the 2-D voice keeps the half
    with a positive along-track (cross link) or vertical (along link) component,
    both positive here), and the linked component has the wave's sign."""
    step = DXC if link == "cross_track" else DXA
    ds, want = link_swath(link, n_steps, sign * 0.3 / step)
    w = analyse_waves(ds, "swath_2dp1", n_scales=80, link=link)
    keep = [slice(4, 20), slice(3, 17), slice(2, 10)]
    keep[LINK_AXIS[link]] = slice(None)
    for got, v in zip(link_triple(w, tuple(keep)), want):
        assert np.allclose(got, v, rtol=1e-5, atol=1e-12), (got[:3], v)
    assert np.allclose(w["amplitude_voice"].values[tuple(keep)], 2.0, rtol=0.01)
    assert (w["wave_flag"].values[tuple(keep)] == 0).all()
    assert json.loads(w.attrs["analysis"])["options"]["link"] == link
    comment = w[f"wavenumber_{link}"].attrs["comment"]
    assert "adjacent steps" in comment and "1/(2 step)" in comment
    assert "comment" not in w["wavenumber_level"].attrs


@pytest.mark.parametrize("cycles, reported", [(0.45, 0.45), (0.55, -0.45)])
def test_swath_2dp1_link_is_unambiguous_to_half_a_cycle_per_step(cycles, reported):
    """Adjacent steps: a linked wavenumber below 1/(2 step) is measured, one above
    it aliases to k - 1/step (the steps of the phase are taken in (-pi, pi])."""
    ds, _ = link_swath("cross_track", 6, cycles / DXC)
    w = analyse_waves(ds, "swath_2dp1", n_scales=80, link="cross_track")
    got = w["wavenumber_cross_track"].values[4:20, :, 2:10]
    assert np.allclose(got, reported / DXC, rtol=1e-4)


@pytest.mark.parametrize("link", ["along_track", "cross_track"])
def test_swath_2dp1_link_with_axes_exchanged_equals_the_default(link):
    """Metamorphic: the swath with the level and the linked dimension exchanged,
    linked there, gives the default's answer on the original (a plane wave below
    both ambiguity limits; levels i-1, i+1 and adjacent steps agree)."""
    swap = (LINK_AXIS[link], 2)
    order = [0, 1, 2]
    order[swap[0]], order[swap[1]] = order[swap[1]], order[swap[0]]
    pert = signed_plane(1, -1, 1)
    spacing = [DXA, DXC, DZS]
    spacing[swap[0]], spacing[swap[1]] = spacing[swap[1]], spacing[swap[0]]
    turned = np.transpose(pert, order)
    other = make_swath(turned, altitude=20 + spacing[2] * np.arange(turned.shape[2]),
                       dxa=spacing[0], dxc=spacing[1])
    default = analyse_waves(make_swath(pert), "swath_2dp1", n_scales=80)
    linked = analyse_waves(other, "swath_2dp1", n_scales=80, link=link)
    names = ["wavenumber_along_track", "wavenumber_cross_track", "wavenumber_level"]
    for i, name in enumerate(names):
        back = np.transpose(linked[names[order[i]]].values, order)
        np.testing.assert_allclose(back, default[name].values, rtol=1e-5,
                                   atol=1e-9, err_msg=name)
    for name in ("amplitude_voice", "amplitude_boosted"):
        np.testing.assert_allclose(np.transpose(linked[name].values, order),
                                   default[name].values, rtol=1e-5, err_msg=name)


def test_swath_2dp1_link_gaps_in_the_linked_dimension():
    """A plane without any value: pairs with it are left out, the others measure
    the wave; with 3 planes and the middle one empty no pair is left: every point
    flagged too_few_linked_levels and no_peak, wavenumbers NaN."""
    ds, want = link_swath("cross_track", 5, 0.3 / DXC, gap=2)
    w = analyse_waves(ds, "swath_2dp1", n_scales=80, link="cross_track")
    keep = (slice(4, 20), [0, 1, 3, 4], slice(2, 10))
    for got, v in zip(link_triple(w, keep), want):
        assert np.allclose(got, v, rtol=1e-5, atol=1e-12)
    assert (w["wave_flag"].values[:, 2] & 8).all()
    assert not (w["wave_flag"].values & 2).any()
    ds, _ = link_swath("cross_track", 3, 0.3 / DXC, gap=1)
    w = analyse_waves(ds, "swath_2dp1", n_scales=80, link="cross_track")
    assert ((w["wave_flag"].values & 18) == 18).all()
    assert np.isnan(w["wavenumber_cross_track"].values).all()


def test_swath_2dp1_link_options_refused_or_generalised():
    ds, want = link_swath("cross_track", 4, -0.2 / DXC)
    for bad in ({"vertical_sign": "fft"}, {"copy_top_level": True},
                {"matlab_compat": True}, {"link": "time"}):
        with pytest.raises(ValueError, match="link|level"):
            analyse_waves(ds, "swath_2dp1", **{"link": "cross_track", **bad})
    with pytest.raises(ValueError, match="swath_2dp1"):
        analyse_waves(ds, "swath_3d", link="cross_track")
    with pytest.raises(ValueError, match="link_weight_min"):  # c 4: no pair kept
        analyse_waves(ds, "swath_2dp1", link="cross_track", c=[0.25, 4, 0.25])
    analyse_waves(ds, "swath_2dp1", link="level", matlab_compat=True, n_scales=30)
    w3 = analyse_waves(ds, "swath_3d", link="level", n_scales=30)
    assert "link" not in json.loads(w3.attrs["analysis"])["options"]
    keep = (slice(4, 20), slice(None), slice(2, 10))
    # height_scaling: a wave growing as exp((z - 42) / (2 H)) is flattened by the
    # weights and its amplitude scaled back per level
    growth = np.exp((ALT - 42.0) / (2 * 7.0))
    for options in ({"zero_phase_nan": True}, {"amplitude_at_peak": False},
                    {"link_weight_min": 0.9}, {"height_scaling": 7.0},
                    {"boost": False}, {"max_wavelength_km": [1000, 1, 1000]}):
        scaled = "height_scaling" in options
        grown = ds.copy()
        if scaled:
            grown["temperature_perturbation"] = ds["temperature_perturbation"] * (
                xr.DataArray(growth, dims="level"))
        w = analyse_waves(grown, "swath_2dp1", n_scales=80, link="cross_track",
                          **options)
        for got, v in zip(link_triple(w, keep), want):
            assert np.allclose(got, v, rtol=1e-5, atol=1e-12), options
        amp = np.broadcast_to(2.0 * (growth if scaled else 1.0), ds[
            "temperature_perturbation"].shape)
        assert np.allclose(w["amplitude_voice"].values[keep], amp[keep],
                           rtol=0.01), options


def test_swath_2dp1_link_feeds_wave_parameters_as_the_default():
    """The same wave linked in each dimension gives the same momentum flux."""
    ds = make_swath(signed_plane(1, -1, 1))
    flux = {}
    for link in ("level", "along_track", "cross_track"):
        w = analyse_waves(ds, "swath_2dp1", n_scales=80, link=link)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = wave_parameters(w, background_temperature=240.0, pressure=10.0,
                                buoyancy_frequency=0.02)
        flux[link] = np.array([inside(p, n) for n in (
            "momentum_flux_zonal", "momentum_flux_meridional")])
    assert np.abs(flux["level"]).min() > 0
    for link in ("along_track", "cross_track"):
        np.testing.assert_allclose(flux[link], flux["level"], rtol=1e-4)
