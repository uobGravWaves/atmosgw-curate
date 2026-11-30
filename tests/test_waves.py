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

from atmosgw.curate.analysis import analyse_waves
from atmosgw.curate.analysis import waves as waves_module
from atmosgw.curate.data import states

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
    wm = analyse_waves(ds, "limb_1d", options="matlab")
    a = wm["amplitude_voice"].values[0, MID] / 2.0
    assert RETAIN_BOOSTED[0] < a.min() and a.max() < RETAIN_BOOSTED[1]
    assert wm["amplitude_voice"].attrs["amplitude_kind"] == "boosted"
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
@pytest.mark.parametrize("options", ["default", "matlab"])
def test_pair_horizontal_wavenumber_and_sign(sign, options):
    """Phase advancing by 0.8 rad from each profile to the next, 1 degree of
    latitude apart: k_link = +-0.8 / (2 pi separation), positive when the
    phase increases from member a to member b."""
    dphi = sign * 0.8
    ds = make(waves([0.3, 0.3 + dphi, 0.3 + 2 * dphi]), dlat=1.0)
    w = analyse_waves(ds, "limb_pairs", options=options)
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
    w = analyse_waves(ds, "limb_pairs", options="matlab", c=0.5)
    info = json.loads(w.attrs["analysis"])
    assert info["preset"] == "limb_pairs" and info["option_set"] == "matlab"
    assert info["options"]["c"] == 0.5 and info["options"]["drop_first_scale"]
    assert info["options"]["scales"] == "matlab"
    assert info["ndst_version"] and info["atmosgw_curate_version"]
    assert info["waves_per_point"] == 1
    assert json.loads(w.attrs["detrending"]) == {"variable": "temperature"}
    clean = json.loads(analyse_waves(ds, "limb_pairs").attrs["analysis"])
    assert clean["option_set"] == "default" and not clean["options"]["boost"]
    assert w["wave_flag"].dtype == np.uint16
    assert list(w["wave_flag"].attrs["flag_masks"]) == [1, 2, 4, 8, 16, 32]
    with pytest.raises(ValueError, match="preset"):
        analyse_waves(ds, "limb_3d")
    with pytest.raises(ValueError, match="swath"):
        analyse_waves(ds, "swath_3d")  # a profile Dataset is not a swath
    with pytest.raises(ValueError, match="unknown option"):
        analyse_waves(ds, "limb_1d", nonsense=1)
    with pytest.raises(ValueError, match="options"):
        analyse_waves(ds, "limb_1d", options="other")
    with pytest.raises(ValueError, match="detrend"):
        analyse_waves(ds.drop_vars("temperature_perturbation"), "limb_1d")


def test_input_unchanged_and_one_profile():
    ds = make(waves([0.3]))
    before = ds.copy(deep=True)
    w = analyse_waves(ds, "limb_pairs")
    assert w.sizes["pair"] == 0
    xr.testing.assert_identical(ds, before)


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
# - boosting a single 3-D plane wave is not stable (observed 0.65-1.72 times the
#   amplitude, as MATLAB): only BOOSTED_3D bounds are tested.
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


@pytest.mark.parametrize("options", ["default", "matlab"])
@pytest.mark.parametrize("tilt", [1, -1])
def test_swath_3d_plane_wave_signs_and_amplitude(tilt, options):
    """cos(ka a + kc c + tilt kz z): ndst keeps the member with a positive
    vertical wavenumber, so tilt -1 is reported as (-ka, -kc, +kz): signed as
    measured, vertical positive by construction."""
    ds = make_swath(plane(tilt))
    w = analyse_waves(ds, "swath_3d", options=options, n_scales=50)
    assert w["wave_flag"].values.max() == 0
    for name, want in (("wavenumber_along_track", tilt * KA),
                       ("wavenumber_cross_track", tilt * KC),
                       ("wavenumber_level", KZ)):
        assert np.allclose(inside(w, name), want, rtol=RTOL_EXACT, atol=0), name
    amp = inside(w, "amplitude_voice") / 2.0
    if options == "default":
        assert np.allclose(amp, 1.0, atol=AMP_ATOL)
        assert w["amplitude_voice"].attrs["amplitude_kind"] == "voice"
    else:
        assert BOOSTED_3D[0] < amp.min() and amp.max() < BOOSTED_3D[1]
        assert w["amplitude_voice"].attrs["amplitude_kind"] == "boosted"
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
    wm = analyse_waves(ds, "swath_2dp1", options="matlab", n_scales=50)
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


@pytest.mark.parametrize("options", ["default", "matlab"])
@pytest.mark.parametrize("preset", SWATH_PRESETS)
def test_segments_are_analysed_separately(preset, options):
    """Two segments in one Dataset give exactly what each gives alone."""
    rng = np.random.default_rng(3)
    first, second = rng.normal(0, 1, (14, NC, NL)), rng.normal(0, 1, (18, NC, NL))
    both = make_swath(np.concatenate([first, second]),
                      segment=[1] * 14 + [2] * 18)
    w = analyse_waves(both, preset, options=options, n_scales=40)
    w1 = analyse_waves(make_swath(first), preset, options=options, n_scales=40)
    w2 = analyse_waves(make_swath(second), preset, options=options, n_scales=40)
    for name in w.data_vars:
        if name not in w1 or w[name].dims != P3:
            continue
        joined = np.concatenate([w1[name].values, w2[name].values])
        assert np.array_equal(w[name].values, joined, equal_nan=True), name
    info = json.loads(w.attrs["analysis"])
    assert [s["rows"] for s in info["segments"]] == [[1, 14], [15, 32]]
    # a different pair of segments is not the same thing as one long one
    one = analyse_waves(make_swath(np.concatenate([first, second])), preset,
                        options=options, n_scales=40)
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
    # an array of weights = the same factors; "matlab" = its scale height
    weights = np.exp(-(ALT - 20.0) / (2 * scale_height))
    arr = analyse_waves(ds, preset, n_scales=50, height_scaling=weights)
    assert np.array_equal(arr["amplitude_voice"].values, on["amplitude_voice"].values)
    info = json.loads(arr.attrs["analysis"])
    assert info["height_scaling"]["mode"] == "weights" and info["amplitude_scaled_back"]
    h42 = 15 / np.log(8.6802 / 1.1091)  # H at 42 km, gwanalyse_airs_3d.m scale_height
    m = analyse_waves(ds, preset, n_scales=50, height_scaling="matlab")
    g = analyse_waves(ds, preset, n_scales=50, height_scaling=h42)
    assert np.allclose(m["amplitude_voice"].values, g["amplitude_voice"].values,
                       rtol=1e-6)
    assert json.loads(m.attrs["analysis"])["height_scaling"]["scale_height_km"] == \
        pytest.approx(h42, rel=1e-12)


def test_height_scaling_errors_and_matlab_defaults():
    ds = make_swath(plane(1))
    with pytest.raises(ValueError, match="swath_3d and swath_2dp1"):
        analyse_waves(ds, "swath_2d", height_scaling=7.0)
    with pytest.raises(ValueError, match="one per level"):
        analyse_waves(ds, "swath_3d", height_scaling=np.ones(NL - 1))
    with pytest.raises(ValueError, match="positive"):
        analyse_waves(ds, "swath_3d", height_scaling=-3.0)
    with pytest.raises(ValueError, match="height_scaling"):
        analyse_waves(ds, "swath_3d", height_scaling="other")
    # gwanalyse_airs_3d.m scales on the 3-D route only
    kinds = {p: json.loads(analyse_waves(ds, p, options="matlab", n_scales=20)
                           .attrs["analysis"])["height_scaling"]["mode"]
             for p in SWATH_PRESETS}
    assert kinds == {"swath_3d": "scale_height", "swath_2dp1": "off", "swath_2d": "off"}
    clean = json.loads(analyse_waves(ds, "swath_3d", n_scales=20).attrs["analysis"])
    assert clean["height_scaling"]["mode"] == "off"
    assert not clean["amplitude_scaled_back"]


def test_matlab_set_copies_the_top_level_clean_does_not():
    rng = np.random.default_rng(5)
    ds = make_swath(rng.normal(0, 1, (NA, NC, NL)))
    m = analyse_waves(ds, "swath_2dp1", options="matlab", n_scales=60)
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
    w = analyse_waves(ds, "swath_2dp1", options="matlab", n_scales=30, c=0.5)
    info = json.loads(w.attrs["analysis"])
    assert info["preset"] == "swath_2dp1" and info["option_set"] == "matlab"
    assert info["options"]["boost"] and info["options"]["copy_top_level"]
    assert info["options"]["c"] == 0.5 and info["waves_per_point"] == 1
    assert info["spacing_km"] == pytest.approx([DXA, DXC, DZS])
    assert info["spacing_order"] == list(P3)
    assert info["segments"] == [{"rows": [1, NA], "analysed": True,
                                 "scales": info["segments"][0]["scales"]}]
    assert info["ndst_version"] and info["atmosgw_curate_version"]
    assert w.attrs["status"] == "new and preliminary"
    assert json.loads(w.attrs["detrending"]) == {"variable": "temperature"}
    clean = json.loads(analyse_waves(ds, "swath_2dp1", n_scales=30).attrs["analysis"])
    assert clean["option_set"] == "default" and not clean["options"]["boost"]
    assert clean["options"]["vertical_sign"] == "phase"
    assert w["wave_flag"].attrs["flag_masks"].tolist() == [1, 2, 4, 8, 16, 32]
    with pytest.raises(ValueError, match="unknown option"):
        analyse_waves(ds, "swath_3d", pad=3)  # a limb option
    with pytest.raises(ValueError, match="unknown option"):
        analyse_waves(make_swath(plane(1)), "limb_1d", n_scales=3)
    with pytest.raises(ValueError, match="vertical_sign"):
        analyse_waves(ds, "swath_2dp1", vertical_sign="up")
    with pytest.raises(ValueError, match="options"):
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
    wm = analyse_waves(ds, "swath_2dp1", options="matlab", n_scales=50)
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


def test_amplitude_kind_is_boosted_for_the_dominant_voice_only():
    ds = make_swath(plane(1))
    for options, kind in (("default", "voice"), ("matlab", "boosted")):
        w = analyse_waves(ds, "swath_2dp1", options=options, n_scales=30)
        assert w["amplitude_voice"].attrs["amplitude_kind"] == kind
        for name in ("amplitude_voice_a", "amplitude_voice_b", "amplitude_covarying"):
            assert w[name].attrs["amplitude_kind"] == "voice", (options, name)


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
    if preset == "swath_2dp1":  # the zero level itself: NaN amplitude, flag 16
        assert np.isnan(w["amplitude_voice"].values[:, :, 5]).any()
        assert ((flag[:, :, 5] & 16) > 0).all()


def test_zero_phase_difference_becomes_nan_only_with_zero_phase_nan(monkeypatch):
    """nph_2dst_plus1.m line 341: a phase difference of exactly 0 becomes NaN,
    and so does the vertical wavenumber (matlab set); the clean default keeps 0.
    The transform of identical levels is not exactly in phase through ndst
    (rounding of the complex products leaves about 1e-8 rad), so the transform is
    replaced here by its modulus (real spectra): the phase difference is then
    exactly 0 at every peak. The rule itself is also tested on its helper."""
    def real_ndst(*args, **kwargs):
        st = real_ndst.original(*args, **kwargs)
        if "ST" in st:
            st["ST"] = np.abs(st["ST"]).astype(np.complex64)
        return st

    real_ndst.original = waves_module.ndst
    monkeypatch.setattr(waves_module, "ndst", real_ndst)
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
    m = analyse_waves(ds, "swath_2dp1", options="matlab", n_scales=50)
    assert json.loads(m.attrs["analysis"])["options"]["zero_phase_nan"] is True
    assert np.isnan(inside(m, "wavenumber_level")).all()
    # the helper alone: exact zeros only
    ph, k = waves_module._zero_phase_to_nan(np.array([0.0, 1e-12, -0.5]),
                                            np.array([0.0, 2.0, 3.0]))
    assert np.isnan(ph[0]) and np.isnan(k[0])
    assert ph[1] == 1e-12 and k[1] == 2.0 and ph[2] == -0.5 and k[2] == 3.0
