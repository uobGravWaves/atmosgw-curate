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

import numpy as np
import pytest
import xarray as xr

from atmosgw.curate.analysis import analyse_waves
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
        analyse_waves(ds, "swath_3d")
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
