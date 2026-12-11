"""analyse_waves preset "sonde_bands": known answers on synthetic sondes.

The band fit (order 2) takes a little of each wave, so hodograph quantities
are checked to a few per cent, not exactly.
"""

import numpy as np
import pytest
from test_detrend import example_profile

from atmosgw.curate.analysis import analyse_waves, detrend

ZS = np.round(np.arange(0.0, 30.0001, 0.05), 6)  # km, 50 m
LZ = 2.3  # km: 3 cycles in the 6.9 km Wang bands


def _sonde(u=None, v=None, eps=0.01):
    """One profile: 220 K with a relative temperature wave eps, and winds."""
    phase = 2 * np.pi * ZS / LZ
    t = 220.0 * (1 + eps * np.sin(phase))
    ds = example_profile(t[None, :], ZS, converted_from="trajectory")
    for name, values in (("eastward_wind", u), ("northward_wind", v)):
        if values is not None:
            ds[name] = (("profile", "level"), values[None, :], {"units": "m s-1"})
    return ds


def _detrended(ds, winds=True):
    out = detrend(ds, "wang05")
    if winds:
        for w in ("eastward_wind", "northward_wind"):
            out = detrend(out, "wang05", var=w)
    return out


def _ellipse(major, minor, angle_deg, sense=1):
    """u, v of a hodograph: major axis at angle_deg anticlockwise from east;
    sense +1 anticlockwise with height, -1 clockwise."""
    phase = 2 * np.pi * ZS / LZ
    a, b = major * np.cos(phase), sense * minor * np.sin(phase)
    r = np.radians(angle_deg)
    return a * np.cos(r) - b * np.sin(r), a * np.sin(r) + b * np.cos(r)


def test_temperature_only():
    rec = analyse_waves(_detrended(_sonde(), winds=False), "sonde_bands")
    assert rec.attrs["preset"] == "sonde_bands"
    assert rec.sizes == {"profile": 1, "band": 2}
    np.testing.assert_allclose(rec["band_bottom"], [2.0, 18.0])
    # T'/T = eps sin: mean square eps^2 / 2
    np.testing.assert_allclose(rec["temperature_variance"], 0.01 ** 2 / 2, rtol=0.05)
    np.testing.assert_allclose(rec["wavenumber_level"], 1 / LZ, rtol=0.1)
    assert "stokes_i" not in rec and np.all(rec["wave_flag"] == 0)


@pytest.mark.parametrize("sense", [1, -1])
def test_circular_hodograph(sense):
    u, v = _ellipse(5.0, 5.0, 0.0, sense)
    rec = analyse_waves(_detrended(_sonde(u, v)), "sonde_bands")
    np.testing.assert_allclose(rec["degree_of_polarisation"], 1.0, atol=0.03)
    np.testing.assert_allclose(rec["axial_ratio"], 1.0, atol=0.1)
    assert np.all(np.sign(rec["stokes_q"]) == sense)
    anti, clock = rec["rotary_anticlockwise"], rec["rotary_clockwise"]
    assert np.all((anti > 10 * clock) if sense == 1 else (clock > 10 * anti))
    # I is the band variance of u' and v': 5^2 / 2 each
    np.testing.assert_allclose(rec["stokes_i"], 25.0, rtol=0.05)
    np.testing.assert_allclose(rec["wind_variance"], 25.0, rtol=0.05)


@pytest.mark.parametrize("angle", [30.0, -60.0, 80.0])
def test_elliptical_hodograph(angle):
    u, v = _ellipse(6.0, 2.0, angle)
    rec = analyse_waves(_detrended(_sonde(u, v)), "sonde_bands")
    np.testing.assert_allclose(rec["axial_ratio"], 3.0, rtol=0.05)
    np.testing.assert_allclose(rec["major_axis_angle"], angle, atol=2.0)
    np.testing.assert_allclose(rec["degree_of_polarisation"], 1.0, atol=0.03)


def test_ambiguity_covariance_changes_sign_with_temperature_phase():
    u, v = _ellipse(6.0, 2.0, 0.0)
    a = analyse_waves(_detrended(_sonde(u, v)), "sonde_bands")
    b = analyse_waves(_detrended(_sonde(u, v, eps=-0.01)), "sonde_bands")
    ca, cb = (r["parallel_wind_temperature_covariance"].values for r in (a, b))
    assert np.all(np.abs(ca) > 0) and np.all(np.sign(ca) == -np.sign(cb))


def test_uncovered_band_not_analysed():
    ds = _sonde()
    ds["temperature"][0, ZS > 23.0] = np.nan  # burst inside the upper band
    rec = analyse_waves(_detrended(ds, winds=False), "sonde_bands")
    assert rec["wave_flag"].values.tolist() == [[0, 32]]
    assert np.isnan(rec["temperature_variance"].values[0, 1])


def test_errors():
    plain = detrend(_sonde(), "savgol", mask_tropopause_kink=False)
    with pytest.raises(ValueError, match="band"):
        analyse_waves(plain, "sonde_bands")
    det = _detrended(_sonde(), winds=False)
    with pytest.raises(ValueError, match="MATLAB"):
        analyse_waves(det, "sonde_bands", matlab_compat=True)
    with pytest.raises(TypeError, match="no options"):
        analyse_waves(det, "sonde_bands", c=1)


def test_wind_fill_and_wind_failure_are_flagged():
    """Filled winds set bit 8 like filled T; NaN winds set 1024, T kept."""
    from atmosgw.curate.data import states
    u, v = _ellipse(5.0, 5.0, 0.0)
    det = _detrended(_sonde(u, v))
    name = "eastward_wind_perturbation_flag"
    flag = (det[name].values.copy() if name in det
            else states.new_flags(det["eastward_wind_perturbation"].shape))
    states.set_state(flag, np.broadcast_to((ZS > 3) & (ZS < 4), flag.shape),
                     "filled")
    det[name] = (("profile", "level"), flag, states.flag_attrs())
    det["northward_wind_perturbation"][0, ZS > 20.0] = np.nan
    rec = analyse_waves(det, "sonde_bands")
    assert rec["wave_flag"].values.tolist() == [[8, 1024]]
    assert np.isfinite(rec["temperature_variance"].values).all()
    assert np.isnan(rec["stokes_i"].values[0, 1])


def test_irregular_levels_raise():
    det = _detrended(_sonde(), winds=False)
    alt = det["altitude"].values.copy()
    alt[..., (ZS > 3) & (ZS < 5)] += 0.01  # 10 m steps among 50 m ones
    det["altitude"].values[...] = alt
    with pytest.raises(ValueError, match="evenly spaced"):
        analyse_waves(det, "sonde_bands")
    det = _detrended(_sonde(), winds=False).isel(level=slice(None, None, -1))
    with pytest.raises(ValueError, match="ascending"):
        analyse_waves(det, "sonde_bands")


def test_mean_wavenumber_counts_the_nyquist_bin_once():
    # cos(bin 7) + cos(Nyquist), equal amplitudes: variances 1/2 and 1, so
    # (m_7 / 2 + m_N) / 1.5 (2026-12-11: the Nyquist bin was weighted twice)
    from atmosgw.curate.analysis.sonde_bands import _mean_wavenumber
    n, dz, k = 70, 0.1, 7
    j = np.arange(n)
    x = np.cos(2 * np.pi * k * j / n) + np.cos(np.pi * j)
    assert _mean_wavenumber(x, dz) == pytest.approx(
        (k / (n * dz) * 0.5 + 0.5 / dz) / 1.5, abs=1e-9)
    # odd length: no Nyquist bin, the plain periodogram mean
    y = np.cos(2 * np.pi * 7 * np.arange(71) / 71)
    assert _mean_wavenumber(y, dz) == pytest.approx(7 / (71 * dz), abs=1e-9)
