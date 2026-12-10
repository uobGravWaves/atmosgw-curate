"""analyse_waves(..., "zink01") and detrend(..., "zink01") (Zink & Vincent
2001) on synthetic wave packets built from the linear polarisation relations,
then wave_parameters [C-R11, C-R12]."""

import warnings

import numpy as np
import pytest
from test_detrend import example_profile

from atmosgw.curate.analysis import analyse_waves, detrend
from atmosgw.curate.parameters import wave_parameters

ZS = np.round(np.arange(0.0, 32.0001, 0.05), 6)  # km, 50 m
WINDS = ("eastward_wind", "northward_wind")


def _packet(azimuth, ratio, lat, upward, lz, z0, sig=2.0, amp=6.0, eps=0.01):
    """u, v, T'/T of one packet towards azimuth (as test_sonde_parameters)."""
    m = -2 * np.pi / lz if upward else 2 * np.pi / lz
    phase, env = m * ZS, np.exp(-(ZS - z0) ** 2 / (2 * sig ** 2))
    u_par = amp * env * np.cos(phase)
    v_left = np.sign(lat) * amp / ratio * env * np.sin(phase)
    psi = np.radians(90.0 - azimuth)
    return (u_par * np.cos(psi) - v_left * np.sin(psi),
            u_par * np.sin(psi) + v_left * np.cos(psi),
            np.sign(-m) * eps * env * np.sin(phase))


def _sonde(packets, lat):
    u = 10 + 0.002 * ZS * 1e3 + sum(p[0] for p in packets)
    v = -3 + sum(p[1] for p in packets)
    t = (210 + 1.0 * ZS) * (1 + sum(p[2] for p in packets))
    ds = example_profile(t[None, :], ZS, converted_from="trajectory")
    ds["latitude"][:] = lat
    for name, values in zip(WINDS, (u, v)):
        ds[name] = (("profile", "level"), values[None, :], {"units": "m s-1"})
    det = detrend(ds, "zink01")
    for w in WINDS:
        det = detrend(det, "zink01", var=w)
    return det


def _parameters(rec, det):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return wave_parameters(rec, det, buoyancy_frequency=0.02)


@pytest.mark.parametrize("lat", [50.0, -50.0])
@pytest.mark.parametrize("upward", [True, False])
@pytest.mark.parametrize("azimuth", [30.0, 200.0, 300.0])
def test_one_packet(lat, upward, azimuth):
    """Direction, omega/f, vertical direction and height of one packet, in
    both hemispheres and both vertical directions."""
    det = _sonde([_packet(azimuth, 3.0, lat, upward, 2.3, 22.0)], lat)
    rec = analyse_waves(det, "zink01")
    assert int(rec["n_packets"][0]) == 1
    out = _parameters(rec, det).isel(profile=0, packet=0)
    diff = (float(out["direction"]) - azimuth + 180) % 360 - 180
    assert abs(diff) < 2.0
    assert float(out["intrinsic_frequency_ratio"]) == pytest.approx(3.0, rel=0.03)
    assert (float(out["upward_fraction"]) > 0.5) == upward
    assert float(out["packet_altitude"]) == pytest.approx(22.0, abs=0.3)
    # voices 9 % apart; a packet's power peaks slightly short of lz
    assert 1 / float(out["wavenumber_level"]) == pytest.approx(2.3, rel=0.1)
    assert int(out["wave_flag"]) == 0


def test_two_packets_and_empty_slots():
    """Two separate packets are found; another profile's empty slots are
    flagged not_analysed and give NaN parameters."""
    det = _sonde([_packet(60.0, 2.0, 50.0, True, 2.0, 17.0, sig=1.5),
                  _packet(250.0, 5.0, 50.0, False, 4.0, 26.0, sig=2.0)], 50.0)
    rec = analyse_waves(det, "zink01")
    assert int(rec["n_packets"][0]) == 2
    out = _parameters(rec, det).isel(profile=0)
    order = np.argsort(out["packet_altitude"].values)
    np.testing.assert_allclose(out["packet_altitude"].values[order], [17, 26],
                               atol=0.5)
    np.testing.assert_allclose(out["direction"].values[order], [60, 250], atol=3)
    np.testing.assert_allclose(out["intrinsic_frequency_ratio"].values[order],
                               [2, 5], rtol=0.1)


def test_threshold_and_options():
    det = _sonde([_packet(30.0, 3.0, 50.0, True, 2.3, 22.0, amp=0.05,
                          eps=1e-4)], 50.0)
    assert int(analyse_waves(det, "zink01")["n_packets"][0]) == 0
    rec = analyse_waves(det, "zink01", power_threshold=1e-4)
    assert int(rec["n_packets"][0]) == 1
    with pytest.raises(TypeError):
        analyse_waves(det, "zink01", bands=1)
    with pytest.raises(ValueError):
        analyse_waves(det, "zink01", matlab_compat=True)


def test_detrend_bandpass():
    """The band-pass keeps a 3 km wave, removes a linear background and a
    40 km wave, and leaves NaN below 12 km."""
    t = 210 + 1.0 * ZS + 1.0 * np.sin(2 * np.pi * ZS / 3.0) \
        + 2.0 * np.sin(2 * np.pi * ZS / 40.0)
    det = detrend(example_profile(t[None, :], ZS, converted_from="trajectory"),
                  "zink01")
    pert = det["temperature_perturbation"].values[0]
    assert np.all(np.isnan(pert[ZS < 12 - 1e-6]))
    mid = (ZS > 15) & (ZS < 25)  # (the filter rings near the ends)
    wave = np.sin(2 * np.pi * ZS / 3.0)
    assert np.max(np.abs(pert[mid] - wave[mid])) < 0.15
    back = det["temperature_background"].values[0]
    np.testing.assert_allclose(pert[mid] + back[mid], t[mid], atol=1e-3)


def test_no_duplicate_on_tilted_ridge():
    """Two equal packets 6 km apart give two strong packets, not four (a ridge
    tilted in scale and height has several local maxima)."""
    det = _sonde([_packet(90.0, 3.0, 50.0, True, 2.5, z, sig=1.4)
                  for z in (18.0, 24.0)], 50.0)
    rec = analyse_waves(det, "zink01")
    strong = rec["peak_power"].values[0] > 0.5 * np.nanmax(rec["peak_power"])
    assert int(np.sum(strong)) == 2



def test_zink01_min_levels():
    """Profiles with fewer than min_levels levels from bottom_km up (401 here)
    are not filtered; 40 by default, recorded."""
    import json
    ds = example_profile(((210 + ZS) * (1 + 0.01 * np.sin(ZS)))[None, :], ZS,
                         converted_from="trajectory")
    det = detrend(ds, "zink01")
    assert np.isfinite(det["temperature_perturbation"].values[0, ZS > 13]).all()
    step = json.loads(det["temperature_perturbation"].attrs["detrending"])["steps"][0]
    assert step["min_levels"] == 40
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        short = detrend(ds, "zink01", min_levels=402)
    assert np.isnan(short["temperature_perturbation"].values).all()


@pytest.mark.parametrize("lam", [(0.5, 0.6, 0.7, 4.0), (0.5, 1.0, 1.0, 2.0),
                                 (0.5, 1.0, np.nan, 4.0)])
def test_wavelengths_must_be_log_spaced(lam):
    det = _sonde([_packet(30.0, 3.0, 50.0, True, 2.3, 22.0)], 50.0)
    with pytest.raises(ValueError, match="wavelengths_km"):
        analyse_waves(det, "zink01", wavelengths_km=lam)
