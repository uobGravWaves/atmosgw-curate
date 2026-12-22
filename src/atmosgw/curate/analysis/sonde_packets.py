"""The ``"zink01"`` preset of ``analyse_waves``: gravity-wave packets in
radiosonde profiles by Morlet wavelet analysis, after Zink & Vincent (2001,
JGR 106, 10275, https://doi.org/10.1029/2000JD900847; "ZV01"), Sects. 2-3.
Signal processing only: direction, intrinsic frequency, wavelengths and
energies come from ``wave_parameters`` on the same record variables as
``"sonde_bands"`` ([C-R12], [C-R11]).

The transform is ndst at c = 5.4 / (2 pi): ndst's 1-D voice is an analytic
Morlet (G(am) = exp(-(am - 5.4)^2 / 2), ZV01 eq. 9 without its sqrt(2 pi)),
normalised so that a sinusoid of amplitude A has |W| = A at its voice
(ZV01's eq. 2 gives sqrt(2 pi)/2 A, so their power threshold is converted).
New (no MATLAB version); PRELIMINARY.

Limits of the method (synthetic tests, 2026-12-11), from ZV01's own rules:
- a wave that fills the profile is not one packet: the box edges stop at the
  first rise of S (no tolerance), so the numerical ripple of a uniform
  circular sinusoid over 12-32 km splits it into 25-29 packets, each with the
  full peak power. Their variances do not then scale as amplitude squared
  (x 10.8 for amplitude x 3).
- the box reconstruction (ZV01 eq. 5) recovers 35-45 % of a sinusoid's
  variance (``wind_variance`` 0.36-0.45 A^2 for a uniform wave, 0.39 A^2 for
  a Gaussian packet of sigma 2 km), so kinetic energies are about 2x low
  against the wave's own. Gaussian packets give one packet each, as expected.
  Kept as ZV01, on purpose: the energies are then comparable with the papers
  that use the method (validation: Moffat-Griffin et al. 2013, 2017 within
  about 5 %). Dividing each packet by the share of a sinusoid's response in
  its box would give 0.84 A^2 for the uniform wave, about 1.7x the published.
"""

import json

import numpy as np
import xarray as xr
from ndst import ndst
from scipy.integrate import quad
from scipy.ndimage import maximum_filter

from atmosgw.curate import __version__
from atmosgw.curate.analysis.detrend import REGULAR_GRID_TOLERANCE, _heights, _spread
from atmosgw.curate.analysis.sonde_bands import _DESCRIPTIONS as _BAND_DESCRIPTIONS
from atmosgw.curate.data import states

WINDS = ("eastward_wind", "northward_wind")
OMEGA0 = 5.4  # Morlet centre (ZV01 eq. 8)
# ZV01 Sect. 3.2: wavelengths 450 m x 2^(i/8), i = 0..39
DEFAULTS = {"power_threshold": 0.01,  # m2 s-2, in ZV01's normalisation (Sect. 2.3)
            "boundary_fraction": 0.25,  # ZV01 Sect. 2.3
            "wavelengths_km": tuple(0.45 * 2.0 ** (np.arange(40) / 8))}
MIN_LEVELS = 40  # fewer contiguous levels with u, v and T: not analysed
_NOT_ANALYSED, _FILLED = 32, 8  # wave_flag bits (as analyse_waves)
# |W|^2 in ZV01's normalisation (eq. 2, G peak sqrt(2 pi), one-sided) over ours
_ZV_POWER = np.pi / 2
# reconstruction constant for sum_j W_j dln(a) (ZV01 eqs. 5-6, our normalisation)
_C_DELTA = quad(lambda x: np.exp(-(x - OMEGA0) ** 2 / 2) / x, 1e-6, 40.0,
                limit=200)[0]

_DESCRIPTIONS = {
    **{k: v for k, v in _BAND_DESCRIPTIONS.items()
       if k not in ("wavenumber_level", "parallel_wind_temperature_covariance")},
    "temperature_variance": (
        "packet mean of (T'/T_background)^2, T' the reconstructed packet", "1"),
    "wind_variance": ("packet mean of u'^2 + v'^2, reconstructed packet", "m2 s-2"),
    "wavenumber_level": ("1/wavelength of the voice at the packet's power maximum",
                         "km-1"),
    "parallel_wind_temperature_covariance": (
        "packet mean of u_par * Im(T'/T_background), Im of the reconstructed "
        "analytic packet (its Hilbert transform, cos -> sin); its sign resolves "
        "the 180-degree ambiguity", "m s-1"),
    "packet_altitude": ("altitude of the packet's power maximum", "km"),
    "vertical_extent": ("full width at half maximum of the reconstructed packet's "
                        "u'^2 + v'^2 envelope (ZV01 Sect. 2.3)", "km"),
    "peak_power": ("|W_u|^2 + |W_v|^2 at the maximum, in ZV01's normalisation "
                   "(eq. 2; = pi/2 x amplitude^2 for one sinusoid)", "m2 s-2"),
}
_STOKES_NOTE = (" Stokes and rotary quantities from the analytic (complex) "
                "reconstruction over the packet's heights.")


def analyse_sonde_packets(ds, var, matlab_compat, say, options):
    """See analyse_waves (preset "zink01")."""
    if matlab_compat:
        raise ValueError("'zink01' has no MATLAB version: matlab_compat=True does "
                         "not apply.")
    unknown = set(options) - set(DEFAULTS)
    if unknown:
        raise TypeError(f"'zink01' has no option(s) {sorted(unknown)}; it has: "
                        f"{', '.join(DEFAULTS)}")
    opt = {**DEFAULTS, **options}
    lam = np.sort(np.asarray(opt["wavelengths_km"], dtype=float).ravel())
    if lam.size < 3 or not np.all(np.isfinite(lam)) or np.any(lam <= 0):
        raise ValueError("wavelengths_km: at least 3 finite positive wavelengths.")
    steps = np.diff(np.log(lam))
    # (the reconstruction gives every scale the same weight, the mean log step)
    if np.any(steps <= 0) or not abs(_spread(steps)) < REGULAR_GRID_TOLERANCE:
        raise ValueError("wavelengths_km must be distinct and evenly spaced in "
                         "log(wavelength) (a geometric sequence, e.g. "
                         "0.45 * 2 ** (np.arange(40) / 8)).")
    var = var or "temperature"
    if ds.attrs.get("format") != "profile":
        raise ValueError("'zink01' needs profiles (grid_trajectories of the sondes), "
                         "detrended (e.g. detrend(ds, 'zink01') for T and winds).")
    names = [f"{var}_perturbation", f"{var}_background"] + [
        f"{w}_perturbation" for w in WINDS]
    missing = [n for n in names if n not in ds]
    if missing:
        raise ValueError(f"{', '.join(missing)} not in the Dataset: 'zink01' needs "
                         f"winds and {var}, detrended (detrend(ds, 'zink01', "
                         "var=...) for each).")
    dims = ("profile", "level")
    alt = np.asarray(_heights(ds, dims), dtype=np.float64)
    tp, tb, up, vp = (ds[n].transpose(*dims).values.astype(np.float64)
                      for n in names)
    filled_bit = states.state("filled").bit
    filled = np.zeros(tp.shape, dtype=bool)
    for n in (names[0], *names[2:]):
        if f"{n}_flag" in ds:
            filled |= (ds[f"{n}_flag"].transpose(*dims).values & filled_bit) > 0
    threshold = float(opt["power_threshold"]) / _ZV_POWER  # (our normalisation)
    c = OMEGA0 / (2 * np.pi)
    dln = float(np.mean(np.diff(np.log(lam))))
    n_prof = tp.shape[0]
    say(f"--> zink01: {n_prof} profiles, {lam.size} wavelengths "
        f"{lam[0]:.3g}-{lam[-1]:.3g} km")
    found, analysed = [], np.zeros(n_prof, dtype=bool)
    for p in range(n_prof):
        t_hat = tp[p] / tb[p]
        span = _longest_run(np.isfinite(t_hat) & np.isfinite(up[p])
                            & np.isfinite(vp[p]))
        if span is None or span.stop - span.start < MIN_LEVELS:
            continue
        z = alt[p, span]
        dz = float(np.mean(np.diff(z)))
        if np.ptp(np.diff(z)) > 0.01 * dz:
            raise ValueError("'zink01' needs a regular height grid.")
        analysed[p] = True
        coef = [_transform(x, dz, lam, c)
                for x in (up[p, span], vp[p, span], t_hat[span])]
        for packet in _packets(coef, threshold, float(opt["boundary_fraction"]),
                               dln):
            packet.update(profile=p, level=span.start + packet["iz"],
                          bottom=z[packet["z1"]], top=z[packet["z2"]],
                          altitude=z[packet["iz"]],
                          wavenumber=1.0 / lam[packet["ia"]],
                          extent=packet["fwhm_levels"] * dz,
                          filled=bool(filled[p, span][packet["z1"]:packet["z2"] + 1]
                                      .any()))
            found.append(packet)
    say(f"--> zink01: {len(found)} packets in {int(analysed.sum())} profiles")
    return _assemble(ds, var, names, found, analysed, opt, lam)


def _longest_run(ok):
    """The longest run of True, as a slice (None if none)."""
    if not ok.any():
        return None
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    starts, stops = edges[::2], edges[1::2]
    k = int(np.argmax(stops - starts))
    return slice(int(starts[k]), int(stops[k]))


def _transform(x, dz, lam, c):
    """Analytic Morlet coefficients [wavelength, level] of x (ndst, c =
    5.4/2pi, zero-padded by 3 scales of the longest wavelet each side; the pad
    length is UNVERIFIED: ZV01 Sect. 2.2 pads by about half the longest
    wavelet's extent)."""
    pad = int(np.ceil(3 * lam[-1] * OMEGA0 / (2 * np.pi) / dz))
    n = x.size + 2 * pad
    xp = np.concatenate([np.zeros(pad), x, np.zeros(pad)])
    st = ndst(xp, n * dz / lam, dz, c, "full", "noboost", "nozeromean")
    return np.asarray(st["ST"])[:, pad:pad + x.size].astype(np.complex128)


def _packets(coef, threshold, fraction, dln):
    """Packets of one profile: ZV01 Sect. 2.3."""
    wu, wv, wt = coef
    power = np.abs(wu) ** 2 + np.abs(wv) ** 2
    peaks = (power == maximum_filter(power, size=3, mode="nearest")) & (
        power > threshold)
    # strongest first; a maximum inside a stronger packet's box is part of it
    # (a ridge tilted in scale and height has several 3 x 3 maxima: UNVERIFIED,
    # ZV01 do not say)
    boxes = []
    for ia, iz in sorted(zip(*np.nonzero(peaks)), key=lambda k: -power[k]):
        if any(b[2] <= ia <= b[3] and b[4] <= iz <= b[5] for b in boxes):
            continue
        top = power[ia, iz]
        z1, z2 = _walk(power[ia, :], iz, top * fraction)
        a1, a2 = _walk(power[:, iz], ia, top * fraction)
        boxes.append((ia, iz, a1, a2, z1, z2, top))
    # coefficients shared by several packets: their variance split equally
    count = np.zeros(power.shape)
    for _, _, a1, a2, z1, z2, _ in boxes:
        count[a1:a2 + 1, z1:z2 + 1] += 1
    packets = []
    for ia, iz, a1, a2, z1, z2, top in boxes:
        box = (slice(a1, a2 + 1), slice(z1, z2 + 1))
        weight = 1.0 / np.sqrt(count[box])
        u, v, t = (np.sum(w[box] * weight, axis=0) * dln / _C_DELTA
                   for w in (wu, wv, wt))
        envelope = np.abs(u) ** 2 + np.abs(v) ** 2
        packets.append({"ia": int(ia), "iz": int(iz), "z1": int(z1), "z2": int(z2),
                        "peak_power": float(top) * _ZV_POWER,
                        "fwhm_levels": _fwhm(envelope, int(iz - z1)),
                        **_quantities(u, v, t)})
    return packets


def _walk(line, i, floor):
    """Indices (lo, hi) reached from i along line while the value stays >=
    floor and does not rise again (ZV01 Sect. 2.3: "until it drops to a value
    1/4 S(a_max,z_max) or starts rising again"; the ends are the last indices
    kept; along the two axes through the maximum, a rectangle: UNVERIFIED)."""
    lo = i
    while lo > 0 and floor <= line[lo - 1] <= line[lo]:
        lo -= 1
    hi = i
    while hi < line.size - 1 and floor <= line[hi + 1] <= line[hi]:
        hi += 1
    return lo, hi


def _fwhm(envelope, i):
    """Levels around i where envelope >= half its value at i."""
    half = envelope[i] / 2
    lo = i
    while lo > 0 and envelope[lo - 1] >= half:
        lo -= 1
    hi = i
    while hi < envelope.size - 1 and envelope[hi + 1] >= half:
        hi += 1
    return hi - lo + 1


def _quantities(u, v, t):
    """Packet quantities from the analytic reconstructions u, v (m/s) and
    t (T'/T): the "sonde_bands" names, Stokes from the analytic signals."""
    i = 0.5 * float(np.mean(np.abs(u) ** 2 + np.abs(v) ** 2))
    d = 0.5 * float(np.mean(np.abs(u) ** 2 - np.abs(v) ** 2))
    cross = u * np.conj(v)
    p = float(np.mean(cross.real))
    q = float(np.mean(cross.imag))
    pol = np.sqrt(d * d + p * p + q * q) / i if i > 0 else np.nan
    theta = 0.5 * np.arctan2(p, d)
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = 0.5 * np.arcsin(np.clip(q / (pol * i), -1.0, 1.0))
        ratio = float(np.abs(1.0 / np.tan(xi))) if xi != 0 else np.inf
    u_par = (u * np.cos(theta) + v * np.sin(theta)).real
    return {"temperature_variance": float(np.mean(t.real ** 2)),
            "wind_variance": float(np.mean(u.real ** 2 + v.real ** 2)),
            "stokes_i": i, "stokes_d": d, "stokes_p": p, "stokes_q": q,
            "degree_of_polarisation": pol,
            "major_axis_angle": float(np.degrees(theta)),
            "axial_ratio": ratio,
            "rotary_anticlockwise": float(np.mean(np.abs(u + 1j * v) ** 2)) / 4,
            "rotary_clockwise": float(np.mean(np.abs(u - 1j * v) ** 2)) / 4,
            "parallel_wind_temperature_covariance": float(np.mean(u_par * t.imag))}


_KEYS = {"wavenumber_level": "wavenumber", "packet_altitude": "altitude",
         "vertical_extent": "extent"}


def _assemble(ds, var, names, found, analysed, opt, lam):
    n_prof = analysed.size
    per = np.bincount([f["profile"] for f in found], minlength=n_prof)
    n_pack = max(int(per.max()) if per.size else 0, 1)
    slot = np.zeros(n_prof, dtype=int)
    index = []
    for f in found:
        index.append((f["profile"], slot[f["profile"]]))
        slot[f["profile"]] += 1
    dims = ("profile", "packet")
    result = xr.Dataset()
    for key, (long_name, units) in _DESCRIPTIONS.items():
        values = np.full((n_prof, n_pack), np.nan)
        for (p, k), f in zip(index, found):
            values[p, k] = f[_KEYS.get(key, key)]
        result[key] = (dims, values.astype(np.float32),
                       {"long_name": long_name, "units": units})
    wave_flag = np.full((n_prof, n_pack), _NOT_ANALYSED, dtype=np.uint16)
    level = np.zeros((n_prof, n_pack), dtype=int)
    bottom = np.full((n_prof, n_pack), np.nan)
    top = np.full((n_prof, n_pack), np.nan)
    for (p, k), f in zip(index, found):
        wave_flag[p, k] = _FILLED if f["filled"] else 0
        level[p, k], bottom[p, k], top[p, k] = f["level"], f["bottom"], f["top"]
    result["wave_flag"] = (dims, wave_flag, {
        "long_name": "wave flags (bit mask)",
        "flag_masks": np.array([_FILLED, _NOT_ANALYSED], dtype=np.uint16),
        "flag_meanings": "input_missing_or_filled not_analysed",
        "comment": "not_analysed: an empty packet slot (no packet)"})
    result["n_packets"] = ("profile", per.astype(np.int16),
                           {"long_name": "packets found in the profile"})
    result["analysed"] = ("profile", analysed,
                          {"long_name": "profile long enough to analyse"})
    rows = np.arange(n_prof)[:, None]
    for name in ("latitude", "longitude", "time"):
        if name in ds:
            values = ds[name].transpose("profile", "level").values[rows, level]
            values = np.where(wave_flag == _NOT_ANALYSED,
                              np.array("NaT" if values.dtype.kind == "M" else np.nan,
                                       dtype=values.dtype), values)
            result[name] = (dims, values, dict(ds[name].attrs))
    result = result.assign_coords(packet_bottom=(dims, bottom),
                                  packet_top=(dims, top))
    for name in ("packet_bottom", "packet_top"):
        result[name].attrs.update(units="km", comment="heights over which the "
                                  "packet was reconstructed (ZV01 z1, z2)")
    for name in ("flight_id", "platform_id", "platform_name", "start_time"):
        if name in ds and ds[name].dims == ("profile",):
            result[name] = ds[name]
    result.attrs.update({
        "format": "wave_record", "preset": "zink01",
        "detrending": ds[names[0]].attrs.get("detrending", ""),
        "analysis": json.dumps({
            "preset": "zink01", "variable": var,
            "power_threshold_m2s2": float(opt["power_threshold"]),
            "boundary_fraction": float(opt["boundary_fraction"]),
            "wavelengths_km": [round(float(x), 6) for x in lam],
            "omega0": OMEGA0, "min_levels": MIN_LEVELS,
            "curate_version": __version__}),
        "comment": "latitude, longitude and time at each packet's power maximum."
                   + _STOKES_NOTE})
    return result
