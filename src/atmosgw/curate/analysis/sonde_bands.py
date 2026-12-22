"""The ``"sonde_bands"`` preset of ``analyse_waves``: band-averaged wave
measurements in detrended radiosonde profiles, after Allen & Vincent (1995,
JGR 100, 1327, https://doi.org/10.1029/94JD02688) and Wang, Geller & Alexander
(2005, JAS 62, 125, https://doi.org/10.1175/JAS-3364.1), with the Stokes
parameters of Eckermann & Vincent (1989, https://doi.org/10.1007/BF00874472) and
the rotary decomposition of Vincent (1984,
https://doi.org/10.1016/0021-9169(84)90137-5). Signal processing only:
intrinsic frequency, direction, upward fraction and energies are for
``wave_parameters`` ([C-R11]).
Equations: docs/theory.md C-R9, C-R10. New (no MATLAB version); PRELIMINARY.
"""

import json

import numpy as np
import xarray as xr
from scipy.signal import hilbert

from atmosgw.curate import __version__
from atmosgw.curate.analysis.detrend import (
    BAND_TOLERANCE_KM,
    REGULAR_GRID_TOLERANCE,
    _heights,
    _spread,
)
from atmosgw.curate.data import states

WINDS = ("eastward_wind", "northward_wind")
MIN_LEVELS = 8  # fewer levels in a band: not analysed
_NOT_ANALYSED, _FILLED = 32, 8  # wave_flag bits (as analyse_waves)
_NO_WIND = 1024  # wave_flag bit: winds given but not analysed (T results kept)

_DESCRIPTIONS = {
    "temperature_variance": (
        "band mean of (T'/T_background)^2, the normalised temperature variance "
        "(Wang et al. 2005 eq. 2 without g^2/2N^2)", "1"),
    "wavenumber_level": (
        "energy-weighted mean vertical wavenumber of the normalised temperature "
        "spectrum, 1/wavelength (Wang et al. 2005)", "km-1"),
    "wind_variance": ("band mean of u'^2 + v'^2", "m2 s-2"),
    "stokes_i": ("Stokes I from the one-sided spectra U, V of u', v' "
                 "(wavenumber 0 excluded): sum of |U|^2 + |V|^2, scaled so that "
                 "I is the band variance of u' and v'", "m2 s-2"),
    "stokes_d": ("Stokes D: sum of |U|^2 - |V|^2 (scaled as I)", "m2 s-2"),
    "stokes_p": ("Stokes P: sum of 2 Re(U conj(V)) (scaled as I)", "m2 s-2"),
    "stokes_q": ("Stokes Q: sum of 2 Im(U conj(V)) (scaled as I); positive: the "
                 "wind vector turns anticlockwise with increasing height",
                 "m2 s-2"),
    "degree_of_polarisation": ("sqrt(D^2 + P^2 + Q^2) / I", "1"),
    "major_axis_angle": ("orientation of the hodograph's major axis, "
                         "0.5 atan2(P, D), anticlockwise from east, (-90, 90]; "
                         "the propagation direction is this or this + 180",
                         "degree"),
    "axial_ratio": ("major / minor axis of the hodograph, 1 / |tan(xi)| with "
                    "xi = 0.5 asin(Q / (d I)); inf for a line", "1"),
    "rotary_anticlockwise": ("variance of the wind turning anticlockwise with "
                             "increasing height", "m2 s-2"),
    "rotary_clockwise": ("variance of the wind turning clockwise with "
                         "increasing height", "m2 s-2"),
    "parallel_wind_temperature_covariance": (
        "band mean of u_par * H(T'/T_background): u_par the wind along "
        "major_axis_angle, H the Hilbert transform in height (scipy: cos -> "
        "sin); its sign resolves the 180-degree ambiguity", "m s-1"),
}


def analyse_sonde_bands(ds, var, matlab_compat, say, options):
    """See analyse_waves (preset "sonde_bands")."""
    if matlab_compat:
        raise ValueError("'sonde_bands' has no MATLAB version: matlab_compat=True "
                         "does not apply.")
    if options:
        raise TypeError(f"'sonde_bands' has no options; got {sorted(options)}.")
    var = var or "temperature"
    if ds.attrs.get("format") != "profile":
        raise ValueError("'sonde_bands' needs profiles (grid_trajectories of the "
                         "sondes), detrended with a band preset.")
    pert, back = f"{var}_perturbation", f"{var}_background"
    for name in (pert, back):
        if name not in ds:
            raise ValueError(f"{name} is not in the Dataset: detrend first, with a "
                             "band preset (e.g. 'wang05').")
    bands = _bands_of(ds[pert], pert)
    winds = [f"{w}_perturbation" for w in WINDS]
    have_wind = all(w in ds for w in winds)
    if have_wind:
        for w in winds:
            if _bands_of(ds[w], w) != bands:
                raise ValueError(f"{w} was detrended with other bands than {pert}.")
    dims = ("profile", "level")
    alt = np.asarray(_heights(ds, dims), dtype=np.float64)
    tp = ds[pert].transpose(*dims).values.astype(np.float64)
    tb = ds[back].transpose(*dims).values.astype(np.float64)
    filled_bit = states.state("filled").bit
    filled = np.zeros(tp.shape, dtype=bool)  # T or (if analysed) winds filled
    for name in (pert, *(winds if have_wind else ())):
        if f"{name}_flag" in ds:
            filled |= (ds[f"{name}_flag"].transpose(*dims).values
                       & filled_bit) > 0
    up = vp = None
    if have_wind:
        up, vp = (ds[w].transpose(*dims).values.astype(np.float64) for w in winds)
    n_prof, n_band = tp.shape[0], len(bands)
    say(f"--> sonde_bands: {n_prof} profiles x {n_band} bands, winds {have_wind}")
    out = {k: np.full((n_prof, n_band), np.nan) for k in _DESCRIPTIONS}
    wave_flag = np.zeros((n_prof, n_band), dtype=np.uint16)
    middle = np.zeros((n_prof, n_band), dtype=int)
    for b, (lo, hi) in enumerate(bands):
        inside = (alt >= lo - BAND_TOLERANCE_KM) & (alt <= hi + BAND_TOLERANCE_KM)
        for p in range(n_prof):
            idx = np.flatnonzero(inside[p])
            middle[p, b] = idx[idx.size // 2] if idx.size else 0
            t_hat = tp[p, idx] / tb[p, idx]
            if idx.size < MIN_LEVELS or not np.all(np.isfinite(t_hat)):
                wave_flag[p, b] |= _NOT_ANALYSED
                continue
            if np.any(filled[p, idx]):
                wave_flag[p, b] |= _FILLED
            steps = np.diff(alt[p, idx])
            if not np.all(steps > 0):
                raise ValueError("'sonde_bands' needs strictly ascending "
                                 "levels: reverse the level dimension first.")
            if not abs(_spread(steps)) < REGULAR_GRID_TOLERANCE:
                raise ValueError(
                    "'sonde_bands' needs evenly spaced levels, but the steps "
                    f"vary by {100 * abs(_spread(steps)):.2g} % in a band: use "
                    "sondes gridded by grid_trajectories.")
            dz = float(np.mean(steps))
            out["temperature_variance"][p, b] = np.mean(t_hat ** 2)
            out["wavenumber_level"][p, b] = _mean_wavenumber(t_hat, dz)
            if have_wind:
                u, v = up[p, idx], vp[p, idx]
                if np.all(np.isfinite(u)) and np.all(np.isfinite(v)):
                    for key, value in _hodograph(u, v, t_hat).items():
                        out[key][p, b] = value
                else:
                    wave_flag[p, b] |= _NO_WIND
    return _assemble(ds, var, pert, bands, out, wave_flag, middle, have_wind)


def _bands_of(da, name):
    """The bands (km) of the detrend step that used band windows."""
    record = json.loads(da.attrs.get("detrending", "{}"))
    for step in record.get("steps", []):
        if "bands_km" in step:
            return [tuple(b) for b in step["bands_km"]]
    raise ValueError(f"{name} was not detrended with band windows: use a band "
                     "preset such as detrend(ds, 'wang05').")


def _mean_wavenumber(x, dz):
    """Energy-weighted mean wavenumber (km^-1) of the periodogram of x,
    wavenumber 0 excluded."""
    power = np.abs(np.fft.rfft(x))[1:] ** 2
    if x.size % 2 == 0:  # (one-sided: the Nyquist bin has no partner, as _hodograph)
        power[-1] /= 2
    m = np.fft.rfftfreq(x.size, dz)[1:]
    return float(np.sum(m * power) / np.sum(power)) if power.sum() > 0 else np.nan


def _hodograph(u, v, t_hat):
    """Stokes parameters, hodograph shape, rotary variances and the ambiguity
    covariance of one band (wavenumber 0 excluded)."""
    n = u.size
    big_u, big_v = np.fft.rfft(u)[1:], np.fft.rfft(v)[1:]
    if n % 2 == 0:  # (the Nyquist term counts once, not twice)
        big_u[-1] /= np.sqrt(2.0)
        big_v[-1] /= np.sqrt(2.0)
    scale = 2.0 / n ** 2  # (Parseval: I is then the band variance of u and v)
    cross = big_u * np.conj(big_v)
    i = scale * float(np.sum(np.abs(big_u) ** 2 + np.abs(big_v) ** 2))
    d = scale * float(np.sum(np.abs(big_u) ** 2 - np.abs(big_v) ** 2))
    p = scale * float(2 * np.sum(cross.real))
    q = scale * float(2 * np.sum(cross.imag))
    pol = np.sqrt(d * d + p * p + q * q) / i if i > 0 else np.nan
    theta = 0.5 * np.arctan2(p, d)
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = 0.5 * np.arcsin(np.clip(q / (pol * i), -1.0, 1.0))
        ratio = float(np.abs(1.0 / np.tan(xi))) if xi != 0 else np.inf
    w = np.fft.fft(u + 1j * v)
    power = np.abs(w) ** 2 / n ** 2  # (Parseval: sums to the mean of |w|^2)
    half = n // 2
    if n % 2 == 0:
        anti = power[1:half].sum() + power[half] / 2
        clock = power[half + 1:].sum() + power[half] / 2
    else:
        anti, clock = power[1:half + 1].sum(), power[half + 1:].sum()
    u_par = u * np.cos(theta) + v * np.sin(theta)
    return {"wind_variance": float(np.mean(u * u + v * v)),
            "stokes_i": i, "stokes_d": d, "stokes_p": p, "stokes_q": q,
            "degree_of_polarisation": pol,
            "major_axis_angle": float(np.degrees(theta)),
            "axial_ratio": ratio,
            "rotary_anticlockwise": float(anti), "rotary_clockwise": float(clock),
            "parallel_wind_temperature_covariance": float(
                np.mean(u_par * np.imag(hilbert(t_hat))))}


def _assemble(ds, var, pert, bands, out, wave_flag, middle, have_wind):
    pb = ("profile", "band")
    rows = np.arange(middle.shape[0])[:, None]
    result = xr.Dataset()
    for key, values in out.items():
        if not have_wind and key not in ("temperature_variance", "wavenumber_level"):
            continue
        long_name, units = _DESCRIPTIONS[key]
        result[key] = (pb, values.astype(np.float32),
                       {"long_name": long_name, "units": units})
    result["wave_flag"] = (pb, wave_flag, {
        "long_name": "wave flags (bit mask)",
        "flag_masks": np.array([_FILLED, _NOT_ANALYSED, _NO_WIND],
                               dtype=np.uint16),
        "flag_meanings": "input_missing_or_filled not_analysed wind_not_analysed",
        "comment": "input_missing_or_filled: temperature or (if given) wind "
                   "filled in the band; wind_not_analysed: winds given but not "
                   "finite throughout the band (temperature results kept)"})
    for name in ("latitude", "longitude", "time"):
        if name in ds:
            values = ds[name].transpose("profile", "level").values[rows, middle]
            result[name] = (pb, values, dict(ds[name].attrs))
    result = result.assign_coords(
        band_bottom=("band", np.array([b[0] for b in bands])),
        band_top=("band", np.array([b[1] for b in bands])))
    result["band_bottom"].attrs.update(units="km")
    result["band_top"].attrs.update(units="km")
    for name in ("flight_id", "platform_id", "platform_name", "start_time"):
        if name in ds and ds[name].dims == ("profile",):
            result[name] = ds[name]
    result.attrs.update({
        "format": "wave_record", "preset": "sonde_bands",
        "detrending": ds[pert].attrs.get("detrending", ""),
        "analysis": json.dumps({"preset": "sonde_bands", "variable": var,
                                "winds": have_wind, "min_levels": MIN_LEVELS,
                                "curate_version": __version__}),
        "comment": "latitude, longitude and time at each band's middle level"})
    return result
