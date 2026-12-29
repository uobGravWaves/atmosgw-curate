"""The ``"trajectory_wavelet"`` preset of ``analyse_waves``: u', v', w' (and T')
along a balloon flight or an aircraft leg, as complex wavelet coefficients per
(flight, sample, scale). Signal processing only: cospectra, momentum flux and
energies are ``wave_parameters`` (``parameters.trajectory``) [C-R17], [C-R18].

Balloons (quasi-Lagrangian; Loon) follow Green et al. (2024,
https://doi.org/10.1029/2023JD039927), Sect. 2, and their published notebooks
(2_data_gaps, 5_interptime_processing, calculate_segment_fluxes; Google Drive
folder "momentum_flux_paper" given in the paper): passive-drift segments
(``acs`` and ``propeller_on`` zero) of at least 2 days, dropped if over 20 %
of their u, v or altitude is missing; GPS spikes removed (a jump of over 2 m
s-1 in u or v, or 100 m in altitude, reversed at the next sample, is set to
the previous value); non-isopycnal motion cut as in their notebook 2: where
the 1 h running-mean altitude changes faster than 1000 m in 4 h, and within 2 h
either side its range exceeds 1000 m, those samples are dropped; a regular
2-minute grid (PCHIP, across any gap); altitude, u and v linearly detrended
per segment, the centred time difference of altitude the balloon's vertical
velocity (isopycnal: ``wave_parameters`` scales it to isentropes); periods 10
min to 1 day; coefficients of w below 3x the noise of a 2.5 m GPS altitude
error zeroed; 2 h removed at each segment end. Not repeated: their 78 hand-made
cuts and their screen of u and v against noise (under 5 % on fluxes here).

Aircraft (FAAM, IAGOS: fast platforms, so the signal is spatial): straight
and level legs (heading of 5 km chords within 2 degrees, altitude within 30 m
of the leg's start; at least 50 km), a regular 1 km
distance grid (samples closer than half a grid step, e.g. FAAM at 1 Hz, are
averaged over each grid cell, so that scales below 2 km do not alias into the
band, and the coefficients divided by the cell mean's response sinc(step /
wavelength), 0.94 at 5 km; otherwise linear; gaps in a variable of up to
``max_gap_km``, 2 km, bridged linearly; a longer gap splits that
variable's leg into pieces
analysed on their own if at least ``min_leg_km`` long, else NaN, so patchy w
is not filled across; of samples repeating a position only the first is used,
and a leg with positions mostly over ``max_gap_km`` apart is left out: many
IAGOS flights of 1994-2001, with positions held for several samples), each piece
linearly detrended, wavelengths 5-200 km (UNVERIFIED band), coefficients within
the cone of influence
(0.93 x wavelength of a leg end, Torrence and Compo 1998 Sect. 3g for the
omega0 = 4 Morlet) set to NaN. w is FAAM's measured ``upward_wind``; IAGOS has
none (variances only).

The leg thresholds and gap limit are choices, tested on 27 FAAM TEAMx flights
(July-August 2025) only: against roll angle and pressure altitude they keep
88 % of straight, level distance (3 degrees: 94 %). Campaign-mean absolute flux
is insensitive to 3-5 degrees or 60 m; a 15 m altitude limit lowers the median
flux by 17 %. Gap limits of 1-5 km make little difference there. The longest
usable wavelength is about half the leg length: a 100 km leg gives nothing
beyond about 54 km. In the FAAM test (legs up to 147 km) nothing remains at
80 km, and 21 % of leg distance is usable at 40 km (docs/validation.md).

The transform is ndst at c = omega0 / (2 pi), omega0 = 4 (Green et al.): its
1-D voice is an analytic Morlet, normalised so that a sinusoid of amplitude A
has |W| = A at its voice (as ``zink01``). Scales are 8 per octave.
New (no MATLAB version); established (balloons checked sample by sample
against Green et al.'s own fluxes, docs/validation.md); interfaces may change.
"""

import json
import warnings
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import xarray as xr
from ndst import ndst
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator

from atmosgw.curate import __version__
from atmosgw.curate.geodesy import azimuth, haversine

OMEGA0 = 4.0  # Morlet centre (Green et al. 2024 Sect. 2)
VOICES_PER_OCTAVE = 8
# <u'w'> = sum_j Re(W_u W_w*) dln / (2 K2) for this normalisation [C-R17]
COSPECTRUM_K2 = quad(lambda x: np.exp(-(x - OMEGA0) ** 2) / x, 1e-6, 40.0,
                     limit=200)[0]
BALLOON = {"step_s": 120.0, "min_period_s": 600.0, "max_period_s": 86400.0,
           "min_segment_s": 2 * 86400.0, "max_gap_s": np.inf, "edge_s": 7200.0,
           "max_missing_fraction": 0.2, "wind_spike": 2.0, "altitude_spike_m": 100.0,
           "jump_m": 1000.0, "jump_time_s": 4 * 3600.0, "jump_mean_s": 3600.0,
           "altitude_noise_m": 2.5, "noise_factor": 3.0}
AIRCRAFT = {"step_km": 1.0, "min_wavelength_km": 5.0, "max_wavelength_km": 200.0,
            "min_leg_km": 50.0, "max_gap_km": 2.0, "max_heading_change": 2.0,
            "max_altitude_change_m": 30.0, "chord_km": 5.0}
BALLOON_INSTRUMENTS = ("Loon",)
COI_PER_WAVELENGTH = np.sqrt(2) * (OMEGA0 + np.sqrt(2 + OMEGA0 ** 2)) / (4 * np.pi)
_NOT_ANALYSED = 32  # wave_flag bit (as analyse_waves)
WINDS = ("eastward_wind", "northward_wind")


def analyse_trajectory_wavelet(ds, options, say):
    """See analyse_waves (preset "trajectory_wavelet")."""
    if ds.attrs.get("format") != "trajectory":
        raise ValueError("'trajectory_wavelet' needs a trajectory Dataset as "
                         "load_trajectories returns it (not detrended).")
    platform = options.pop("platform", None) or (
        "balloon" if ds.attrs.get("instrument") in BALLOON_INSTRUMENTS else "aircraft")
    if platform not in ("balloon", "aircraft"):
        raise ValueError("platform must be 'balloon' or 'aircraft'.")
    defaults = BALLOON if platform == "balloon" else AIRCRAFT
    unknown = set(options) - set(defaults)
    if unknown:
        raise TypeError(f"'trajectory_wavelet' ({platform}) has no option(s) "
                        f"{sorted(unknown)}; it has: {', '.join(defaults)}")
    opt = {**defaults, **options}
    missing = [n for n in ("time", "latitude", "longitude", "altitude", *WINDS)
               if n not in ds]
    if missing:
        raise ValueError(f"{', '.join(missing)} not in the Dataset.")
    if platform == "balloon":
        return _balloons(ds, opt, say)
    return _aircraft(ds, opt, say)


# balloons


def _balloons(ds, opt, say):
    step = float(opt["step_s"])
    periods = _geometric(opt["min_period_s"], opt["max_period_s"])
    for name in ("acs", "propeller_on"):
        if name not in ds:
            warnings.warn(f"{name} not in the Dataset (load it with "
                          f"additional_vars=['acs', 'propeller_on']): manoeuvres "
                          "are not cut out.", UserWarning, stacklevel=4)
    noise = _noise_per_scale(periods, step, float(opt["altitude_noise_m"]))
    rows = []
    for k in range(ds.sizes["flight"]):
        f = ds.isel(flight=k)
        t = _seconds(f["time"].values)
        x = {n: np.asarray(f[n].values, dtype=float)
             for n in ("latitude", "longitude", "altitude", *WINDS)}
        x["pressure"] = (np.asarray(f["pressure"].values, dtype=float)
                         if "pressure" in f else np.full(t.shape, np.nan))
        x["temperature"] = (np.asarray(f["temperature"].values, dtype=float)
                            if "temperature" in f else np.full(t.shape, np.nan))
        passive = np.ones(t.shape, dtype=bool)
        for name in ("acs", "propeller_on"):
            if name in f:
                passive &= np.asarray(f[name].values, dtype=float) == 0
        ok = np.isfinite(x["altitude"])
        for n in ("latitude", "longitude", *WINDS):
            ok &= np.isfinite(x[n])
        segments = []
        for run in _runs(passive & np.isfinite(t), passive, t,
                         float(opt["max_gap_s"])):
            # (Green et al.: a segment with over 20 % missing u, v or altitude
            # dropped; the rest bridged)
            if (1 - ok[run].mean() > opt["max_missing_fraction"]
                    or ok[run].sum() < 4):
                continue
            run = run[ok[run]]
            if t[run][-1] - t[run][0] < opt["min_segment_s"]:
                continue
            raw = {n: v[run].copy() for n, v in x.items()}
            for n in WINDS:
                _despike(raw[n], float(opt["wind_spike"]))
            _despike(raw["altitude"], float(opt["altitude_spike_m"]) / 1e3)
            grid_t, grid = _regrid_time(t[run], raw, step)
            for piece in _cut_jumps(grid["altitude"], step, opt):
                if piece.stop - piece.start < opt["min_segment_s"] / step:
                    continue
                segments.append((grid_t[piece],
                                 {n: v[piece] for n, v in grid.items()}))
        rows.append(segments)
    n_seg = sum(len(r) for r in rows)
    say(f"--> trajectory_wavelet: {n_seg} balloon segments in {len(rows)} flights, "
        f"{periods.size} periods {periods[0]:.0f}-{periods[-1]:.0f} s")
    out = []
    for segments in rows:
        flight = []
        for number, (gt, g) in enumerate(segments, start=1):
            zeta = _detrend(g["altitude"] * 1e3)  # m
            w = np.gradient(zeta, step)  # isopycnal vertical velocity, m s-1
            coef = {"eastward_wind": _transform(_detrend(g["eastward_wind"]), step,
                                                periods),
                    "northward_wind": _transform(_detrend(g["northward_wind"]), step,
                                                 periods),
                    "upward_velocity": _transform(w, step, periods)}
            # (Green et al.: |W_w| below 3x the GPS noise zeroed)
            floor = opt["noise_factor"] * noise[:, None]
            coef["upward_velocity"][np.abs(coef["upward_velocity"]) < floor] = 0
            edge = int(round(opt["edge_s"] / step))
            keep = np.zeros(gt.size, dtype=bool)
            keep[edge:gt.size - edge] = True
            for c in coef.values():
                c[:, ~keep] = np.nan
            flight.append(dict(time=gt, segment=number, keep=keep, coef=coef,
                               **{n: g[n] for n in ("latitude", "longitude",
                                                     "altitude", "pressure",
                                                     "temperature")}))
        out.append(flight)
    scale = ("period", periods, {"units": "s", "long_name": "Morlet period of the "
                                 "voice"})
    return _assemble(ds, out, scale, "balloon", opt, step, "s")


def _runs(ok, passive, t, max_gap):
    """Index arrays of the ok samples, broken where a manoeuvre (not passive)
    lies between two of them or the time step exceeds max_gap or is not
    positive; missing values in between are bridged (as transmission gaps)."""
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return []
    manoeuvres = np.cumsum(~passive)
    dt = np.diff(t[idx])
    breaks = np.flatnonzero((dt > max_gap) | (dt <= 0)
                            | (np.diff(manoeuvres[idx]) > 0)) + 1
    return [part for part in np.split(idx, breaks) if part.size >= 4]


def _despike(x, threshold):
    """Green et al. Sect. 2: a jump over threshold followed by one over threshold
    of the other sign: the value set to the previous one (in place)."""
    for i in range(1, x.size - 1):
        d1, d2 = x[i] - x[i - 1], x[i + 1] - x[i]
        if abs(d1) > threshold and abs(d2) > threshold and d1 * d2 < 0:
            x[i] = x[i - 1]


def _regrid_time(t, raw, step):
    """Values on a regular grid of step s inside [t0, t1]: PCHIP (altitude, winds;
    Green et al.: no overshoots, unlike a cubic spline), linear (positions,
    pressure, temperature)."""
    gt = np.arange(np.ceil(t[0] / step) * step, t[-1] + 1e-6, step)
    out = {}
    for n, v in raw.items():
        if n in ("altitude", *WINDS):
            out[n] = PchipInterpolator(t, v)(gt)
        elif n == "longitude":
            out[n] = (np.interp(gt, t, np.rad2deg(np.unwrap(np.deg2rad(v)))) + 180) \
                % 360 - 180
        else:
            good = np.isfinite(v)
            out[n] = (np.interp(gt, t[good], v[good]) if good.sum() > 1
                      else np.full(gt.shape, np.nan))
    return gt, out


def _cut_jumps(alt_km, step, opt):
    """Slices left after cutting non-isopycnal motion (Green et al., notebook 2,
    flag_largedz): the jump_mean_s running mean of altitude; runs of samples where
    its rate exceeds jump_m per jump_time_s, widened by jump_time_s / 2 either
    side, are dropped if the running mean's range over them exceeds jump_m."""
    z = alt_km * 1e3
    n = max(int(round(opt["jump_mean_s"] / step)) // 2 * 2 + 1, 3)  # (odd)
    if z.size < 2 * n:
        return [slice(0, z.size)]
    # (running mean; shorter windows at the ends, as theirs)
    c = np.concatenate([[0.0], np.cumsum(z)])
    i = np.arange(z.size)
    lo = np.maximum(i - n // 2, 0)
    hi = np.minimum(i + n // 2 + 1, z.size)
    mean = (c[hi] - c[lo]) / (hi - lo)
    rate = np.gradient(mean, step)
    limit = opt["jump_m"] / opt["jump_time_s"]
    sign = np.where(rate > limit, 1, np.where(rate < -limit, -1, 0))
    half = int(round(opt["jump_time_s"] / 2 / step))
    bad = np.zeros(z.size, dtype=bool)
    edges = np.flatnonzero(np.diff(np.r_[0, sign != 0, 0].astype(int)))
    for a, b in zip(edges[::2], edges[1::2]):
        w0, w1 = max(a - half, 0), min(b + half, z.size)
        if np.ptp(mean[w0:w1]) > opt["jump_m"]:
            bad[w0:w1] = True
    edges = np.flatnonzero(np.diff(np.r_[0, (~bad).astype(int), 0]))
    return [slice(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


# aircraft


def _aircraft(ds, opt, say):
    step = float(opt["step_km"])
    lengths = _geometric(opt["min_wavelength_km"], opt["max_wavelength_km"])
    names = [n for n in (*WINDS, "upward_wind", "temperature") if n in ds]
    out = []
    n_leg = 0
    for k in range(ds.sizes["flight"]):
        f = ds.isel(flight=k)
        t = _seconds(f["time"].values)
        lat = np.asarray(f["latitude"].values, dtype=float)
        lon = np.asarray(f["longitude"].values, dtype=float)
        alt = np.asarray(f["altitude"].values, dtype=float)
        ok = np.isfinite(t) & np.isfinite(lat) & np.isfinite(lon) & np.isfinite(alt)
        idx = np.flatnonzero(ok)
        flight = []
        if idx.size > 2:
            d = np.r_[0.0, np.cumsum(haversine(lat[idx[:-1]], lon[idx[:-1]],
                                               lat[idx[1:]], lon[idx[1:]]))]
            moved = np.r_[True, np.diff(d) > 0]  # (repeated positions: the first)
            idx, d = idx[moved], d[moved]
            for leg in _legs(d, lat[idx], lon[idx], alt[idx], opt):
                sel = idx[leg]
                dd = d[leg]
                # (positions mostly further apart than max_gap_km: nothing to analyse)
                if (dd[-1] - dd[0] < opt["min_leg_km"]
                        or np.median(np.diff(dd)) > opt["max_gap_km"]):
                    continue
                gd = np.arange(dd[0], dd[-1] + 1e-9, step)
                # (samples finer than the grid: cell means, not point samples)
                average = np.median(np.diff(dd)) < step / 2
                g = {"time": np.interp(gd, dd, t[sel]),
                     "latitude": np.interp(gd, dd, lat[sel]),
                     "longitude": (np.interp(gd, dd, np.rad2deg(np.unwrap(
                         np.deg2rad(lon[sel])))) + 180) % 360 - 180,
                     "altitude": np.interp(gd, dd, alt[sel])}
                for n in ("pressure", "temperature", *names):
                    v = (np.asarray(f[n].values, dtype=float)[sel] if n in f
                         else np.full(sel.size, np.nan))
                    g[n] = _fill_short_gaps(gd, dd, v, opt["max_gap_km"], average)
                coef = {}
                for n in names:
                    key = "upward_velocity" if n == "upward_wind" else n
                    c = np.full((lengths.size, gd.size), np.nan + 0j)
                    # (each run of data without a long gap on its own, if long
                    # enough; cone of influence: NaN within 0.93 wavelength of
                    # a run end)
                    for run in _finite_runs(g[n]):
                        pos = gd[run] - gd[run][0]
                        if pos[-1] < opt["min_leg_km"]:
                            continue
                        part = _transform(_detrend(g[n][run]), step, lengths)
                        if average:  # (undo the cell mean's damping of each voice)
                            part = part / np.sinc(step / lengths)[:, None]
                        near = np.minimum(pos, pos[-1] - pos)[None, :] < (
                            COI_PER_WAVELENGTH * lengths[:, None])
                        part[near] = np.nan
                        c[:, run] = part
                    if np.isfinite(c).any():
                        coef[key] = c
                n_leg += 1
                flight.append(dict(time=g["time"], segment=len(flight) + 1,
                                   keep=np.ones(gd.size, dtype=bool), coef=coef,
                                   distance=gd, **{n: g[n] for n in (
                                       "latitude", "longitude", "altitude",
                                       "pressure", "temperature")}))
        out.append(flight)
    say(f"--> trajectory_wavelet: {n_leg} aircraft legs in {len(out)} flights, "
        f"{lengths.size} wavelengths {lengths[0]:.3g}-{lengths[-1]:.3g} km")
    scale = ("wavelength", lengths, {"units": "km", "long_name": "Morlet "
                                     "wavelength of the voice, along track"})
    return _assemble(ds, out, scale, "aircraft", opt, step, "km")


def _fill_short_gaps(gd, dd, v, max_gap, average=False):
    """v (at distances dd) on the grid gd, linear, or with average the mean of
    the good samples within half a grid step (linear where there are none); NaN
    inside gaps between good samples longer than max_gap (km) and outside the
    good samples."""
    good = np.isfinite(v)
    if good.sum() < 2:
        return np.full(gd.shape, np.nan)
    x, y = dd[good], v[good]
    out = np.interp(gd, x, y, left=np.nan, right=np.nan)
    if average and gd.size > 1:
        cell = np.floor((x - gd[0]) / (gd[1] - gd[0]) + 0.5).astype(int)
        inside = (cell >= 0) & (cell < gd.size)
        count = np.bincount(cell[inside], minlength=gd.size)
        total = np.bincount(cell[inside], y[inside], gd.size)
        out = np.where((count > 0) & np.isfinite(out), total / np.maximum(count, 1),
                       out)
    j = np.clip(np.searchsorted(x, gd), 1, x.size - 1)
    out[(x[j] - x[j - 1]) > max_gap] = np.nan
    return out


def _finite_runs(v):
    """Slices of consecutive finite values."""
    edges = np.flatnonzero(np.diff(np.r_[0, np.isfinite(v).astype(int), 0]))
    return [slice(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def _legs(d, lat, lon, alt, opt):
    """Straight and level legs (slices): the bearing of each chord_km chord within
    max_heading_change of the leg's first, altitude within max_altitude_change_m
    of the leg's first (thresholds: module docstring)."""
    half = opt["chord_km"] / 2
    a = np.clip(np.searchsorted(d, d - half), 0, d.size - 1)
    b = np.clip(np.searchsorted(d, d + half), 0, d.size - 1)
    bearing = azimuth(lat[a], lon[a], lat[b], lon[b])
    legs, start = [], 0
    for i in range(1, d.size + 1):
        if i < d.size:
            turn = abs((bearing[i] - bearing[start] + 180) % 360 - 180)
            climb = abs(alt[i] - alt[start]) * 1e3
            if turn <= opt["max_heading_change"] and climb <= opt[
                    "max_altitude_change_m"]:
                continue
        legs.append(slice(start, i))
        start = i
    return legs


# shared


def _geometric(lo, hi):
    """lo x 2^(j/8) up to hi (inclusive within rounding)."""
    n = int(np.floor(np.log2(hi / lo) * VOICES_PER_OCTAVE + 1e-9)) + 1
    return float(lo) * 2.0 ** (np.arange(n) / VOICES_PER_OCTAVE)


def _seconds(t):
    """datetime64 -> float seconds (NaN for NaT)."""
    t = np.asarray(t, dtype="datetime64[us]")
    out = t.astype("int64").astype(float) / 1e6
    out[np.isnat(t)] = np.nan
    return out


def _detrend(x):
    """x minus its least-squares line."""
    i = np.arange(x.size, dtype=float)
    return x - np.polyval(np.polyfit(i, x, 1), i)


def _transform(x, step, lengths):
    """Analytic Morlet coefficients [scale, sample] of x (ndst, c = omega0 / 2pi,
    zero-padded by 3 x the longest wavelet's e-folding each side)."""
    pad = int(np.ceil(3 * lengths[-1] * OMEGA0 / (2 * np.pi) / step))
    n = x.size + 2 * pad
    xp = np.concatenate([np.zeros(pad), np.asarray(x, dtype=float), np.zeros(pad)])
    st = ndst(xp, n * step / lengths, step, OMEGA0 / (2 * np.pi), "full", "noboost",
              "nozeromean")
    return np.asarray(st["ST"])[:, pad:pad + x.size].astype(np.complex128)


def _noise_per_scale(periods, step, sigma_m):
    """Standard deviation of |W| of the centred-difference velocity of white
    altitude noise sigma_m (m), per scale: sigma * sqrt(sum |h_j|^2) from the
    transform of the differenced unit impulse."""
    pad = int(np.ceil(3 * periods[-1] * OMEGA0 / (2 * np.pi) / step))
    n = 4 * pad + 1
    impulse = np.zeros(n)
    impulse[n // 2] = 1.0
    h = _transform(np.gradient(impulse, step), step, periods)
    return sigma_m * np.sqrt(np.sum(np.abs(h) ** 2, axis=1))


def _assemble(ds, flights, scale, platform, opt, step, step_units):
    n_flight = len(flights)
    n_sample = max((sum(s["time"].size for s in f) for f in flights), default=0)
    n_sample = max(n_sample, 1)
    scale_name, scale_values, scale_attrs = scale
    n_scale = scale_values.size
    names = sorted({n for f in flights for s in f for n in s["coef"]})

    def grid(key, dtype=float, fill=np.nan):
        out = np.full((n_flight, n_sample), fill, dtype=dtype)
        for k, f in enumerate(flights):
            i = 0
            for s in f:
                m = s["time"].size
                value = s.get(key)
                if key == "segment":
                    out[k, i:i + m] = s["segment"]
                elif value is not None:
                    out[k, i:i + m] = value
                i += m
        return out

    ts = ("flight", "sample")
    t = grid("time")
    time = np.full(t.shape, np.datetime64("NaT", "us"), dtype="datetime64[us]")
    good = np.isfinite(t)
    time[good] = (np.round(t[good] * 1e6).astype("int64")).astype("datetime64[us]")
    keep = grid("keep", dtype=bool, fill=False)
    flag = np.where(keep, 0, _NOT_ANALYSED).astype(np.uint16)
    result = xr.Dataset()
    for n in names:
        coef = np.full((n_flight, n_sample, n_scale), np.nan + 0j, dtype=np.complex64)
        for k, f in enumerate(flights):
            i = 0
            for s in f:
                m = s["time"].size
                if n in s["coef"]:
                    coef[k, i:i + m, :] = s["coef"][n].T
                i += m
        units = "K" if n == "temperature" else "m s-1"
        result[f"wavelet_{n}"] = (ts + ("scale",), coef, {
            "units": units, "long_name": f"Morlet coefficient of {n}' (|W| = "
            "amplitude of a sinusoid at its voice)" + (
                "; balloon: isopycnal (the balloon's own) vertical velocity"
                if n == "upward_velocity" and platform == "balloon" else "")})
    result["wave_flag"] = (ts, flag, {
        "long_name": "wave flags (bit mask)",
        "flag_masks": np.array([_NOT_ANALYSED], dtype=np.uint16),
        "flag_meanings": "not_analysed",
        "comment": "not_analysed: padding, or a segment end removed for edge effects"})
    result["segment"] = (ts, grid("segment", dtype=np.int16, fill=0), {
        "long_name": "segment (balloon) or leg (aircraft) within the flight, "
                     "1-based; 0 none"})
    coords = {"time": (ts, time, {"long_name": "time"}),
              "latitude": (ts, grid("latitude"), {"units": "degrees_north"}),
              "longitude": (ts, grid("longitude"), {"units": "degrees_east"}),
              "altitude": (ts, grid("altitude"), {"units": "km"}),
              scale_name: (("scale",), scale_values, scale_attrs)}
    if platform == "aircraft":
        coords["distance"] = (ts, grid("distance"), {"units": "km", "long_name":
                                                       "distance along the flight"})
    result = result.assign_coords(coords)
    for n in ("pressure", "temperature"):
        result[n] = (ts, grid(n), {"units": "hPa" if n == "pressure" else "K",
                                   "long_name": f"measured {n}, regridded"})
    for name in ("flight_id", "platform_id", "platform_name"):
        if name in ds and ds[name].dims == ("flight",):
            result[name] = ds[name]
    # provenance as the other presets: the loader's record carried over (as
    # loaded: instrument ... multiple_matches; its call arguments as
    # load_options), the input variables' attributes, ndst's version and commit
    from atmosgw.curate.analysis._waves_common import _ndst_commit
    try:
        ndst_version = version("ndst")
    except PackageNotFoundError:
        ndst_version = None
    for key in ("instrument", "product", "characterisation", "data", "preprocessing",
                "time_range", "source", "files_read", "source_versions",
                "files_not_found", "files_without_data", "multiple_matches"):
        if key in ds.attrs:
            result.attrs[key] = ds.attrs[key]
    if "options" in ds.attrs:
        result.attrs["load_options"] = ds.attrs["options"]
    inputs = {n: {k: (v.tolist() if isinstance(v, np.ndarray) else
                      v if isinstance(v, (str, int, float, bool)) else str(v))
                  for k, v in ds[n].attrs.items()}
              for n in ("latitude", "longitude", "time", "altitude", "pressure",
                        "temperature", *WINDS, "upward_wind", "acs", "propeller_on")
              if n in ds}
    result.attrs.update({
        "format": "wave_record", "format_version": 1, "preset": "trajectory_wavelet",
        "status": "established; interfaces may change",
        "platform": platform, "instrument": ds.attrs.get("instrument", ""),
        "analysis": json.dumps({
            "preset": "trajectory_wavelet", "platform": platform,
            "omega0": OMEGA0, "voices_per_octave": VOICES_PER_OCTAVE,
            "step": step, "step_units": step_units,
            "cospectrum_k2": COSPECTRUM_K2,
            "dln_scale": float(np.log(2) / VOICES_PER_OCTAVE),
            # (None: no limit, as max_gap_s for balloons; JSON has no infinity)
            **{k: float(v) if np.isfinite(v) else None for k, v in opt.items()},
            "input_variables": inputs,
            "ndst_version": ndst_version, "ndst_commit": _ndst_commit(),
            "atmosgw_curate_version": __version__,
            "curate_version": __version__}),
        "comment": "Complex coefficients (complex64; to_netcdf stores them as "
                   "_real and _imag parts). Cospectra, flux and energies: "
                   "wave_parameters."})
    return result
