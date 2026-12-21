"""Planetary-wave ("Hindley23") background for ``detrend(ds, "hindley23")``.

Method of the group's MATLAB ``pw_hindley_v2.m`` (C. Wright, after N. Hindley;
unpublished): at each fit time, latitude and height, zonal waves 1-9 and the mean
are fitted to temperature against longitude by least squares, with Gaussian weights
in latitude, height and time (full widths at half maximum ``fwhm``). Weights of
``MIN_WEIGHT`` or less are dropped and at least ``MIN_POINTS`` points are needed. The
coefficients are interpolated linearly to each observation. The normal equations
are built from the weighted sums of cos(k lon) and sin(k lon), k = 0-18, which give
the same matrix as MATLAB's products.

Differences from MATLAB: fits at the heights of the gridded data, not the mean
levels of the block of days loaded; fits with a condition number above
``MAX_CONDITION`` (too little longitude coverage) are NaN; double precision;
coefficients are placed at the centres of their latitude, height and time windows
(MATLAB: at the mean position of the data fitted, averaged over the block; up to
about 0.4 K different at 20-60 km, but that leaves the outermost 1-2 degrees of
latitude without a background). At the lowest and highest fit heights the window
is one-sided, so a fit there is the mean over data inside the profile and the
background is biased by the vertical gradient: 0.25 K for 0.5 K/km at the
outermost level with the default 2 km height FWHM, 0.13 K 0.5 km in, gone within
about 2 km (synthetic test, 2026-12-11). That is about 3 K at a tropospheric lapse
rate, so trim the lowest and highest 2 km of the fitted heights where the gradient
is large.

A day's data use the fits from 00:00 of that day to 00:00 of the next
(``interval_hours`` apart), each reaching ``_REACH`` x the time FWHM (about one
day) either side.
"""

import numpy as np
import xarray as xr

from atmosgw.curate.analysis._fit_threads import limited
from atmosgw.curate.data.select import profile_mean_times

# raise by one whenever a change here alters the fitted values: fit files
# (detrend save_fit) with another number are refused
FIT_VERSION = 2  # (1: the fits of load_limb_sounders(pw_fit=...), up to 0.18)

LATITUDES = np.arange(-90.0, 91.0, 2.0)
WAVES = np.arange(1, 10)
MIN_WEIGHT = 0.05
MIN_POINTS = 20
MAX_CONDITION = 100.0
DEFAULTS = {"fwhm": (4.0, 2.0, 1.0),  # degrees latitude, km, days
            "interval_hours": 24.0}

_N = WAVES.size
_DAY = np.timedelta64(86_400_000_000, "us")
# distance at which a Gaussian weight falls to MIN_WEIGHT, in FWHM
_REACH = np.sqrt(2 * np.log(1 / MIN_WEIGHT)) / 2.355


def check_options(options, instrument=None):
    """The fit options with defaults filled in, checked."""
    given = dict(options or {})
    unknown = set(given) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown options {sorted(unknown)} for 'hindley23'; known: "
                         f"{', '.join(DEFAULTS)}.")
    options = {**DEFAULTS, **given}
    fwhm = tuple(float(x) for x in options["fwhm"])
    if len(fwhm) != 3 or not all(np.isfinite(x) and x > 0 for x in fwhm):
        raise ValueError("hindley23: fwhm must be three positive numbers: degrees "
                         "latitude, km, days.")
    hours = float(options["interval_hours"])
    if not 0 < hours <= 24 or abs(24 / hours - round(24 / hours)) > 1e-9:
        raise ValueError("hindley23: interval_hours must divide 24 h exactly "
                         "(e.g. 24, 12, 6, 3).")
    return {"fwhm": fwhm, "interval_hours": hours}


@limited
def fit_waves(ds, times, heights, fwhm):
    """Fit waves to ds.temperature at each of times (datetime64) and heights (km).

    Returns a Dataset: cosine and sine (time, latitude, height, wave), mean
    (time, latitude, height).
    """
    lat, lon, alt, temp = (np.asarray(ds[n].values, dtype=float) for n in
                           ("latitude", "longitude", "altitude", "temperature"))
    ok = np.isfinite(lat + lon + alt + temp) & ~np.isnat(ds.time.values)
    lat, lon, alt, temp = lat[ok], lon[ok], alt[ok], temp[ok]
    days = (ds.time.values[ok] - times[0]) / _DAY  # from the first fit time
    std = np.asarray(fwhm) / 2.355
    reach = np.asarray(fwhm) * _REACH
    shape = (len(times), LATITUDES.size, len(heights))
    coefficients = np.full(shape + (2 * _N + 1,), np.nan)  # cos 1-9, sin 1-9, mean

    for i_time, day in enumerate((times - times[0]) / _DAY):
        near = np.flatnonzero(np.abs(days - day) < reach[2])
        near = near[np.argsort(alt[near], kind="stable")]  # (so heights are slices)
        t_lat, t_lon, t_alt, t_temp = lat[near], lon[near], alt[near], temp[near]
        w_time = (days[near] - day) ** 2 / (2 * std[2] ** 2)
        for i_lat, lat_0 in enumerate(LATITUDES):
            q = np.flatnonzero(np.abs(t_lat - lat_0) < reach[0])
            if q.size < MIN_POINTS:
                continue
            z, y = t_alt[q], t_temp[q]
            exponent = w_time[q] + (t_lat[q] - lat_0) ** 2 / (2 * std[0] ** 2)
            # cos(k lon), sin(k lon) as complex powers, k = 0-18
            powers = np.empty((q.size, 2 * _N + 1), dtype=complex)
            powers[:, 0] = 1
            step = np.exp(1j * np.deg2rad(t_lon[q]))
            for k in range(1, 2 * _N + 1):
                powers[:, k] = powers[:, k - 1] * step
            powers = powers.view(float)  # [points x (cos 0, sin 0, cos 1, ...)]
            first = np.searchsorted(z, heights - reach[1])
            last = np.searchsorted(z, heights + reach[1])
            used, sums, right = [], [], []
            for i_z in np.flatnonzero(last - first >= MIN_POINTS):
                s = slice(first[i_z], last[i_z])
                w = np.exp(-exponent[s] - (z[s] - heights[i_z]) ** 2
                           / (2 * std[1] ** 2))
                w[w <= MIN_WEIGHT] = 0
                if np.count_nonzero(w) < MIN_POINTS:
                    continue
                used.append(i_z)
                sums.append(w @ powers[s])
                right.append((w * y[s]) @ powers[s, :2 * _N + 2])
            if not used:
                continue
            matrix, vector = _normal_equations(np.array(sums), np.array(right))
            eigen = np.linalg.eigvalsh(matrix)
            good = eigen[:, 0] * MAX_CONDITION > eigen[:, -1]
            if not good.any():
                continue
            used = np.array(used)[good]
            coefficients[i_time, i_lat, used] = np.linalg.solve(
                matrix[good], vector[good][..., None])[..., 0]

    dims = ("time", "latitude", "height")
    return xr.Dataset(
        {"cosine": (dims + ("wave",), coefficients[..., :_N]),
         "sine": (dims + ("wave",), coefficients[..., _N:2 * _N]),
         "mean": (dims, coefficients[..., -1])},
        coords={"time": times, "latitude": LATITUDES, "height": heights,
                "wave": WAVES})


def _normal_equations(sums, right):
    """[fits x 19 x 19] and [fits x 19] from the sums of cos, sin (k lon) (and of
    those times temperature), using cos a cos b = (cos(a-b) + cos(a+b)) / 2 etc."""
    c, s = sums[:, 0::2], sums[:, 1::2]
    minus, plus = WAVES[:, None] - WAVES, WAVES[:, None] + WAVES
    c_minus, s_minus = c[:, np.abs(minus)], s[:, np.abs(minus)] * np.sign(minus)
    n = _N
    matrix = np.empty((len(sums), 2 * n + 1, 2 * n + 1))
    matrix[:, :n, :n] = (c_minus + c[:, plus]) / 2
    matrix[:, n:2 * n, n:2 * n] = (c_minus - c[:, plus]) / 2
    matrix[:, :n, n:2 * n] = (s[:, plus] - s_minus) / 2  # cos(row) sin(column)
    matrix[:, n:2 * n, :n] = np.swapaxes(matrix[:, :n, n:2 * n], 1, 2)
    matrix[:, -1, :n] = matrix[:, :n, -1] = c[:, WAVES]
    matrix[:, -1, n:2 * n] = matrix[:, n:2 * n, -1] = s[:, WAVES]
    matrix[:, -1, -1] = c[:, 0]
    vector = np.concatenate([right[:, 2::2], right[:, 3::2], right[:, :1]], axis=1)
    return matrix, vector


def evaluate_waves(fits, ds):
    """The fitted waves at the points of ds, [profile x level x wave] in K; the last
    wave includes the mean (as MATLAB). NaN where a fit needed is missing."""
    lat, lon, alt = (np.asarray(ds[n].values, dtype=float) for n in
                     ("latitude", "longitude", "altitude"))
    out = np.full(lat.shape + (_N,), np.nan)
    ok = np.isfinite(lat + lon + alt) & ~np.isnat(ds.time.values)
    times = fits.time.values
    interval = (times[1] - times[0]) / _DAY
    heights = fits.height.values
    for start in range(0, lat.shape[0], 1000):  # (blocks of profiles: memory)
        block = slice(start, start + 1000)
        q = ok[block]
        la, lo, z = lat[block][q], lon[block][q], alt[block][q]
        when = (ds.time.values[block][q] - times[0]) / _DAY / interval
        before = np.clip(np.floor(when).astype(int), 0, len(times) - 2)
        angle = np.deg2rad(lo)[:, None] * WAVES
        cos, sin = np.cos(angle), np.sin(angle)
        # (points beyond the fit times have no value)
        waves = np.zeros(cos.shape)
        waves[(when < 0) | (when > len(times) - 1)] = np.nan
        row = np.interp(z, heights, np.arange(heights.size), np.nan, np.nan)
        column = np.interp(la, LATITUDES, np.arange(LATITUDES.size), np.nan, np.nan)
        for i_time in np.unique(np.concatenate([before, before + 1])):
            p = np.flatnonzero((before == i_time) | (before + 1 == i_time))
            share = 1 - np.abs(when[p] - i_time)
            a, b, m = (_bilinear(fits[n].values[i_time], column[p], row[p])
                       for n in ("cosine", "sine", "mean"))
            part = a * cos[p] + b * sin[p]
            part[:, -1] += m
            waves[p] += np.where(share[:, None] > 0, share[:, None] * part, 0.0)
        out[block][q] = waves
    return out


def _bilinear(values, column, row):
    """values [latitude x height (x wave)] at fractional indices; NaN if a corner
    with any weight is NaN."""
    inside = np.isfinite(column) & np.isfinite(row)
    out = np.full((column.size,) + values.shape[2:], np.nan)
    i = np.minimum(column[inside].astype(int), values.shape[0] - 2)
    j = np.minimum(row[inside].astype(int), values.shape[1] - 2)
    u, v = column[inside] - i, row[inside] - j
    total = 0
    for d_i, w_i in ((0, 1 - u), (1, u)):
        for d_j, w_j in ((0, 1 - v), (1, v)):
            w = (w_i * w_j).reshape((-1,) + (1,) * (values.ndim - 2))
            total = total + np.where(w > 0, w * values[i + d_i, j + d_j], 0.0)
    out[inside] = total
    return out


def _fit_times(first, last, interval_hours):
    """Fit times (datetime64[us]) from at or before first to at or after last."""
    step = np.timedelta64(round(interval_hours * 3_600_000_000), "us")
    day = first.astype("datetime64[D]").astype("datetime64[us]")
    start = day + ((first - day) // step) * step
    count = -((start - last) // step)  # (rounded up)
    return start + np.arange(max(int(count), 1) + 1) * step




# the interface of the planetary-wave methods (analysis._pw_fit)


def modes(o):
    """Names of the background's modes."""
    return [f"wave {k}" for k in WAVES[:-1]] + [f"wave {WAVES[-1]} and mean"]


def span_days(o):
    """(before, after): days of data needed before 00:00 and after 24:00 of a day."""
    reach = o["fwhm"][2] * _REACH
    return reach, reach


def coefficient_layout(o, heights):
    """{name: (dims, shape)} of one day's coefficients."""
    n_times = round(24 / o["interval_hours"]) + 1
    base = (n_times, LATITUDES.size, heights.size)
    dims = ("fit_time", "latitude", "height")
    return {"cosine": (dims + ("wave",), base + (_N,)),
            "sine": (dims + ("wave",), base + (_N,)),
            "mean": (dims, base)}


def day_times(day, o):
    """The fit times a day's data use (datetime64[us]): 00:00 to 00:00 next day."""
    step = np.timedelta64(round(o["interval_hours"] * 3_600_000_000), "us")
    start = day.astype("datetime64[us]")
    return start + np.arange(round(24 / o["interval_hours"]) + 1) * step


def fit_days(ds, days, heights, o, legs=None):
    """Yield (day, coefficients) for each of days (datetime64[D], sorted), fitted to
    ds. The fit at 00:00 shared by two consecutive days is made once."""
    previous = None
    for day in days:
        times = day_times(day, o)
        if previous is not None and previous[0] == day - np.timedelta64(1, "D"):
            last = previous[1].isel(time=[-1])
            rest = fit_waves(ds, times[1:], heights, o["fwhm"])
            fits = xr.concat([last.assign_coords(time=times[:1]), rest], "time")
        else:
            fits = fit_waves(ds, times, heights, o["fwhm"])
        previous = (day, fits)
        yield day, {n: fits[n].values for n in ("cosine", "sine", "mean")}


def evaluate(coefficients, day, ds, heights, o, legs=None):
    """[profile x level x mode] the waves at the points of ds (all on day)."""
    dims = ("time", "latitude", "height")
    fits = xr.Dataset(
        {"cosine": (dims + ("wave",), coefficients["cosine"]),
         "sine": (dims + ("wave",), coefficients["sine"]),
         "mean": (dims, coefficients["mean"])},
        coords={"time": day_times(day, o), "latitude": LATITUDES,
                "height": heights, "wave": WAVES})
    # (a profile across midnight: its levels past the day's end use the fit there)
    times = fits["time"].values
    time = np.asarray(ds["time"].values).astype("datetime64[us]")
    return evaluate_waves(fits, ds.assign(
        time=(ds["time"].dims, np.clip(time, times[0], times[-1]))))


def fit_and_evaluate(ctx_ds, ds, o, heights):
    """[profile x level x mode] the waves at the points of ds, fitted to ctx_ds
    (which must cover ds's days +- the windows)."""
    out = np.full(np.shape(ds.latitude.values) + (_N,), np.nan)
    day_of = profile_mean_times(ds.time.values).astype("datetime64[D]")
    days = np.unique(day_of[~np.isnat(day_of)])
    for day, coefficients in fit_days(ctx_ds, days, heights, o):
        p = np.flatnonzero(day_of == day)
        out[p] = evaluate(coefficients, day, ds.isel(profile=p), heights, o)
    return out
