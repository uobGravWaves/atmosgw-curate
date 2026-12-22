"""Binned planetary-wave background for ``detrend(ds, "pwgrid")``.

Method of the group's MATLAB ``PWgrid`` filter (``func_filter_pwgrid.m``,
``pwfilter.m``; C. Wright, unpublished), corrected: in each time window, latitude
band and height, temperatures are averaged in longitude bins, and the zonal mean and
zonal waves 1 to ``max_wave`` are fitted to the bin means, every filled bin counting
the same. Bands with fewer than ``min_filled`` % of their bins filled have no fit.
Coefficients are interpolated linearly in latitude and height to each observation
(next to a band with no fit: those of its own band, constant in latitude), from the
window centred nearest its profile's time. Modes of
``temperature_pw``: the mean, then waves 1 to ``max_wave``.

Differences from MATLAB, all deliberate:
- latitude bands are centred on their latitudes and waves are in phase (MATLAB gives
  each bin mean to the bin's lower edge, which moves the background 10 degrees west
  and 2.5 degrees south, and about half a level down if the data were not already on
  a regular height grid);
- the cosines and sines are averaged over the same points as the temperatures, and
  the waves are evaluated at each observation's longitude (MATLAB: taken at the bin
  edges, then interpolated linearly across 20 degrees, which weakens short waves);
- mean and waves are fitted together (MATLAB: one after another, each with its own
  constant, so with empty bins they take parts of each other; a band whose bin
  means sum to exactly 0 once the mean is removed gets no waves at all);
- no fit, or one with a condition number above ``MAX_CONDITION``: NaN (MATLAB:
  background 0, so the perturbation is the whole temperature);
- one background: residual = temperature - sum of modes exactly (MATLAB's BG is
  interpolated again, in time too, so T' + BG is not T);
- exactly ``min_filled`` % filled is enough (MATLAB: must be more), of the bins that
  can be filled (MATLAB also counts an empty one at 180 degrees);
- windows are centred on 12:00 UTC by default and always have their full data
  (MATLAB: on 00:00, half empty at the ends of the data loaded).

Profiles are interpolated linearly to the fit heights first, as ``gwanalyse_limb``.
"""

import numpy as np

from atmosgw.curate.analysis import _pw_hindley23 as _hindley
from atmosgw.curate.analysis._fit_threads import limited
from atmosgw.curate.analysis._pw_ern18 import _profile_times

DEFAULTS = {"max_wave": 3, "window_days": 1.0, "interval_hours": 24.0,
            "lon_bin": 20.0, "lat_bin": 5.0,  # degrees
            "min_filled": 66.0}  # % of the longitude bins
_DAY = _hindley._DAY
# raise by one whenever a change here alters the fitted values: fit files
# (detrend save_fit) with another number are refused
FIT_VERSION = 2  # (1: windows held the profiles whose first time was in them)


def check_options(options, instrument=None):
    """The options with defaults filled in, checked."""
    given = dict(options or {})
    unknown = set(given) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown options {sorted(unknown)} for 'pwgrid'; known: "
                         f"{', '.join(DEFAULTS)}.")
    o = {k: float(v) for k, v in {**DEFAULTS, **given}.items()}
    if not (o["max_wave"] >= 0 and o["max_wave"] == np.floor(o["max_wave"])):
        raise ValueError("pwgrid: max_wave must be a whole number >= 0.")
    o["max_wave"] = int(o["max_wave"])
    for name, whole, unit in (("interval_hours", 24, "h"), ("lon_bin", 360, "degrees"),
                              ("lat_bin", 180, "degrees")):
        if not 0 < o[name] <= whole or abs(whole / o[name]
                                           - round(whole / o[name])) > 1e-9:
            raise ValueError(f"pwgrid: {name} must divide {whole} {unit} exactly.")
    if not (np.isfinite(o["window_days"])
            and o["window_days"] >= o["interval_hours"] / 24):
        raise ValueError("pwgrid: window_days must be at least interval_hours.")
    if not 0 < o["min_filled"] <= 100:
        raise ValueError("pwgrid: min_filled must be a percentage, > 0 to 100.")
    if 2 * o["max_wave"] + 1 > 360 / o["lon_bin"] * o["min_filled"] / 100:
        raise ValueError("pw_options: too few longitude bins (lon_bin, min_filled) for "
                         "max_wave: 2 max_wave + 1 unknowns.")
    return o


def on_heights(ds, heights):
    """(latitude, longitude, temperature) [profile x height], linear between
    neighbouring levels; NaN outside a profile or next to a missing level."""
    lat, lon, alt, temp = (np.asarray(ds[n].values, dtype=float) for n in
                           ("latitude", "longitude", "altitude", "temperature"))
    # (already on the heights; a grid point the gridder removed has NaN altitude
    # and temperature, and stays NaN)
    if alt.shape[1:] == heights.shape and np.all(np.isnan(alt) | (alt == heights)):
        return np.stack([lat, lon, temp])
    out = np.full((3, alt.shape[0], heights.size), np.nan)
    for i in range(alt.shape[0]):
        k = np.flatnonzero(np.isfinite(lat[i] + lon[i] + alt[i]))
        if k.size < 2:
            continue
        k = k[np.argsort(alt[i, k], kind="stable")]
        # (longitudes unwrapped: a profile may cross the dateline)
        for j, values in enumerate((lat[i, k], np.unwrap(lon[i, k], period=360),
                                    temp[i, k])):
            out[j, i] = np.interp(heights, alt[i, k], values, np.nan, np.nan)
    return out


def _waves(lon, max_wave):
    """[... x unknowns] 1, cos lon, sin lon, cos 2 lon, ... (lon in degrees)."""
    out = np.ones(lon.shape + (2 * max_wave + 1,))
    for k in range(1, max_wave + 1):
        out[..., 2 * k - 1] = np.cos(k * np.deg2rad(lon))
        out[..., 2 * k] = np.sin(k * np.deg2rad(lon))
    return out


def fit_window(lat, lon, temp, o):
    """Fit one window's profiles (from on_heights, [profile x height]). Returns
    [latitude x height x unknowns]: mean, cos 1, sin 1, cos 2, ..."""
    n_lat, n_lon = round(180 / o["lat_bin"]) + 1, round(360 / o["lon_bin"])
    n_z = lat.shape[1]
    shape = (n_lat, n_z, n_lon)
    ok = np.isfinite(lat + lon + temp)
    i_z = np.broadcast_to(np.arange(n_z), lat.shape)[ok]
    i_lat = np.floor((lat[ok] + 90) / o["lat_bin"] + 0.5).astype(int)
    i_lon = np.floor(np.mod(lon[ok], 360) / o["lon_bin"]).astype(int) % n_lon
    cell = np.ravel_multi_index((i_lat, i_z, i_lon), shape)

    def total(values=None):
        return np.bincount(cell, values, np.prod(shape)).reshape(shape)

    count = total()
    filled = count > 0
    each = np.maximum(count, 1)
    terms = _waves(lon[ok], o["max_wave"])
    x = np.stack([total(terms[:, p]) / each for p in range(terms.shape[1])], -1)
    y = total(temp[ok]) / each
    matrix = np.einsum("...bp,...bq->...pq", x, x)  # (empty bins are 0)
    vector = np.einsum("...bp,...b->...p", x, y)
    eigen = np.linalg.eigvalsh(matrix)
    good = ((filled.sum(-1) >= n_lon * o["min_filled"] / 100 - 1e-9)
            & (eigen[..., 0] * _hindley.MAX_CONDITION > eigen[..., -1]))
    out = np.full((n_lat, n_z, terms.shape[1]), np.nan)
    out[good] = np.linalg.solve(matrix[good], vector[good][..., None])[..., 0]
    return out


def window_centres(first, last, interval_hours):
    """Window centres (datetime64[us]): the middles of the intervals, counted from
    00:00 UTC, that hold first to last."""
    step = np.timedelta64(round(interval_hours * 3_600_000_000), "us")
    day = first.astype("datetime64[D]").astype("datetime64[us]")
    start = day + ((first - day) // step) * step
    return start + np.arange((last - start) // step + 1) * step + step // 2


def _evaluate_window(fit, ds, heights, o):
    """[profile x level x mode] one window's fit at the points of ds."""
    lat, lon, alt = (np.asarray(ds[n].values, dtype=float) for n in
                     ("latitude", "longitude", "altitude"))
    ok = np.isfinite(lat + lon + alt)
    row = np.interp(alt[ok], heights, np.arange(heights.size), np.nan, np.nan)
    column = (lat[ok] + 90) / o["lat_bin"]
    at = _hindley._bilinear(fit, column, row)
    # next to a band with no fit (the edge of the coverage): the point's own band
    own = np.isnan(at).any(-1)
    at[own] = _hindley._bilinear(fit, np.floor(column[own] + 0.5), row[own])
    parts = at * _waves(lon[ok], o["max_wave"])
    modes = np.full(ok.shape + (o["max_wave"] + 1,), np.nan)
    modes[ok] = np.concatenate([parts[:, :1], parts[:, 1::2] + parts[:, 2::2]], 1)
    return modes


# the interface of the planetary-wave methods (analysis._pw_fit)


def modes(o):
    """Names of the background's modes."""
    return ["mean", *(f"wave {k}" for k in range(1, o["max_wave"] + 1))]


def span_days(o):
    """(before, after): days of data needed before 00:00 and after 24:00 of a day."""
    half = o["window_days"] / 2 - o["interval_hours"] / 48
    return max(half, 0.0), max(half, 0.0)


def coefficient_layout(o, heights):
    """{name: (dims, shape)} of one day's coefficients."""
    n_lat = round(180 / o["lat_bin"]) + 1
    return {"fit": (("window", "latitude_band", "height", "unknown"),
                    (round(24 / o["interval_hours"]), n_lat, heights.size,
                     2 * o["max_wave"] + 1))}


def _day_centres(day, o):
    step = np.timedelta64(round(o["interval_hours"] * 3_600_000_000), "us")
    return (day.astype("datetime64[us]") + step // 2
            + np.arange(round(24 / o["interval_hours"])) * step), step


def fit_days(ds, days, heights, o, legs=None):
    """Yield (day, coefficients) for each of days (datetime64[D]), fitted to ds."""
    when = _profile_times(ds).astype("datetime64[us]")
    half = np.timedelta64(round(o["window_days"] / 2 * 86_400e6), "us")
    layout = coefficient_layout(o, heights)["fit"][1]
    for day in days:
        centres, _ = _day_centres(day, o)
        fit = np.full(layout, np.nan)
        for i, centre in enumerate(centres):
            use = np.flatnonzero((when >= centre - half) & (when < centre + half))
            if use.size:
                fit[i] = fit_window(*on_heights(ds.isel(profile=use), heights), o)
        yield day, {"fit": fit}


def evaluate(coefficients, day, ds, heights, o, legs=None):
    """[profile x level x mode] the mean and waves at the points of ds (all on
    day), each profile from the window centred nearest its time."""
    out = np.full(ds.latitude.shape + (o["max_wave"] + 1,), np.nan)
    when = _profile_times(ds).astype("datetime64[us]")
    centres, step = _day_centres(day, o)
    for i, centre in enumerate(centres):
        mine = np.flatnonzero((when >= centre - step // 2)
                              & (when < centre + step // 2))
        if mine.size:
            out[mine] = _evaluate_window(coefficients["fit"][i],
                                         ds.isel(profile=mine), heights, o)
    return out


@limited
def fit_and_evaluate(ctx_ds, ds, o, heights):
    """[profile x level x mode] the mean and waves at the points of ds, fitted to
    ctx_ds (which must cover the windows of ds's profiles)."""
    out = np.full(ds.latitude.shape + (o["max_wave"] + 1,), np.nan)
    day_of = _profile_times(ds).astype("datetime64[D]")
    days = np.unique(day_of[~np.isnat(day_of)])
    for day, coefficients in fit_days(ctx_ds, days, heights, o):
        p = np.flatnonzero(day_of == day)
        out[p] = evaluate(coefficients, day, ds.isel(profile=p), heights, o)
    return out
