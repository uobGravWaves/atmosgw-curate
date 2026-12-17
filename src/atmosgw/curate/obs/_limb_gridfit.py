"""Binned planetary-wave background for ``load_limb_sounders(pw_fit="pwgrid")``.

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

from atmosgw.curate.obs import _limb_pwfit as _hindley
from atmosgw.curate.obs._fit_threads import limited
from atmosgw.curate.obs._limb_ernfit import _profile_times

DEFAULTS = {"max_wave": 3, "window_days": 1.0, "interval_hours": 24.0,
            "lon_bin": 20.0, "lat_bin": 5.0,  # degrees
            "min_filled": 66.0}  # % of the longitude bins
_DAY = _hindley._DAY


def check_options(pw_options):
    """The options with defaults filled in, checked."""
    given = dict(pw_options or {})
    unknown = set(given) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown pw_options {sorted(unknown)} for 'pwgrid'; known: "
                         f"{', '.join(DEFAULTS)}.")
    o = {k: float(v) for k, v in {**DEFAULTS, **given}.items()}
    if not (o["max_wave"] >= 0 and o["max_wave"] == np.floor(o["max_wave"])):
        raise ValueError("pw_options max_wave must be a whole number >= 0.")
    o["max_wave"] = int(o["max_wave"])
    for name, whole, unit in (("interval_hours", 24, "h"), ("lon_bin", 360, "degrees"),
                              ("lat_bin", 180, "degrees")):
        if not 0 < o[name] <= whole or abs(whole / o[name]
                                           - round(whole / o[name])) > 1e-9:
            raise ValueError(f"pw_options {name} must divide {whole} {unit} exactly.")
    if not (np.isfinite(o["window_days"])
            and o["window_days"] >= o["interval_hours"] / 24):
        raise ValueError("pw_options window_days must be at least interval_hours.")
    if not 0 < o["min_filled"] <= 100:
        raise ValueError("pw_options min_filled must be a percentage, > 0 to 100.")
    if 2 * o["max_wave"] + 1 > 360 / o["lon_bin"] * o["min_filled"] / 100:
        raise ValueError("pw_options: too few longitude bins (lon_bin, min_filled) for "
                         "max_wave: 2 max_wave + 1 unknowns.")
    return o


def on_heights(ds, heights):
    """(latitude, longitude, temperature) [profile x height], linear between
    neighbouring levels; NaN outside a profile or next to a missing level."""
    lat, lon, alt, temp = (np.asarray(ds[n].values, dtype=float) for n in
                           ("latitude", "longitude", "altitude", "temperature"))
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


@limited
def fit_and_evaluate(ctx_ds, ds, o, heights):
    """[profile x level x mode] the mean and waves at the points of ds, fitted to
    ctx_ds (which must cover the windows of ds's profiles)."""
    lat, lon, alt = (np.asarray(ds[n].values, dtype=float) for n in
                     ("latitude", "longitude", "altitude"))
    out = np.full(lat.shape + (o["max_wave"] + 1,), np.nan)
    when = _profile_times(ds).astype("datetime64[us]")
    valid = ~np.isnat(when)
    if not valid.any():
        return out
    ctx_when = _profile_times(ctx_ds).astype("datetime64[us]")
    half = np.timedelta64(round(o["window_days"] / 2 * 86_400e6), "us")
    step = np.timedelta64(round(o["interval_hours"] * 3_600_000_000), "us")
    for centre in window_centres(when[valid].min(), when[valid].max(),
                                 o["interval_hours"]):
        mine = np.flatnonzero((when >= centre - step // 2)
                              & (when < centre + step // 2))
        use = np.flatnonzero((ctx_when >= centre - half) & (ctx_when < centre + half))
        if not mine.size or not use.size:
            continue
        fit = fit_window(*on_heights(ctx_ds.isel(profile=use), heights), o)
        la, lo, z = lat[mine], lon[mine], alt[mine]
        ok = np.isfinite(la + lo + z)
        row = np.interp(z[ok], heights, np.arange(heights.size), np.nan, np.nan)
        column = (la[ok] + 90) / o["lat_bin"]
        at = _hindley._bilinear(fit, column, row)
        # next to a band with no fit (the edge of the coverage): the point's own band
        own = np.isnan(at).any(-1)
        at[own] = _hindley._bilinear(fit, np.floor(column[own] + 0.5), row[own])
        parts = at * _waves(lo[ok], o["max_wave"])
        modes = np.full(ok.shape + (o["max_wave"] + 1,), np.nan)
        modes[ok] = np.concatenate([parts[:, :1], parts[:, 1::2] + parts[:, 2::2]], 1)
        out[mine] = modes
    return out


def add_waves(ds, mode, pw_options, source, load):
    """Add temperature_pw (modes: mean, waves 1 to max_wave) and
    temperature_residual to a loaded Dataset. mode: "live" only."""
    instrument = ds.attrs["instrument"]
    o = check_options(pw_options)
    low, high = _hindley.HEIGHTS[instrument]
    heights = np.arange(low, high + _hindley.HEIGHT_STEP / 2, _hindley.HEIGHT_STEP)
    when = _profile_times(ds).astype("datetime64[us]")
    when = when[~np.isnat(when)]
    if when.size:
        centres = window_centres(when.min(), when.max(), o["interval_hours"])
        half = np.timedelta64(round(o["window_days"] / 2 * 86_400e6), "us")
        ctx_ds = load((centres[0] - half, centres[-1] + half), instrument,
                      time_handling="strict", date_warning=False, **source)
        waves = fit_and_evaluate(ctx_ds, ds, o, heights)
    else:
        waves = np.empty(ds.temperature.shape + (o["max_wave"] + 1,))
    return _hindley.attach_background(
        ds, waves, "planetary-wave temperature: zonal mean, then zonal waves 1 to "
        f"{o['max_wave']}", planetary_wave_fit="pwgrid", planetary_wave_fits=mode,
        planetary_wave_options=repr(o),
        planetary_wave_modes=["mean", *(f"wave {k}" for k in
                                        range(1, o["max_wave"] + 1))])
