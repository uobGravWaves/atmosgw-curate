"""Planetary-wave ("Hindley23") fits for ``load_limb_sounders(pw_fit="hindley23")``.

Method of the group's MATLAB ``pw_hindley_v2.m`` (C. Wright, after N. Hindley;
unpublished): at each fit time, latitude and height, zonal waves 1-9 and the mean
are fitted to temperature against longitude by least squares, with Gaussian weights
in latitude, height and time (full widths at half maximum ``fwhm``). Weights of
``MIN_WEIGHT`` or less are dropped and at least ``MIN_POINTS`` points are needed. The
coefficients are interpolated linearly to each observation. The normal equations
are built from the weighted sums of cos(k lon) and sin(k lon), k = 0-18, which give
the same matrix as MATLAB's products.

Differences from MATLAB: fits at fixed heights, not the mean levels of the block of
days loaded; fits with a condition number above ``MAX_CONDITION`` (too little
longitude coverage) are NaN; double precision; coefficients are placed at the centres
of their latitude, height and time windows (MATLAB: at the mean position of the data
fitted, averaged over the block; up to about 0.4 K different at 20-60 km, but that
leaves the outermost 1-2 degrees of latitude without a background). At the lowest
and highest fit heights the window is one-sided, so a fit there is the mean over
data inside the profile and the background is biased by the vertical gradient:
0.25 K for 0.5 K/km at the outermost level with the default 2 km height FWHM,
0.13 K 0.5 km in, gone within about 2 km (synthetic test, 2026-12-11). That is
about 3 K at a tropospheric lapse rate, so trim the lowest and highest 2 km of
the fitted heights where the gradient is large.

Saved fits: ``<pws folder>/<yyyy>/<INSTRUMENT>_PWfits_<yyyy>d<ddd>.nc``, the fit
times from 00:00 of that day to before the next. A day's data also need the next
day's first fit, so ``save_planetary_waves`` writes one day more than asked for.
"""

import os
import warnings

import netCDF4
import numpy as np
import xarray as xr

from atmosgw.curate.data import states
from atmosgw.curate.matlab_time import datenum_to_datetime
from atmosgw.curate.obs._common import find_instrument, to_datenums
from atmosgw.curate.obs._fit_threads import limited
from atmosgw.curate.paths import dataset_dir

# raise by one whenever a change here or in a loader alters the fitted values:
# saved fits with another number are refused
FIT_VERSION = 1

# instruments fitted, with the heights of the fits (km): (first, last)
HEIGHTS = {"GNSS": (0.0, 40.0), "HIRDLS": (0.0, 82.0), "LIMS": (10.0, 80.0),
           "MLS": (8.0, 100.0), "SABER": (10.0, 110.5)}
HEIGHT_STEP = 0.5  # km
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


def check_options(pw_options):
    """The fit options with defaults filled in, checked."""
    given = dict(pw_options or {})
    unknown = set(given) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown pw_options {sorted(unknown)}; known: "
                         f"{', '.join(DEFAULTS)}.")
    options = {**DEFAULTS, **given}
    fwhm = tuple(float(x) for x in options["fwhm"])
    if len(fwhm) != 3 or not all(np.isfinite(x) and x > 0 for x in fwhm):
        raise ValueError("pw_options fwhm must be three positive numbers: degrees "
                         "latitude, km, days.")
    hours = float(options["interval_hours"])
    if not 0 < hours <= 24 or abs(24 / hours - round(24 / hours)) > 1e-9:
        raise ValueError("pw_options interval_hours must divide 24 h exactly "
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


def _fit_period(load, instrument, times, fwhm, source, warn=False):
    """Load what the fits at times need, with the loader's default screening, and
    fit."""
    pad = np.timedelta64(int(np.ceil(fwhm[2] * _REACH * 86_400e6)), "us")
    ds = load((times[0] - pad, times[-1] + pad), instrument, time_handling="strict",
              date_warning=warn, **source)
    low, high = HEIGHTS[instrument]
    heights = np.arange(low, high + HEIGHT_STEP / 2, HEIGHT_STEP)
    return fit_waves(ds, times, heights, fwhm)


def add_waves(ds, mode, pw_options, source, load):
    """Add temperature_pw and temperature_residual to a loaded Dataset.

    mode: "live" or "saved"; source: the loader options that choose the files and
    heights (file_path, saber_files, mls_height); load: load_limb_sounders.
    """
    options = check_options(pw_options)
    instrument = ds.attrs["instrument"]
    valid = ds.time.values[~np.isnat(ds.time.values)]
    if valid.size:
        times = _fit_times(valid.min().astype("datetime64[us]"),
                           valid.max().astype("datetime64[us]"),
                           options["interval_hours"])
        fits = (_fit_period(load, instrument, times, options["fwhm"], source)
                if mode == "live" else
                _read_fits(instrument, times, options, source))
        waves = evaluate_waves(fits, ds)
    else:
        waves = np.empty(ds.temperature.shape + (_N,))
    return attach_background(
        ds, waves, "planetary-wave temperature: zonal waves 1-9, the last with the "
        "mean", planetary_wave_fit="hindley23", planetary_wave_fits=mode,
        planetary_wave_fit_version=FIT_VERSION,
        planetary_wave_fwhm=list(options["fwhm"]),  # degrees latitude, km, days
        planetary_wave_interval_hours=options["interval_hours"])


def attach_background(ds, waves, text, **attrs):
    """ds with temperature_pw (waves: [profile x level x mode]) and
    temperature_residual = temperature - sum of the modes; attrs added."""
    instrument = ds.attrs["instrument"]
    temperature = np.asarray(ds.temperature.values, dtype=float)
    waves[np.isnan(temperature)] = np.nan
    residual = temperature - waves.sum(axis=-1)
    measured = np.isfinite(temperature)
    lost = np.count_nonzero(measured & np.isnan(residual))
    if lost > 0.1 * np.count_nonzero(measured):
        warnings.warn(
            f"{100 * lost / np.count_nonzero(measured):.0f} % of the {instrument} "
            "temperatures have no planetary-wave background (NaN, not_computed): the "
            "fit before or after them has too little data, e.g. next to a day without "
            "data or a SABER yaw manoeuvre.", stacklevel=4)
    flag = (ds.temperature_flag.values
            & ~states.FLAG_DTYPE(states.state("derived").bit))
    states.set_state(flag, measured & np.isnan(residual), "not_computed")
    states.set_state(flag, np.isfinite(residual), "derived")
    ds = ds.copy()
    dims = ds.temperature.dims
    for name, value, value_dims, long_name in (
            ("temperature_residual", residual, dims,
             "temperature minus planetary waves"),
            ("temperature_pw", waves, dims + ("mode",), text)):
        ds[name] = (value_dims, value, {
            "units": "K", "long_name": long_name, "origin": "derived",
            "ancillary_variables": f"{name}_flag"})
        value_flag = (flag if value.ndim == 2
                      else np.repeat(flag[..., None], value.shape[-1], -1))
        ds[f"{name}_flag"] = (value_dims, value_flag, states.flag_attrs())
    availability = states.parse_availability(ds.attrs["availability"])
    availability.update(temperature_residual_uncertainty="not_provided",
                        temperature_pw_uncertainty="not_provided")
    ds.attrs.update(
        data="planetary-wave-filtered",
        availability=states.format_availability(availability),
        **attrs,
        state_counts=states.counts_text(
            {n[:-5]: ds[n].values for n in ds.data_vars if n.endswith("_flag")}))
    return ds


# saved fits


def _settings(instrument, options, source):
    """What a saved file must match to be used (file attributes)."""
    out = {"instrument": instrument, "fit_version": FIT_VERSION,
           "fwhm": np.array(options["fwhm"]),
           "interval_hours": options["interval_hours"]}
    if instrument == "MLS":
        out["mls_height"] = (source.get("mls_height") or "gph").lower()
    return out


def _path(instrument, day):
    """The saved-fit file of a day (datetime64[D])."""
    year = str(day)[:4]
    doy = int((day - np.datetime64(f"{year}-01-01", "D")).astype(int)) + 1
    return os.path.join(str(dataset_dir(instrument, "pws", must_exist=False)), year,
                        f"{instrument}_PWfits_{year}d{doy:03d}.nc")


def _mismatch(path, wanted):
    """Text naming the first setting of a saved file that differs, or None."""
    with netCDF4.Dataset(path) as f:
        for name, value in wanted.items():
            found = getattr(f, name, None)
            if found is None or not np.array_equal(found, value):
                return f"{name} is {found}, not {value}"
    return None


def _read_fits(instrument, times, options, source):
    """The saved fits at times; an error if any is missing or made differently."""
    wanted = _settings(instrument, options, source)
    days = np.unique(times.astype("datetime64[D]"))
    remake = (f"Make them with save_planetary_waves(..., {instrument!r}), or use "
              "pw_mode='live'.")
    missing = [d for d in days if not os.path.isfile(_path(instrument, d))]
    if missing:
        raise FileNotFoundError(
            f"No saved planetary-wave fits for {instrument} on "
            f"{', '.join(str(d) for d in missing[:5])}"
            f"{' and others' if len(missing) > 5 else ''} (a day's data also need the "
            f"next day's; first looked for: {_path(instrument, missing[0])}). {remake}")
    parts = []
    for day in days:
        problem = _mismatch(_path(instrument, day), wanted)
        if problem:
            raise ValueError(f"The saved planetary-wave fits {_path(instrument, day)} "
                             f"do not match: {problem}. {remake}")
        with xr.open_dataset(_path(instrument, day)) as f:
            parts.append(f.load())
    fits = xr.concat(parts, "time") if len(parts) > 1 else parts[0]
    return fits.sel(time=times)


def _write_fits(fits, path, settings):
    """One day's fits to netCDF: single precision, rounded to 1/128 K, compressed."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = fits.astype({n: "float32" for n in fits.data_vars})
    for name in ("cosine", "sine", "mean"):
        out[name].attrs = {"units": "K"}
    out["latitude"].attrs = {"units": "degrees_north"}
    out["height"].attrs = {"units": "km"}
    out["wave"].attrs = {"long_name": "zonal wavenumber"}
    out.attrs = {"title": "Planetary-wave fits to limb-sounder temperature",
                 "formula": "T = mean + sum over wave of cosine cos(wave lon) + sine "
                            "sin(wave lon)", **settings}
    encoding = {n: {"zlib": True, "complevel": 4, "shuffle": True,
                    "least_significant_digit": 2} for n in ("cosine", "sine", "mean")}
    encoding["time"] = {"units": "seconds since 1970-01-01", "dtype": "int64"}
    partial = f"{path}.{os.getpid()}.part"  # (never a half-written file at path)
    out.to_netcdf(partial, engine="netcdf4", encoding=encoding)
    os.replace(partial, path)


def save_planetary_waves(time_range, instrument, *, pw_options=None, mls_height=None,
                         file_path=None, overwrite=False, verbose=True):
    """Fit planetary waves and save them, for load_limb_sounders(pw_fit="hindley23",
    pw_mode="saved").

    time_range: one day or (first, last), whole days. The day after the last is
    also written: the last day's data need its first fit. instrument: "GNSS",
    "HIRDLS", "MLS" or "SABER". pw_options, mls_height, file_path: as
    load_limb_sounders. Files go to the instrument's ``pws`` folder (datasets.toml
    or your config file), one per day. Days already saved with the same settings are
    skipped, so a stopped run can be restarted; ``overwrite=True`` refits them, and is
    needed to replace fits made with other settings. Returns the paths.
    """
    from atmosgw.curate.obs.limb import load_limb_sounders

    instrument = find_instrument(instrument, HEIGHTS)
    options = check_options(pw_options)
    source = {"file_path": file_path}
    if mls_height is not None:
        source["mls_height"] = mls_height
    settings = _settings(instrument, options, source)
    first, last = (datenum_to_datetime(np.floor(t)).astype("datetime64[D]")
                   for t in (min(to_datenums(time_range)),
                             max(to_datenums(time_range))))
    days, paths = np.arange(first, last + 2), []
    todo = []
    for day in days:
        path = _path(instrument, day)
        paths.append(path)
        if os.path.isfile(path) and not overwrite:
            problem = _mismatch(path, settings)
            if problem:
                raise ValueError(f"{path} exists with other settings ({problem}): "
                                 "pass overwrite=True to replace it.")
            continue
        todo.append(day)
    per_day = round(24 / options["interval_hours"])
    step = np.timedelta64(round(options["interval_hours"] * 3_600_000_000), "us")
    while todo:  # runs of up to five consecutive days share one load
        run = [todo.pop(0)]
        while todo and len(run) < 5 and todo[0] == run[-1] + 1:
            run.append(todo.pop(0))
        times = run[0].astype("datetime64[us]") + np.arange(len(run) * per_day) * step
        fits = _fit_period(load_limb_sounders, instrument, times, options["fwhm"],
                           source, warn=True)  # (missing files: the fits are NaN)
        for k, day in enumerate(run):
            _write_fits(fits.isel(time=slice(k * per_day, (k + 1) * per_day)),
                        _path(instrument, day), settings)
        if verbose:
            print(f"--> {instrument} planetary-wave fits saved: {run[0]} to {run[-1]}")
    return paths
