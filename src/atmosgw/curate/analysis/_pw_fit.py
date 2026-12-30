"""Planetary-wave backgrounds for ``detrend``: the steps ``"ern18"``,
``"hindley23"`` and ``"pwgrid"``.

Each fits the zonal structure of temperature across many profiles (all latitudes
and longitudes, over a time window around each day), so it needs the whole globe
and the days either side of each day in the Dataset given to detrend: the caller
loads them (e.g. 15 days before and after for ``"ern18"``). Days whose window is
not all there are fitted with what is present, named in an
``IncompleteFitWindowWarning``, and their values get the state
``incomplete_fit_window``.

Fits can be saved to a file (``save_fit``) and used again (``fit``), which only
evaluates them: fit a season once, then detrend single days. The file holds the
coefficients by day, the options, the fit heights, the method's fit version and
each day's window completeness. A day not in the file, other options or other
heights are an error; nothing else is checked (the file must belong to the data).

The fits run with one BLAS thread (analysis._fit_threads: much faster for their
many small matrix calls); the environment variable ``ATMOSGW_FIT_THREADS`` (a
number, or "default") changes it. ``ATMOSGW_FIT_WORKERS`` (default 1) fits that many
latitudes at once ("ern18"; _fit_threads.run_parallel).

The method modules (``_pw_ern18``, ``_pw_hindley23``, ``_pw_pwgrid``) each give
``DEFAULTS``, ``FIT_VERSION``, ``check_options``, ``modes``, ``span_days``,
``coefficient_layout``, ``fit_days`` and ``evaluate``.
"""

import json
import os
import warnings

import netCDF4
import numpy as np
import xarray as xr

from atmosgw.curate.analysis import _pw_ern18, _pw_hindley23, _pw_pwgrid
from atmosgw.curate.analysis._fit_threads import limited

METHODS = {"ern18": _pw_ern18, "hindley23": _pw_hindley23, "pwgrid": _pw_pwgrid}
# options of every method, besides its own
COMMON = {"outlier_removal": True, "fit_days": None, "save_fit": None, "fit": None}
PRESETS = {name: {**m.DEFAULTS, **COMMON} for name, m in METHODS.items()}
# a calendar day is needed by a day's fit if its window covers this much of it
NEEDED_FRACTION = 0.5
# longitude coverage below which a day's fit is warned about: the fraction of
# LON_BINS bins of 30 degrees holding profiles
LON_BINS = 12
MIN_LON_FRACTION = 2 / 3
HEIGHT_TOLERANCE_KM = 1e-3  # levels this far apart between profiles: not a grid
FILE_KIND = "atmosgw-curate planetary-wave fit"
_DAY = np.timedelta64(1, "D")


class IncompleteFitWindowWarning(UserWarning):
    """A planetary-wave fit's time window was not all in the data."""


@limited
def run(ds, name, options, values, dims, say=print):
    """Fit (or read) the step's background at every point of ds.

    values: what the step is given [profile x level]. Returns (waves [profile x
    level x mode], mode names, incomplete [profile x level] bool, record).
    """
    method = METHODS[name]
    if ds.attrs.get("format") != "profile" or tuple(dims) != ("profile", "level"):
        raise ValueError(f"{name!r} fits planetary waves to limb profiles: it needs "
                         "profile data (profile x level), from grid_limb_sounders.")
    if options["save_fit"] is not None and options["fit"] is not None:
        raise ValueError(f"{name!r}: give save_fit (fit and save) or fit (read a "
                         "saved fit), not both.")
    o = method.check_options({k: options[k] for k in method.DEFAULTS},
                             ds.attrs.get("instrument"))
    heights = _fit_heights(ds, name)
    work = xr.Dataset({n: (("profile", "level"), np.asarray(ds[n].values))
                       for n in ("latitude", "longitude", "altitude", "time")})
    work["temperature"] = (("profile", "level"), values)
    when = _pw_ern18._profile_times(work)
    has_data = ~np.isnat(when) & np.isfinite(values).any(axis=1)
    day_of = np.where(has_data, when.astype("datetime64[D]"),
                      np.datetime64("NaT", "D"))
    present = np.unique(day_of[has_data])
    days = _chosen_days(present, options["fit_days"], name)
    legs = None
    if o.get("tides"):
        legs = _pw_ern18.orbit_legs(work)
    record = {"fit_heights_km": [float(heights[0]), float(heights[-1]),
                                 int(heights.size)],
              "modes": method.modes(o), "days": int(days.size)}

    if options["fit"] is not None:
        source = _FitFile(options["fit"], name, method, o, heights)
        missing = {d: source.missing_window_days(d) for d in days}
        absent = [d for d in days if d not in source.days]
        if absent:
            raise ValueError(
                f"{name!r}: the fit file {options['fit']} has no fit for "
                + ", ".join(str(d) for d in absent[:5])
                + (" and others" if len(absent) > 5 else "")
                + f" (it covers {source.days_text()}).")
        fits = ((d, source.read(d)) for d in days)
        record["fit_file"] = str(options["fit"])
        say(f"--> {name}: evaluating the fits read from {options['fit']}")
    else:
        missing = {d: _missing_window_days(d, present, method.span_days(o))
                   for d in days}
        _warn_coverage(work, day_of, days, name)
        fits = method.fit_days(work, days, heights, o, legs)
        say(f"--> {name}: fitting {days.size} days")

    writer = None
    if options["save_fit"] is not None:
        writer = _FitWriter(options["save_fit"], name, method, o, heights,
                            ds.attrs.get("instrument", ""))
        record["fit_file_saved"] = str(options["save_fit"])
    n_modes = len(method.modes(o))
    waves = np.full(values.shape + (n_modes,), np.nan)
    try:
        for day, coefficients in fits:
            p = np.flatnonzero(day_of == day)
            waves[p] = method.evaluate(coefficients, day, work.isel(profile=p),
                                       heights, o,
                                       None if legs is None else legs[p])
            if writer is not None:
                writer.add(day, coefficients, missing[day])
        if writer is not None:
            writer.close()
            writer = None
    finally:
        if writer is not None:
            writer.abandon()

    waves[np.isnan(values)] = np.nan
    short = {d: n for d, n in missing.items() if n}
    incomplete = np.isin(day_of, np.array(list(short), dtype="datetime64[D]"))
    incomplete = np.broadcast_to(incomplete[:, None], values.shape).copy()
    if short:
        listed = sorted(short)
        before, after = method.span_days(o)
        warnings.warn(
            f"{name}: the fit window of {len(listed)} of {days.size} days is not "
            "all in the data (" + ", ".join(f"{d}: {short[d]} days missing"
                                            for d in listed[:6])
            + (", ..." if len(listed) > 6 else "")
            + f"). Each day needs the data from {before:g} days before it to "
            f"{after:g} days after it; load them too. These days were fitted with "
            "the data present and their values have the state "
            "'incomplete_fit_window'.", IncompleteFitWindowWarning, stacklevel=4)
        record["days_incomplete"] = [str(d) for d in listed]
    return waves, method.modes(o), incomplete, record


def _fit_heights(ds, name):
    """The heights of the gridded levels (km), the same in every profile."""
    alt = np.asarray(ds["altitude"].values, dtype=float)
    if alt.ndim == 1:
        alt = alt[None, :]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        heights = np.nanmedian(alt, axis=0)
        spread = np.nanmax(np.abs(alt - heights), axis=0, initial=0.0)
    if np.any(spread > HEIGHT_TOLERANCE_KM):
        raise ValueError(f"{name!r} fits on the levels of a height grid, but this "
                         "Dataset's altitudes differ between profiles: grid it with "
                         "grid_limb_sounders.")
    heights = heights[np.isfinite(heights)]
    if heights.size == 0:
        raise ValueError(f"{name!r} has nothing to fit: the Dataset has no profiles "
                         "with heights (no data on the days loaded?).")
    if heights.size < 2 or np.any(np.diff(heights) <= 0):
        raise ValueError(f"{name!r} needs at least two levels with increasing "
                         "heights.")
    return heights


def _chosen_days(present, fit_days, name):
    """The days fitted: those with data, within fit_days (first, last) if given."""
    if fit_days is None:
        return present
    try:
        first, last = (np.datetime64(d, "D") for d in fit_days)
    except (TypeError, ValueError):
        raise ValueError(f"{name!r}: fit_days must be (first, last) dates, e.g. "
                         "('2007-01-01', '2007-01-31').") from None
    return present[(present >= first) & (present <= last)]


def needed_days(day, span):
    """The calendar days (datetime64[D]) a day's fit needs: those whose window,
    from span[0] days before the day to span[1] after it, covers at least
    NEEDED_FRACTION of."""
    before, after = span
    first = day - int(np.floor(before + 1 - NEEDED_FRACTION)) * _DAY
    last = day + int(np.floor(after + 1 - NEEDED_FRACTION)) * _DAY
    return np.arange(first, last + _DAY)


def _missing_window_days(day, present, span):
    need = needed_days(day, span)
    return int(np.count_nonzero(~np.isin(need, present)))


def _warn_coverage(work, day_of, days, name):
    """A warning if a day's profiles cover too few longitudes (a box: the fits
    need the globe)."""
    lon = np.asarray(work.longitude.values, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lon = np.nanmedian(lon, axis=1)
    bins = np.floor(np.mod(lon, 360) / (360 / LON_BINS))
    poor = []
    for day in days:
        here = bins[(day_of == day) & np.isfinite(bins)]
        if np.unique(here).size < MIN_LON_FRACTION * LON_BINS:
            poor.append(day)
    if poor:
        warnings.warn(
            f"{name}: on {len(poor)} days ({', '.join(str(d) for d in poor[:3])}"
            f"{', ...' if len(poor) > 3 else ''}) the profiles cover less than "
            f"{MIN_LON_FRACTION:.0%} of longitudes: planetary-wave fits need the "
            "whole globe (do not cut the data to a box before this step).",
            UserWarning, stacklevel=5)


# fit files


def _options_text(o):
    return json.dumps({k: (list(v) if isinstance(v, tuple) else v)
                       for k, v in sorted(o.items())})


class _FitWriter:
    """Writes one day's coefficients at a time (to path.part, renamed at the
    end)."""

    def __init__(self, path, name, method, o, heights, instrument):
        path = os.fspath(path)
        if os.path.exists(path):
            raise FileExistsError(f"{path} exists: remove it, or read it with "
                                  "fit= instead of save_fit=.")
        folder = os.path.dirname(os.path.abspath(path))
        os.makedirs(folder, exist_ok=True)
        self.path, self.partial = path, f"{path}.{os.getpid()}.part"
        f = netCDF4.Dataset(self.partial, "w")
        self.f = f
        layout = method.coefficient_layout(o, heights)
        f.createDimension("day", None)
        sizes = {}
        for dims, shape in layout.values():
            for d, n in zip(dims, shape):
                sizes[d] = n
        for d, n in sizes.items():
            f.createDimension(d, n)
        v = f.createVariable("day", "i4", ("day",))
        v.units = "days since 1970-01-01"
        v = f.createVariable("missing_window_days", "i2", ("day",))
        v.long_name = "days of the day's fit window with no data"
        v = f.createVariable("height", "f8", ("height",))
        v.units = "km"
        v[:] = heights
        for key, (dims, _) in layout.items():
            f.createVariable(key, "f4", ("day",) + dims, zlib=True, complevel=4,
                             shuffle=True)
        f.setncatts({"title": FILE_KIND, "method": name,
                     "fit_version": method.FIT_VERSION,
                     "options": _options_text(o), "instrument": instrument,
                     "comment": "coefficients by day: read with atmosgw.curate."
                                f"analysis.detrend(ds, {name!r}, fit=<this file>)"})
        self.n = 0

    def add(self, day, coefficients, missing):
        k = self.n
        self.f["day"][k] = int((day - np.datetime64("1970-01-01", "D"))
                               // _DAY)
        self.f["missing_window_days"][k] = missing
        for key, value in coefficients.items():
            self.f[key][k] = value
        self.n += 1

    def close(self):
        self.f.close()
        os.replace(self.partial, self.path)

    def abandon(self):
        try:
            self.f.close()
        finally:
            if os.path.exists(self.partial):
                os.remove(self.partial)


class _FitFile:
    """A file written by save_fit, checked against the call."""

    def __init__(self, path, name, method, o, heights):
        path = os.fspath(path)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"No fit file {path} (make it with "
                                    f"detrend(ds, {name!r}, save_fit=...)).")
        with netCDF4.Dataset(path) as f:
            attrs = {a: f.getncattr(a) for a in f.ncattrs()}
            if attrs.get("title") != FILE_KIND:
                raise ValueError(f"{path} is not a planetary-wave fit file.")
            if attrs.get("method") != name:
                raise ValueError(f"{path} holds {attrs.get('method')!r} fits, not "
                                 f"{name!r}.")
            if int(attrs.get("fit_version", -1)) != method.FIT_VERSION:
                raise ValueError(f"{path} was made by fit version "
                                 f"{attrs.get('fit_version')}; this version is "
                                 f"{method.FIT_VERSION}: fit again.")
            saved, wanted = json.loads(attrs["options"]), json.loads(_options_text(o))
            if saved != wanted:
                differ = sorted(k for k in set(saved) | set(wanted)
                                if saved.get(k) != wanted.get(k))
                raise ValueError(f"{path} was fitted with other options: "
                                 + "; ".join(f"{k} {saved.get(k)!r}, not "
                                             f"{wanted.get(k)!r}" for k in differ))
            saved_heights = np.asarray(f["height"][:], dtype=float)
            if (saved_heights.shape != heights.shape
                    or np.max(np.abs(saved_heights - heights)) > HEIGHT_TOLERANCE_KM):
                raise ValueError(
                    f"{path} was fitted on other heights ({saved_heights[0]:g} to "
                    f"{saved_heights[-1]:g} km, {saved_heights.size} levels), not "
                    f"{heights[0]:g} to {heights[-1]:g} km, {heights.size} levels: "
                    "grid the data as they were when fitted.")
            day_numbers = np.asarray(f["day"][:], dtype=np.int64)
            self.missing = np.asarray(f["missing_window_days"][:], dtype=int)
            self.keys = list(method.coefficient_layout(o, heights))
        self.path = path
        self.index = {np.datetime64("1970-01-01", "D") + int(n) * _DAY: i
                      for i, n in enumerate(day_numbers)}
        self.days = set(self.index)

    def days_text(self):
        if not self.days:
            return "no days"
        return f"{min(self.days)} to {max(self.days)}, {len(self.days)} days"

    def missing_window_days(self, day):
        i = self.index.get(day)
        return 0 if i is None else int(self.missing[i])

    def read(self, day):
        i = self.index[day]
        with netCDF4.Dataset(self.path) as f:
            f.set_auto_mask(False)
            return {k: np.asarray(f[k][i], dtype=np.float64) for k in self.keys}
