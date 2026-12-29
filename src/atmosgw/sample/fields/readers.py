"""Readers: model files opened lazily as ``GriddedField`` objects.

Common to all readers: ``time_range`` is ``(first, last)`` datetime64, one
time, or a Dataset with ``time`` (observations or a plan: the span of its
valid times). The steps returned bracket the whole range (last step at or
before ``first`` to first at or after ``last``), using the day before and
after when present; a missing day's file, or no step at or before ``first`` or at
or after ``last``, raises ``FileNotFoundError`` listing the files looked for. Time
``calendar`` attributes: the standard ones and ``noleap``; others (``360_day``) raise
``ValueError``. Folder: ``path``,
else ``atmosgw.curate.paths.dataset_dir(name)``, else the data root /
ERA5, JAWARA/regular, JRA-3Q/regular or MERRA2. Only coordinates and the
first step's level mask are read on opening; ``field.description`` and
``field.files`` record what was used.

>>> from atmosgw.sample.fields.readers import open_model  # doctest: +SKIP
>>> field = open_model("era5", (t, t))  # doctest: +SKIP
"""

import re
from pathlib import Path

import netCDF4
import numpy as np

from atmosgw.curate import paths
from atmosgw.sample.fields.gridded import GriddedField
from atmosgw.sample.fields.vertical import HybridLevels, StoredPressure

LNSP_MATLAB = 11.06059  # ln(Pa): the surface pressure of load_era5.m
_DATA = Path(__file__).parent / "data"
_FOLDERS = {"era5": ("ERA5", ""), "jawara": ("JAWARA", "regular"),
            "jra3q": ("JRA-3Q", "regular"), "merra2": ("MERRA2", "")}
# one read-only handle per model file, shared by every field opened in this
# process (separate handles to the same file, left to garbage collection,
# crashed the HDF5 library inside netCDF4 after many sample_model calls)
_HANDLES = {}
_UNITS = {"seconds": 1.0, "minutes": 60.0, "hours": 3600.0, "days": 86400.0}
# "calendar" attributes of the time variable (CF conventions, lower case)
_STANDARD_CALENDARS = ("standard", "gregorian", "proleptic_gregorian")
_NOLEAP_CALENDARS = ("noleap", "365_day")
_HPA = ("hpa", "millibar", "millibars", "mbar", "mb")
_PA = ("pa", "pascal", "pascals")
_PRESSURE_UNITS = {1.0: _HPA, 0.01: _PA}  # by the factor to hPa


class ConcatTime:
    """One variable of several files as one lazy array along its first axis.

    ``variables``: netCDF4 variables (or arrays) with the same other axes; only
    steps ``first`` to ``stop`` are visible. ``levels``: optional stored indices
    of the levels (axis 1) to keep. Index by (time, ...), integer or slice first;
    a read touches only the files and slices asked for.
    """

    def __init__(self, variables, first=0, stop=None, levels=None):
        self.variables = list(variables)
        counts = [v.shape[0] for v in self.variables]
        self._starts = np.concatenate([[0], np.cumsum(counts)])
        stop = self._starts[-1] if stop is None else stop
        self.first, self.stop = int(first), int(stop)
        self.levels = None if levels is None else np.asarray(levels, dtype=np.int64)
        shape = list(self.variables[0].shape)
        shape[0] = self.stop - self.first
        if self.levels is not None:
            shape[1] = self.levels.size
        self.shape = tuple(shape)
        self.dtype = self.variables[0].dtype

    def __getitem__(self, index):
        time, rest = index[0], tuple(index[1:])
        if isinstance(time, slice):
            steps = range(*time.indices(self.shape[0]))
            return np.ma.concatenate([self[(i,) + rest][None] for i in steps])
        global_step = self.first + int(time)
        file = int(np.searchsorted(self._starts, global_step, side="right")) - 1
        local = global_step - int(self._starts[file])
        variable = self.variables[file]
        if self.levels is None:
            return variable[(local,) + rest]
        rows = self.levels[rest[0]]
        low, high = int(rows.min()), int(rows.max()) + 1
        block = variable[(local, slice(low, high)) + rest[1:]]
        return block[rows - low]


def open_model(name, time_range, *, path=None, **options):
    """Open model ``name`` ("era5", "jawara", "jra3q", "merra2") with that
    reader's ``open_*`` and keyword ``options``. time_range: ``(first, last)``
    datetime64, one time, or a Dataset with ``time`` (as every reader).
    """
    readers = {"era5": open_era5, "jawara": open_jawara, "jra3q": open_jra3q,
               "merra2": open_merra2}
    key = str(name).lower().replace("-", "")
    if key not in readers:
        raise ValueError(f"unknown model {name!r}; available: "
                         f"{', '.join(readers)}.")
    return readers[key](time_range, path=path, **options)


def open_era5(time_range, *, path=None, matlab_compat=False, variable="t",
              min_pressure=None, max_pressure=None):
    """ERA5 on 137 model levels from daily files ``<ERA5>/YYYY/era5_YYYYdDDD.nc``
    (old and new layouts, may be mixed). time_range: ``(first, last)``
    datetime64, one time, or a Dataset with ``time``.

    matlab_compat: False (default): each column's own ``lnsp``; full-level
    pressure is the mean of the bounding half levels p_half = A + B ps
    (``data/ecmwf_l137.txt``). True: one fixed axis from ln ps = 11.06059
    (636 hPa), top level 0.01 hPa, as ``load_era5.m`` (SQ9); then
    ``min_pressure``, ``max_pressure`` (hPa) keep levels within them (only
    with matlab_compat=True; otherwise ValueError, as hybrid levels have no
    fixed pressure).
    variable: "t" (default) or another variable on the same grid ("u", "v").
    """
    if not isinstance(matlab_compat, (bool, np.bool_)):
        raise TypeError("matlab_compat must be True or False.")
    if not matlab_compat and (min_pressure is not None or max_pressure is not None):
        raise ValueError("min_pressure/max_pressure need matlab_compat=True (fixed "
                         "pressure levels); hybrid levels have no fixed pressure.")
    root = _root("era5", path)
    sources = _collect(root, time_range, lambda day: _era5_file(root, day))
    first, stop = _steps(sources, time_range)
    datasets = [s["ds"] for s in sources]
    var = [_variable(ds, variable) for ds in datasets]
    for v, s in zip(var, sources):
        if v.shape[1] != 137:
            raise ValueError(f"{s['file']} has {v.shape[1]} levels, not 137.")
    lon, lat = _coordinate(datasets, "longitude"), _coordinate(datasets, "latitude")
    a_half, b_half = ecmwf_l137()
    axes = ("time", "level", "latitude", "longitude")
    times = np.concatenate([s["times"] for s in sources])[first:stop]
    if not matlab_compat:
        lnsp = []
        for ds, s in zip(datasets, sources):
            if "lnsp" not in ds.variables:
                raise ValueError(
                    f"{s['file']} has no 'lnsp' (log surface pressure): ask for "
                    "matlab_compat=True (one fixed surface pressure) or "
                    "add lnsp to the file.")
            lnsp.append(ds["lnsp"])
        a_full, b_full = 0.5 * (a_half[:-1] + a_half[1:]), 0.5 * (b_half[:-1]
                                                                  + b_half[1:])
        vertical = HybridLevels(a_full, b_full, ConcatTime(lnsp, first, stop),
                                log_surface_pressure=True, pressure_scale=0.01)
        field = GriddedField(lon, lat, None, ConcatTime(var, first, stop), times,
                             axes=axes, vertical=vertical)
        what = "hybrid levels from lnsp"
    else:
        prs = matlab_pressure_axis()
        keep = np.ones(prs.size, dtype=bool)
        if min_pressure is not None:
            keep &= prs >= min_pressure
        if max_pressure is not None:
            keep &= prs <= max_pressure
        index = np.flatnonzero(keep)
        field = GriddedField(lon, lat, prs[index],
                             ConcatTime(var, first, stop, levels=index), times,
                             axes=axes)
        what = f"fixed levels at ln ps = {LNSP_MATLAB} (MATLAB loader)"
    return _finish(field, sources, first, stop, f"ERA5 {variable!r}, {what}")


def open_jawara(time_range, *, path=None, matlab_compat=False):
    """JAWARA temperature on pressure levels:
    ``<JAWARA>/regular/YYYY/jawara_t_YYYYMMDD.nc`` (hourly). Levels entirely
    missing at the first step are dropped; matlab_compat=True also drops both end
    levels, as MATLAB (SQ10). time_range as ``open_era5``.
    """
    root = _root("jawara", path)
    return _pressure_levels(
        "JAWARA", root, time_range, lambda day: _daily(root, day, "jawara_t_"),
        "level", 1.0, matlab_compat)


def open_jra3q(time_range, *, path=None, matlab_compat=False):
    """JRA-3Q temperature on pressure levels:
    ``<JRA-3Q>/regular/YYYY/jra3q_t_YYYYMMDD.nc`` (6-hourly, 57 levels).
    matlab_compat and time_range as ``open_jawara``.
    """
    root = _root("jra3q", path)
    return _pressure_levels(
        "JRA-3Q", root, time_range, lambda day: _daily(root, day, "jra3q_t_"),
        "pressure", 0.01, matlab_compat)


def open_merra2(time_range, *, path=None):
    """MERRA-2 temperature on 72 model levels with its own pressure ``PL``
    (``<MERRA2>/YYYY/merra2_t_YYYYDDD.nc``; ``StoredPressure``). time_range as
    ``open_era5``.
    """
    root = _root("merra2", path)
    sources = _collect(root, time_range, lambda day: _merra2_file(root, day))
    first, stop = _steps(sources, time_range)
    datasets = [s["ds"] for s in sources]
    values = ConcatTime([_variable(ds, "T") for ds in datasets], first, stop)
    pressure = ConcatTime([_variable(ds, "PL") for ds in datasets], first, stop)
    for ds in datasets:
        _check_pressure_units(ds["PL"], _PA, ds.filepath())
    times = np.concatenate([s["times"] for s in sources])[first:stop]
    field = GriddedField(_coordinate(datasets, "lon"), _coordinate(datasets, "lat"),
                         None, values, times, axes=("time", "level", "latitude",
                                                    "longitude"),
                         vertical=StoredPressure(pressure, pressure_scale=0.01))
    return _finish(field, sources, first, stop,
                   "MERRA-2 'T' with its mid-level pressure 'PL'")


def from_dataset(ds, variable="temperature", *, vertical=None, description=None,
                 time="time", level="pressure", longitude="longitude",
                 latitude="latitude"):
    """A ``GriddedField`` from the user's own regular gridded ``xarray.Dataset``.

    ``variable`` has dimensions (``time``,) ``level``, ``latitude``,
    ``longitude`` in any order (names given by the other arguments; time may be
    absent). vertical=None: ``level`` is fixed pressure (hPa); otherwise
    ``HybridLevels(a, b, ps, ...)`` or ``StoredPressure(p, ...)`` (lazy
    DataArrays in the order of their ``axes``). Longitudes ascending and regular,
    any range. Read only when sampled.
    """
    da = ds[variable]
    names = {time: "time", level: "level", latitude: "latitude",
             longitude: "longitude"}
    unknown = [d for d in da.dims if d not in names]
    if unknown:
        raise ValueError(f"{variable!r} has dimensions {unknown} that are not "
                         f"{list(names)}; select them first.")
    has_time = time in da.dims
    times = ds[time].values if has_time else None
    pressure = None
    if vertical is None:
        units = str(ds[level].attrs.get("units", "hPa")).lower()
        if units in ("pa", "pascal", "pascals"):
            raise ValueError(f"{level!r} must be in hPa; the dataset's is in Pa.")
        pressure = ds[level].values
    return GriddedField(ds[longitude].values, ds[latitude].values, pressure, da,
                        times, axes=tuple(names[d] for d in da.dims),
                        vertical=vertical, description=description
                        or str(ds.attrs.get("title", "")) or f"dataset {variable!r}")


def as_matlab_model(field):
    """The fixed-level model as ``load_era5.m`` returns it, for
    ``matlab.prepare_model``: dict ``Lon`` (-180..180, sorted, one padding column
    at each end), ``Lat`` (ascending), ``Prs`` (hPa, ascending), ``Time``
    (datenum), ``T`` [time, lon, lat, prs] float64 (all steps in memory).
    """
    from atmosgw.curate.matlab_time import datetime_to_datenum
    if field.column_dependent:
        raise TypeError("the MATLAB layout needs fixed pressure levels (open the "
                        "model with matlab_compat=True).")
    lon = np.where(field.longitude > 180.0, field.longitude - 360.0, field.longitude)
    order = np.argsort(lon, kind="stable")
    lon = lon[order]
    step = np.mean(np.diff(lon))
    n_time = 1 if field.times is None else field.times.size
    shape = (n_time, lon.size + 2, field.latitude.size, field.pressure.size)
    values = np.empty(shape)
    for i in range(n_time):
        one = field.values(None if field.times is None else i).astype(np.float64)
        one = one.reshape(field.pressure.size, field.latitude.size, -1)  # (k, j, i)
        one = one.transpose(2, 1, 0)[order]  # (lon, lat, prs)
        values[i] = np.concatenate([one[-1:], one, one[:1]], axis=0)
    return {"Lon": np.concatenate([[lon[0] - step], lon, [lon[-1] + step]]),
            "Lat": field.latitude.copy(), "Prs": field.pressure.copy(),
            "Time": np.zeros(1) if field.times is None
            else datetime_to_datenum(field.times), "T": values}


def ecmwf_l137():
    """The half-level coefficients ``(A [Pa], B)``, 138 values each."""
    lines = (_DATA / "ecmwf_l137.txt").read_text().splitlines()
    rows = {line.split(":")[0]: np.array(line.split(":")[1].split(","), dtype=float)
            for line in lines if line.startswith(("a_pa:", "b:"))}
    return rows["a_pa"], rows["b"]


def matlab_pressure_axis():
    """The 137 full-level pressures (hPa) of ``load_era5.m``: ln ps = 11.06059,
    level 1 set to 0.01 hPa."""
    a, b = ecmwf_l137()
    half = a + b * np.exp(LNSP_MATLAB)
    full = 0.5 * (half[:-1] + half[1:]) / 100.0
    full[0] = 0.01
    return full


# supporting functions


def _root(name, path):
    if path is not None:
        return Path(path)
    try:
        return Path(paths.dataset_dir(name))
    except (KeyError, FileNotFoundError, paths.DataDirNotSetError):
        pass
    folder, sub = _FOLDERS[name]
    root = paths.local_data_dir() / folder
    return root / sub if sub else root


def _year(day):
    return int(str(day.astype("datetime64[Y]")))


def _doy(day):
    return int((day - day.astype("datetime64[Y]").astype("datetime64[D]"))
               / np.timedelta64(1, "D")) + 1


def _era5_file(root, day):
    y = _year(day)
    return root / f"{y:04d}" / f"era5_{y:04d}d{_doy(day):03d}.nc"


def _merra2_file(root, day):
    y = _year(day)
    return root / f"{y:04d}" / f"merra2_t_{y:04d}{_doy(day):03d}.nc"


def _daily(root, day, prefix):
    y = _year(day)
    stamp = str(day).replace("-", "")
    return root / f"{y:04d}" / f"{prefix}{stamp}.nc"


def _range(time_range):
    # observations or a plan: the span of their valid times
    if hasattr(time_range, "variables") and "time" in time_range.variables:
        t = np.asarray(time_range["time"].values, dtype="datetime64[us]").reshape(-1)
        t = t[~np.isnat(t)]
        if t.size == 0:
            raise ValueError("the dataset given as time_range has no valid times.")
        return t.min(), t.max()
    t = np.atleast_1d(np.asarray(time_range, dtype="datetime64[us]"))
    if t.size not in (1, 2) or np.isnat(t).any():
        raise ValueError("time_range must be one time or (first, last), not NaT.")
    return t[0], t[-1]


def _decode_times(var):
    match = re.match(r"\s*(\w+)\s+since\s+(\d{4}-\d{2}-\d{2})(?:[ T](\d{2}:\d{2}"
                     r"(?::\d{2}(?:\.\d*)?)?))?", var.units)
    if not match or match.group(1) not in _UNITS:
        raise ValueError(f"cannot read the time units {var.units!r}.")
    # a reference time of day in another form (e.g. "6:00:00", "T06") was read
    # as 00:00, shifting every model time; only UTC markers may follow
    rest = var.units[match.end():].strip()
    if rest and not re.fullmatch(r"Z|UTC|[+-]0{1,2}:?0{2}", rest, re.IGNORECASE):
        raise ValueError(f"cannot read the time units {var.units!r}: the reference "
                         "time must be YYYY-MM-DD or YYYY-MM-DD hh:mm[:ss].")
    reference = match.group(2) + ("T" + match.group(3) if match.group(3) else "")
    calendar = str(getattr(var, "calendar", "standard")).strip().lower()
    if calendar in _NOLEAP_CALENDARS:
        return _decode_noleap(np.asarray(var[:], dtype=np.float64), match.group(1),
                              reference)
    if calendar not in _STANDARD_CALENDARS:
        raise ValueError(f"cannot read times in the calendar {calendar!r} (only "
                         f"{', '.join(_STANDARD_CALENDARS + _NOLEAP_CALENDARS)}): its "
                         "dates do not all match real ones (e.g. 30 February).")
    base = np.datetime64(reference, "us")
    seconds = np.asarray(var[:], dtype=np.float64) * _UNITS[match.group(1)]
    return base + np.round(seconds * 1e6).astype(np.int64).astype("timedelta64[us]")


def _decode_noleap(values, unit, reference):
    """datetime64 of times counted in years without 29 February (CAM and other
    climate models). Each such date also exists in the standard calendar."""
    dates = netCDF4.num2date(values, f"{unit} since {reference.replace('T', ' ')}",
                             calendar="noleap")
    times = np.empty(values.shape, dtype="datetime64[us]")
    for i, date in np.ndenumerate(dates):
        times[i] = np.datetime64(date.isoformat(), "us")
    return times


def _collect(root, time_range, file_of):
    """Open the daily files of a time range (plus the day before and after when
    present): list of dicts (file, ds, times).
    """
    first, last = _range(time_range)
    d0, d1 = first.astype("datetime64[D]"), last.astype("datetime64[D]")
    one_day = np.timedelta64(1, "D")
    required = [d0 + i * one_day for i in range(int((d1 - d0) / one_day) + 1)]
    missing = [file_of(d) for d in required if not file_of(d).is_file()]
    if missing:
        raise FileNotFoundError(
            "model files not found: " + ", ".join(str(m) for m in missing)
            + f" (looked in {root})")
    sources = []
    for day in [d0 - one_day] + required + [d1 + one_day]:
        file = file_of(day)
        if file.is_file():
            ds = _open(file)
            sources.append({"file": file, "ds": ds, "times": _decode_times(
                ds["valid_time" if "valid_time" in ds.variables else "time"])})
    times = np.concatenate([s["times"] for s in sources])
    if np.any(np.diff(times.astype(np.int64)) <= 0):
        raise ValueError("the time steps of the files are not ascending.")
    if times[0] > first:
        raise FileNotFoundError(
            f"no model step at or before {first}: {file_of(d0 - one_day)} is "
            "needed and not found.")
    if times[-1] < last:
        raise FileNotFoundError(
            f"no model step at or after {last}: {file_of(d1 + one_day)} is "
            "needed and not found.")
    return sources


def _open(file):
    """The process's open handle to file (opened again if closed or if the
    file changed since; an older handle is left to fields still using it)."""
    key = Path(file).resolve()
    stamp = key.stat().st_mtime_ns
    held = _HANDLES.get(key)
    if held is not None and held[0] == stamp and held[1].isopen():
        return held[1]
    ds = netCDF4.Dataset(key)
    _HANDLES[key] = (stamp, ds)
    return ds


def _steps(sources, time_range):
    """The range of step numbers (over all the files) that brackets the time
    range."""
    first, last = _range(time_range)
    times = np.concatenate([s["times"] for s in sources])
    start = max(int(np.searchsorted(times, first, side="right")) - 1, 0)
    stop = min(int(np.searchsorted(times, last, side="left")) + 1, times.size)
    return start, stop


def _check_pressure_units(var, accepted, file):
    """Refuse a pressure variable whose ``units`` is not in ``accepted`` (lower
    case); no attribute means the layout's unit.
    """
    units = getattr(var, "units", None)
    if units is not None and str(units).strip().lower() not in accepted:
        raise ValueError(f"{file}: {var.name!r} has units {units!r}; expected one "
                         f"of {sorted(accepted)}.")


def _variable(ds, name):
    if name not in ds.variables:
        raise ValueError(f"{ds.filepath()} has no variable {name!r}; it has "
                         f"{', '.join(ds.variables)}.")
    return ds[name]


def _coordinate(datasets, name):
    values = [np.asarray(ds[name][:], dtype=np.float64) for ds in datasets]
    for other in values[1:]:
        if other.shape != values[0].shape or not np.allclose(other, values[0]):
            raise ValueError(f"the files disagree about {name!r}.")
    return values[0]


def _finish(field, sources, first, stop, what):
    edge, used = 0, []
    for source in sources:
        n = source["times"].size
        if edge + n > first and edge < stop:
            used.append(str(source["file"]))
        edge += n
    field.files = tuple(used)
    field._open_files = [s["ds"] for s in sources]
    field.description = (f"{what}; {field.times.size} steps from {field.times[0]} "
                         f"to {field.times[-1]}; {len(used)} file(s)")
    return field


def _pressure_levels(name, root, time_range, file_of, level_name, to_hpa,
                     matlab_levels):
    sources = _collect(root, time_range, file_of)
    first, stop = _steps(sources, time_range)
    datasets = [s["ds"] for s in sources]
    var = [_variable(ds, "t") for ds in datasets]
    for ds in datasets:
        _check_pressure_units(ds[level_name], _PRESSURE_UNITS[to_hpa], ds.filepath())
    pressure = _coordinate(datasets, level_name) * to_hpa
    if matlab_levels:
        order = np.argsort(pressure, kind="stable")
        keep = np.sort(order[1:-1])
        note = "end levels dropped as the MATLAB loader"
    else:
        keep = np.arange(pressure.size)
        dead = [k for k in keep if np.ma.getmaskarray(var[0][0, k]).all()]
        keep = np.setdiff1d(keep, dead)
        note = (f"levels entirely missing dropped: {pressure[dead].tolist()} hPa"
                if dead else "all levels kept")
    times = np.concatenate([s["times"] for s in sources])[first:stop]
    field = GriddedField(_coordinate(datasets, "lon"), _coordinate(datasets, "lat"),
                         pressure[keep], ConcatTime(var, first, stop, levels=keep),
                         times, axes=("time", "level", "latitude", "longitude"))
    return _finish(field, sources, first, stop,
                   f"{name} temperature, {keep.size} levels ({note})")
