"""
Readers: model files opened lazily as ``GriddedField`` objects.

Inputs and outputs
------------------
``open_model(name, time_range, *, path=None, **options)`` opens the model
``name`` ("era5", "jawara", "jra3q" or "merra2") and calls

- ``open_era5(time_range, *, path=None, surface_pressure="file", variable="t",
  min_pressure=None, max_pressure=None)``: daily files
  ``<ERA5>/YYYY/era5_YYYYdDDD.nc`` on 137 model levels, in two layouts found
  in the group's archive: old (dimensions ``time``, ``level``; ``t`` and
  ``lnsp`` packed short integers; time in hours since 1900-01-01) and new
  (``valid_time``, ``model_level``; float32; seconds since 1970-01-01); the two
  may be mixed. ``surface_pressure="file"``: ``HybridLevels`` from the file's
  ``lnsp`` (ln of the surface pressure in Pa): full-level pressure is the mean
  of the two bounding half-level pressures, p_half = A + B ps, with the A and B
  of ``data/ecmwf_l137.txt``. ``"matlab"``: what the MATLAB loader does, one
  fixed pressure axis for every column from ln ps = 11.06059 (ps = 636 hPa),
  with the top level set to 0.01 hPa (fixed levels; ``min_pressure`` and
  ``max_pressure`` (hPa) keep the levels within them, as the loader's
  ``inrange``). ``variable``: another variable of the files on the same grid
  (``"u"``, ``"v"``).
- ``open_jawara(time_range, *, path=None, matlab_levels=False)``:
  ``<JAWARA>/regular/YYYY/jawara_t_YYYYMMDD.nc`` (``t``; ``level`` in hPa;
  hourly), ``open_jra3q(...)`` (same arguments):
  ``<JRA-3Q>/regular/YYYY/jra3q_t_YYYYMMDD.nc`` (``pressure`` in Pa; 6-hourly).
  All levels are kept, except the ones that are entirely missing at the first
  step (reported in ``field.description``); ``matlab_levels=True`` drops the
  lowest-pressure and the highest-pressure level, as the MATLAB loaders
  (``Prs(2:end-1)``) do.
- ``open_merra2(time_range, *, path=None)``: ``<MERRA2>/YYYY/merra2_t_YYYYDDD.nc``,
  ``T`` and the mid-level pressure ``PL`` (Pa) on 72 model levels (level 1 at the
  top): ``StoredPressure``.
- ``from_dataset(ds, variable="temperature", *, vertical=None, ...)``: a user's
  own regular gridded ``xarray.Dataset``.
- ``as_matlab_model(field)``: the arrays of the MATLAB loader's layout (see
  ``matlab.model_from_field``) of a fixed-level field.

``time_range``: ``(first, last)`` datetime64 (or a single time), or the
observations or a plan themselves (a Dataset with ``time``: the span of its
valid times, NaT ignored, as ``open_era5(obs)``): the model steps
returned are the last step at or before ``first`` and the first step at or
after ``last`` and all between (so the steps that bracket every time of the
range, whether sampled "nearest" or "linear"), spanning the daily files, the
day before and the day after included when they exist. A day of the range
whose file is missing, or no step at or after ``last``, raises
``FileNotFoundError`` listing the files looked for. Folders: ``path`` if
given; else ``atmosgw.curate.paths.dataset_dir(name)`` if configured there;
else the data root (``local_data_dir()``) / ERA5, JAWARA/regular,
JRA-3Q/regular or MERRA2. Every field has ``description`` and ``files`` (the
files whose steps it uses). Nothing is read but coordinates, times and the
first step's level mask: values are read in blocks by the engine, across the
daily files, by ``ConcatTime``, a lazy concatenation of one variable of
several files along time that also picks levels.

Science
-------
ERA5 full levels. p_k = (p_half[k-1] + p_half[k]) / 2 with p_half = A + B ps,
levels counted from the top (k = 1 ... 137, p_half[0] = 0): ECMWF's definition
of the full-level pressure used for graphics and interpolation (the value at
the layer's mid-point in pressure). It is linear in ps, so a hybrid level pair
a_k = (A[k-1] + A[k]) / 2, b_k likewise, describes it exactly. The MATLAB
loader (``load_era5.m``) uses ln ps = 11.06059 for every column and sets level 1
to 0.01 hPa because its routine gives a NaN there (this reader: 0.010002 hPa,
set to 0.01 exactly in ``"matlab"`` mode). The L137 coefficients: a copy of the
group's ``ecmwf_prs_v3.m``, checked against ECMWF's table at every row (see
``data/ecmwf_l137.txt``; nine rows tested in ``tests/sample/test_sample_readers.py``).
The
packed ``t`` and ``lnsp`` of the old files are decoded by netCDF4 (scale and
offset; the fill value becomes NaN).

JAWARA and JRA-3Q levels are those of the files (JAWARA: 124 levels in hPa
down to 1e-6 hPa; the top one is entirely missing in the files read, so it is
dropped; JRA-3Q: 57 levels, 274 hPa to 0.01 hPa). The MATLAB loaders drop the
two end levels of the 57 or 124 (a quirk, ``docs/sample/quirks.md``).

Origin
------
New code. The coefficient table is copied from ``ecmwf_prs_v3.m`` (the group's
MatlabFunctions repository, 2021); the file layouts and the "matlab"
mode follow ``load_era5.m``, ``load_jawara.m``, ``load_jra3q.m`` and
``load_merra2.m`` of Model-Sampling.

Validation
----------
``tests/sample/test_sample_readers.py`` (synthetic files in every layout; always run)
and
``tests/sample/test_real_models.py`` (local data).

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> from atmosgw.sample.fields.readers import open_model  # doctest: +SKIP
>>> t = np.datetime64("2007-01-01T06:00")  # doctest: +SKIP
>>> field = open_model("era5", (t, t))  # doctest: +SKIP

Change log
----------
2026/12/02 [Claude] first version
2026/12/02 [Claude] check the units of the level and PL variables; no personal name
2026/12/03 [Claude] time_range may be the observations or a plan (their time span)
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
_UNITS = {"seconds": 1.0, "minutes": 60.0, "hours": 3600.0, "days": 86400.0}
_HPA = ("hpa", "millibar", "millibars", "mbar", "mb")
_PA = ("pa", "pascal", "pascals")
_PRESSURE_UNITS = {1.0: _HPA, 0.01: _PA}  # by the factor to hPa


class ConcatTime:
    """One variable of several files as one lazy array along its first axis.

    ``variables``: netCDF4 variables (or any arrays) with the same other axes;
    only steps ``first`` to ``stop`` of the concatenation are visible.
    ``levels``: optional stored indices of the levels (axis 1) to keep. Indexing
    is by (time, ...) with an integer or slice first; the rest is forwarded, so
    a read touches only the files and slices asked for."""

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
    """Open the model ``name`` (see the module docstring)."""
    readers = {"era5": open_era5, "jawara": open_jawara, "jra3q": open_jra3q,
               "merra2": open_merra2}
    key = str(name).lower().replace("-", "")
    if key not in readers:
        raise ValueError(f"unknown model {name!r}; available: "
                         f"{', '.join(readers)}.")
    return readers[key](time_range, path=path, **options)


def open_era5(time_range, *, path=None, surface_pressure="file", variable="t",
              min_pressure=None, max_pressure=None):
    """ERA5 on 137 model levels (see the module docstring)."""
    if surface_pressure not in ("file", "matlab"):
        raise ValueError("surface_pressure must be 'file' or 'matlab'.")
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
    if surface_pressure == "file":
        lnsp = []
        for ds, s in zip(datasets, sources):
            if "lnsp" not in ds.variables:
                raise ValueError(
                    f"{s['file']} has no 'lnsp' (log surface pressure): ask for "
                    "surface_pressure='matlab' (one fixed surface pressure) or "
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


def open_jawara(time_range, *, path=None, matlab_levels=False):
    """JAWARA temperature on pressure levels (see the module docstring)."""
    root = _root("jawara", path)
    return _pressure_levels(
        "JAWARA", root, time_range, lambda day: _daily(root, day, "jawara_t_"),
        "level", 1.0, matlab_levels)


def open_jra3q(time_range, *, path=None, matlab_levels=False):
    """JRA-3Q temperature on pressure levels (see the module docstring)."""
    root = _root("jra3q", path)
    return _pressure_levels(
        "JRA-3Q", root, time_range, lambda day: _daily(root, day, "jra3q_t_"),
        "pressure", 0.01, matlab_levels)


def open_merra2(time_range, *, path=None):
    """MERRA-2 temperature on 72 model levels with its own pressure ``PL``."""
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
    ``longitude`` in any order (named by the other arguments; the time dimension
    may be absent). With ``vertical=None`` the ``level`` coordinate is the
    fixed pressure (hPa) of every column; otherwise give
    ``HybridLevels(a, b, ps, ...)`` or ``StoredPressure(p, ...)`` (their data
    arrays should be lazily loaded ``DataArray`` s with the dimension order
    given by their ``axes``). Longitudes need to be ascending and regular, any
    range. The variable stays on disk until sampled."""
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
    """The model as the MATLAB loaders (``load_era5.m``) return it, ready for
    ``matlab.prepare_model(Lon, Lat, Prs, Time, T)``: a dict ``Lon`` (wrapped
    to -180..180, sorted, one padding column at each end: the first minus and
    the last plus the mean spacing), ``Lat`` (ascending), ``Prs`` (hPa,
    ascending), ``Time`` (datenum) and ``T`` [time, lon, lat, prs] (float64;
    one whole time step is held at a time while it is made, and the result
    holds all the field's steps). Fixed levels only."""
    from atmosgw.curate.matlab_time import datetime_to_datenum
    if field.column_dependent:
        raise TypeError("the MATLAB layout needs fixed pressure levels (open the "
                        "model with surface_pressure='matlab').")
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
    base = np.datetime64(match.group(2) + ("T" + match.group(3)
                                           if match.group(3) else ""), "us")
    seconds = np.asarray(var[:], dtype=np.float64) * _UNITS[match.group(1)]
    return base + np.round(seconds * 1e6).astype(np.int64).astype("timedelta64[us]")


def _collect(root, time_range, file_of):
    """Open the daily files of a time range, the day before and the day after
    included when they exist. Returns a list of dicts (file, ds, times)."""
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
            ds = netCDF4.Dataset(file)
            sources.append({"file": file, "ds": ds, "times": _decode_times(
                ds["valid_time" if "valid_time" in ds.variables else "time"])})
    times = np.concatenate([s["times"] for s in sources])
    if np.any(np.diff(times.astype(np.int64)) <= 0):
        raise ValueError("the time steps of the files are not ascending.")
    if times[-1] < last:
        raise FileNotFoundError(
            f"no model step at or after {last}: {file_of(d1 + one_day)} is "
            "needed and not found.")
    return sources


def _steps(sources, time_range):
    """The range of step numbers (over all the files) that brackets the time
    range."""
    first, last = _range(time_range)
    times = np.concatenate([s["times"] for s in sources])
    start = max(int(np.searchsorted(times, first, side="right")) - 1, 0)
    stop = min(int(np.searchsorted(times, last, side="left")) + 1, times.size)
    return start, stop


def _check_pressure_units(var, accepted, file):
    """Refuse a pressure variable whose ``units`` attribute is not one of
    ``accepted`` (lower case); a variable without the attribute is taken as
    the layout's unit."""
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
