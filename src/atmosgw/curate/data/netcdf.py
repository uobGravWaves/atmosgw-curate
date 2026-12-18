"""Write Datasets in the common formats to netCDF, and read them back exactly.

``to_netcdf`` / ``load_netcdf``: the same variables, types, states and
attributes, times exact to the microsecond. Only valid Datasets are written,
and a failed write leaves no file. See help(to_netcdf); formats:
docs/formats.md.
"""

import os
import uuid
from pathlib import Path

import numpy as np
import xarray as xr

from atmosgw.curate.data.formats import FORMATS, FormatError, data_variables, validate

# resolution of packed values (pack=True), by variable kind
TEMPERATURE_RESOLUTION = 0.01  # K, data variables in K
UNCERTAINTY_RESOLUTION = 0.001  # K, their uncertainties
POSITION_RESOLUTION = 1e-7  # degrees (about 1 cm)
HEIGHT_RESOLUTION = 1e-6  # km (1 mm)

_POSITIONS = ("latitude", "longitude", "native_latitude", "native_longitude")
_HEIGHTS = ("altitude", "dx")
_TIME_UNITS = "microseconds since 1970-01-01"
_COMPRESSION = {"zlib": True, "complevel": 4, "shuffle": True}
# analysis outputs (analyse_waves / wave_parameters): written and read without
# a format check (they have no schema) and never packed
WAVE_RECORD_FORMATS = ("wave_record", "wave_record_swath", "wave_record_grid_4d")


def to_netcdf(ds, path, pack=False, clobber=False, drop=None):
    """Write a valid Dataset in one of the formats to netCDF-4 (zlib level 4, shuffle).

    ds : Dataset ("profile", "swath", "time_height", "trajectory" or "grid_4d";
        checked with ``data.validate`` first, ``FormatError``, nothing written),
        or the output of ``analyse_waves`` / ``wave_parameters`` (not checked;
        never packed).
    path : str or Path; its folder must exist.
    pack : bool, False. Lossy CF packing (int16, else int32, else unpacked;
        float32 variables int16 or unpacked, as an int32 packing with a float32
        scale reads back as float64; never clipped; read back within half the
        resolution, in the original float type): data in K 0.01 K, their
        ``_uncertainty`` 0.001 K, positions 1e-7 degree, ``altitude`` and
        ``dx`` 1e-6 km. Positions and heights that are exactly float32 are left
        unpacked (they compress better). Never
        packed: variables with < 2 dims, no finite value or infinities,
        pressure, times, flags, indices, text, ``additional_vars``. Use for
        archives, not bit-for-bit reproduction.
    clobber : bool, False. Replace an existing file; otherwise
        ``FileExistsError``. Without it, of several jobs writing one new file
        exactly one succeeds (hard link; not atomic on filesystems without
        them).
    drop : None, or a name or list of names: variables left out of the file
        (names not in ds are ignored); the rest must still be a valid Dataset.

    Complex variables are stored as two float variables ``<name>_real`` and
    ``<name>_imag`` (attribute ``complex_part``), never as a netCDF complex
    type; ``load_netcdf`` joins them again, exactly.
    Times are stored as int64 microseconds since 1970 (NaT as ``_FillValue``).
    Any encoding carried from a read file is ignored (re-saving a packed file
    without ``pack`` stores it unpacked). Missing text values are stored, and
    read back, as empty text.

    >>> to_netcdf(ds, "/path/to/saber_2007-01-01.nc")  # doctest: +SKIP
    """
    if not isinstance(pack, (bool, np.bool_)) or not isinstance(clobber,
                                                                (bool, np.bool_)):
        raise TypeError("pack and clobber must be True or False.")
    if drop is not None:
        names = [drop] if isinstance(drop, str) else [str(n) for n in drop]
        ds = ds.drop_vars([n for n in names if n in ds.variables])
    format_name = ds.attrs.get("format")
    record = format_name in WAVE_RECORD_FORMATS
    if format_name not in FORMATS and not record:
        raise FormatError(
            f"The Dataset's 'format' attribute is {format_name!r}, not one of "
            f"{', '.join((*FORMATS, *WAVE_RECORD_FORMATS))}: to_netcdf writes "
            "only Datasets in the package's formats (use the Dataset's own "
            "to_netcdf for others).")
    if not record:
        validate(ds, format_name)  # (raises FormatError listing every problem)

    path = Path(os.path.expandvars(str(path))).expanduser()
    if not path.parent.is_dir():
        raise FileNotFoundError(f"The folder {path.parent} does not exist.")
    if path.exists() and not clobber:
        raise FileExistsError(f"{path} exists: pass clobber=True to replace it.")

    # (a shallow copy without the encodings of any file it was read from)
    out = split_complex(ds.copy(deep=False))
    for variable in out.variables.values():
        variable.encoding = {}
    encoding = {name: _encoding(name, out[name], format_name, pack and not record)
                for name in out.variables}

    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex[:12]}.partial")
    try:
        out.to_netcdf(temporary, engine="netcdf4", format="NETCDF4",
                      encoding=encoding)
        if clobber:
            os.replace(temporary, path)
        else:
            _publish_new(temporary, path)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise


def _publish_new(temporary, path):
    """Move the temporary file to path only if path does not exist (atomic via os.link
    where available)."""
    try:
        os.link(temporary, path)
    except FileExistsError:
        raise FileExistsError(f"{path} exists: pass clobber=True to replace it.") \
            from None
    except OSError:  # (no hard links here: the check and rename are separate)
        if path.exists():
            raise FileExistsError(f"{path} exists: pass clobber=True to replace "
                                  "it.") from None
        os.replace(temporary, path)
        return
    try:  # (path is complete; a temporary file left behind is only clutter)
        temporary.unlink()
    except OSError:
        pass


def load_netcdf(path):
    """Read a netCDF file of a Dataset in one of the formats into memory, unpacked,
    times as datetime64[us].

    Checked with ``data.validate`` (``FormatError``; use ``xarray.load_dataset``
    to read an invalid file anyway); wave records are not checked.
    """
    path = Path(os.path.expandvars(str(path))).expanduser()
    ds = join_complex(xr.load_dataset(
        path, engine="netcdf4", decode_times=xr.coders.CFDatetimeCoder(time_unit="us")))
    format_name = ds.attrs.get("format")
    if format_name in WAVE_RECORD_FORMATS:
        return ds
    if format_name not in FORMATS:
        raise FormatError(f"{path}: the 'format' attribute is {format_name!r}, not "
                          f"one of {', '.join((*FORMATS, *WAVE_RECORD_FORMATS))} "
                          "(read it with xarray.load_dataset instead).")
    validate(ds, format_name)
    return ds


def split_complex(ds):
    """Each complex variable as ``<name>_real`` and ``<name>_imag`` (same dims,
    attributes and float precision, plus ``complex_part`` "real"/"imag"), so no
    netCDF complex type is needed; ``join_complex`` reverses it exactly."""
    complex_names = [n for n, v in ds.variables.items() if v.dtype.kind == "c"]
    if not complex_names:
        return ds
    out = ds.copy(deep=False)
    for name in complex_names:
        variable = out.variables[name]
        if name in out.indexes:
            raise ValueError(f"{name!r} is a complex dimension coordinate: it "
                             "cannot be split into real and imaginary parts.")
        taken = [f"{name}_{p}" for p in ("real", "imag")
                 if f"{name}_{p}" in out.variables]
        if taken:
            raise ValueError(f"Cannot split complex variable {name!r}: "
                             f"{', '.join(taken)} already exist.")
        coord = name in out.coords
        out = out.drop_vars(name)
        for part in ("real", "imag"):
            values = getattr(np.asarray(variable.values), part)
            split = xr.Variable(variable.dims, values,
                                {**variable.attrs, "complex_part": part})
            if coord:
                out = out.assign_coords({f"{name}_{part}": split})
            else:
                out[f"{name}_{part}"] = split
    return out


def join_complex(ds):
    """Join the ``<name>_real`` / ``<name>_imag`` pairs written by ``split_complex``
    into complex variables (complex64 from float32 parts, else complex128)."""
    for real_name in [n for n, v in ds.variables.items()
                      if v.attrs.get("complex_part") == "real"
                      and n.endswith("_real")]:
        name = real_name[: -len("_real")]
        imag_name = f"{name}_imag"
        if (imag_name not in ds.variables
                or ds.variables[imag_name].attrs.get("complex_part") != "imag"):
            continue
        real, imag = ds.variables[real_name], ds.variables[imag_name]
        dtype = (np.complex64 if real.dtype == np.float32 and imag.dtype == np.float32
                 else np.complex128)
        values = np.empty(real.shape, dtype)
        values.real, values.imag = real.values, imag.values
        attrs = {k: v for k, v in real.attrs.items() if k != "complex_part"}
        joined = xr.Variable(real.dims, values, attrs)
        coord = real_name in ds.coords
        ds = ds.drop_vars([real_name, imag_name])
        if coord:
            ds = ds.assign_coords({name: joined})
        else:
            ds[name] = joined
    return ds


# supporting functions


def _encoding(name, variable, format_name, pack):
    """netCDF encoding of one variable: compression, time units, packing."""
    kind = variable.dtype.kind
    if kind == "M":  # times: microseconds, exact
        return {"units": _TIME_UNITS, "dtype": "int64",
                "_FillValue": np.iinfo(np.int64).min, **_compressed(variable)}
    if kind not in "biuf":  # (text)
        return {}
    encoding = dict(_compressed(variable))
    resolution = _resolution(name, variable, format_name) if pack else None
    if resolution is not None:
        encoding.update(_packing(variable, resolution))
    return encoding


def _compressed(variable):
    """Compression settings, none for empty variables (no chunks to compress)."""
    return dict(_COMPRESSION) if variable.size else {}


def _resolution(name, variable, format_name):
    """The packing resolution of a variable, or None if it is never packed."""
    if variable.ndim < 2 or variable.dtype.kind != "f":
        return None
    data_names = data_variables(format_name)
    in_kelvin = variable.attrs.get("units") == "K"
    if name in data_names and in_kelvin:
        return TEMPERATURE_RESOLUTION
    if (name.endswith("_uncertainty") and name[: -len("_uncertainty")] in data_names
            and in_kelvin):
        return UNCERTAINTY_RESOLUTION
    if name in _POSITIONS + _HEIGHTS:
        # values read from float32 files (not computed) already compress
        # well, and packing them would only make the file larger and lose
        # their last digits (native SABER 2015-07-01: 5.3 MB, 6.1 MB packed)
        if _float32_exact(variable):
            return None
        return POSITION_RESOLUTION if name in _POSITIONS else HEIGHT_RESOLUTION
    return None


def _float32_exact(variable):
    """True if every value is exactly a float32 value."""
    values = np.asarray(variable.values)
    if values.dtype == np.float32:
        return True
    with np.errstate(over="ignore", invalid="ignore"):
        return bool(np.array_equal(values.astype(np.float32).astype(values.dtype),
                                   values, equal_nan=True))


def _packing(variable, resolution):
    """CF packing at resolution in the smallest of int16/int32 without clipping ({} if
    neither); scale in the variable's float type. float32: int16 only (netCDF
    readers decode int32 with a float32 scale as float64, so the file would not
    load as the format; the resolution is never coarsened to fit int16)."""
    values = np.asarray(variable.values, dtype=np.float64)
    if np.any(np.isinf(values)):
        return {}
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {}
    low, high = float(finite.min()), float(finite.max())
    offset = resolution * np.round((low + high) / 2 / resolution)
    steps = np.round((np.array([low, high]) - offset) / resolution)
    real = variable.dtype.type
    for int_type in (np.int16,) if real is np.float32 else (np.int16, np.int32):
        info = np.iinfo(int_type)
        if info.min < steps[0] and steps[1] <= info.max:  # (the minimum is the fill)
            return {"dtype": np.dtype(int_type).name, "scale_factor": real(resolution),
                    "add_offset": real(offset), "_FillValue": int_type(info.min)}
    return {}
