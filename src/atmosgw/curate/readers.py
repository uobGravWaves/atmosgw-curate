"""
Finding and reading data files: format-level helpers shared by the loaders
(``find_files`` as MATLAB ``wildcardsearch``; ``read_mat``, ``read_hdf5``,
``read_netcdf`` as ``nph_getnet``; ``read_attrs``).
"""

import os
import re

import h5py
import netCDF4
import numpy as np


def find_files(root, pattern, case_sensitive=False, listing=None):
    """Paths (str) of files and folders below root whose path relative to root
    matches ``pattern`` anywhere, as MATLAB ``wildcardsearch``: ``*`` any
    characters, ``?`` one, ``.`` a dot, other characters regular-expression
    ones; ``os.pathsep`` separates alternatives; case ignored unless
    ``case_sensitive``. Order: per level, sub-folders by name (listed, then
    searched), then files by name; folder links followed. ``listing``:
    ``list_tree(root)``, to search one folder many times."""
    alternatives = pattern.split(os.pathsep)
    regex = "|".join(f"({_wildcard_to_regex(a)})" for a in alternatives)
    flags = 0 if case_sensitive else re.IGNORECASE
    compiled = re.compile(regex, flags)
    root = str(root)
    if not root.endswith(os.sep):
        root = root + os.sep
    if listing is None:
        listing = list_tree(root)
    return [path for path in listing if compiled.search(path[len(root):])]


def list_tree(root):
    """Every folder (with a trailing separator) and file below root, in
    find_files' search order."""
    root = str(root)
    if not root.endswith(os.sep):
        root = root + os.sep
    return _list(root)


def read_mat(path):
    """Variables of a .mat file (any version, via ``mat-io``) as a dict, in
    MATLAB shapes (row vector 1 x n); tables as DataFrame, a 1 x 1 struct as
    a dict (recursively); struct and cell arrays as ``mat-io`` gives them.
    Needs the optional ``matlab`` extra."""
    try:
        import matio
    except ImportError as error:
        raise ImportError(
            f"Reading {path} needs mat-io: "
            'install the "matlab" extra (Python 3.11-3.13), e.g. pip install '
            '"atmosgw-curate[matlab] @ git+https://github.com/uobGravWaves/'
            'atmosgw-curate" (README, Install), or uv sync --extra matlab'
        ) from error
    try:
        contents = matio.load_from_mat(str(path))
    except Exception as error:  # (truncated, empty or not a MAT-file)
        raise OSError(f"Cannot read {path}: {error}") from error
    return {
        name: _struct_to_dict(value)
        for name, value in contents.items()
        if not name.startswith("__")
    }


def read_hdf5(path, name):
    """One HDF5 dataset as float64, in file (C) order (2-D: the transpose of
    MATLAB's)."""
    try:
        f = h5py.File(path, "r")
    except OSError as error:
        raise OSError(f"Cannot read {path}: {error}") from error
    with f:
        if name not in f:
            raise KeyError(f"{name} not found in {path}")
        return np.asarray(f[name][()], dtype=np.float64)


def read_attrs(path, group="/"):
    """Attributes of a netCDF file or an HDF5 group, as a dict of text."""
    path = str(path)
    if path.lower().endswith((".nc", ".nc4")):
        with netCDF4.Dataset(path) as f:
            return {a: str(f.getncattr(a)) for a in f.ncattrs()}
    with h5py.File(path, "r") as f:
        if group not in f:
            return {}
        return {k: (v.decode(errors="replace") if isinstance(v, bytes)
                    else str(v.ravel()[0].decode(errors="replace")
                             if isinstance(v, np.ndarray) and v.size == 1
                             and isinstance(v.ravel()[0], bytes) else v))
                for k, v in f[group].attrs.items()}


def read_netcdf(path, names, rows=None):
    """Dict of netCDF variables as MATLAB nph_getnet: numeric as float64,
    ``_FillValue`` then ``missing_value`` to NaN, then ``scale_factor`` and
    ``add_offset`` (``valid_range`` not applied); text as read. File (C)
    order (2-D: transpose of rCDF's). ``rows``: read only these indices of
    the first dimension."""
    out = {}
    with netCDF4.Dataset(path) as f:
        f.set_auto_maskandscale(False)
        f.set_auto_chartostring(False)
        for name in names:
            var = f.variables[name]
            raw = var[rows, ...] if rows is not None else var[...]
            raw = np.asarray(raw)
            if raw.dtype.kind not in "biuf":
                out[name] = raw
                continue
            value = raw.astype(np.float64)
            attrs = {a.lower(): var.getncattr(a) for a in var.ncattrs()}
            for key in ("_fillvalue", "missing_value"):
                flag = np.asarray(attrs.get(key, ""))
                if flag.dtype.kind in "biuf":  # (every value, if several)
                    value[np.isin(value, flag.ravel().astype(np.float64))] = np.nan
            if "scale_factor" in attrs:
                value = value * np.float64(attrs["scale_factor"])
            if "add_offset" in attrs:
                value = value + np.float64(attrs["add_offset"])
            out[name] = value
    return out


def read_netcdf_present(path, names, rows=None):
    """read_netcdf of those of names that the file has (others left out)."""
    with netCDF4.Dataset(path) as f:
        present = [n for n in names if n in f.variables]
    return read_netcdf(path, present, rows=rows)


# supporting functions


def _wildcard_to_regex(pattern):
    """MATLAB regexptranslate('wildcard', ...): only '.', '*' and '?' change."""
    return pattern.replace(".", r"\.").replace("*", ".*").replace("?", ".")


def _list(folder):
    """Depth-first listing in regexpdir order (each sub-folder, then its
    contents; then the files), as the MATLAB search visits them."""
    found = []
    try:
        names = sorted(os.listdir(folder))
    except FileNotFoundError:
        return found
    folders = [n for n in names if os.path.isdir(os.path.join(folder, n))]
    files = [n for n in names if not os.path.isdir(os.path.join(folder, n))]
    for name in folders:
        path = os.path.join(folder, name) + os.sep
        found.append(path)
        found.extend(_list(path))
    found.extend(os.path.join(folder, name) for name in files)
    return found


def _struct_to_dict(value):
    """A 1 x 1 MATLAB struct (structured array) as a dict of its fields."""
    if isinstance(value, np.ndarray) and value.dtype.names and value.size == 1:
        return {
            name: _struct_to_dict(value[name].reshape(-1)[0])
            for name in value.dtype.names
        }
    return value
