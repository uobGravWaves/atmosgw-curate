"""Sampling plans and weight tables saved to netCDF and loaded back.

Arrays round-trip bit for bit with their dtype; dictionaries are stored as JSON
and attributes come back as netCDF stores them (a list as a NumPy array). A
file of another format or version (``FILE_VERSION`` for plans,
``WEIGHTS_VERSION`` for weight tables), or a table whose stored plan no longer
matches its hash, is refused. Weight tables of version 1 are refused with a
request to rebuild them: their grid identity could not tell some grids apart
(a 13 x 12 and a 12 x 13 grid hashed the same). A loaded table applies exactly as the
original (``apply_weights`` still checks grid, plan and surface pressure).

>>> from atmosgw import save_plan, load_plan  # doctest: +SKIP
>>> save_plan(plan, "plan.nc"); plan = load_plan("plan.nc")  # doctest: +SKIP
"""

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import xarray as xr

from atmosgw.curate.data.netcdf import join_complex, split_complex

FILE_VERSION = 1  # sampling plan files
WEIGHTS_VERSION = 2  # weight table files (1: ambiguous grid hash, refused)
_DTYPE = "atmosgw_dtype"  # marks variables stored in another type
_SPARSE = ("h", "v", "w", "simple_w")
_ARRAYS = ("kind", "separable_index", "exception_index", "dependent", "simple_on",
           "simple_dependent", "on_grid_fraction", "valid_weight_fraction", "step",
           "model_time", "model_time_offset_seconds")
_LINEAR = ("time_before", "time_after", "time_fraction")


def save_plan(plan, path):
    """Write a sampling plan to a netCDF4 file."""
    from atmosgw.sample.plan import check_plan

    check_plan(plan)
    ds = _encode(plan)
    ds.attrs["file_format"] = "sampling_plan_file"
    ds.attrs["file_version"] = FILE_VERSION
    _write(ds, path, mode="w")


def load_plan(path):
    """A sampling plan from a file written by ``save_plan``."""
    from atmosgw.sample.plan import check_plan

    ds = _read(path, None)
    _check_file(ds, "sampling_plan_file", path)
    plan = _decode(ds)
    check_plan(plan)
    return plan


def save_weights(table, path):
    """Write a weight table (with its plan) to a netCDF4 file."""
    path = Path(path)
    _write(_table_dataset(table, "weight_table_file"), path, mode="w")
    _write(_encode(table.plan), path, mode="a", group="plan")
    if table.after is not None:
        _write(_table_dataset(table.after, "weight_table_part"), path, mode="a",
               group="after")


def load_weights(path):
    """A weight table from a file written by ``save_weights``."""
    from atmosgw.sample.engine import prepare_plan
    from atmosgw.sample.weights import _plan_hash

    ds = _read(path, None)
    _check_file(ds, "weight_table_file", path)
    plan = _decode(_read(path, "plan"))
    table = _table_from(ds, plan)
    if _plan_hash(prepare_plan(plan)[0]) != table.plan_hash:
        raise ValueError(f"{path}: the plan stored in the weight table file does not "
                         "match the table's recorded plan hash (the file is damaged "
                         "or was edited).")
    if ds.attrs.get("has_after"):
        after = _read(path, "after")
        _check_file(after, "weight_table_part", path)
        table.after = _table_from(after, plan)
        if table.after.plan_hash != table.plan_hash:
            raise ValueError(f"{path}: the second time step's table was built for "
                             "another plan (the file is damaged or was edited).")
    return table


# supporting functions


def _write(ds, path, mode, group=None):
    ds = split_complex(ds)  # (no netCDF complex types)
    encoding = {}
    for name in ds.variables:
        spec = {"_FillValue": None}  # no fill attribute: NaN is stored as NaN
        if ds[name].dtype.kind in "fiub" and ds[name].size > 0:
            spec.update(zlib=True, complevel=4)
        encoding[name] = spec
    ds.to_netcdf(path, mode=mode, group=group, engine="netcdf4", encoding=encoding)


def _read(path, group):
    with xr.open_dataset(path, group=group, engine="netcdf4", decode_times=False,
                         decode_timedelta=False, mask_and_scale=False,
                         decode_coords=False) as ds:
        return join_complex(ds.load())


def _check_file(ds, kind, path):
    if ds.attrs.get("file_format") != kind:
        raise ValueError(f"{path} is not a {kind} (its file_format is "
                         f"{ds.attrs.get('file_format')!r}).")
    wanted = FILE_VERSION if kind == "sampling_plan_file" else WEIGHTS_VERSION
    found = int(ds.attrs.get("file_version", -1))
    if found != wanted and kind != "sampling_plan_file" and found == 1:
        raise ValueError(f"{path} is a weight table of file_version 1, whose grid "
                         "identity could not tell some grids apart (e.g. 13 x 12 and "
                         "12 x 13): rebuild it with build_weights and save_weights.")
    if found != wanted:
        raise ValueError(f"{path} has file_version {ds.attrs.get('file_version')!r}; "
                         f"this version of atmosgw.sample reads {wanted}.")


def _encode(ds):
    """A copy of ``ds`` in types netCDF stores exactly, marked with the original
    dtypes for ``_decode``.
    """
    out = ds.copy()
    for name in list(out.variables):
        var = out[name]
        attrs = dict(var.attrs)
        if var.dtype.kind == "M":
            values = np.asarray(var.values).view(np.int64)
        elif var.dtype.kind == "b":
            values = np.asarray(var.values).astype(np.uint8)
        elif var.dtype.kind in "US":
            values = np.asarray(var.values).astype(object)
        else:
            continue
        attrs[_DTYPE] = str(var.dtype)
        out[name] = (var.dims, values, attrs)
    return out


def _decode(ds):
    """The dataset ``_encode`` was given, from what the file holds."""
    out = ds.copy()
    for name in list(out.variables):
        var = out[name]
        kind = var.attrs.get(_DTYPE)
        if kind is None:
            continue
        attrs = {k: v for k, v in var.attrs.items() if k != _DTYPE}
        if kind.startswith("datetime64"):
            values = np.asarray(var.values).astype(np.int64).view(kind)
        else:  # bool, or fixed-width strings
            values = np.asarray(var.values).astype(kind)
        out[name] = (var.dims, values, attrs)
    for key in ("file_format", "file_version"):
        out.attrs.pop(key, None)
    return out


def _table_dataset(table, kind):
    variables, attrs = {}, {}
    for name in _ARRAYS:
        variables[name] = ((f"{name}_n",), np.asarray(getattr(table, name)))
    for name in _LINEAR:
        value = getattr(table, name)
        if value is not None:
            variables[name] = ((f"{name}_n",), np.asarray(value))
    for name in _SPARSE:
        m = sp.csr_matrix(getattr(table, name))
        variables[f"{name}_data"] = ((f"{name}_nnz",), m.data)
        variables[f"{name}_indices"] = ((f"{name}_nnz",), m.indices.astype(np.int64))
        variables[f"{name}_indptr"] = ((f"{name}_rows",), m.indptr.astype(np.int64))
        attrs[f"{name}_shape"] = json.dumps([int(s) for s in m.shape])
    grid = table.grid
    variables["grid_longitude"] = (("grid_longitude_n",), np.asarray(grid["longitude"]))
    variables["grid_latitude"] = (("grid_latitude_n",), np.asarray(grid["latitude"]))
    variables["grid_vertical"] = (("grid_vertical_n",),
                                  np.frombuffer(grid["vertical"], dtype=np.uint8))
    if grid.get("times") is not None:
        variables["grid_times"] = (("grid_times_n",), np.asarray(grid["times"]))
    hashes = {}
    for t, (columns, digest) in table.dependence.items():
        variables[f"dependence_{int(t)}"] = ((f"dependence_{int(t)}_n",),
                                            np.asarray(columns, dtype=np.int64))
        hashes[str(int(t))] = digest
    if table.fixed_mask is not None:
        mask = np.asarray(table.fixed_mask, dtype=bool)
        variables["fixed_mask_bits"] = (("fixed_mask_bytes",),
                                        np.packbits(mask.reshape(-1)))
        attrs["fixed_mask_shape"] = json.dumps([int(s) for s in mask.shape])
    attrs.update({"file_format": kind, "file_version": WEIGHTS_VERSION,
                  "shape": json.dumps([int(s) for s in table.shape]),
                  "settings": json.dumps(table.settings),
                  "grid_hash": table.grid_hash, "plan_hash": table.plan_hash,
                  "dependence_hashes": json.dumps(hashes),
                  "has_after": int(getattr(table, "after", None) is not None)})
    return _encode(xr.Dataset(variables, attrs=attrs))


def _table_from(ds, plan):
    from atmosgw.sample.weights import WeightTable

    ds = _decode(ds)
    attrs = ds.attrs
    matrices = {}
    for name in _SPARSE:
        shape = tuple(json.loads(attrs[f"{name}_shape"]))
        matrices[name] = sp.csr_matrix(
            (ds[f"{name}_data"].values, ds[f"{name}_indices"].values,
             ds[f"{name}_indptr"].values), shape=shape)
    hashes = json.loads(attrs["dependence_hashes"])
    dependence = {int(t): (ds[f"dependence_{t}"].values, digest)
                  for t, digest in hashes.items()}
    fixed_mask = None
    if "fixed_mask_bits" in ds.variables:
        shape = tuple(json.loads(attrs["fixed_mask_shape"]))
        bits = np.unpackbits(ds["fixed_mask_bits"].values, count=int(np.prod(shape)))
        fixed_mask = bits.astype(bool).reshape(shape)
    grid = {"longitude": ds["grid_longitude"].values,
            "latitude": ds["grid_latitude"].values,
            "vertical": ds["grid_vertical"].values.astype(np.uint8).tobytes(),
            "times": ds["grid_times"].values if "grid_times" in ds.variables else None}
    table = WeightTable(
        shape=tuple(json.loads(attrs["shape"])),
        **{name: ds[name].values for name in _ARRAYS},
        **matrices, dependence=dependence, settings=json.loads(attrs["settings"]),
        grid_hash=str(attrs["grid_hash"]), plan_hash=str(attrs["plan_hash"]),
        plan=plan, grid=grid, fixed_mask=fixed_mask)
    for name in _LINEAR:
        if name in ds.variables:
            setattr(table, name, ds[name].values)
    return table
