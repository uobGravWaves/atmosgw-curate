"""A "profile" Dataset rebuilt from the MATLAB struct that ``gw_struct`` makes
(the Python half of ``matlab/gw_dataset.m``; see docs/matlab.md).

``profile_from_matlab(variables, attrs_json, var_attrs_json, note)``:
``variables`` maps each name to {"values", "shape", "dims"}: the values in
MATLAB's column-major order (numbers, or a list of text), the Python shape and
the dimension names. Times arrive as datenums. Types follow the format: times
datetime64[us], flags uint16, ``detrend`` outputs float32, other numbers
float64, text as text. Attributes come as JSON text (MATLAB jsonencode of
``S.attrs`` and ``S.var_attrs``).

States: a value that is NaN where its flag has no "no value" state (e.g. NaN
spread by a convolution in MATLAB) gets ``not_computed``; other flags are kept
as they are. A <name>_uncertainty is set NaN wherever <name> is NaN (the format
requires it). ``data`` "raw" becomes "preprocessed" and ``preprocessing``
records the rebuild (with the note); ``state_counts`` is recounted. The result
is checked with ``validate(ds, "profile")``.
"""

import json

import numpy as np
import xarray as xr

from atmosgw.curate.data import states
from atmosgw.curate.data.formats import ANALYSIS_SUFFIXES, FORMATS, validate
from atmosgw.curate.matlab_time import datenum_to_datetime

_SPEC = FORMATS["profile"]["variables"]


def profile_from_matlab(variables, attrs_json, var_attrs_json, note=""):
    """A valid "profile" Dataset from gw_struct's struct (module docstring)."""
    attrs = json.loads(str(attrs_json)) or {}
    var_attrs = json.loads(str(var_attrs_json)) or {}
    if attrs.get("format") != "profile":
        raise ValueError(
            f"gw_dataset rebuilds 'profile' Datasets only (limb sounders, GNSS, "
            f"sondes as profiles); this struct's format is {attrs.get('format')!r}.")

    names = list(variables)
    data = {}
    for name in names:
        item = variables[name]
        values = _values(name, item["values"], tuple(int(s) for s in item["shape"]),
                         names)
        dims = tuple(str(d) for d in item["dims"])
        if values.ndim != len(dims):
            raise ValueError(f"{name!r}: {values.ndim}-D values but dimensions "
                             f"{dims}.")
        data[name] = xr.Variable(dims, values, attrs=_attrs(name, var_attrs, values))

    # NaN where the flag says there is a value: not computed (e.g. a kernel
    # reached a gap)
    set_counts = {}
    for name in names:
        flag_name = f"{name}_flag"
        if flag_name not in data or data[name].dtype.kind != "f":
            continue
        flags = data[flag_name].values
        new = np.isnan(data[name].values) & ~states.no_value_mask(flags)
        if np.any(new):
            flags = flags.copy()
            states.set_state(flags, new, "not_computed")
            data[flag_name] = xr.Variable(data[flag_name].dims, flags,
                                          attrs=data[flag_name].attrs)
            set_counts[name] = int(new.sum())

    # no uncertainty without a value (the format requires it)
    for name in names:
        label = f"{name}_uncertainty"
        if label in data and data[name].dims == data[label].dims:
            gone = np.isnan(np.asarray(data[name].values, dtype=float))
            if np.any(gone):
                u = data[label].values.copy()
                u[gone] = np.nan
                data[label] = xr.Variable(data[label].dims, u,
                                          attrs=data[label].attrs)

    attrs = _provenance(attrs, note, set_counts)
    if "state_counts" in attrs:
        attrs["state_counts"] = states.counts_text(
            {name: data[f"{name}_flag"].values for name in names
             if f"{name}_flag" in data})
    ds = xr.Dataset(data, attrs=attrs)
    validate(ds, "profile")  # (raises FormatError listing every problem)
    return ds


def _values(name, values, shape, names):
    """One variable's values in its Python shape and the format's type."""
    if isinstance(values, (list, tuple)) and any(isinstance(v, str) for v in values):
        return np.array([str(v) for v in values], dtype=object).reshape(shape,
                                                                         order="F")
    array = np.asarray(values).ravel()
    if array.size != int(np.prod(shape)):
        raise ValueError(f"{name!r}: {array.size} values for shape {shape}.")
    array = array.reshape(shape, order="F")
    if _SPEC.get(name, {}).get("kind") == "time":
        return datenum_to_datetime(array, resolution="us")
    if name.endswith("_flag") and name[:-5] in names:
        return array.astype(states.FLAG_DTYPE)
    if array.dtype.kind in "biu":
        return array
    if any(name.endswith(s) and name[:-len(s)] in names for s in ANALYSIS_SUFFIXES):
        return array.astype(np.float32)
    return array.astype(np.float64)


def _attrs(name, var_attrs, values):
    """A variable's attributes: those from MATLAB, with a flag's CF attributes
    from the state registry (JSON loses their type)."""
    out = dict(var_attrs.get(name) or {})
    if name.endswith("_flag") and values.dtype == states.FLAG_DTYPE:
        out.update(states.flag_attrs())
    return out


def _provenance(attrs, note, set_counts):
    attrs = dict(attrs)
    if attrs.get("data") == "raw":
        attrs["data"] = "preprocessed"
    text = "changed in MATLAB and rebuilt with gw_dataset"
    if note:
        text += f": {note}"
    if set_counts:
        text += " (NaN set not_computed: " + ", ".join(
            f"{k} {v}" for k, v in set_counts.items()) + ")"
    previous = str(attrs.get("preprocessing") or "")
    attrs["preprocessing"] = f"{previous}; {text}" if previous else text
    return attrs
