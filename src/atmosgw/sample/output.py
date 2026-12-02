"""
Sample a model as an instrument would observe it, and return a profile Dataset.

Inputs and outputs
------------------
``sample_model(obs, model, characterisation, *, route="direct",
nodes=DEFAULT_NODES, extent_sigma=4.0, time="nearest", instrument=None)`` -> a
"profile" ``xarray.Dataset`` that passes ``atmosgw.curate.data.validate`` and
goes into ``detrend`` and ``analyse_waves`` unchanged.

- ``obs``: the observations' "profile" Dataset (``load_limb_sounders``): its
  geolocation, times and pressures say where and when to sample. Not altered.
- ``model``: a ``fields.base.Field`` (e.g. ``GriddedField``,
  ``synthetic_field``) or an ``xarray.Dataset`` with coordinates
  ``longitude``, ``latitude``, ``pressure`` (hPa), ``time`` and variable
  ``temperature`` (made into a ``GriddedField``).
- ``characterisation``: mapping, path or name (see ``characterisation``).
- ``route``: "direct", "factored" (gridded model, limb geometry), "table"
  (builds a weight table and applies it once) or "auto" (factored where it
  is valid, else direct). The result is the same to rounding; ``options``
  records ``route`` (asked for) and ``route_used``. ``nodes``,
  ``extent_sigma``, ``time``: see ``engine``.
- ``instrument``: the instrument imitated; default the characterisation's.

The output keeps ``obs``'s profile order, ``latitude``, ``longitude``,
``time``, ``altitude``, ``pressure`` (with its flag, origin and uncertainty)
and the source indices (``source_profile``, ``source_file``, untouched,
1-based) and ``original_files``, ``dx``. It replaces ``temperature``
(float32, origin "derived"; flag: state ``derived`` on values and
``not_computed`` where NaN) and adds (profile, level): float32
``temperature_point`` (with its own flag), ``on_grid_fraction``,
``valid_weight_fraction``; float64 ``model_time_offset_seconds`` (model minus
observation, s) and ``line_of_sight_azimuth`` (degree, as used);
datetime64[us] ``model_time`` (NaT where the field has no times).

Every other variable of ``obs`` (winds, uncertainties of the observed
temperature, retrieval extras ...) is dropped as no longer true, and listed in
the ``availability`` attribute: winds ``not_requested``, uncertainties
``not_provided``. Measurements that cannot be sampled (see ``plan``) or have no
value are NaN with state ``not_computed`` (no observation flags are carried
over: the sampled value does not depend on whether the observation was good).

Attributes: those of ``obs``, with ``instrument`` (imitated), ``data``
"sampled", ``sampled_from`` (the model's description),
``characterisation`` (the id), ``characterisation_sha256``,
``atmosgw_sample_version``, ``options`` (JSON: route, nodes, extent_sigma,
time, counts and, as ``observation_options``, the observations' own
``options``), ``availability`` and ``state_counts`` as the format requires.

Science
-------
See ``engine`` and ``plan``. Sampled values are NaN-free only where the blob
overlaps model data; there is no minimum ``valid_weight_fraction``, so apply
your own threshold to it. Calculations are float64; the stored values float32.

Origin
------
New code, after ``sampling_core_v3.m`` (Model-Sampling, commit 9e2c32b).

Validation
----------
``tests/test_output.py`` (``validate``, and a vertical-wave test through
``detrend`` and ``analyse_waves``).

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> from atmosgw.sample import sample_model  # doctest: +SKIP
>>> name = "HIRDLS-TEMPERATURE-gaussian/1"  # doctest: +SKIP
>>> sampled = sample_model(obs, model_ds, name)  # doctest: +SKIP

Change log
----------
2026/12/02 [Claude] first version
"""

import json
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import xarray as xr
from atmosgw.curate import __version__ as curate_version
from atmosgw.curate.data import states
from atmosgw.curate.data.formats import FORMATS

from atmosgw.sample.characterisation import read_characterisation
from atmosgw.sample.engine import sample_direct, sample_factored
from atmosgw.sample.fields.base import Field
from atmosgw.sample.fields.gridded import GriddedField
from atmosgw.sample.plan import PLAN_DIMS, check_plan, make_plan
from atmosgw.sample.quadrature import DEFAULT_NODES
from atmosgw.sample.weights import apply_weights, build_weights

# attributes of the observations' loading, which do not describe the sampled data
_OBSERVATION_ATTRS = ("source", "files_read", "files_not_found", "multiple_matches",
                      "atmosgw_curate_version", "source_versions",
                      "files_without_data")
ROUTES = ("direct", "factored", "table", "auto")
# variables of obs that stay true of the sampled data
_KEEP = ("latitude", "longitude", "time", "altitude", "pressure", "pressure_flag",
         "pressure_uncertainty", "source_profile", "source_file", "original_files",
         "dx")

try:
    __version__ = version("atmosgw-sample")
except PackageNotFoundError:
    __version__ = "0+unknown"


def sample_model(obs, model, characterisation, *, route="direct",
                 nodes=DEFAULT_NODES, extent_sigma=4.0, time="nearest",
                 instrument=None):
    """Sample a model as the instrument would (see the module docstring)."""
    if route not in ROUTES:
        raise ValueError(f"route is {route!r}; available: {', '.join(ROUTES)}.")
    if str(obs.attrs.get("product", "")).lower() == "hlos_wind":
        raise ValueError("sample_model samples temperature; the observations are "
                         "an HLOS wind product.")
    char = read_characterisation(characterisation)
    field = model if isinstance(model, Field) else _field_from(model)
    plan = make_plan(obs, char)
    check_plan(plan)
    route_used = route
    if route == "auto":
        route_used = "factored" if _factored_possible(plan, field) else "direct"
    kwargs = {"nodes": nodes, "extent_sigma": extent_sigma, "time": time}
    if route_used == "direct":
        sampled = sample_direct(plan, field, **kwargs)
    elif route_used == "factored":
        sampled = sample_factored(plan, field, **kwargs)
    else:
        sampled = apply_weights(build_weights(plan, field, **kwargs), field)
    options = {"route": route, "route_used": route_used,
               "nodes": [int(n) for n in nodes],
               "extent_sigma": float(extent_sigma), "time": time,
               "line_of_sight_rule": plan.attrs["line_of_sight_rule"],
               "measurements": int(plan["valid"].size),
               "measurements_sampled": int(plan["valid"].values.sum()),
               "observation_options": str(obs.attrs.get("options", ""))}
    return _assemble(obs, plan, sampled, field, char, options,
                     instrument or char["instrument"])


# supporting functions


def _factored_possible(plan, field):
    """True for a gridded field and limb geometry (view_zenith_angle == 0)."""
    if not isinstance(field, GriddedField):
        return False
    sampled = plan["valid"].values
    return not np.any(plan["view_zenith_angle"].values[sampled] != 0)


def _field_from(model):
    if isinstance(model, xr.Dataset):
        return GriddedField.from_dataset(model)
    raise TypeError("model must be a Field or an xarray.Dataset, not "
                    f"{type(model).__name__}.")


def _assemble(obs, plan, sampled, field, char, options, instrument):
    keep = [n for n in obs.variables if n in _KEEP or n in obs.dims]
    out = obs.drop_vars([n for n in obs.variables if n not in keep])
    dropped = [n for n in obs.data_vars if n not in keep]
    flags = {}

    def add(name, values, attrs, flagged=True):
        if flagged:
            flag = states.new_flags(values.shape)
            finite = np.isfinite(values)
            states.set_state(flag, finite, "derived")
            states.set_state(flag, ~finite, "not_computed")
            flags[name] = flag
            attrs = {**attrs, "ancillary_variables": f"{name}_flag"}
            out[f"{name}_flag"] = (PLAN_DIMS, flag, states.flag_attrs())
        out[name] = (PLAN_DIMS, values, attrs)

    add("temperature", sampled["temperature"].astype(np.float32), {
        "units": "K", "long_name": "temperature sampled from a model",
        "origin": "derived",
        "comment": "weighted mean of the model over the measurement's Gaussian "
                   "blob (atmosgw.sample); NaN where no blob node has a value"})
    add("temperature_point", sampled["temperature_point"].astype(np.float32), {
        "units": "K", "long_name": "model temperature at the measurement centre",
        "origin": "derived",
        "comment": "the model interpolated at the measurement position and "
                   "pressure, with no blob (the control for temperature)"})
    add("on_grid_fraction", sampled["on_grid_fraction"].astype(np.float32), {
        "units": "1", "long_name": "weight of the blob inside the model grid"},
        flagged=False)
    add("valid_weight_fraction", sampled["valid_weight_fraction"].astype(np.float32), {
        "units": "1", "long_name": "weight of the blob nodes that had a model value"},
        flagged=False)
    add("model_time_offset_seconds", sampled["model_time_offset_seconds"], {
        "units": "s", "long_name": "model time step minus observation time"},
        flagged=False)
    add("model_time", sampled["model_time"], {
        "long_name": "time of the model step used"}, flagged=False)
    add("line_of_sight_azimuth", plan["line_of_sight_azimuth"].values.copy(), {
        "units": "degree",
        "long_name": "azimuth of the blob's +X axis, clockwise from north"},
        flagged=False)

    # pressure's flag counts, as in obs
    for name in ("pressure",):
        if f"{name}_flag" in out.variables:
            flags = {name: out[f"{name}_flag"].values, **flags}

    # availability: what is no longer in the Dataset, and what is not provided
    listed = states.parse_availability(obs.attrs.get("availability", ""))
    for name in dropped:
        if name.endswith("_uncertainty"):
            listed[name] = "not_provided"
    for name, spec in FORMATS["profile"]["variables"].items():
        if spec.get("tracked") and name not in out.variables:
            listed.setdefault(name, "not_requested")
        if spec["kind"] == "data" and name in out.variables \
                and f"{name}_uncertainty" not in out.variables:
            listed[f"{name}_uncertainty"] = "not_provided"
    listed = {k: v for k, v in listed.items() if k not in out.variables}

    # attributes that describe how the OBSERVATIONS were loaded stay under an
    # observation_ prefix; the format's own attributes are given values true of
    # the sampled data
    attrs = dict(obs.attrs)
    for key in _OBSERVATION_ATTRS:
        if key in attrs:
            attrs[f"observation_{key}"] = attrs.pop(key)
    attrs.update({
        "source": field.description or "a model (not named)",
        "files_read": ", ".join(field.files),
        "files_not_found": "", "multiple_matches": "",
        "atmosgw_curate_version": curate_version,
        "instrument": instrument, "data": "sampled",
        "sampled_from": field.description or "a model (not named)",
        "characterisation": char["id"],
        "characterisation_sha256": char["sha256"],
        "atmosgw_sample_version": __version__,
        "options": json.dumps(options),
        "availability": states.format_availability(listed),
        "state_counts": states.counts_text(flags),
    })
    out.attrs = attrs
    return out
