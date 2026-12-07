"""Sample a model as an instrument would observe it (``sample_model``)."""

import json
import warnings
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import xarray as xr

from atmosgw.curate import __version__ as curate_version
from atmosgw.curate.data import states
from atmosgw.curate.data.formats import FORMATS
from atmosgw.sample import matlab
from atmosgw.sample.auto_fine_grid import DEFAULT_TOLERANCE, resolve_fine_grid, summary
from atmosgw.sample.budget import DEFAULT_MEMORY_BUDGET
from atmosgw.sample.characterisation import read_characterisation
from atmosgw.sample.engine import (
    require_method,
    sample_column,
    sample_direct,
    sample_factored,
)
from atmosgw.sample.fields.base import Field
from atmosgw.sample.fields.gridded import GriddedField
from atmosgw.sample.plan import (
    OBSERVATION_KEEP,
    PLAN_DIMS,
    SWATH_KEEP,
    along_line_of_sight,
    check_plan,
    make_plan,
    observations_from_plan,
    plan_dims,
)
from atmosgw.sample.weights import apply_weights, build_weights

# attributes of the observations' loading, which do not describe the sampled data
_OBSERVATION_ATTRS = ("source", "files_read", "files_not_found", "multiple_matches",
                      "atmosgw_curate_version", "source_versions",
                      "files_without_data")
METHODS = ("direct", "factored", "column", "table", "auto")
# variables of obs that stay true of the sampled data (the lists are in plan.py)
_KEEP = {"profile": OBSERVATION_KEEP, "swath": SWATH_KEEP}
# the sampled variable of a 2-D swath: a kernel average of kinetic temperature (D7)
SWATH_2D_NAME = "temperature"

try:
    __version__ = version("atmosgw-curate")
except PackageNotFoundError:
    __version__ = "0+unknown"


def sample_model(obs, model, characterisation, *, method="auto",
                 fine_grid=None, extent_sigma=None, time="nearest",
                 instrument=None, matlab_compat=False, fine_spacing=None,
                 blob_scale=3.0,
                 min_signal=0.97, memory_budget=DEFAULT_MEMORY_BUDGET,
                 batch_points=None, fine_grid_tolerance=DEFAULT_TOLERANCE):
    """Sample a model as the instrument would; returns a Dataset in the format of obs.

    obs: native observations (``load_limb_sounders`` profiles or
    ``load_nadir_sounders`` swaths): sampled at their own levels, to be gridded
    with ``grid_*(sampled, like=obs_g)``. Gridded limb profiles are sampled
    at their grid points (output keeps their ``gridding``); gridded swaths are
    refused. Or a plan
    (``make_plan``/``load_plan``): same output; characterisation may then be
    None, and if given must be the plan's. NaN positions are not sampled.
    model: a ``Field`` (``GriddedField``, ``synthetic_field``) or a Dataset with
    ``longitude``, ``latitude``, ``pressure`` (hPa), ``time``, ``temperature``.
    characterisation: mapping, path or name.
    method ("auto"): "direct", "factored" (gridded model, limb), "column"
    (nadir), "table" or "auto" (column for nadir, else factored where valid,
    else direct); all agree to rounding.
    fine_grid (None/"auto": chosen within fine_grid_tolerance (rms, largest; K)
    by ``choose_fine_grid``; or three counts, used unchecked); extent_sigma
    (None: the characterisation's, else 4).
    time ("nearest" or "linear"): nearest leaves NaN more than half a model
    interval outside the model's times (SQ13); a one-step model is used for all
    times, with a warning. "linear" adds ``model_time_before``/``_after``/
    ``_fraction``.
    instrument: imitated instrument (default the characterisation's).
    matlab_compat (bool, False): True reproduces the MATLAB sampler per
    measurement (GriddedField only; ignores method, fine_grid, extent_sigma,
    time); fine_spacing (km along, km across, pressure decades, or a key of
    ``matlab.FINE_SPACINGS``; default the instrument's entry; MATLAB references
    for merged limb tracks used "limb_regions"), blob_scale, min_signal are
    MATLAB's FineGrid, BlobScale, MinSignal.
    memory_budget (bytes, 1 GiB), batch_points: working-memory limits.

    Output keeps obs's order, positions, ``time``, ``altitude``, ``pressure``
    (flag keeps only "no value" states and ``derived``, so ``like=`` gridding
    blanks the same points) and source indices; ``temperature`` (float32,
    ``derived``; ``not_computed`` where NaN) is the blob average, plus
    ``temperature_simple``, ``on_grid_fraction``, ``valid_weight_fraction`` (no
    threshold applied: apply your own), ``model_time``,
    ``model_time_offset_seconds`` (s, model minus observation),
    ``horizontal_viewing_angle`` (and for swaths ``vertical_viewing_angle``, per
    footprint). AIRS 2-D ``temperature`` is a kernel average of kinetic
    temperature, not a brightness temperature. Other obs variables are dropped
    and listed in ``availability``. Attributes: ``data`` "sampled",
    ``sampled_from``, ``characterisation`` and its sha256, ``options`` (JSON:
    settings, ``method_used``, ``fine_grid_choice``, the observations' options).

    >>> sampled = sample_model(obs, model_ds, "hirdls")  # doctest: +SKIP
    >>> obs_g = grid_limb_sounders(obs)  # doctest: +SKIP
    >>> model_g = grid_limb_sounders(sampled, like=obs_g)  # doctest: +SKIP
    """
    if method not in METHODS:
        raise ValueError(f"method is {method!r}; available: {', '.join(METHODS)}.")
    if not isinstance(matlab_compat, (bool, np.bool_)):
        raise TypeError("matlab_compat must be True or False.")
    mode = "matlab" if matlab_compat else "default"
    given_plan = obs if obs.attrs.get("format") == "sampling_plan" else None
    dropped = None
    if given_plan is not None:
        obs, dropped = observations_from_plan(given_plan)
    if str(obs.attrs.get("product", "")).lower() == "hlos_wind":
        raise ValueError("sample_model samples temperature; the observations are "
                         "an HLOS wind product.")
    if characterisation is None and given_plan is not None:
        characterisation = given_plan.attrs["characterisation"]
    char = read_characterisation(characterisation)
    field = model if isinstance(model, Field) else _field_from(model)
    if mode == "matlab" and not isinstance(field, GriddedField):
        raise TypeError("matlab_compat=True needs a GriddedField (fixed pressure "
                        f"levels), not {type(field).__name__}.")
    if given_plan is None:
        plan = make_plan(obs, char, matlab_compat=mode == "matlab")
    else:
        plan = given_plan
        _check_given_plan(plan, char, mode)
        # the widths are the plan's: record the file the plan was made from
        char = {**char, "sha256": plan.attrs.get("characterisation_sha256", "")}
    check_plan(plan)
    _warn_single_step(plan, field)
    method_used = method
    matlab_options = {}
    if mode == "matlab":
        require_method(plan, "MATLAB-matching")
        method_used = "matlab"
        grid = _matlab_fine_spacing(fine_spacing, char)
        sampled = _sample_matlab(plan, field, grid, blob_scale, min_signal)
        matlab_options = {"fine_spacing": [float(v) for v in grid],
                          "blob_scale": float(blob_scale),
                          "min_signal": float(min_signal)}
    else:
        if method != "auto":  # (refuse before any automatic count search)
            require_method(plan, method)
        fine_grid, extent_sigma, fine_grid_choice = resolve_fine_grid(
            plan, field, fine_grid, extent_sigma, time, fine_grid_tolerance,
            memory_budget, batch_points)
        if method == "auto" and along_line_of_sight(plan):
            method_used = "column"
        elif method == "auto":
            method_used = "factored" if _factored_possible(plan, field) else "direct"
        require_method(plan, method_used)
        kwargs = {"fine_grid": fine_grid, "extent_sigma": extent_sigma, "time": time,
                  "memory_budget": memory_budget, "batch_points": batch_points}
        if method_used == "direct":
            sampled = sample_direct(plan, field, **kwargs)
        elif method_used == "factored":
            sampled = sample_factored(plan, field, **kwargs)
        elif method_used == "column":
            sampled = sample_column(plan, field, **kwargs)
        else:
            sampled = apply_weights(build_weights(plan, field, **kwargs), field,
                                    memory_budget=memory_budget,
                                    batch_points=batch_points)
    if mode == "matlab":
        # only the settings this mode used: the method, node counts, extent and time
        # rule belong to the default mode and are not recorded
        used = {"matlab_compat": True, "method_used": method_used, **matlab_options}
    else:
        used = {"matlab_compat": False, "method": method, "method_used": method_used,
                "fine_grid": [int(n) for n in fine_grid],
                "extent_sigma": float(extent_sigma), "time": time,
                "memory_budget": int(memory_budget),
                "fine_grid_choice": _choice_text(fine_grid_choice)}
    options = {**used,
               "line_of_sight_rule": plan.attrs["line_of_sight_rule"],
               "measurements": int(plan["valid"].size),
               "measurements_sampled": int(plan["valid"].values.sum()),
               "observation_options": str(obs.attrs.get("options", ""))}
    return _assemble(obs, plan, sampled, field, char, options,
                     instrument or char["instrument"], dropped)


# supporting functions


def _check_given_plan(plan, char, mode):
    """A plan given in place of obs must match this characterisation (id; file
    where both hashes are known) and, for MATLAB mode with track_offset, use
    MATLAB's longitude mean.
    """
    if plan.attrs.get("characterisation") != char["id"]:
        raise ValueError(f"the plan was made with characterisation "
                         f"{plan.attrs.get('characterisation')!r}, not {char['id']!r}.")
    stored = plan.attrs.get("characterisation_sha256", "")
    if stored and char.get("sha256") and stored != char["sha256"]:
        raise ValueError(f"the characterisation file {char['id']!r} has changed since "
                         "this saved plan or weight table was made (any edit to the "
                         "file counts, comments included): make the plan again.")
    rule = str(plan.attrs.get("line_of_sight_rule", ""))
    # the longitude mean matters only where the track_offset rule set the azimuth
    exempt = "arithmetic" in rule or "replaced" in rule
    if mode == "matlab" and rule.startswith("track_offset") and not exempt:
        raise ValueError("matlab_compat=True needs a plan made with "
                         "make_plan(..., matlab_compat=True) for the track_offset "
                         "line-of-sight rule.")


def _matlab_fine_spacing(fine_spacing, char):
    """The fine grid of the MATLAB mode: the argument, or the instrument's own
    entry of ``matlab.FINE_SPACINGS`` (``instrument_settings.m``)."""
    if fine_spacing is not None:
        return matlab.resolve_fine_spacing(fine_spacing)
    if char["instrument"] in matlab.FINE_SPACINGS:
        return matlab.FINE_SPACINGS[char["instrument"]]
    raise ValueError(f"matlab_compat=True needs fine_spacing for instrument "
                     f"{char['instrument']!r} (MATLAB sets it per track name: "
                     f"{', '.join(matlab.FINE_SPACINGS)}), as (km, km, decades).")


def _sample_matlab(plan, field, fine_spacing, blob_scale, min_signal):
    """The plan sampled by the MATLAB mode, as the arrays ``_assemble`` takes."""
    shape = tuple(plan.sizes[d] for d in PLAN_DIMS)
    track, weight, _ = matlab.plan_to_track(plan)
    model = matlab.model_from_field(field)
    result = matlab.sample_track(track, weight, model, fine_spacing=fine_spacing,
                                 blob_scale=blob_scale, min_signal=min_signal)
    sampled = {"temperature": result["T"].astype(np.float64).reshape(shape),
               "temperature_simple": (
                   result["TSimple"].astype(np.float64).reshape(shape)),
               # MATLAB has no counterpart of the on-grid fraction
               "on_grid_fraction": np.full(shape, np.nan),
               "valid_weight_fraction": np.where(
                   result["status"] == 0, result["valid_weight"], np.nan
               ).astype(np.float64).reshape(shape)}
    step = result["time_step"].reshape(shape)
    obs_time = np.asarray(plan["time"].transpose(*PLAN_DIMS).values)
    if field.times is None:
        sampled["model_time"] = np.full(shape, np.datetime64("NaT", "us"),
                                        dtype="datetime64[us]")
        sampled["model_time_offset_seconds"] = np.full(shape, np.nan)
    else:
        model_time = np.where(step >= 0, field.times[np.maximum(step, 0)],
                              np.datetime64("NaT", "us")).astype("datetime64[us]")
        sampled["model_time"] = model_time
        sampled["model_time_offset_seconds"] = (
            (model_time - obs_time) / np.timedelta64(1, "us") / 1e6)
    return sampled


def _choice_text(report):
    """How the counts were chosen, for ``options``."""
    return summary(report) if report is not None else "given"


def _factored_possible(plan, field):
    """True for a gridded field and limb geometry (vertical_viewing_angle == 90)."""
    if not isinstance(field, GriddedField) or along_line_of_sight(plan):
        return False
    sampled = plan["valid"].values
    return not np.any(plan["vertical_viewing_angle"].values[sampled] != 90)


def _field_from(model):
    if isinstance(model, xr.Dataset):
        return GriddedField.from_dataset(model)
    raise TypeError("model must be a Field or an xarray.Dataset, not "
                    f"{type(model).__name__}.")


def _no_value_states(flags):
    """A copy of flags with only "no value" states and ``derived``; other
    qualifiers describe the observation's retrieval and would be spread to the
    model by the gridder.
    """
    kept = states.new_flags(np.shape(flags))
    for s in states.STATES:
        if s.no_value or s.name == "derived":
            states.set_state(kept, states.has_state(flags, s.name), s.name)
    return kept


def _warn_single_step(plan, field):
    """One UserWarning, with the largest offset, if the field has one time step
    and a measurement's time differs from it.
    """
    times = getattr(field, "times", None)
    if times is None or np.size(times) != 1:
        return
    obs_time = np.asarray(plan["time"].values)[np.asarray(plan["valid"].values)]
    obs_time = obs_time[~np.isnat(obs_time)].astype("datetime64[us]")
    if obs_time.size == 0:
        return
    step = np.asarray(times).astype("datetime64[us]").reshape(-1)[0]
    largest = np.max(np.abs((obs_time - step) / np.timedelta64(1, "s")))
    if largest > 0:
        warnings.warn(
            f"The model has a single time step ({step}); it is used for every "
            f"observation as a snapshot, up to {largest / 3600:.3g} h away "
            "(model_time_offset_seconds records each offset).",
            UserWarning, stacklevel=3)


def _assemble(obs, plan, sampled, field, char, options, instrument, dropped=None):
    kind = obs.attrs.get("format")
    dims = plan_dims(plan)
    # a swath's time and viewing angles are per footprint (along, cross)
    per_footprint = dims[:2] if kind == "swath" else dims
    keep = [n for n in obs.variables if n in _KEEP[kind] or n in obs.dims]
    out = obs.drop_vars([n for n in obs.variables if n not in keep])
    if dropped is None:  # the observations' other data variables
        dropped = [n for n in obs.data_vars if n not in keep]
    # kept observation flags: only the "no value" states (see the docstring)
    for name in keep:
        if name.endswith("_flag"):
            out[name] = out[name].copy(data=_no_value_states(out[name].values))
    flags = {}

    def add(name, values, attrs, flagged=True, footprint=False):
        target = dims
        if footprint and per_footprint != dims:
            values, target = _per_footprint(values), per_footprint
        if flagged:
            flag = states.new_flags(values.shape)
            finite = np.isfinite(values)
            states.set_state(flag, finite, "derived")
            states.set_state(flag, ~finite, "not_computed")
            flags[name] = flag
            attrs = {**attrs, "ancillary_variables": f"{name}_flag"}
            out[f"{name}_flag"] = (target, flag, states.flag_attrs())
        out[name] = (target, values, attrs)

    main, comment = "temperature", ("weighted mean of the model over the "
                                    "measurement's Gaussian blob (atmosgw.sample); "
                                    "NaN where no blob node has a value")
    if kind == "swath":
        comment = ("weighted mean of the model over the measurement's blob, slanted "
                   "along the line of sight (atmosgw.sample); NaN where no blob "
                   "node has a value")
        if "channel" in dims:
            main = SWATH_2D_NAME
            comment += ("; a kernel average of kinetic temperature, not a "
                        "radiative-transfer brightness temperature")
    add(main, sampled["temperature"].astype(np.float32), {
        "units": "K", "long_name": "temperature sampled from a model",
        "origin": "derived", "comment": comment})
    add("temperature_simple", sampled["temperature_simple"].astype(np.float32), {
        "units": "K", "long_name": "model temperature at the measurement centre",
        "origin": "derived",
        "comment": "the model interpolated at the measurement position and "
                   "pressure, with no blob (the control for temperature)"})
    add("on_grid_fraction", sampled["on_grid_fraction"].astype(np.float32), {
        "units": "1", "long_name": "weight of the blob inside the model grid"},
        flagged=False)
    add("valid_weight_fraction",
        sampled["valid_weight_fraction"].astype(np.float32), {
            "units": "1",
            "long_name": "weight of the blob nodes that had a model value"},
        flagged=False)
    add("model_time_offset_seconds", sampled["model_time_offset_seconds"], {
        "units": "s", "long_name": "model time step minus observation time"},
        flagged=False, footprint=True)
    add("model_time", sampled["model_time"], {
        "long_name": "time of the model step used (NaT for time='linear')"},
        flagged=False, footprint=True)
    if "model_time_before" in sampled:
        add("model_time_before", sampled["model_time_before"], {
            "long_name": "earlier model time step of the linear interpolation"},
            flagged=False, footprint=True)
        add("model_time_after", sampled["model_time_after"], {
            "long_name": "later model time step of the linear interpolation"},
            flagged=False, footprint=True)
        add("model_time_fraction", sampled["model_time_fraction"], {
            "units": "1", "long_name": "weight of the later step (0 at the "
            "earlier one, 1 at the later)"}, flagged=False, footprint=True)
    add("horizontal_viewing_angle",
        plan["horizontal_viewing_angle"].transpose(*dims).values.copy(), {
            "units": "degree",
            "long_name": "azimuth of the blob's +X axis, clockwise from north"},
        flagged=False, footprint=True)
    if kind == "swath":
        add("vertical_viewing_angle",
            plan["vertical_viewing_angle"].transpose(*dims).values.copy(), {
                "units": "degree",
                "long_name": "angle of the line of sight from the local downward "
                             "vertical at the footprint"}, flagged=False,
            footprint=True)

    # pressure's flag counts, as in obs
    for name in ("pressure",):
        if f"{name}_flag" in out.variables:
            flags = {name: out[f"{name}_flag"].values, **flags}

    # availability: what is no longer in the Dataset, and what is not provided
    listed = states.parse_availability(obs.attrs.get("availability", ""))
    for name in dropped:
        if name.endswith("_uncertainty"):
            listed[name] = "not_provided"
    for name, spec in FORMATS[kind]["variables"].items():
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


def _per_footprint(values):
    """A swath's per-measurement values reduced to one per footprint (last axis):
    any level's or channel's value (they are equal).
    """
    values = np.asarray(values)
    if values.dtype.kind == "M":  # (NaT is the smallest int64)
        return values.view(np.int64).max(axis=-1).view(values.dtype)
    has = np.isfinite(values)
    first = np.take_along_axis(values, np.argmax(has, axis=-1)[..., None], -1)[..., 0]
    return np.where(has.any(axis=-1), first, np.nan)
