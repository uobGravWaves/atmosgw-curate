"""
Sample a model as an instrument would observe it, and return a profile Dataset.

Inputs and outputs
------------------
``sample_model(obs, model, characterisation, *, method="auto",
fine_grid=None, extent_sigma=None, time="nearest", instrument=None,
mode="default", fine_spacing=None, blob_scale=3.0, min_signal=0.97)`` -> a
"profile" ``xarray.Dataset`` that passes ``atmosgw.curate.data.validate``, in
the format of ``obs``: native observations give the sampled model on their
native levels, which ``grid_limb_sounders(sampled, like=obs_g)`` grids exactly
as the observations were gridded (``obs_g = grid_limb_sounders(obs)``), for
``detrend`` and ``analyse_waves``.

- ``obs``: the observations' "profile" Dataset (``load_limb_sounders``, native
  levels): its geolocation, times and pressures say where and when to sample;
  levels padded with NaN and points the loader removed (NaN positions) are not
  sampled. Gridded observations are sampled at their grid points, as until
  0.2.0 (the output then keeps their ``gridding`` attribute). Not altered.
  Or a sampling plan (``make_plan``, or ``files.load_plan``), which carries the
  observation variables the output keeps: the output is then the same as from
  the observations. ``characterisation`` may be None for a plan (the plan's
  own); if given it must be the one the plan was made with (same id and file).
  The MATLAB mode with a track_offset rule needs a plan made with
  ``lon_mean="arithmetic"``.
- ``model``: a ``fields.base.Field`` (e.g. ``GriddedField``,
  ``synthetic_field``) or an ``xarray.Dataset`` with coordinates
  ``longitude``, ``latitude``, ``pressure`` (hPa), ``time`` and variable
  ``temperature`` (made into a ``GriddedField``).
- ``characterisation``: mapping, path or name (see ``characterisation``).
- ``method``: "direct", "factored" (gridded model, limb geometry), "column"
  (nadir plans), "table" (builds a weight table and applies it once) or "auto"
  (the default: column for nadir plans, else factored where it is valid, else
  direct). The result is the same to rounding; ``options``
  records ``method`` (asked for) and ``method_used``. ``fine_grid`` (None or "auto",
  the default: chosen within ``fine_grid_tolerance`` by
  ``auto_fine_grid.choose_fine_grid``,
  starting from the characterisation's ``[sampling]`` counts; or three counts,
  used as given) and ``extent_sigma`` (None: the characterisation's, else 4);
  ``options`` records the counts used and, as ``fine_grid_choice``, how they were
  chosen (start, tolerance, estimated error, subsample, rounds, converged; or
  "given"), ``time`` ("nearest",
  or "linear" in time), ``memory_budget``
  (bytes, default 1 GiB) and ``batch_points``: see ``engine`` and ``budget``.
  With ``time="linear"`` the output also has ``model_time_before``,
  ``model_time_after`` and ``model_time_fraction``, and ``model_time`` and
  ``model_time_offset_seconds`` are NaT and NaN.
- ``instrument``: the instrument imitated; default the characterisation's.
- ``mode``: "default" (the methods above) or "matlab": reproduce what the MATLAB
  sampler computes (``matlab``), one measurement at a time. It needs a
  ``GriddedField``; ``method``, ``fine_grid``, ``extent_sigma`` and ``time`` are
  ignored; the line of sight uses MATLAB's arithmetic longitude mean
  (``make_plan(..., lon_mean="arithmetic")``) and the widths MATLAB's
  sigma = FWHM / 2.355; ``fine_spacing`` (km along, km across, decades of
  pressure; or a key of ``matlab.FINE_SPACINGS``; default: the instrument's
  entry), ``blob_scale`` and ``min_signal`` are MATLAB's ``FineGrid``,
  ``BlobScale`` and ``MinSignal``. The default fine grid is the one MATLAB's
  ``instrument_settings.m`` has for a track of the instrument's NAME:
  (10, 2, 1/80) for an instrument named HIRDLS or SABER, which is what that
  entry gives to tracks of those names. The merged-limb track generator
  (``oif_mergedlimb.m``) names its tracks ``limb_regions``, whose entry is
  (10, 0.5, 1/80), and both large MATLAB references used that grid; to compare
  with them give ``fine_spacing="limb_regions"`` (or ``(10, 0.5, 1/80)``).
  ``on_grid_fraction`` is NaN (MATLAB has no counterpart) and
  ``valid_weight_fraction`` is the weight of the kept nodes that had a model
  value. ``options`` records ``mode``, ``method_used`` ("matlab"),
  ``fine_spacing``, ``blob_scale`` and ``min_signal`` (and the usual
  ``line_of_sight_rule`` and counts), not ``method``, ``fine_grid``, ``extent_sigma``
  or ``time``, which this mode does not use.

The output keeps ``obs``'s profile order, ``latitude``, ``longitude``,
``time``, ``altitude``, ``pressure`` (with its flag, origin and uncertainty)
and the source indices (``source_profile``, ``source_file``, untouched,
1-based) and ``original_files``, ``dx``. It replaces ``temperature``
(float32, origin "derived"; flag: state ``derived`` on values and
``not_computed`` where NaN) and adds (profile, level): float32
``temperature_simple`` (with its own flag), ``on_grid_fraction``,
``valid_weight_fraction``; float64 ``model_time_offset_seconds`` (model minus
observation, s) and ``horizontal_viewing_angle`` (degree, as used);
datetime64[us] ``model_time`` (NaT where the field has no times).

Native swaths (``load_nadir_sounders``; AIRS 3-D and 2-D, column and direct
methods):
the output is a native swath on the observations' dimensions, keeping
``latitude``, ``longitude``, ``time``, ``altitude`` (3-D), ``granule``,
``granule_day``, ``segment``, the channel names and the other ``SWATH_KEEP``
variables, so ``grid_nadir_sounders(sampled, like=obs_g)`` accepts it. The
sampled value is ``temperature`` (3-D) or ``brightness_temperature`` (2-D, the
name the swath format requires; the value is a kernel average of kinetic
temperature); ``model_time``, ``model_time_offset_seconds``,
``horizontal_viewing_angle`` and ``vertical_viewing_angle`` are per footprint
(``along_track``, ``cross_track``). ``temperature_simple``, ``on_grid_fraction``
and ``valid_weight_fraction`` are on the channels of 2-D swaths, and left out of
3-D swaths: ``grid_nadir_sounders`` interpolates no level variable but the main
one, so they would stop the gridding (an atmosgw-curate change will bring them
back).

Every other variable of ``obs`` (winds, uncertainties of the observed
temperature, retrieval extras ...) is dropped as no longer true, and listed in
the ``availability`` attribute: winds ``not_requested``, uncertainties
``not_provided``. Measurements that cannot be sampled (see ``plan``) or have no
value are NaN with state ``not_computed`` (no observation flags are carried
over: the sampled value does not depend on whether the observation was good).

Gridding: ``latitude``, ``longitude``, ``time`` and ``altitude`` are the
observations' own, so ``grid_limb_sounders(..., like=obs_g)`` accepts the
output (it refuses data at other positions). The kept ``pressure_flag`` (and
any other kept ``*_flag``) carries only the observations' "no value" states
(``states.state(name).no_value``: removed as bad, missing, no_observation ...),
which the gridder spreads to every variable, so the grid points that are NaN in
``obs_g`` because of points the loader removed are NaN in the gridded model
too. ``derived`` is also kept: it describes the kept values themselves (a
pressure the loader estimated from height stays flagged). The other qualified
states (``a_priori_dominated``, ``filled`` ...) are cleared: they describe the
observation's retrieval, and the gridder would otherwise put them on the model
temperature. (The plan keeps the flags unchanged; they are cleared here, so a
saved plan gives the same output.)

Attributes: those of ``obs``, with ``instrument`` (imitated), ``data``
"sampled", ``sampled_from`` (the model's description),
``characterisation`` (the id), ``characterisation_sha256``,
``atmosgw_sample_version``, ``options`` (JSON: method, nodes, extent_sigma,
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
``tests/test_output.py`` (``validate``; native observations through
``grid_limb_sounders(..., like=)``, which refuses a model sampled elsewhere;
a vertical-wave test through ``detrend`` and ``analyse_waves``).
``docs/validation.md``: sampling at native levels then gridding against
sampling at the gridded positions (HIRDLS, SABER, MLS; ERA5).

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> from atmosgw.sample import sample_model  # doctest: +SKIP
>>> name = "HIRDLS-TEMPERATURE-gaussian/2"  # doctest: +SKIP
>>> sampled = sample_model(obs, model_ds, name)  # doctest: +SKIP
>>> obs_g = grid_limb_sounders(obs)  # doctest: +SKIP
>>> model_g = grid_limb_sounders(sampled, like=obs_g)  # doctest: +SKIP

Change log
----------
2026/12/02 [Claude] first version
2026/12/02 [Claude] mode="matlab" (MATLAB-matching mode)
2026/12/02 [Claude] nodes and extent_sigma default to the instrument's [sampling]
2026/12/03 [Claude] fine_grid=None chooses counts within fine_grid_tolerance; recorded
2026/12/03 [Claude] a sampling plan accepted in place of the observations
2026/12/03 [Claude] from a plan: the plan's characterisation hash recorded
2026/12/03 [Claude] renamed after Wright and Hindley (2018) (fine_grid, x/y/z, ...)
2026/12/03 [Claude] vertical_viewing_angle is WH2018's beta (90 for limb, was 0)
2026/12/03 [Claude] method defaults to "auto" (was "direct"; same result to rounding)
2026/12/04 [Claude] native observations in, native levels out; grid with like= (docs)
2026/12/04 [Claude] kept observation flags carry only "no value" states (not qualifiers)
2026/12/04 [Claude] ... and derived (estimated pressures stay flagged)
2026/12/04 [Claude] native swaths (AIRS 3-D and 2-D) in, native swaths out
2026/12/04 [Claude] method "column" (nadir plans; "auto" chooses it for them)
"""

import json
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
MODES = ("default", "matlab")
# variables of obs that stay true of the sampled data (the lists are in plan.py)
_KEEP = {"profile": OBSERVATION_KEEP, "swath": SWATH_KEEP}
# the sampled variable of a 2-D swath: the swath format and grid_nadir_sounders
# require this name for 2-D products (the value is a kernel average of kinetic
# temperature, D7: "temperature" once atmosgw-curate accepts it)
SWATH_2D_NAME = "brightness_temperature"

try:
    __version__ = version("atmosgw-sample")
except PackageNotFoundError:
    __version__ = "0+unknown"


def sample_model(obs, model, characterisation, *, method="auto",
                 fine_grid=None, extent_sigma=None, time="nearest",
                 instrument=None, mode="default", fine_spacing=None, blob_scale=3.0,
                 min_signal=0.97, memory_budget=DEFAULT_MEMORY_BUDGET,
                 batch_points=None, fine_grid_tolerance=DEFAULT_TOLERANCE):
    """Sample a model as the instrument would (see the module docstring).

    ``mode="matlab"``: the default ``fine_spacing`` for an instrument named HIRDLS or
    SABER is (10, 2, 1/80), MATLAB's entry for tracks of that name; the merged-limb
    generator and the two large references use ``limb_regions``, (10, 0.5, 1/80):
    give ``fine_spacing="limb_regions"`` to match them. ``options`` then records only
    the settings that mode uses (``mode``, ``method_used``, ``fine_spacing``,
    ``blob_scale``, ``min_signal``), not ``method``, ``fine_grid``, ``extent_sigma`` or
    ``time``."""
    if method not in METHODS:
        raise ValueError(f"method is {method!r}; available: {', '.join(METHODS)}.")
    if mode not in MODES:
        raise ValueError(f"mode is {mode!r}; available: {', '.join(MODES)}.")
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
        raise TypeError("mode='matlab' needs a GriddedField (fixed pressure "
                        f"levels), not {type(field).__name__}.")
    if given_plan is None:
        plan = make_plan(obs, char, lon_mean="arithmetic" if mode == "matlab"
                         else "circular")
    else:
        plan = given_plan
        _check_given_plan(plan, char, mode)
        # the widths are the plan's: record the file the plan was made from
        char = {**char, "sha256": plan.attrs.get("characterisation_sha256", "")}
    check_plan(plan)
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
        given = fine_grid is not None and not isinstance(fine_grid, str)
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
            sampled = apply_weights(build_weights(plan, field, **kwargs), field)
    if mode == "matlab":
        # only the settings this mode used: the method, node counts, extent and time
        # rule belong to the default mode and are not recorded
        used = {"mode": mode, "method_used": method_used, **matlab_options}
    else:
        used = {"mode": mode, "method": method, "method_used": method_used,
                "fine_grid": [int(n) for n in fine_grid],
                "extent_sigma": float(extent_sigma), "time": time,
                "memory_budget": int(memory_budget),
                "fine_grid_choice": _choice_text(fine_grid_choice, given, plan)}
    options = {**used,
               "line_of_sight_rule": plan.attrs["line_of_sight_rule"],
               "measurements": int(plan["valid"].size),
               "measurements_sampled": int(plan["valid"].values.sum()),
               "observation_options": str(obs.attrs.get("options", ""))}
    return _assemble(obs, plan, sampled, field, char, options,
                     instrument or char["instrument"], dropped)


# supporting functions


def _check_given_plan(plan, char, mode):
    """A plan given in place of the observations must have been made with this
    characterisation (same id; same file, where both hashes are known) and, for
    the MATLAB mode with the track_offset rule, MATLAB's longitude mean."""
    if plan.attrs.get("characterisation") != char["id"]:
        raise ValueError(f"the plan was made with characterisation "
                         f"{plan.attrs.get('characterisation')!r}, not {char['id']!r}.")
    stored = plan.attrs.get("characterisation_sha256", "")
    if stored and char.get("sha256") and stored != char["sha256"]:
        raise ValueError(f"the characterisation file {char['id']!r} has changed since "
                         "the plan was made (SHA-256 differs): make the plan again.")
    rule = str(plan.attrs.get("line_of_sight_rule", ""))
    # the longitude mean matters only where the track_offset rule set the azimuth
    exempt = "arithmetic" in rule or "replaced" in rule
    if mode == "matlab" and rule.startswith("track_offset") and not exempt:
        raise ValueError("mode='matlab' needs a plan made with "
                         "make_plan(..., lon_mean='arithmetic') for the track_offset "
                         "line-of-sight rule.")


def _matlab_fine_spacing(fine_spacing, char):
    """The fine grid of the MATLAB mode: the argument, or the instrument's own
    entry of ``matlab.FINE_SPACINGS`` (``instrument_settings.m``)."""
    if fine_spacing is not None:
        return matlab.resolve_fine_spacing(fine_spacing)
    if char["instrument"] in matlab.FINE_SPACINGS:
        return matlab.FINE_SPACINGS[char["instrument"]]
    raise ValueError(f"mode='matlab' needs fine_spacing for instrument "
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


def _choice_text(report, given, plan):
    """How the counts were chosen, for ``options``."""
    if report is not None:
        return summary(report)
    if given or not along_line_of_sight(plan):
        return "given"
    return "characterisation (no automatic choice for nadir sounders yet)"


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
    """A copy of flags with only its "no value" states (no_value True) and
    ``derived`` set: ``derived`` describes the kept values themselves (e.g. a
    pressure the loader estimated from height), the other qualifiers describe
    the observation's retrieval and are dropped."""
    kept = states.new_flags(np.shape(flags))
    for s in states.STATES:
        if s.no_value or s.name == "derived":
            states.set_state(kept, states.has_state(flags, s.name), s.name)
    return kept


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
    # (3-D swaths: per-level variables other than the main one wait until
    # grid_nadir_sounders grids them; it interpolates only the main one)
    if "level" not in dims or kind != "swath":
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
    """A swath's per-measurement values reduced to one per footprint (the last
    axis): the value of any level or channel that has one (they are equal:
    times and angles are those of the footprint)."""
    values = np.asarray(values)
    if values.dtype.kind == "M":  # (NaT is the smallest int64)
        return values.view(np.int64).max(axis=-1).view(values.dtype)
    has = np.isfinite(values)
    first = np.take_along_axis(values, np.argmax(has, axis=-1)[..., None], -1)[..., 0]
    return np.where(has.any(axis=-1), first, np.nan)
