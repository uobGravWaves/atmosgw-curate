"""
Internal helpers shared by the gridders.

The parts of gridding that are the same for every format, so that every
gridder records its work and handles ``like=`` the same way
(``docs/design/gridding.md`` section 6):

- the input: ``check_native`` (the right format, not gridded already),
  ``loader_options`` (the loader's options, as recorded in the input),
  ``loader_keep_outliers`` (the loader's keep_outliers, with ``like`` the
  one like's record holds);
- the ``gridding`` record: ``native_record`` (a SHA-256 hash of the native
  geolocation, and its shape), ``gridding_settings`` (the options given, or,
  with ``like``, the settings another Dataset was gridded with, after
  checking that the geolocation is the same), ``gridding_attr`` (the
  attribute text) and ``read_gridding``;
- ``warn_dropped_heights``: one warning when the grid reaches heights that
  the loader's ``height_range`` dropped;
- ``interpolated_altitude_attrs``: the attributes of heights on a new grid;
- ``distance_to_previous``: great-circle distance from the previous point
  along one axis (the ``dx`` and ``dy`` options);
- ``SAMPLER_SMALLER``, ``SAMPLER_NEAREST``: the sampled model's diagnostics,
  with fixed rules (the smaller of the samples carrying weight; nearest);
- ``is_whole_numbers``: other extras (flags, counts) interpolated by nearest;
  ``nearest_extras``: which entries of a gridder's data are such extras
  (``grid_time_height``, ``grid_trajectories``);
- ``times_to_numbers``, ``numbers_to_times``: datetime64 variables gridded
  as float microseconds and turned back; ``other_times``: those other than
  ``time``, gridded by nearest (e.g. a sampled model's ``model_time``: they
  identify model time steps, a blend of two is meaningless);
- ``in_own_type``: a gridded variable in its input's floating type (float64
  for integer inputs: NaN has no integer form; datetime64[us] for times);
- ``average_groups``: samples averaged in groups, states ORed (time bins of
  ``grid_time_height``, samples sharing an axis value in
  ``grid_trajectories``); whole-number extras take one sample's value;
- linear interpolation between neighbouring samples, with data states
  (``grid_time_height``, ``grid_trajectories``): ``increasing`` (the samples
  usable as abscissa), ``linear_plan`` (neighbours and weights),
  ``interpolate``, ``interpolate_values`` and
  ``interpolation_kind`` (pressure in log(pressure), whole-number extras by
  nearest) and ``carry_flags`` (the states of the samples that carry
  weight), ``flags_on_grid`` (the final flag: carried states but
  ``missing`` and ``no_observation``, then exactly one of these by coverage).

The ``gridding`` attribute (JSON): ``{"gridder": <name>, "version": 1,
"settings": {...}, "native": {"geolocation_sha256": ..., "shape": [...],
...}}``. ``settings`` holds every gridding setting resolved to its values
(e.g. the actual height grid), so that ``like=`` reproduces the gridding
exactly; ``native`` describes the input (the gridder may add what it read
from it, e.g. ``keep_outliers``).

Origin
------
New code (no MATLAB equivalent).

Validation
----------
``tests/test_grid_limb.py``, ``tests/test_grid_nadir.py``,
``tests/test_grid_time_height.py``, ``tests/test_grid_trajectories.py``
(``like=``, refusals, the warning, the linear interpolation and its states).

Status
------
Proposal (design of 2026-12-04). AI-originated (Claude); not yet reviewed
line by line.
"""

import hashlib
import json
import warnings

import numpy as np

from atmosgw.curate.data import states
from atmosgw.curate.geodesy import haversine
from atmosgw.curate.obs._common import options_json
from atmosgw.curate.profiles import state_flags

GRIDDING = "gridding"  # the attribute
VERSION = 1  # of the gridding record
# attributes by which versions before 0.9 marked gridded output
_OLD_GRIDDED = {"heights": "interpolated", "grid": "regular"}
# the states set by coverage on the grid (flags_on_grid), never carried
_COVERAGE = ("missing", "no_observation")


def check_native(ds, format_name, gridder):
    """ValueError unless ds is a native Dataset of the format: its ``format``
    attribute is format_name and it was not gridded (no ``gridding``
    attribute, nor an older version's mark of gridded output)."""
    found = ds.attrs.get("format")
    if found != format_name:
        raise ValueError(f"{gridder} grids {format_name!r} Datasets, not "
                         f"{found!r} (attribute 'format').")
    if GRIDDING in ds.attrs:
        done = read_gridding(ds)["gridder"]
        raise ValueError(f"This Dataset is already gridded (by {done}): grid the "
                         "native Dataset, as the loader returns it.")
    for name, value in _OLD_GRIDDED.items():
        if ds.attrs.get(name) == value:
            raise ValueError(f"This Dataset was gridded by an older version "
                             f"({name} {value!r}): load the data again, then "
                             f"grid them with {gridder}.")


def loader_options(ds):
    """The options of the call that made ds, from its ``options`` attribute
    (JSON; {} if absent or empty)."""
    return json.loads(ds.attrs.get("options") or "{}")


def loader_keep_outliers(ds, like):
    """The loader's keep_outliers, which the gridder follows: without like,
    from ds's options (False if not recorded); with like, the one recorded
    in like's gridding record (native), so that a model sampled at the
    observations' positions, whose options are the sampler's, is masked
    exactly as the observations were."""
    if like is None:
        return bool(loader_options(ds).get("keep_outliers", False))
    return bool(read_gridding(like)["native"].get("keep_outliers", False))


def native_record(ds, names):
    """{"geolocation_sha256": ..., "shape": [...]} of the native Dataset ds:
    a SHA-256 hash of the variables names (positions, times, heights), each
    with its name and shape; NaN and -0.0 are made canonical first, and times
    are hashed as integer microseconds, so a copy of the same positions
    (e.g. read back from netCDF) has the same hash."""
    digest = hashlib.sha256()
    for name in names:
        value = np.asarray(ds[name].values)
        if value.dtype.kind == "M":
            value = value.astype("datetime64[us]").view(np.int64)
        else:
            value = value.astype(np.float64) + 0.0  # (-0.0 becomes 0.0)
            value = np.where(np.isnan(value), np.nan, value)
        digest.update(f"{name}{value.shape}".encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    return {"geolocation_sha256": digest.hexdigest(),
            "shape": [int(n) for n in ds[names[0]].shape]}


def gridding_settings(gridder, options, like, native):
    """
    The settings to grid with. Without like: the options given (those not
    None). With like (a Dataset gridded by gridder): its recorded settings;
    TypeError if any option is also given, ValueError unless the record's
    version is VERSION and like's native geolocation hash is native's (the
    data must lie exactly where like's did).
    """
    given = {name: value for name, value in options.items() if value is not None}
    if like is None:
        return given
    if given:
        raise TypeError(f"like= reuses the settings {gridder} recorded in the "
                        f"Dataset given; it takes no other gridding option (got "
                        f"{', '.join(given)}).")
    record = read_gridding(like)
    if record is None or record.get("gridder") != gridder:
        made = "not gridded" if record is None else f"gridded by {record['gridder']}"
        raise ValueError(f"like= needs a Dataset gridded by {gridder}; this one is "
                         f"{made}.")
    if record.get("version") != VERSION:
        raise ValueError(f"like= reads gridding records of version {VERSION}; this "
                         f"one is version {record.get('version')!r}: grid the "
                         "observations again with this version.")
    if record["native"]["geolocation_sha256"] != native["geolocation_sha256"]:
        raise ValueError(
            "like= needs data at exactly the positions, times and heights the "
            f"Dataset given was gridded from; these differ (native shape "
            f"{native['shape']}, like's {record['native']['shape']}).")
    return dict(record["settings"])


def gridding_attr(gridder, settings, native):
    """The ``gridding`` attribute text (JSON) recording a gridding."""
    return options_json({"gridder": gridder, "version": VERSION,
                         "settings": settings, "native": native})


def read_gridding(ds):
    """The ``gridding`` record of ds as a dict, or None if ds has none."""
    text = ds.attrs.get(GRIDDING)
    return None if text is None else json.loads(text)


def warn_dropped_heights(ds, heights, stacklevel):
    """Warn if heights (km) reach outside the loader's height_range recorded
    in ds: native levels there were dropped, so the grid can have no data."""
    recorded = loader_options(ds).get("height_range")
    if recorded is None or np.size(heights) == 0:
        return
    low, high = (float(h) for h in recorded)  # ("inf" is recorded as text)
    low, high = min(low, high), max(low, high)
    if np.min(heights) < low or np.max(heights) > high:
        warnings.warn(
            f"The grid ({np.min(heights):g} to {np.max(heights):g} km) reaches "
            f"heights outside the loader's height_range ({low:g}, {high:g}) km, "
            "where the native levels were dropped: the grid has no data there. "
            "Load with a wider height_range, or give the gridder a height_range.",
            UserWarning, stacklevel=stacklevel + 1)


def interpolated_altitude_attrs(attrs):
    """The attributes of heights on a new grid, from those of the native
    heights (attrs): no source variable; a comment naming the native heights'
    origin (their comment, else their source variable)."""
    out = {k: v for k, v in attrs.items() if k not in ("source_variable", "comment")}
    origin = attrs.get("comment") or attrs.get("source_variable")
    out["comment"] = "the height scale; the data were interpolated to it" + (
        f" from the file's heights ({origin})" if origin else "")
    return out


def distance_to_previous(lat, lon, axis):
    """km, the great-circle distance (geodesy.haversine) of each point of the
    2-D arrays lat, lon (degrees) from the previous point along axis (0 or
    1); NaN for the first."""
    lat, lon = np.asarray(lat), np.asarray(lon)
    distance = np.full(lat.shape, np.nan)
    if lat.shape[axis] > 1:
        here = (slice(None),) * axis + (slice(1, None),)
        before = (slice(None),) * axis + (slice(None, -1),)
        distance[here] = haversine(lat[before], lon[before], lat[here], lon[here])
    return distance


# sampled-model diagnostics (atmosgw.sample) with fixed interpolation rules,
# whatever their values: the weight fractions take the smaller of the samples
# that carry weight (a sample's own value where a grid point coincides with
# it; as the sampler blends them in time), so that a threshold on them is
# conservative; the time offset (paired with model_time, gridded by nearest)
# and the viewing angles (angles: no blend across 0/360) take the nearest
SAMPLER_SMALLER = ("on_grid_fraction", "valid_weight_fraction")
SAMPLER_NEAREST = ("model_time_offset_seconds", "horizontal_viewing_angle",
                   "vertical_viewing_angle")


def is_whole_numbers(value):
    """True if the finite values are all whole numbers (and there are some)."""
    value = np.asarray(value)
    if value.dtype.kind not in "biuf":
        return False
    finite = value[np.isfinite(value)]
    return finite.size > 0 and bool(np.all(finite == np.round(finite)))


def nearest_extras(data, flags, skip=(), times=()):
    """The names of the entries of data ({name: array}) that take one
    sample's value (nearest) instead of being averaged or interpolated:
    those named in times (datetime64 variables but time, as numbers:
    times_to_numbers), and the extras of whole numbers (flags, counts):
    those without a state flag (not in flags), not an uncertainty (name
    ending "_uncertainty"), not in skip (e.g. the geolocation), whose values
    are whole numbers (is_whole_numbers)."""
    return set(times) | {name for name, value in data.items()
                         if name not in flags and name not in skip
                         and not name.endswith("_uncertainty")
                         and is_whole_numbers(value)}


def times_to_numbers(value):
    """value as float64; datetime64 values as microseconds since 1970 (NaN
    for NaT; exact: whole numbers far below 2**53), to be gridded as numbers
    and turned back by numbers_to_times."""
    value = np.asarray(value)
    if value.dtype.kind != "M":
        return np.asarray(value, dtype=np.float64)
    value = value.astype("datetime64[us]")
    return np.where(np.isnat(value), np.nan, value.view(np.int64).astype(np.float64))


def other_times(ds, dims):
    """The names of the datetime64 variables of ds (data variables or
    coordinates) whose first dimensions are dims, other than time (e.g. a
    sampled model's model_time): gridded by nearest, as numbers
    (times_to_numbers), and returned as datetime64[us]."""
    return {name for name, var in ds.variables.items()
            if var.dims[:len(dims)] == tuple(dims) and var.dtype.kind == "M"
            and name != "time"}


def numbers_to_times(value):
    """Microseconds since 1970 (float) as datetime64[us], rounded to the
    microsecond (NaT for NaN)."""
    value = np.asarray(value, dtype=np.float64)
    out = np.full(value.shape, np.datetime64("NaT", "us"))
    finite = np.isfinite(value)
    out[finite] = np.round(value[finite]).astype(np.int64).astype("datetime64[us]")
    return out


def in_own_type(value, dtype):
    """A gridded variable (float64) in the input's dtype if that is a floating
    type (e.g. float32 kept), datetime64[us] if a datetime64 one (from
    microseconds, numbers_to_times), else float64: integers and booleans have
    no NaN for the grid points without a value."""
    kind = np.dtype(dtype).kind
    if kind == "M":
        return numbers_to_times(value)
    return value.astype(dtype) if kind == "f" else value


# linear interpolation between neighbouring samples, with data states


def increasing(x):
    """[rows x samples] bool: the samples of each row of x whose value exceeds
    every earlier finite value of the row (a strictly increasing running
    maximum, so ending at the row's largest value; NaN never kept): the
    samples usable as the abscissa of a linear interpolation."""
    x = np.asarray(x, dtype=np.float64)
    valid = np.isfinite(x)
    running = np.maximum.accumulate(np.where(valid, x, -np.inf), axis=1)
    earlier = np.concatenate([np.full((x.shape[0], 1), -np.inf),
                              running[:, :-1]], axis=1)[:, :x.shape[1]]
    return valid & (x > earlier)


def average_groups(data, flags, group, size, nearest=(), rank=None):
    """
    Samples averaged in groups (repeated samples, time bins): each entry of
    data ({name: [samples (x ...)]}) averaged over the samples of each group
    (group: [samples] int, 0 to size - 1), NaN ignored (one value: kept
    exactly; none: NaN); each flag of flags ({name: flag} of data entries)
    ORed over the group's samples with a value of that variable (over all
    its samples where the mean is NaN; 0 in an empty group). The entries
    named in nearest (whole-number extras, nearest_extras) are not averaged:
    each takes the value of the sample of lowest rank ([samples], e.g. the
    distance from the bin centre; default 0) among the group's samples with a
    value there, ties going to the earlier sample. Returns (data, flags), the
    first axis of length size.
    """
    shape = (size,) + next(iter(data.values())).shape[1:]
    means = {}
    for name, value in data.items():
        if name in nearest:
            means[name] = _first_in_groups(value, group, size, rank)
            continue
        present = np.isfinite(value)
        total, count = np.zeros(shape), np.zeros(shape)
        np.add.at(total, group, np.where(present, value, 0.0))
        np.add.at(count, group, present)
        with np.errstate(invalid="ignore", divide="ignore"):
            means[name] = np.where(count > 0, total / count, np.nan)
    ored = {}
    for name, flag in flags.items():
        with_value = np.zeros(shape, dtype=states.FLAG_DTYPE)
        every = np.zeros(shape, dtype=states.FLAG_DTYPE)
        np.bitwise_or.at(with_value, group, np.where(np.isfinite(data[name]), flag, 0)
                         .astype(states.FLAG_DTYPE))
        np.bitwise_or.at(every, group, flag)
        ored[name] = np.where(np.isfinite(means[name]), with_value, every)
    return means, ored


def _first_in_groups(value, group, size, rank):
    """[size (x ...)]: per group (and per element of the further axes) the
    value of the sample of lowest rank (ties: the earlier sample) among those
    with a finite value; NaN where none has one."""
    value = np.asarray(value, dtype=np.float64)
    n = value.shape[0]
    flat = value.reshape(n, -1)
    rank = np.zeros(n) if rank is None else np.asarray(rank)
    order = np.lexsort((np.arange(n), rank))  # (best first)
    ordered, groups = flat[order], np.asarray(group)[order]
    columns = np.broadcast_to(np.arange(flat.shape[1]), ordered.shape)
    position = np.where(np.isfinite(ordered), np.arange(n)[:, None], n)
    first = np.full((size, flat.shape[1]), n)
    np.minimum.at(first, (np.broadcast_to(groups[:, None], ordered.shape), columns),
                  position)
    out = np.full(first.shape, np.nan)
    found = first < n
    out[found] = ordered[first[found], np.nonzero(found)[1]]
    return out.reshape((size,) + value.shape[1:])


def linear_plan(x, new_x):
    """
    (lower, upper, weight, inside), each of new_x's shape, to interpolate
    linearly from samples at x (1-D, finite, strictly increasing) to new_x:
    the indices of the samples either side, the weight of the upper one, and
    whether new_x lies within the samples (ends included).
    """
    x, new_x = np.asarray(x, dtype=np.float64), np.asarray(new_x, dtype=np.float64)
    zeros = np.zeros(new_x.shape, dtype=np.intp)
    if x.size < 2:  # (one sample: only new_x exactly on it)
        inside = (new_x == x[0]) if x.size else np.zeros(new_x.shape, dtype=bool)
        return zeros, zeros, np.zeros(new_x.shape), inside
    # sample j holds x[j] <= new_x < x[j + 1]; the last sample goes in the last
    lower = np.clip(np.searchsorted(x, new_x, side="right") - 1, 0, x.size - 2)
    upper = lower + 1
    inside = (new_x >= x[0]) & (new_x <= x[-1])
    weight = np.where(inside, (new_x - x[lower]) / (x[upper] - x[lower]), 0.0)
    return lower, upper, weight, inside


def interpolate(values, plan):
    """values [samples (x ...)] interpolated along their first axis by plan
    (linear_plan): NaN outside, and where a sample that carries weight is
    NaN (no bridging); on a sample exactly, its value."""
    lower, upper, weight, inside = plan
    values = np.asarray(values, dtype=np.float64)
    shape = weight.shape + values.shape[1:]
    if values.shape[0] == 0:
        return np.full(shape, np.nan)
    w = weight.reshape(weight.shape + (1,) * (values.ndim - 1))
    a, b = values[lower], values[upper]
    with np.errstate(invalid="ignore"):
        out = np.where(w == 0, a, np.where(w == 1, b, a + w * (b - a)))
    out[~np.broadcast_to(inside.reshape(w.shape), shape)] = np.nan
    return out


def interpolation_kind(name, nearest):
    """How a variable is interpolated by interpolate_values: "log" for
    pressure, "nearest" for whole-number extras (named in nearest,
    nearest_extras), otherwise "linear"."""
    if name == "pressure":
        return "log"
    return "nearest" if name in nearest else "linear"


def interpolate_values(values, plan, kind):
    """interpolate by kind: "linear"; "log": in log(values) (pressure [C-R3];
    values <= 0 have no log: NaN); "nearest": the value of the sample with
    the larger weight (the upper one at 0.5)."""
    lower, upper, weight, inside = plan
    if kind == "nearest":
        return interpolate(values, (lower, upper, np.where(weight < 0.5, 0.0, 1.0),
                                    inside))
    if kind == "log":
        with np.errstate(invalid="ignore", divide="ignore"):
            logs = np.log(np.where(np.asarray(values) > 0, values, np.nan))
        return np.exp(interpolate(logs, plan))
    return interpolate(values, plan)


def carry_flags(flags, plan):
    """The state flags of the samples that carry weight in each interpolated
    value (flags [samples (x ...)], ORed; none outside)."""
    lower, upper, weight, inside = plan
    shape = weight.shape + flags.shape[1:]
    if flags.shape[0] == 0:
        return np.zeros(shape, dtype=states.FLAG_DTYPE)
    w = weight.reshape(weight.shape + (1,) * (flags.ndim - 1))
    keep = inside.reshape(w.shape)
    return (np.where(keep & (w < 1), flags[lower], 0)
            | np.where(keep & (w > 0), flags[upper], 0)).astype(states.FLAG_DTYPE)


def flags_on_grid(value, carried):
    """The flag of a gridded variable [rows x samples]: the states carried
    (carry_flags, average_groups; qualified states only on values) but
    missing and no_observation, which samples of one value can disagree on;
    then at every other NaN exactly one of them: missing between the row's
    first and last value (points removed as bad count as measured),
    no_observation outside (profiles.state_flags)."""
    masks = {s.name: states.has_state(carried, s.name) for s in states.STATES
             if s.name not in _COVERAGE}
    return state_flags(value, value.shape, {name: mask for name, mask in masks.items()
                                            if mask.any()})
