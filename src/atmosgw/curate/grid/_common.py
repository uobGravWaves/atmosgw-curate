"""Internal helpers shared by the gridders: input checks, the ``gridding``
record and ``like=`` (docs/formats.md), time and whole-number handling,
group averaging and linear interpolation with data states.

``gridding`` attribute (JSON): ``{"gridder", "version": 1, "settings":
{every setting resolved to values}, "native": {"geolocation_sha256",
"shape", ...}}``, so that ``like=`` reproduces a gridding exactly.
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
    """ValueError unless ds has ``format`` format_name and was not gridded."""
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
    """The loader call's options from ds's ``options`` attribute ({} if none)."""
    return json.loads(ds.attrs.get("options") or "{}")


def loader_keep_outliers(ds, like):
    """The loader's keep_outliers: from ds's options (False if absent); with like,
    from like's gridding record, so a sampled model is masked as the
    observations were.
    """
    if like is None:
        return bool(loader_options(ds).get("keep_outliers", False))
    return bool(read_gridding(like)["native"].get("keep_outliers", False))


def native_record(ds, names):
    """{"geolocation_sha256", "shape"} of native ds. NaN and -0.0 are made
    canonical and times hashed as integer microseconds, so a copy (e.g. from
    netCDF) hashes the same.
    """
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
    """Settings to grid with: the options given (not None), or with like its
    recorded settings. TypeError if options are also given; ValueError unless
    the record version is VERSION and the native geolocation hashes match.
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
    """Warn if heights (km) reach outside the loader's recorded height_range."""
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
    """Attributes of heights on a new grid: no source variable; a comment naming
    the native heights' origin.
    """
    out = {k: v for k, v in attrs.items() if k not in ("source_variable", "comment")}
    origin = attrs.get("comment") or attrs.get("source_variable")
    out["comment"] = "the height scale; the data were interpolated to it" + (
        f" from the file's heights ({origin})" if origin else "")
    return out


def distance_to_previous(lat, lon, axis):
    """Great-circle distance (km) of each point of 2-D lat, lon from the previous
    point along axis; NaN for the first.
    """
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
    """Names in data taking one sample's value (nearest) instead of being averaged
    or interpolated: those in times, and whole-number extras without a state
    flag, not "_uncertainty", not in skip.
    """
    return set(times) | {name for name, value in data.items()
                         if name not in flags and name not in skip
                         and not name.endswith("_uncertainty")
                         and is_whole_numbers(value)}


def times_to_numbers(value):
    """value as float64; datetime64 as microseconds since 1970 (NaT -> NaN)."""
    value = np.asarray(value)
    if value.dtype.kind != "M":
        return np.asarray(value, dtype=np.float64)
    value = value.astype("datetime64[us]")
    return np.where(np.isnat(value), np.nan, value.view(np.int64).astype(np.float64))


def other_times(ds, dims):
    """datetime64 variables of ds on dims other than time (e.g. model_time):
    gridded by nearest and returned as datetime64[us].
    """
    return {name for name, var in ds.variables.items()
            if var.dims[:len(dims)] == tuple(dims) and var.dtype.kind == "M"
            and name != "time"}


def numbers_to_times(value):
    """Microseconds since 1970 -> datetime64[us], rounded (NaN -> NaT)."""
    value = np.asarray(value, dtype=np.float64)
    out = np.full(value.shape, np.datetime64("NaT", "us"))
    finite = np.isfinite(value)
    out[finite] = np.round(value[finite]).astype(np.int64).astype("datetime64[us]")
    return out


def in_own_type(value, dtype):
    """A gridded float64 variable in the input's floating dtype, datetime64[us] for
    times, else float64 (integers have no NaN).
    """
    kind = np.dtype(dtype).kind
    if kind == "M":
        return numbers_to_times(value)
    return value.astype(dtype) if kind == "f" else value


# linear interpolation between neighbouring samples, with data states


def increasing(x):
    """[rows x samples] bool: samples exceeding every earlier finite value of the
    row (usable as an interpolation abscissa).
    """
    x = np.asarray(x, dtype=np.float64)
    valid = np.isfinite(x)
    running = np.maximum.accumulate(np.where(valid, x, -np.inf), axis=1)
    earlier = np.concatenate([np.full((x.shape[0], 1), -np.inf),
                              running[:, :-1]], axis=1)[:, :x.shape[1]]
    return valid & (x > earlier)


def average_groups(data, flags, group, size, nearest=(), rank=None):
    """Average data ({name: [samples (x ...)]}) over groups (group: [samples] int,
    0..size-1), NaN ignored, and OR each flag of flags over the group's samples
    with a value (all samples where the mean is NaN). Entries in nearest take
    the value of the lowest-rank sample with a value (ties: earlier). Returns
    (data, flags) with first axis of length size.
    """
    shape = (size,) + next(iter(data.values())).shape[1:]
    means = {}
    for name, value in data.items():
        if name in nearest:
            means[name] = _first_in_groups(value, group, size, rank)
            continue
        base = name[:-len("_uncertainty")] if name.endswith("_uncertainty") else None
        if base in data:
            # uncertainty of the mean of independent errors: sqrt(sum s^2) / n
            # over the values averaged (NaN if one of them has no uncertainty)
            present = np.isfinite(data[base])
            total, count = np.zeros(shape), np.zeros(shape)
            np.add.at(total, group, np.where(present, np.asarray(value) ** 2, 0.0))
            np.add.at(count, group, present)
            with np.errstate(invalid="ignore", divide="ignore"):
                means[name] = np.where(count > 0, np.sqrt(total) / count, np.nan)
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
    """[size (x ...)]: per group the value of the lowest-rank sample with a finite
    value (ties: earlier); NaN where none.
    """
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


ON_SAMPLE = 1e-9  # (weight; as grid.trajectories: ~1e-8 m at 10 m spacing)


def linear_plan(x, new_x):
    """(lower, upper, weight, inside) of new_x's shape for linear interpolation from
    x (1-D, finite, strictly increasing): neighbour indices, upper weight, and
    whether new_x lies within x (ends included).
    """
    x, new_x = np.asarray(x, dtype=np.float64), np.asarray(new_x, dtype=np.float64)
    zeros = np.zeros(new_x.shape, dtype=np.intp)
    if x.size < 2:  # (one sample: only new_x exactly on it)
        inside = (new_x == x[0]) if x.size else np.zeros(new_x.shape, dtype=bool)
        return zeros, zeros, np.zeros(new_x.shape), inside
    # sample j holds x[j] <= new_x < x[j + 1]; the last sample goes in the last
    lower = np.clip(np.searchsorted(x, new_x, side="right") - 1, 0, x.size - 2)
    upper = lower + 1
    # a new_x on a sample to rounding (k * step against a file's value differ in
    # the last bit) is on it: at the ends too, so within ON_SAMPLE of a step
    inside = ((new_x >= x[0] - ON_SAMPLE * (x[1] - x[0]))
              & (new_x <= x[-1] + ON_SAMPLE * (x[-1] - x[-2])))
    weight = np.where(inside, (new_x - x[lower]) / (x[upper] - x[lower]), 0.0)
    weight = np.where(weight < ON_SAMPLE, 0.0,
                      np.where(weight > 1.0 - ON_SAMPLE, 1.0, weight))
    return lower, upper, weight, inside


def interpolate(values, plan):
    """values [samples (x ...)] interpolated by plan: NaN outside and where a
    weighted sample is NaN (no bridging).
    """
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
    """"log" for pressure, "nearest" for names in nearest, "uncertainty" for
    <var>_uncertainty, else "linear"."""
    if name == "pressure":
        return "log"
    if name.endswith("_uncertainty") and name not in nearest:
        return "uncertainty"
    return "nearest" if name in nearest else "linear"


def interpolate_values(values, plan, kind):
    """interpolate by kind: "log" in log(values) [C-R3] (values <= 0: NaN);
    "nearest": the sample with the larger weight (upper at 0.5).
    """
    lower, upper, weight, inside = plan
    if kind == "nearest":
        return interpolate(values, (lower, upper, np.where(weight < 0.5, 0.0, 1.0),
                                    inside))
    if kind == "uncertainty":  # (independent errors: weights squared)
        return _interpolate_uncertainty(values, plan)
    if kind == "log":
        with np.errstate(invalid="ignore", divide="ignore"):
            logs = np.log(np.where(np.asarray(values) > 0, values, np.nan))
        return np.exp(interpolate(logs, plan))
    return interpolate(values, plan)


def _interpolate_uncertainty(values, plan):
    """sqrt((1-w)^2 a^2 + w^2 b^2), as interpolate (NaN outside, no bridging)."""
    lower, upper, weight, inside = plan
    values = np.asarray(values, dtype=np.float64)
    shape = weight.shape + values.shape[1:]
    if values.shape[0] == 0:
        return np.full(shape, np.nan)
    w = weight.reshape(weight.shape + (1,) * (values.ndim - 1))
    a, b = values[lower], values[upper]
    with np.errstate(invalid="ignore"):
        out = np.where(w == 0, a, np.where(w == 1, b,
                                           np.sqrt((1 - w) ** 2 * a ** 2
                                                   + w ** 2 * b ** 2)))
    out[~np.broadcast_to(inside.reshape(w.shape), shape)] = np.nan
    return out


def carry_flags(flags, plan):
    """State flags ORed over the samples carrying weight (none outside)."""
    lower, upper, weight, inside = plan
    shape = weight.shape + flags.shape[1:]
    if flags.shape[0] == 0:
        return np.zeros(shape, dtype=states.FLAG_DTYPE)
    w = weight.reshape(weight.shape + (1,) * (flags.ndim - 1))
    keep = inside.reshape(w.shape)
    return (np.where(keep & (w < 1), flags[lower], 0)
            | np.where(keep & (w > 0), flags[upper], 0)).astype(states.FLAG_DTYPE)


def flags_on_grid(value, carried):
    """Flag of a gridded variable [rows x samples]: carried states except missing
    and no_observation; then at every other NaN, missing between the row's first
    and last value, no_observation outside.
    """
    masks = {s.name: states.has_state(carried, s.name) for s in states.STATES
             if s.name not in _COVERAGE}
    return state_flags(value, value.shape, {name: mask for name, mask in masks.items()
                                            if mask.any()})
