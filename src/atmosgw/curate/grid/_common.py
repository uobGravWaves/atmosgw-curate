"""
Internal helpers shared by the gridders.

The parts of gridding that are the same for every format, so that every
gridder records its work and handles ``like=`` the same way
(``docs/design/gridding.md`` section 6):

- the input: ``check_native`` (the right format, not gridded already),
  ``loader_options`` (the loader's options, as recorded in the input);
- the ``gridding`` record: ``native_record`` (a SHA-256 hash of the native
  geolocation, and its shape), ``gridding_settings`` (the options given, or,
  with ``like``, the settings another Dataset was gridded with, after
  checking that the geolocation is the same), ``gridding_attr`` (the
  attribute text) and ``read_gridding``;
- ``warn_dropped_heights``: one warning when the grid reaches heights that
  the loader's ``height_range`` dropped;
- ``interpolated_altitude_attrs``: the attributes of heights on a new grid.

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
``tests/test_grid_limb.py``, ``tests/test_grid_nadir.py`` (``like=``,
refusals, the warning).

Status
------
Proposal (design of 2026-12-04). AI-originated (Claude); not yet reviewed
line by line.

Change log
----------
2026/12/04 [Claude] initial version (gridding record, like=, native hash)
2026/12/04 [Claude] used by grid_nadir_sounders too
"""

import hashlib
import json
import warnings

import numpy as np

from atmosgw.curate.obs._common import options_json

GRIDDING = "gridding"  # the attribute
VERSION = 1  # of the gridding record
# attributes by which versions before 0.9 marked gridded output
_OLD_GRIDDED = {"heights": "interpolated", "grid": "regular"}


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
    TypeError if any option is also given, ValueError unless like's native
    geolocation hash is native's (the data must lie exactly where like's
    did).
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
