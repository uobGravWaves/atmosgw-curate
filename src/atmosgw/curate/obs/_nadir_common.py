"""
Internal: what the nadir loader and ``grid_nadir_sounders`` share.

- ``GEOMETRY``: per instrument (the swath Dataset's ``instrument``
  attribute), the facts about its swath that loading and gridding need, in
  one table so that ``load_nadir_sounders`` and ``grid_nadir_sounders``
  cannot disagree: nominal scan width (km, first to last pixel), the time
  gap that splits a swath into segments (s), seconds per native along-track
  row, the gridding defaults (``n_cross`` points across track,
  ``rows_per_granule`` along track per 6-minute granule, ``fill_gaps``), the
  regridding kind ("scan_lines": ``swath.regrid``; "footprints":
  ``swath.regrid_footprints``) and the cross-track columns never regridded
  (CrIS fields of regard 1 and 30, ``EMPTY_COLUMNS``);
- ``TRUSTED_HEIGHT_KM``: per instrument, the heights (km) where its 3-D
  retrieval is trusted, the loader's default ``height_range``;
- ``placeable`` and ``plausible_width``: which scans have positions, a time
  and a width good enough to be placed on a grid (the loader splits segments
  around the others and marks implausible widths ``bad_geolocation``; the
  gridder regrids only segments of placeable scans);
- ``derived_variable``: the values and states of a variable the files
  provide already derived (e.g. a producer's perturbation), from the main
  variable's states;
- ``swap_along_cross``: [cross x along (x ...)] <-> [along x cross (x ...)],
  between the readers' arrays and the Dataset's.

Arrays are [cross x along (x ...)], as the nadir readers return them.

Origin
------
Moved unchanged from ``obs/nadir.py`` (the loader before the gridding split,
``docs/design/gridding.md``); the instrument facts are those of its
``INSTRUMENTS`` table, the CrIS columns those of ``obs/_nadir_cris.py``.

Status
------
AI-moved (Claude); not yet reviewed line by line.
"""

import numpy as np

from atmosgw.curate import swath
from atmosgw.curate.data import states

# a scan can be placed if its width is within these factors of the
# instrument's nominal width: wide enough for real scans (which vary by under
# 3 %) and for the synthetic test swaths, narrow enough to catch broken
# geolocation (e.g. AIRS 2015-01-07 granule 170: scans 13.6 km wide)
WIDTH_FACTORS = (0.5, 1.5)

# CrIS: fields of regard 1 and 30 are NaN in every channel of every file held:
# their index-layout columns (3 per field of regard) are never regridded
EMPTY_FORS = (1, 30)
EMPTY_COLUMNS = tuple(3 * (j - 1) + c for j in EMPTY_FORS for c in range(3))

GEOMETRY = {
    "AIRS": {
        # nominal scan width, first to last pixel (km): the middle of the
        # widths of 1.5e6 scans 2002-2025, 1735-1835 km (2026-11-26)
        "scan_width_km": 1785.0,
        # the daily files store times as float32, in steps of 16 s in 2007 to
        # 64 s in 2025, so a 1.5-scan rule would split every granule; a
        # missing granule leaves a 6 min gap
        "max_row_gap_seconds": 180.0,
        "row_seconds": 360 / 135, "n_cross": 90, "rows_per_granule": 135,
        "fill_gaps": "none", "regrid": "scan_lines", "empty_columns": (),
    },
    # IASI: n_cross and rows_per_granule are the regridding defaults (MATLAB
    # NXT 90, NAT 135 per granule, as for AIRS), not the native 60 x 90
    # (proposal: as MATLAB)
    "IASI": {
        # (the middle of the widths of 1.1e5 scans 2008-2018, 2086-2163 km)
        "scan_width_km": 2125.0,
        "max_row_gap_seconds": 12.0,  # 1.5 scans of 8 s
        "row_seconds": 4.0, "n_cross": 90, "rows_per_granule": 135,
        # gaps (screened points, NaN in the files) filled along track, as
        # MATLAB fills every one (fillmissing 'nearest'); linear here, runs of
        # at most 5 along-track rows (2.5 scans) by default (decided 2026-11-28)
        "fill_gaps": "linear", "regrid": "scan_lines", "empty_columns": (),
    },
    # CrIS: L. Hoffmann's daily 2-D files, in the index layout (90 across, 3
    # rows per 8 s scan: the AIRS grid sizes) and pseudo-granules of 45 scans;
    # regridded from the footprints' own positions (swath.regrid_footprints),
    # as the fields of view of a field of regard rotate towards the swath edges
    "CrIS": {
        # first to last pixel of an index-layout row: 2041-2276 km on
        # 2016-01-01 and 2019-01-01 (rows differ: the edge fields of regard
        # are rotated)
        "scan_width_km": 2145.0,
        "max_row_gap_seconds": 12.0,  # 1.5 scans of 8 s
        "row_seconds": 8.0 / 3, "n_cross": 90, "rows_per_granule": 135,
        "fill_gaps": "none", "regrid": "footprints",
        "empty_columns": EMPTY_COLUMNS,
    },
}

# 3-D retrievals: the heights (km) whose values are trusted scientifically, the
# loader's default height_range (decided 2026-12-04); an instrument without an
# entry keeps every level
TRUSTED_HEIGHT_KM = {"AIRS": (20.0, 60.0), "IASI": (20.0, 60.0)}


def placeable(lat, lon, time, nominal_km):
    """True for each along-track row whose positions are all valid (finite and
    in range, as for bad_geolocation), whose width is plausible (within
    WIDTH_FACTORS of nominal_km) and which has a valid time (a stray pixel
    time alone does not stop regridding). time: datenums (NaN: missing)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    with np.errstate(invalid="ignore"):
        ok = (np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90)
              & (np.abs(lon) <= 180))
    has_time = np.any(np.isfinite(np.asarray(time, float)), axis=0)
    return np.all(ok, axis=0) & has_time & plausible_width(lat, lon, nominal_km)


def plausible_width(lat, lon, nominal_km):
    """True for scans whose width (first to last pixel) is within
    WIDTH_FACTORS of the instrument's nominal width nominal_km (AIRS
    2015-01-07 granule 170 has scans 13.6 km wide, with temperatures of 0 K,
    which collapsed the whole regridded swath; real scans vary by less than
    3 %). Judged scan by scan, so it does not depend on what else is loaded
    (until 2026-11-26 it was 20 % of the median of the scans loaded, so a
    collapsed granule loaded alone passed, and one loaded beside a healthy
    granule of the same length could fail both: Q14). True where the width is
    unknown (missing positions: handled elsewhere)."""
    if lat.shape[0] < 2 or lat.shape[1] == 0:
        return np.ones(lat.shape[1], dtype=bool)
    arc, _ = swath.arc_distance(lat[0], lon[0], lat[-1], lon[-1])
    width = np.deg2rad(np.asarray(arc, dtype=float)) * swath.EARTH_RADIUS_KM
    low, high = (f * nominal_km for f in WIDTH_FACTORS)
    with np.errstate(invalid="ignore"):
        return ~((width < low) | (width > high))


def derived_variable(value, flags, keep_outliers):
    """
    (value, flags) of a variable the files provide already derived (e.g. a
    producer's perturbation), on the grid of the main variable: value as
    float32, NaN where the main variable has a "no value" state (flags)
    unless keep_outliers; its states those of the main variable, without
    "extrapolated" where it has no value and without "filled" (fill_gaps
    fills the main variable only), plus "derived" at every value and
    "no_observation" at a NaN with no other "no value" state.
    """
    value = np.asarray(value).astype(np.float32).reshape(flags.shape)
    if not keep_outliers:
        value[states.no_value_mask(flags)] = np.nan
    dflag = flags.copy()
    dflag[np.isnan(value)] &= ~states.FLAG_DTYPE(states.state("extrapolated").bit)
    dflag &= ~states.FLAG_DTYPE(states.state("filled").bit)
    states.set_state(dflag, np.isfinite(value), "derived")
    states.set_state(dflag, np.isnan(value) & ~states.no_value_mask(dflag),
                     "no_observation")
    return value, dflag


def swap_along_cross(x):
    """[along x cross (x ...)] <-> [cross x along (x ...)] (a view)."""
    x = np.asarray(x)
    return np.swapaxes(x, 0, 1) if x.ndim >= 2 else x
