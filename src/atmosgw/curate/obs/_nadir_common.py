"""Internal: facts shared by the nadir loader and ``grid_nadir_sounders``.

``GEOMETRY`` (per instrument: scan width, segment gap, gridding defaults,
regridding kind, ``EMPTY_COLUMNS``), ``TRUSTED_HEIGHT_KM`` (default
``height_range``), ``placeable``/``plausible_width`` (scans fit to grid),
``derived_variable`` and ``swap_along_cross``. Arrays are
[cross x along (x ...)], as the readers return them.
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
        # widths of 1.5e6 scans 2002-2025, 1735-1835 km
        "scan_width_km": 1785.0,
        # the daily files store times as float32, in steps of 16 s in 2007 to
        # 64 s in 2025, so a 1.5-scan rule would split every granule; a
        # missing granule leaves a 6 min gap
        "max_row_gap_seconds": 180.0,
        "row_seconds": 360 / 135, "n_cross": 90, "rows_per_granule": 135,
        # the gridded cross-track axis: total width (km; the narrowest real
        # scan, so every scan covers every column) and its centre's offset
        # from the scan's middle pixel (km, towards the scan's last pixel)
        # (swath survey, 15th of each month 2007, 388,800 scans: widths
        # 1758-1833 km, narrowest at 10-20 N; median centre +5.6 km)
        "cross_width_km": 1755.0, "cross_centre_km": 5.6,
        # with a fixed width, one gridded row per native scan by default
        # (n_along "native"; spacing 18.09-18.32 km), so rows do not move with
        # the granules loaded
        "native_rows": True,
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
        # (swath survey, 5 days 2007/2018, 106,424 scans: widths 2087-2165
        # km; median centre +15.8 km)
        "cross_width_km": 2085.0, "cross_centre_km": 15.8,
        # (rows evenly spaced, 135 per granule: native rows are 90 per granule,
        # two per 8 s scan, likely unevenly spaced; not checked on real data)
        "native_rows": False,
        # gaps (screened points, NaN in the files) filled along track, as
        # MATLAB fills every one (fillmissing 'nearest'); linear here, runs of
        # at most 5 along-track rows (2.5 scans) by default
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
        # (cross-track axis from the footprint track, positive right of it)
        # ("data": the median width of the scans loaded, as before; a fixed
        # width at the narrowest scan, 2047 km in the 2022 survey, would drop
        # about 4 real columns per scan: open decision)
        "cross_width_km": "data", "cross_centre_km": 0.0, "native_rows": False,
        "fill_gaps": "none", "regrid": "footprints",
        "empty_columns": EMPTY_COLUMNS,
    },
}

# 3-D retrievals: the heights (km) whose values are trusted scientifically, the
# loader's default height_range; an instrument without an
# entry keeps every level
TRUSTED_HEIGHT_KM = {"AIRS": (20.0, 60.0), "IASI": (20.0, 60.0)}


def placeable(lat, lon, time, nominal_km):
    """True for each along-track row with all positions valid, a plausible width
    and a valid time (a stray pixel time alone does not count). time: datenums
    (NaN: missing).
    """
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    with np.errstate(invalid="ignore"):
        ok = (np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90)
              & (np.abs(lon) <= 180))
    has_time = np.any(np.isfinite(np.asarray(time, float)), axis=0)
    return np.all(ok, axis=0) & has_time & plausible_width(lat, lon, nominal_km)


def plausible_width(lat, lon, nominal_km):
    """True for scans whose first-to-last-pixel width is within WIDTH_FACTORS of
    nominal_km (Q14), judged scan by scan; True where the width is unknown.
    """
    if lat.shape[0] < 2 or lat.shape[1] == 0:
        return np.ones(lat.shape[1], dtype=bool)
    arc, _ = swath.arc_distance(lat[0], lon[0], lat[-1], lon[-1])
    width = np.deg2rad(np.asarray(arc, dtype=float)) * swath.EARTH_RADIUS_KM
    low, high = (f * nominal_km for f in WIDTH_FACTORS)
    with np.errstate(invalid="ignore"):
        return ~((width < low) | (width > high))


def derived_variable(value, flags, keep_outliers):
    """(value, flags) of a variable the files provide already derived, on the main
    variable's grid: float32, NaN where the main variable has a "no value" state
    unless keep_outliers; flags are the main variable's, minus "extrapolated" at
    no-value points and "filled", plus "derived" at values and "no_observation"
    at other NaNs.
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
