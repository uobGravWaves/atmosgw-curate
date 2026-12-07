"""
Heights of the MLS levels for the ``mls_height`` option of the MLS limb reader
(options: help(load_limb_sounders)).

"gph": the ML2GPH product converted to geometric height above the geoid
(``geopotential_to_geometric``, [C-R4]; used to 100 km, beyond its sources,
checked to within a few metres there). "hydrostatic": the thickness from the
temperature profile [C-R5],
anchored at 100 hPa to a monthly, latitude-band table of the product's mean
height (``ANCHOR_GPH``, made by ``tests/tools/make_mls_gph_anchor_table.py``),
evaluated at the middle of the request day. "pressure": standard-atmosphere
heights of the pressure levels. A day's temperature and GPH files must agree
row for row (counts, levels, geolocation, quality fields, and thickness within
``THICKNESS_TOLERANCE_M``), else ValueError naming the day.
"""

import os
import re
import warnings

import numpy as np

from atmosgw.curate.atmosphere import G0, GAS_CONSTANT, MOLECULAR_WEIGHT
from atmosgw.curate.obs._common import choose_file, find_in, record
from atmosgw.curate.obs._limb_tools import newest_mls_version

HEIGHT_MODES = ("gph", "hydrostatic", "pressure")
# codes of altitude_source (per point)
ALT_SOURCE = {"gph": 1, "hydrostatic": 2, "gph_apriori": 3, "hydrostatic_apriori": 4}
ALT_SOURCE_TEXT = ("1 ML2GPH product, 2 hydrostatic from temperature, 3 ML2GPH "
                   "product at a point failing the screening (a priori dominated "
                   "or outside 261-0.00046 hPa), 4 hydrostatic through a "
                   "temperature failing the screening")

# [C-R4] eq. (2) and the text below it
_GE = 9.780327  # m s-2
_G1 = 0.001931851
_G2 = 0.006694380
_K1 = 3.1570428706e-07  # m-1
_K2 = 2.1026896504e-09  # m-1

ANCHOR_PRESSURE_HPA = 100.0
HYPSOMETRIC_COEFFICIENT = GAS_CONSTANT / MOLECULAR_WEIGHT / G0  # R / g0, m K-1
THICKNESS_TOLERANCE_M = 10.0  # product vs temperature-integrated thickness
# the check uses levels at this pressure or more: above, the product's layers
# are thicker than the integral (measured 2007-01-01: median 14 m at 0.001 hPa,
# 51 m at 0.00046 hPa, against at most 3.6 m up to 0.0022 hPa; not identified)
THICKNESS_TOP_HPA = 0.002

_VERSION = re.compile(r"_v(\d+)-(\d+)-c(\d+)_", re.IGNORECASE)

# 100 hPa geopotential height (m) of the ML2GPH product: mean of the screened
# profiles by calendar month (rows) and 10-degree latitude band (columns,
# centres -85 ... 85), linear in latitude between centres, constant beyond the
# end centres, and linear in time between the months' values placed at the
# middle of each month, cyclic over the year (anchor_gph). Made by
# tests/tools/make_mls_gph_anchor_table.py from 2,390 days of ML2GPH v06-01 and
# v06-02 files, 2004 day 215 to 2011 day 74 (8,091,262 screened profiles; the
# archive then ended there). Against the product's own 100 hPa value on those
# profiles, with the interpolation in time at the middle of each profile's day:
# rms 133 m, 5th-95th percentile -203 to +234 m (with the month's value as a
# step: rms 138 m, -215 to +243 m; a table by latitude only: rms 296 m, -520 to
# +568 m); on the even years with a table from the odd years: rms 139 m, -198
# to +271 m. A table by month was chosen because it more than halves the
# error. Regenerate when the archive is complete.
_MONTH_DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=float)
ANCHOR_SOURCE = "table by month and latitude from 2,390 ML2GPH days, 2004d215-2011d074"
ANCHOR_CENTRES = np.arange(-85.0, 86.0, 10.0)
ANCHOR_GPH = np.array([
    [15867.5, 15879.0, 15937.2, 16085.0, 16313.1, 16504.1,
     16589.7, 16587.4, 16574.2, 16571.6, 16558.2, 16450.2,
     16213.1, 15966.8, 15730.8, 15489.6, 15264.3, 15168.8],
    [15767.2, 15804.0, 15917.5, 16112.3, 16343.7, 16514.6,
     16594.4, 16593.2, 16579.4, 16577.6, 16566.9, 16455.4,
     16206.5, 15957.2, 15742.3, 15566.4, 15446.9, 15407.9],
    [15597.3, 15654.9, 15816.0, 16043.8, 16281.7, 16463.5,
     16572.3, 16592.9, 16582.7, 16580.5, 16567.6, 16460.5,
     16236.1, 16022.8, 15845.3, 15685.6, 15535.0, 15466.8],
    [15284.7, 15376.5, 15614.0, 15899.7, 16172.4, 16376.6,
     16526.4, 16595.4, 16605.3, 16604.4, 16589.8, 16498.3,
     16320.1, 16148.8, 16007.8, 15891.2, 15777.0, 15725.3],
    [14992.4, 15099.4, 15405.2, 15766.2, 16074.2, 16295.8,
     16480.4, 16591.3, 16614.7, 16616.0, 16611.9, 16563.4,
     16443.3, 16302.3, 16195.1, 16134.0, 16098.3, 16085.7],
    [14787.4, 14894.1, 15220.6, 15640.8, 15999.6, 16256.0,
     16469.7, 16586.6, 16603.2, 16605.7, 16624.7, 16642.1,
     16588.8, 16481.4, 16399.3, 16359.0, 16336.0, 16326.4],
    [14607.2, 14719.8, 15069.7, 15545.3, 15973.1, 16272.7,
     16492.5, 16585.1, 16591.4, 16594.2, 16630.1, 16697.9,
     16711.8, 16626.3, 16525.3, 16480.1, 16456.5, 16443.4],
    [14489.2, 14599.1, 14967.9, 15518.3, 15998.2, 16291.2,
     16495.3, 16583.2, 16588.8, 16591.9, 16628.8, 16691.3,
     16701.4, 16615.3, 16487.5, 16398.1, 16334.9, 16303.9],
    [14538.1, 14639.3, 15009.5, 15585.0, 16063.7, 16327.1,
     16498.8, 16580.0, 16587.7, 16590.3, 16616.3, 16648.5,
     16615.8, 16488.4, 16316.9, 16172.5, 16062.7, 16019.5],
    [14705.9, 14820.9, 15220.5, 15749.3, 16146.2, 16359.3,
     16503.6, 16573.2, 16580.3, 16581.1, 16588.4, 16570.8,
     16469.7, 16289.8, 16086.5, 15914.7, 15770.7, 15707.7],
    [15057.5, 15163.7, 15500.5, 15910.3, 16211.3, 16387.7,
     16509.1, 16566.6, 16572.8, 16572.4, 16562.9, 16491.9,
     16316.0, 16103.7, 15888.9, 15700.8, 15541.9, 15474.4],
    [15558.9, 15610.7, 15774.2, 16007.4, 16246.1, 16430.0,
     16545.9, 16575.0, 16568.7, 16566.8, 16554.2, 16457.3,
     16234.2, 15994.4, 15769.1, 15555.4, 15366.6, 15288.3],
])


def geopotential_to_geometric(gph, lat):
    """Geometric height (km above the geoid) from geopotential height (m,
    g0 = 9.80665) at latitude lat (degrees) [C-R4]; NaN if either is NaN or
    beyond the formula's pole."""
    height = np.asarray(gph, dtype=np.float64)
    sin2 = np.sin(np.deg2rad(np.asarray(lat, dtype=np.float64))) ** 2
    ratio = _GE * (1 + _G1 * sin2) / np.sqrt(1 - _G2 * sin2) / G0
    radius = 2.0 / (_K1 - _K2 * sin2)  # m
    scaled = height / ratio
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(scaled < radius, radius * scaled / (radius - scaled), np.nan)
    return z * 1e-3


def anchor_rows(t, n_days):
    """(low row, high row, weight of high row) of the anchor table for t (days
    since 1 January, year of n_days): linear between mid-months, cyclic."""
    length = _MONTH_DAYS.copy()
    length[1] += n_days == 366
    middle = np.cumsum(length) - length / 2
    knots = np.concatenate(([middle[-1] - n_days], middle, [middle[0] + n_days]))
    position = float(np.interp(t, knots, np.arange(-1.0, 13.0)))
    row = int(np.floor(position))
    return row % 12, (row + 1) % 12, position - row


def anchor_gph(lat, t, n_days, table=None):
    """100 hPa geopotential height (m) of ``table`` (default ANCHOR_GPH, [12 x
    18]) at lat (degrees, linear between band centres) and scalar t (days
    since 1 January; see ``anchor_rows``)."""
    table = ANCHOR_GPH if table is None else np.asarray(table)
    lat = np.asarray(lat, dtype=np.float64)
    x = np.clip(lat, ANCHOR_CENTRES[0], ANCHOR_CENTRES[-1])
    low, high, weight = anchor_rows(t, n_days)
    value = ((1 - weight) * np.interp(x, ANCHOR_CENTRES, table[low])
             + weight * np.interp(x, ANCHOR_CENTRES, table[high]))
    return np.where(np.isfinite(lat), value, np.nan)


def hydrostatic_thickness(temp, pres, usable):
    """
    (thickness, index of 100 hPa): geopotential height (m) relative to the
    100 hPa level, trapezoid rule in ln p [C-R5], from temp [profile x level]
    (K), pres [level] (hPa, decreasing); NaN from the first level not
    ``usable`` outwards (everywhere if 100 hPa is not usable).
    """
    pres = np.asarray(pres, dtype=np.float64).ravel()
    if not pres[0] > pres[-1]:
        raise ValueError("MLS pressure levels are not in decreasing order.")
    k0 = int(np.argmin(np.abs(np.log(pres / ANCHOR_PRESSURE_HPA))))
    if abs(pres[k0] / ANCHOR_PRESSURE_HPA - 1) > 1e-3:
        raise ValueError(f"MLS levels have no 100 hPa level (nearest {pres[k0]}).")
    t = np.asarray(temp, dtype=np.float64)
    ok = np.asarray(usable, dtype=bool) & np.isfinite(t)
    ln_p = np.log(pres)
    out = np.full(t.shape, np.nan)
    out[:, k0] = np.where(ok[:, k0], 0.0, np.nan)
    chain = ok[:, k0].copy()
    for j in range(k0, pres.size - 1):  # upwards
        chain = chain & ok[:, j + 1]
        step = HYPSOMETRIC_COEFFICIENT * 0.5 * (t[:, j] + t[:, j + 1]) * (
            ln_p[j] - ln_p[j + 1])
        out[:, j + 1] = np.where(chain, out[:, j] + step, np.nan)
    chain = ok[:, k0].copy()
    for j in range(k0 - 1, -1, -1):  # downwards
        chain = chain & ok[:, j]
        step = HYPSOMETRIC_COEFFICIENT * 0.5 * (t[:, j] + t[:, j + 1]) * (
            ln_p[j] - ln_p[j + 1])
        out[:, j] = np.where(chain, out[:, j + 1] - step, np.nan)
    return out, k0


def hydrostatic_heights(temp, pres, usable, lat, t, n_days):
    """
    (alt, source) [profile x level]: geometric heights (km) from the thickness
    plus ``anchor_gph`` at the profile's latitude and time t. Integrates
    through any finite temperature, stopping at a missing one; source is
    "hydrostatic", or "hydrostatic_apriori" where the path uses a temperature
    not ``usable``; NaN where there is no height.
    """
    t_all = np.asarray(temp, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64).reshape(-1, 1)
    through, _ = hydrostatic_thickness(t_all, pres, np.ones(t_all.shape, dtype=bool))
    clean, _ = hydrostatic_thickness(t_all, pres, usable)
    anchor = anchor_gph(lat.reshape(-1), t, n_days)
    alt = geopotential_to_geometric(through + anchor[:, None], lat)
    source = np.where(np.isfinite(clean), ALT_SOURCE["hydrostatic"],
                      ALT_SOURCE["hydrostatic_apriori"]).astype(float)
    source[~np.isfinite(alt)] = np.nan
    return alt, source


def fill_gap_heights(alt, pres, temp):
    """
    Placeholder heights (linear in ln p between the nearest levels with one)
    for levels with neither temperature nor height, so the gridder keeps the
    gap instead of bridging it. alt, temp [profile x level], pres [level].
    """
    alt = np.array(alt, dtype=np.float64)
    gap = ~np.isfinite(alt) & ~np.isfinite(np.asarray(temp, dtype=np.float64))
    ln_p = np.log(np.asarray(pres, dtype=np.float64).ravel())
    for row in np.flatnonzero(gap.any(axis=1)):
        known = np.isfinite(alt[row])
        if known.sum() < 2:
            continue
        # (ln p decreases with level, the height increases: reverse for interp)
        found = np.interp(ln_p[gap[row]], ln_p[known][::-1], alt[row, known][::-1],
                          left=np.nan, right=np.nan)
        alt[row, gap[row]] = found
    return alt


# files


def _version(path):
    found = _VERSION.search(os.path.basename(path))
    return tuple(int(g) for g in found.groups()) if found else None


def find_product(inst_info, token, product):
    """Files below the MLS folder with token in the path and ``L2GP-<product>``
    in the name."""
    return [p for p in find_in(inst_info, token)
            if f"L2GP-{product}" in os.path.basename(p) and os.path.isfile(p)]


def find_gph(inst_info, token, temp_path, label):
    """The day's ML2GPH file of the temperature file's version (newest cycle;
    recorded in multiple_matches), or None."""
    wanted = _version(temp_path)
    if wanted is None:
        return None
    same = [p for p in find_product(inst_info, token, "GPH")
            if (_version(p) or (None,))[:2] == wanted[:2]]
    return choose_file(same, inst_info, f"{label} (GPH)", newest_mls_version)


# one day


def _same(a, b):
    return np.array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float),
                          equal_nan=True)


def pair_check(day, temp_working, gph_working, temp_path, gph_path):
    """Check the GPH file matches the temperature file row for row (ValueError
    naming the day); return the rows whose GPH geolocation is not fill."""
    where = (f"MLS {day}: {os.path.basename(temp_path)} and "
             f"{os.path.basename(gph_path)}")
    n_t, n_g = (np.shape(w["L2gpValue"])[0] for w in (temp_working, gph_working))
    if n_t != n_g:
        raise ValueError(f"{where} have different numbers of profiles ({n_t}, "
                         f"{n_g}): cannot pair them. Use mls_height='pressure' "
                         "or 'hydrostatic', or remove the GPH file.")
    if not _same(temp_working["Pressure"], gph_working["Pressure"]):
        raise ValueError(f"{where} have different pressure levels.")
    valid = np.ones(n_t, dtype=bool)
    for name in ("Latitude", "Longitude", "Time"):
        valid &= np.isfinite(np.asarray(gph_working[name], dtype=float)).ravel()
    t_time = np.asarray(temp_working["Time"], dtype=float).ravel()
    g_time = np.asarray(gph_working["Time"], dtype=float).ravel()
    if not np.array_equal(t_time[valid], g_time[valid]):
        raise ValueError(f"{where} have different profile times: cannot pair "
                         "them row for row.")
    for name in ("Latitude", "Longitude"):
        if not _same(np.asarray(temp_working[name], dtype=float).ravel()[valid],
                     np.asarray(gph_working[name], dtype=float).ravel()[valid]):
            raise ValueError(f"{where} have different profile {name.lower()}s: "
                             "cannot pair them row for row.")
    for name in ("Status", "Quality", "Convergence"):
        if np.size(temp_working[name]) and np.size(gph_working[name]) and not _same(
                np.asarray(temp_working[name])[valid],
                np.asarray(gph_working[name])[valid]):
            raise ValueError(f"{where} differ in {name} on rows present in "
                             "both: the two files' screening would differ.")
    return valid


def check_thickness(day, gph_value, temp, pres, usable, rows, temp_path):
    """ValueError naming the day if the product's height above 100 hPa differs
    from the integrated thickness by more than THICKNESS_TOLERANCE_M (points
    usable in both files, at THICKNESS_TOP_HPA or more); return the largest
    difference (m) or NaN."""
    thickness, k0 = hydrostatic_thickness(temp, pres, usable)
    g = np.asarray(gph_value, dtype=np.float64)
    difference = np.abs((g - g[:, [k0]]) - thickness)
    p = np.asarray(pres, dtype=np.float64).ravel()
    difference[:, p < THICKNESS_TOP_HPA * (1 - 1e-4)] = np.nan
    difference[~rows] = np.nan
    if not np.isfinite(difference).any():
        return np.nan
    worst = float(np.nanmax(difference))
    if worst > THICKNESS_TOLERANCE_M:
        raise ValueError(
            f"MLS {day}: the ML2GPH heights above 100 hPa differ from the "
            f"thickness integrated from the temperatures in "
            f"{os.path.basename(temp_path)} by up to {worst:.1f} m (tolerance "
            f"{THICKNESS_TOLERANCE_M:g} m): the files may not belong together.")
    return worst


def day_heights(mode, day, temp_working, temp_path, gph_working, gph_path,
                bad_temp, bad_gph, t, n_days):
    """
    Heights of one day wherever possible (screening sets only the source code).
    mode "gph" or "hydrostatic"; gph_working None: whole day hydrostatic;
    bad_temp, bad_gph: [profile x level] screening masks; t, n_days: as
    ``anchor_gph``. Returns (alt km, source code (1-4, NaN: no height),
    n_fill_rows (profiles with temperature but no GPH), worst thickness
    difference).
    """
    temp = np.asarray(temp_working["L2gpValue"], dtype=np.float64)
    pres = np.asarray(temp_working["Pressure"], dtype=np.float64).ravel()
    lat = np.asarray(temp_working["Latitude"], dtype=np.float64).reshape(-1, 1)
    alt_h, source_h = hydrostatic_heights(temp, pres, ~bad_temp, lat, t, n_days)
    if mode == "hydrostatic" or gph_working is None:
        return alt_h, source_h, 0, np.nan
    value = np.asarray(gph_working["L2gpValue"], dtype=np.float64)
    valid = pair_check(day, temp_working, gph_working, temp_path, gph_path)
    has = valid & np.isfinite(value).any(axis=1)  # (valid: GPH geolocation not fill)
    alt_g = geopotential_to_geometric(value, lat)
    source_g = np.where(bad_gph, ALT_SOURCE["gph_apriori"],
                        ALT_SOURCE["gph"]).astype(float)
    source_g[~np.isfinite(alt_g)] = np.nan
    both = ~bad_temp & ~bad_gph  # (the check uses only points usable in both)
    worst = check_thickness(day, value, temp, pres, both, has[:, None] & both,
                            temp_path)
    alt = np.where(has[:, None], alt_g, alt_h)
    source = np.where(has[:, None], source_g, source_h)
    n_fill = int((~has & np.isfinite(temp).any(axis=1)).sum())
    return alt, source, n_fill, worst


# the record of a load (settings["record"]["height"]) and its reports


def height_record(inst_info, mode):
    return record(inst_info).setdefault("height", {
        "mode": mode, "gph_files": [], "gph_versions": [], "fallback_days": [],
        "fallback_rows": 0, "fallback_rows_days": 0, "rows": 0,
        "worst_thickness_m": 0.0})


def finish_note(inst_info, mode):
    """Set the altitude comment and source notes once all days are read."""
    rec = record(inst_info)
    h = rec["height"]
    if mode == "pressure":
        return
    versions = ", ".join(sorted(set(h["gph_versions"]))) or "none read"
    convert = ("converted to geometric height above the geoid with a "
               "latitude-dependent gravity and radius (Mahoney's method as in "
               "Cooper 2017, NCAR/EOL; docs/theory.md C-R4)")
    anchor = ("100 hPa anchor: mean ML2GPH geopotential height by latitude and "
              f"month, linear in time between mid-months ({ANCHOR_SOURCE})")
    if mode == "gph":
        text = (f"geometric height from the ML2GPH geopotential height (GPH "
                f"swath, {versions}), {convert}; "
                f"{h['fallback_rows']} of {h['rows']} profiles (incl. "
                f"{len(h['fallback_days'])} whole days without a usable GPH "
                "file) have hydrostatic heights instead: integrated from the "
                f"temperature, {anchor}; per point in altitude_source "
                f"({ALT_SOURCE_TEXT})")
        rec["source_variables"]["Alt"] = "GPH swath L2gpValue (ML2GPH file)"
    else:
        text = (f"hydrostatic height: geopotential thickness integrated from "
                f"the temperature (trapezoid in ln p, R*/M0/g0), {anchor}, "
                f"{convert}")
        rec["source_variables"]["Alt"] = "Temperature swath L2gpValue, Pressure"
    rec["notes"]["Alt"] = text


def height_attrs(rec, mode):
    """Dataset attributes for the heights of an MLS load (or {})."""
    h = rec.get("height")
    if h is None:
        return {}
    if mode == "pressure":
        return {"height_source": "pressure: heights of the 55 pressure levels "
                                 "estimated from pressure with atmosphere."
                                 "pressure_to_height (U.S. Standard Atmosphere "
                                 "1976), the same for every profile"}
    note = rec["notes"].get("Alt", "")
    return {"height_source": note,
            "gph_files_read": ", ".join(h["gph_files"]),
            "gph_files_not_found": ", ".join(h["fallback_days"])}


def warn_fallback(settings, stacklevel):
    """One warning per load if "gph" fell back to hydrostatic anywhere
    (silenced by date_warning=False)."""
    h = settings["record"].get("height")
    if (h is None or h["mode"] != "gph" or not settings.get("date_warning", True)
            or not h["fallback_rows"]):
        return
    days = h["fallback_days"]
    warnings.warn(
        f"MLS mls_height='gph': {h['fallback_rows']} of {h['rows']} profiles "
        f"have heights integrated from temperature (hydrostatic), not from the "
        f"ML2GPH product: {len(days)} day(s) without a usable ML2GPH file of the "
        f"temperature file's version"
        + (f" (e.g. {days[0]})" if days else "")
        + f", {h['fallback_rows'] - h['fallback_rows_days']} profile(s) with "
        "all-fill GPH. Their source is in altitude_source.",
        stacklevel=stacklevel + 1)
