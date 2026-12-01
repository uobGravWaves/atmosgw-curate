"""Make the 100 hPa anchor table of mls_height="hydrostatic" from ML2GPH files.

Usage (interpreter of the package environment):

    python make_mls_gph_anchor_table.py [MLS_RAW_FOLDER [LAST_DAY]]

LAST_DAY (e.g. 2011d074) leaves out later days, to repeat an earlier table.
MLS_RAW_FOLDER defaults to the MLS raw folder of the data settings
(atmosgw.curate.paths). Every ML2GPH file (name containing ``L2GP-GPH``)
below it is read, whatever its folder; of several files for a day the newest
(version, then cycle) is used; files modified in the last 3 minutes (still
being downloaded) are skipped. Nothing is written to the folder.

For every profile whose geopotential height at the 100 hPa level passes the
MLS data quality screening (``_limb_mls.screen``: Status even, Quality,
Convergence, precision > 0), the height is collected with the profile's
latitude and month. The table is the mean in 18 latitude bands of 10 degrees
(band centres -85 ... 85; values between centres linear in latitude, constant
beyond the end centres). The same is done by calendar month (12 x 18). The
script prints, for both tables, the error (table minus the product's
geopotential height at 100 hPa: rms and the 5th-95th percentile, m) on all
profiles, and on the profiles of even years when the table is made from the
odd years (a check that the table is not tuned to the profiles it is tested
on), also with the table used as the loader does (linear in time between the
mid-months, at the middle of each profile's day); then the table by month
(the one in use), as Python and MATLAB literals, and the files and dates
used. Paste the literals into
``obs/_limb_mls_height.py`` and ``module_load_MLS.m`` (and the provenance
comment above them) when the archive has changed.
"""

import os
import re
import sys
import time

import numpy as np

from atmosgw.curate.obs._limb_mls import _get_mls, pge_version, screen
from atmosgw.curate.obs._limb_mls_height import anchor_gph
from atmosgw.curate.paths import dataset_dir

CENTRES = np.arange(-85.0, 86.0, 10.0)
NAME = re.compile(r"_v(\d+)-(\d+)-c(\d+)_(\d{4})d(\d{3})\.he5$")


def find_gph_files(root):
    """{(year, doy): newest-version path} of the complete ML2GPH files below root."""
    best = {}
    now = time.time()
    for folder, _, names in os.walk(root):
        for name in names:
            found = NAME.search(name)
            if "L2GP-GPH" not in name or not found:
                continue
            path = os.path.join(folder, name)
            if now - os.path.getmtime(path) < 180:
                continue
            *version, year, doy = (int(g) for g in found.groups())
            key = (year, doy)
            if key not in best or tuple(version) > best[key][0]:
                best[key] = (tuple(version), path)
    return {k: v[1] for k, v in sorted(best.items())}


def profiles_at_100hpa(path):
    """(latitude, month, geopotential height m) of the screened profiles."""
    working = _get_mls(path, "GPH")
    bad, _ = screen(working, pge_version(path), {})
    pres = np.asarray(working["Pressure"], dtype=float).ravel()
    k0 = int(np.argmin(np.abs(np.log(pres / 100.0))))
    value = np.asarray(working["L2gpValue"], dtype=float)[:, k0]
    lat = np.asarray(working["Latitude"], dtype=float).ravel()
    good = (bad[:, k0] < 0.5) & np.isfinite(value) & np.isfinite(lat)
    return lat[good], value[good]


def band_index(lat):
    return np.clip(np.round((lat + 85.0) / 10.0).astype(int), 0, CENTRES.size - 1)


def make_table(lat, month, value, by_month):
    """[18] or [12 x 18] means, NaN where a band has no profile."""
    shape = (12, CENTRES.size) if by_month else (CENTRES.size,)
    total, count = np.zeros(shape), np.zeros(shape)
    index = (month - 1, band_index(lat)) if by_month else (band_index(lat),)
    np.add.at(total, index, value)
    np.add.at(count, index, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return total / count


def evaluate(table, lat, month, value):
    """Error (table minus product), linear in latitude between band centres."""
    x = np.clip(lat, CENTRES[0], CENTRES[-1])
    if table.ndim == 1:
        estimate = np.interp(x, CENTRES, table)
    else:
        estimate = np.empty_like(value)
        for m in range(1, 13):
            use = month == m
            estimate[use] = np.interp(x[use], CENTRES, table[m - 1])
    return estimate - value


def evaluate_in_time(table, lat, doy, leap, value):
    """Error (table minus product) of the table as the loader uses it:
    linear in latitude, and linear in time between the mid-months, at the middle
    of each profile's day (day of year doy, 1-based; leap: bool per profile)."""
    estimate = np.empty_like(value)
    key = doy + 1000 * leap.astype(int)
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    edges = np.flatnonzero(np.diff(sorted_key)) + 1
    for group in np.split(order, edges):
        d = int(doy[group[0]])
        n_days = 366 if leap[group[0]] else 365
        estimate[group] = anchor_gph(lat[group], d - 0.5, n_days, table)
    return estimate - value


def summary(error):
    p5, p95 = np.percentile(error, [5, 95])
    rms = np.sqrt(np.mean(error ** 2))
    return f"rms {rms:6.1f} m  5-95 % {p5:7.1f} .. {p95:6.1f} m"


def python_literal(table):
    """The [12 x 18] table as the rows of a Python list (6 numbers a line)."""
    lines = ["ANCHOR_GPH = np.array(["]
    for row in table:
        values = [f"{v:.1f}" for v in row]
        lines.append("    [" + ",\n     ".join(
            ", ".join(values[i:i + 6]) for i in range(0, len(values), 6)) + "],")
    return "\n".join(lines + ["])"])


def matlab_literal(table):
    """The [12 x 18] table as a MATLAB matrix (months down, latitude bands across)."""
    rows = ["  " + " ".join(f"{v:.1f}" for v in row) for row in table]
    return "AnchorGPH = [ ...\n" + " ; ...\n".join(rows) + " ];"


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else str(dataset_dir("MLS", "raw"))
    files = find_gph_files(root)
    if len(sys.argv) > 2:  # last day to use, e.g. 2011d074 (to repeat a table)
        last_year, last_doy = (int(x) for x in sys.argv[2].split("d"))
        files = {k: v for k, v in files.items() if k <= (last_year, last_doy)}
    print(f"{len(files)} complete ML2GPH days below {root}")
    lats, months, years, values, doys = [], [], [], [], []
    for (year, doy), path in files.items():
        lat, value = profiles_at_100hpa(path)
        month = (np.datetime64(f"{year}-01-01") + np.timedelta64(doy - 1, "D")
                 ).astype("datetime64[M]").astype(int) % 12 + 1
        lats.append(lat)
        values.append(value)
        months.append(np.full(lat.size, month))
        years.append(np.full(lat.size, year))
        doys.append(np.full(lat.size, doy))
    lat, value = np.concatenate(lats), np.concatenate(values)
    month, year = np.concatenate(months), np.concatenate(years)
    doy = np.concatenate(doys)
    leap = (year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0))
    first, last = min(files), max(files)
    print(f"{lat.size} screened profiles, {first[0]} d{first[1]:03d} to "
          f"{last[0]} d{last[1]:03d}; years {sorted(set(year.tolist()))}")
    versions = sorted({re.search(r"_v(\d+-\d+)-c", p).group(1) for p in files.values()})
    print("versions:", versions)
    tables = {}
    for by_month in (False, True):
        label = "latitude x month" if by_month else "latitude"
        table = make_table(lat, month, value, by_month)
        tables[by_month] = table
        odd = year % 2 == 1
        t_odd = make_table(lat[odd], month[odd], value[odd], by_month)
        # (bands empty in the odd years: fall back on the full table there)
        t_odd = np.where(np.isfinite(t_odd), t_odd, table)
        error = evaluate(table, lat, month, value)
        print(f"{label:17s} all profiles    : {summary(error)}")
        print(f"{label:17s} even years, odd-year table: "
              f"{summary(evaluate(t_odd, lat[~odd], month[~odd], value[~odd]))}")
        if by_month:  # (as the loader uses it: linear in time between mid-months)
            print(f"{label:17s} in time, all profiles: "
                  f"{summary(evaluate_in_time(table, lat, doy, leap, value))}")
            error = evaluate_in_time(t_odd, lat[~odd], doy[~odd], leap[~odd],
                                     value[~odd])
            print(f"{label:17s} in time, even years, odd-year table: "
                  f"{summary(error)}")
    print(f"{'(constant mean)':17s} all profiles    : "
          f"{summary(np.mean(value) - value)}")
    print()
    print("# Python (obs/_limb_mls_height.py), the table by month:")
    print(python_literal(tables[True]))
    print("% MATLAB (private/mls_heights.m), the table by month:")
    print(matlab_literal(tables[True]))
