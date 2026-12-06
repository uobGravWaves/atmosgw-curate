"""Reader for IASI 3-D temperature retrievals (netCDF orbit dumps,
``iasi_YYYYMMDDhhmmss.nc``; layout: docs/instruments.md). Port of
``get_iasi_granule`` in ``prep_airs_3d.m``.

Files are back-to-back, so a file covers [its start, next file's start);
files of the day before and after are read too, as orbits cross midnight.
Pseudo-granule k of a day holds scans whose first pixel time lies in
[6(k-1), 6k) min after 00:00 UTC (if invalid, the scan's median time). Rows
have 60 cross-track positions; arrays as the AIRS reader.

Differences from MATLAB: files without temperature are skipped and recorded
(MATLAB stops); screened points are not refilled here (MATLAB fills every NaN
from the nearest along-track value; the gridder's ``fill_gaps`` does it as a
flagged step); MATLAB's bad-fraction warnings are replaced by state counts;
fill values, zero times, stray pixel times (> 600 s from the scan) and
misdated scans become NaN, and scans without a valid time are dropped and
listed in ``files_not_found`` (MATLAB reads them as data).
"""

import os
import re
import warnings

import numpy as np

from atmosgw.curate.matlab_time import datenum_to_datetime, datetime_to_datenum
from atmosgw.curate.obs._common import (
    choose_file,
    day_label,
    nadir_fill_to_nan,
    note,
    note_fill_counts,
    note_sources,
    record,
    year_and_day,
)
from atmosgw.curate.obs._nadir_airs import AIRS_LEVELS, J2000
from atmosgw.curate.readers import read_netcdf

N_CROSS = 60
GRANULES_PER_DAY = 240
_NAME = re.compile(r"^iasi_(\d{14})\.nc$")
FILE_NAMES = {"Lat": "l1_lat", "Lon": "l1_lon", "Temp": "ret_temp", "Alt": "ret_z"}


def list_files(root, first_day, last_day, inst_info=None, requested=None):
    """(start datenum, path, copies) of every file for the days, in time order:
    those in each day's yyyy/ddd/ folder and (with inst_info) those of that date
    anywhere else below root; files in another day's folder are skipped
    (misfiled). A name found more than once is read once (the usual folder's
    copy, else the first); copies lists all.

    Searched in steps so a load does not walk the whole archive: (1) each day's
    usual folder; (2) with inst_info, the rest of the tree without entering
    other days' folders; (3) only if a day in requested ((first, last) datenums;
    None: every day; padding days excluded) still has no file, the whole tree.
    So a file in a sub-folder of a day folder is found only via (3).
    """
    days = range(int(first_day), int(last_day) + 1)
    if inst_info is None:
        return _list_days(root, days, {})
    stamps = {_stamp(day) for day in days}
    out = _list_days(root, days, _files_by_date(root, inst_info, stamps))
    found = {int(np.floor(start)) for start, _, _ in out}
    asked = (days if requested is None
             else range(int(np.floor(requested[0])), int(np.floor(requested[1])) + 1))
    if any(day not in found for day in asked):  # (3) backup: the whole tree
        out = _list_days(root, days, _files_by_date(root, inst_info))
    return out


def _stamp(day):
    """yyyymmdd of a day datenum."""
    return str(datenum_to_datetime(day))[:10].replace("-", "")


def _list_days(root, days, by_date):
    """list_files for the days, given _files_by_date's {yyyymmdd: paths}."""
    out = []
    for day in days:
        t = datenum_to_datetime(day)
        year, doy = year_and_day(day)
        folder = os.path.join(root, f"{year:04d}", f"{doy:03d}")
        stamp = str(t)[:10].replace("-", "")
        paths = ([os.path.join(folder, name) for name in sorted(os.listdir(folder))]
                 if os.path.isdir(folder) else [])
        usual = {os.path.normpath(p) for p in paths}
        paths += [p for p in by_date.get(stamp, []) if os.path.normpath(p) not in usual]
        by_name = {}
        for path in paths:
            by_name.setdefault(os.path.basename(path), []).append(path)
        for name, copies in by_name.items():
            match = _NAME.match(name)
            if not (match and match.group(1).startswith(stamp)):
                continue
            copies = [p for p in copies if os.path.isfile(p)]
            if not copies:
                continue
            s = match.group(1)
            start = datetime_to_datenum(np.datetime64(
                f"{s[:4]}-{s[4:6]}-{s[6:8]}T{s[8:10]}:{s[10:12]}:{s[12:14]}"))
            out.append((float(start), copies[0], copies))
    return sorted(out, key=lambda item: (item[0], item[1]))


_DAY_FOLDER = re.compile(r"^(\d{4})$"), re.compile(r"^(\d{3})$")


def _files_by_date(root, inst_info, stamps=None):
    """{yyyymmdd: IASI paths of that date below root, in search order}, misfiled
    ones skipped. stamps None: whole tree; else _partial_tree for those dates.
    """
    from atmosgw.curate.readers import list_tree
    root = str(root)
    if stamps is not None:
        return _by_date(_partial_tree(root, stamps))
    cache = inst_info.setdefault("_iasi_by_date", {})
    if root in cache:
        return cache[root]
    listings = inst_info.setdefault("_listings", {})
    if root not in listings:
        listings[root] = list_tree(root)
    cache[root] = _by_date(listings[root])
    return cache[root]


def _day_folder_date(parent_name, name):
    """yyyymmdd of a day folder (name ddd in a folder named yyyy), else None."""
    if not (_DAY_FOLDER[0].match(parent_name) and _DAY_FOLDER[1].match(name)):
        return None
    folder_day = (np.datetime64(f"{parent_name}-01-01")
                  + np.timedelta64(int(name) - 1, "D"))
    return str(folder_day).replace("-", "")


def _partial_tree(root, stamps):
    """As readers.list_tree(root), without entering day folders (yyyy/ddd at any
    depth) except those of stamps, of which only direct files are listed.
    """
    found = []

    def walk(folder):
        try:
            with os.scandir(folder) as entries:
                listed = sorted((e.name, e.is_dir()) for e in entries)
        except FileNotFoundError:
            return
        parent_name = os.path.basename(os.path.normpath(folder))
        for name, is_dir in listed:
            if not is_dir:
                continue
            path = os.path.join(folder, name) + os.sep
            found.append(path)
            day = _day_folder_date(parent_name, name)
            if day is None:
                walk(path)
            elif day in stamps:  # (its own files only)
                with os.scandir(path) as entries:
                    found.extend(os.path.join(path, n) for n, d in sorted(
                        (e.name, e.is_dir()) for e in entries) if not d)
        found.extend(os.path.join(folder, name) for name, is_dir in listed
                     if not is_dir)

    walk(root if root.endswith(os.sep) else root + os.sep)
    return found


def _by_date(listing):
    """{yyyymmdd: paths} of IASI file names in a listing; misfiled ones skipped."""
    by_date = {}
    for path in listing:
        if path.endswith(os.sep):
            continue
        match = _NAME.match(os.path.basename(path))
        if not match:
            continue
        stamp = match.group(1)[:8]
        parent = os.path.dirname(path)
        year_dir, doy_dir = os.path.basename(os.path.dirname(parent)), os.path.basename(
            parent)
        if _DAY_FOLDER[0].match(year_dir) and _DAY_FOLDER[1].match(doy_dir):
            folder_day = (np.datetime64(f"{year_dir}-01-01")
                          + np.timedelta64(int(doy_dir) - 1, "D"))
            if str(folder_day).replace("-", "") != stamp:
                continue  # (misfiled in another day's folder)
        by_date.setdefault(stamp, []).append(path)
    return by_date


def granule_of(time_seconds):
    """(day datenum, pseudo-granule number) of times in seconds since 2000."""
    t = np.asarray(time_seconds, dtype=float)
    day = J2000 + np.floor(t / 86400)
    return day, np.floor(np.mod(t, 86400) / 360) + 1


def _record_lost_scans(rec, path, place, lost, settings, wanted):
    """Record scans without valid times under the granule they would be in (time
    interpolated from the scan number), if that granule or time was requested.
    """
    rows = np.arange(place.size)
    good = np.flatnonzero(~lost)
    if good.size >= 2:
        step = (place[good[-1]] - place[good[0]]) / (good[-1] - good[0])
        est = np.interp(rows, good, place[good])
        est = np.where(rows < good[0], place[good[0]] - step * (good[0] - rows), est)
        est = np.where(rows > good[-1], place[good[-1]] + step * (rows - good[-1]),
                       est)
    elif good.size == 1:
        est = place[good[0]] + 8.0 * (rows - good[0])  # nominal 8-s scans
    else:
        rec["files_not_found"].append(
            f"{os.path.basename(path)}: {int(lost.sum())} scans without valid times")
        return
    day, gran = granule_of(est[lost])
    datenum = J2000 + est[lost] / 86400
    for d, g in sorted(set(zip(day.tolist(), gran.tolist(), strict=True))):
        here = (day == d) & (gran == g)
        if wanted is not None:
            if (d, g) not in wanted:
                continue
        elif not np.any((datenum[here] >= settings["time_range"][0])
                        & (datenum[here] <= settings["time_range"][1])):
            continue
        rec["files_not_found"].append(
            f"{day_label(d)} granule {int(g)}: {int(here.sum())} scans without "
            f"valid times ({os.path.basename(path)})")


def load(settings, inst_info, var_names):
    """Read the granules; returns (data, file_list)."""
    note_sources(inst_info, {**FILE_NAMES, "Time": "l1_time"})
    note(inst_info, "Time", "l1_time: seconds since 2000-01-01T00:00Z")
    extra = [n for n in var_names if n not in ("Lat", "Lon", "Time", "Temp", "Alt")]
    explicit = settings.get("granules")
    if explicit is not None:
        wanted = {(float(d), float(g)) for d, g in explicit}
        spans = [(d + (g - 1) / 240, d + g / 240) for d, g in wanted]
    else:
        t0, t1 = settings["time_range"]
        spans = [(t0 - 6 / 1440, t1 + 6 / 1440)]
    low, high = min(s[0] for s in spans), max(s[1] for s in spans)
    # the days requested (not the padding days either side): only a requested
    # day without a file starts list_files' whole-tree backup
    if explicit is not None:
        requested = (min(d for d, _ in wanted), max(d for d, _ in wanted))
    else:
        requested = settings.get("request_range", settings["time_range"])

    files = list_files(inst_info["path"], np.floor(low) - 1, np.floor(high) + 1,
                       inst_info, requested)
    if explicit is None:  # (days asked for with no file of their own, anywhere)
        r0, r1 = settings.get("request_range", settings["time_range"])
        file_days = {np.floor(s) for s, _, _ in files}
        for day in range(int(np.floor(r0)), int(np.floor(r1)) + 1):
            if day not in file_days:
                record(inst_info)["files_not_found"].append(day_label(day))
    starts = np.array([s for s, _, _ in files])
    finish = np.append(starts[1:], np.inf) if files else starts
    use = [k for k in range(len(files))
           if any(starts[k] < b and finish[k] > a for a, b in spans)]

    rows, file_list, alt = [], [], None
    rec = record(inst_info)
    fill_counts = {}
    for k in use:
        path = files[k][1]
        if len(files[k][2]) > 1:  # (copies of a file used: recorded, one used)
            choose_file(files[k][2], inst_info, day_label(np.floor(files[k][0])))
        rec["files_opened"] = rec.get("files_opened", 0) + 1
        try:
            values = read_netcdf(path, ["l1_time", "l1_lat", "l1_lon", "ret_temp"]
                                 + extra)
        except KeyError as error:
            rec["files_not_found"].append(f"{os.path.basename(path)}: no {error}")
            continue
        z = read_netcdf(path, ["ret_z"])["ret_z"].ravel()
        if alt is None:
            alt = z
        elif not np.array_equal(alt, z):
            raise ValueError(f"{os.path.basename(path)}: heights differ from those "
                             "of the files before it.")
        start = (files[k][0] - J2000) * 86400  # the file's first scan, s
        counts = nadir_fill_to_nan(values["l1_lat"], values["l1_lon"],
                                   values["l1_time"], values["ret_temp"],
                                   (start, start))
        for key, n in counts.items():
            fill_counts[key] = fill_counts.get(key, 0) + n
        # the time that places a scan: column 1's (MATLAB), else the scan's median
        place = values["l1_time"][:, 0].copy()
        bad = ~np.isfinite(place)
        if bad.any():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                place[bad] = np.nanmedian(values["l1_time"][bad], axis=1)
            lost = ~np.isfinite(place)
            if lost.any():
                _record_lost_scans(rec, path, place, lost, settings, wanted
                                   if explicit is not None else None)
                keep = np.flatnonzero(~lost)
                values = {name: v[keep] for name, v in values.items()}
                place = place[keep]
        day, gran = granule_of(place)
        file_list.append(os.path.basename(path))
        rows.append((values, day, gran, len(file_list), place))

    note_fill_counts(inst_info, fill_counts)

    # assign rows to granules and choose granules
    if not rows:
        for d, g in sorted(wanted) if explicit is not None else ():
            rec["files_not_found"].append(f"{day_label(d)} granule {int(g)}")
        empty = np.empty((N_CROSS, 0))
        n_lev = 27 if alt is None else alt.size
        return ({"Lat": empty, "Lon": empty, "Time": empty,
                 "Temp": np.empty((N_CROSS, 0, n_lev)), "Granule": np.empty(0),
                 "Day": np.empty(0), "SourceFile": np.empty(0),
                 "SourceRow": np.empty(0),
                 # (the files' 27 levels, as AIRS's, when no file was read)
                 "Alt": AIRS_LEVELS.copy() if alt is None else alt},
                file_list)
    time = np.concatenate([J2000 + v["l1_time"] / 86400 for v, *_ in rows], axis=0)
    day = np.concatenate([d for _, d, _, _, _ in rows])
    gran = np.concatenate([g for _, _, g, _, _ in rows])
    source = np.concatenate([np.full(d.size, float(n)) for _, d, _, n, _ in rows])
    place = np.concatenate([p for *_, p in rows])
    key_id = day * 1000 + gran  # one number per (day, granule)
    ids, inverse = np.unique(key_id, return_inverse=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        row_mean = np.nanmean(time, axis=1)
        sums = np.bincount(inverse, weights=np.nan_to_num(row_mean))
        counts = np.bincount(inverse, weights=np.isfinite(row_mean).astype(float))
        mean = sums / counts
    if explicit is not None:
        wanted_ids = {d * 1000 + g for d, g in wanted}
        ok = np.isin(ids, list(wanted_ids))
        for d, g in sorted(wanted):
            if d * 1000 + g not in set(ids[ok].tolist()):
                rec["files_not_found"].append(f"{day_label(d)} granule {int(g)}")
    else:
        ok = (mean >= settings["time_range"][0]) & (mean <= settings["time_range"][1])
    order = np.flatnonzero(ok[inverse])
    order = order[np.argsort(place[order], kind="stable")]

    def stack(name):
        return np.concatenate([v[name] for v, *_ in rows], axis=0)[order]

    data = {"Lat": stack("l1_lat").T, "Lon": stack("l1_lon").T, "Time": time[order].T,
            "Temp": np.transpose(stack("ret_temp"), (1, 0, 2)),
            "Granule": gran[order], "Day": day[order], "SourceFile": source[order],
            "Alt": alt}
    # row within its granule (1-based): rows are in time order
    inv = inverse[order]
    row = np.zeros(order.size)
    for i in np.unique(inv):
        sel = np.flatnonzero(inv == i)
        row[sel] = np.arange(1, sel.size + 1)
    data["SourceRow"] = row
    for name in extra:
        v = stack(name)
        data[name] = np.transpose(v, (1, 0) + tuple(range(2, v.ndim)))
    # keep only files that contributed rows
    used = sorted({int(n) for n in data["SourceFile"]})
    renumber = {old: new for new, old in enumerate(used, start=1)}
    data["SourceFile"] = np.array([renumber[int(n)] for n in data["SourceFile"]],
                                  dtype=float)
    return data, [file_list[n - 1] for n in used]

