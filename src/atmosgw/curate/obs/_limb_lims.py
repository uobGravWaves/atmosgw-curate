"""
Limb-sounder reader for LIMS (Nimbus-7), Version 6 revised Level 2 ASCII
files (format: LIMS V6 User's Guide, section 5).

Each scan: a fixed-width header line, read by column (``HEADER_COLUMNS``;
fields run together and the time has blanks), six channel lines, and 109
level lines on the standard pressure grid, top first (``LEVEL_NAMES``; 1e24
missing). Output: ``Temp`` = tt_std (K), ``Alt`` = zt_std (km, geometric),
``Pres`` = pt_std (hPa), position the 30 km tangent point (``alat``,
``alon``) at every level; ``Time`` = day ``iday`` + ``time`` (GMT).
``geo_heights`` (geopotential, km) and every other level or header value
are available through ``additional_vars``. Neighbouring days' files are read
too (files hold whole orbits). Not screened, as distributed.
"""

import math
import os
import re
import warnings

import numpy as np

from atmosgw.curate.matlab_time import datenum
from atmosgw.curate.obs._common import (
    choose_file,
    day_label,
    find_in,
    note,
    note_sources,
    note_version,
    record,
)
from atmosgw.curate.obs._limb_tools import conform_vars, loop_days, record_if_empty

FILL = 1e24  # missing value in the files (User's Guide, section 5 example)
N_CHANNELS = 6  # channel lines after each header (CO2N, CO2W, O3, HNO3, H2O, NO2)

# values on each level line, in order (User's Guide, section 5)
LEVEL_NAMES = ("dang_std", "zt_std", "pt_std", "tt_std",
               "rad_std1", "rad_std2", "rad_std3", "rad_std4", "rad_std5", "rad_std6",
               "tg_std1", "tg_std2", "qmix_std1", "qmix_std2", "qmix_std3",
               "qmix_std4", "qmix_std5", "geo_heights")

# header line: name -> (first, last + 1) character (0-based, half-open), for the
# fields read; the rest of the line is split on blanks (REST_NAMES)
HEADER_COLUMNS = {"nl_std": (0, 5), "ngs1": (5, 9), "nch": (9, 13),
                  "alat": (13, 22), "alon": (22, 31), "iorbit": (31, 36),
                  "irec": (36, 40), "iday": (40, 44), "hour": (44, 47),
                  "minute": (48, 50), "second": (51, 53), "idn": (53, 59),
                  "iud": (59, 62), "alt": (62, 72), "gt1": (72, 78),
                  "gt2": (78, 84), "icloud": (84, 87), "iad": (87, 90)}
REST_NAMES = ("sunasc", "sundec", "grncha", "avrl", "tkm", "plat", "plon", "szad",
              "shift")

# output names -> LIMS names
FILE_NAMES = {"Lat": "alat", "Lon": "alon", "Alt": "zt_std", "Pres": "pt_std",
              "Temp": "tt_std", "Time": "iday, time"}

_YEAR = re.compile(r"^####\s+Year\s*=\s*(\d+)", re.MULTILINE)
_VERSION = re.compile(r"^####\s+Version\s*=\s*(\S+)", re.MULTILINE)
_TOTAL = re.compile(r"^####\s+Total_Scans\s*=\s*(\d+)", re.MULTILINE)
_STAMP = re.compile(r"LIMS_2_(\d{4})(\d{2})(\d{2})")


def load(settings, inst_info, var_names):
    """Read all days; returns (data, file_list). See limb.py for the arguments."""
    note_sources(inst_info, dict(FILE_NAMES))
    note(inst_info, "Time", "file iday (day of the year) + time (GMT)")
    note(inst_info, "Lat", "30 km tangent point, used for the whole profile")
    note(inst_info, "Lon", "30 km tangent point, used for the whole profile")
    note(inst_info, "Alt", "zt_std, height (km); geopotential height is the "
                           "additional variable geo_heights")
    first = math.floor(min(settings["time_range"]))
    last = math.floor(max(settings["time_range"]))

    def find_file(day):
        stamp = day_label(day).replace("-", "")  # yyyymmdd
        found = find_in(inst_info, f"LIMS_2_{stamp}_*")
        path = choose_file(found, inst_info, day_label(day))
        if path is None and first <= day <= last:  # (the days either side help)
            record(inst_info)["files_not_found"].append(day_label(day))
        return path

    def read_file(path, file_count, day):
        scans = read_lims_file(path)
        note_version(inst_info, path, scans["version"])
        if first <= day <= last:  # (as files_not_found: requested days only)
            record_if_empty(inst_info, path, scans["tt_std"])
        n_prof, n_lev = scans["n_scans"], scans["n_levels"]
        store = {}
        for name in var_names:
            if name == "Time":
                value = scans["time"]
            elif name == "SourceProf":
                value = np.arange(1.0, n_prof + 1)  # 1-based scan number
            elif name == "SourceFile":
                value = np.full(n_prof, float(file_count))
            elif name in FILE_NAMES and FILE_NAMES[name] in scans:
                value = scans[FILE_NAMES[name]]
            elif name in scans:
                value = scans[name]
            else:
                raise KeyError(f"Variable {name} not found in {path}")
            # one value per scan: repeated over levels (extras: by conform_vars)
            if np.ndim(value) == 1 and name not in settings["additional_vars"]:
                value = np.tile(value[:, None], (1, n_lev))
            store[name] = value
        return conform_vars(store, settings)

    # from the day before the start to the day after the end (files run into
    # the next day, and some start before their own); a missing file is
    # recorded by find_file, for requested days only
    shifted = dict(settings, time_range=(min(settings["time_range"]) - 1,
                                         max(settings["time_range"]) + 1))
    return loop_days(shifted, var_names, find_file, read_file, "LIMS")


def read_lims_file(path):
    """
    Every scan of one file: dict of ``n_scans``, ``n_levels``, level values
    [scans x levels] and header values [scans] (float64, 1e24 as NaN),
    ``time`` (datenums), ``version``. UserWarning if fewer scans than the
    header's Total_Scans (a truncated file).
    """
    with open(path, encoding="ascii", errors="replace") as handle:
        text = handle.read()
    year = int(_YEAR.search(text).group(1))
    found = _VERSION.search(text)
    version = f"Version {found.group(1)}" if found else ""
    lines = text.splitlines()
    starts = [k for k, line in enumerate(lines) if line.startswith("*###  SCAN")]
    n_scans = len(starts)
    total = _TOTAL.search(text)
    if total and n_scans < int(total.group(1)):
        warnings.warn(f"{path}: {n_scans} scans, but its header states Total_Scans "
                      f"= {total.group(1)} (a truncated file?): read as it is.",
                      UserWarning, stacklevel=2)
    header = {name: np.full(n_scans, np.nan) for name in
              list(HEADER_COLUMNS) + list(REST_NAMES)}
    level_text = []
    n_levels = None
    for j, k in enumerate(starts):
        line = lines[k + 2]  # (after the marker line below "SCAN n")
        for name, (a, b) in HEADER_COLUMNS.items():
            header[name][j] = float(line[a:b])
        rest = line[HEADER_COLUMNS["iad"][1]:].split()
        for name, value in zip(REST_NAMES, rest):
            header[name][j] = float(value)
        n = int(header["nl_std"][j])
        if n_levels is None:
            n_levels = n
        elif n != n_levels:
            raise ValueError(f"{path}: scan {j + 1} has {n} levels, not {n_levels}")
        first = k + 3 + N_CHANNELS
        level_text.extend(lines[first:first + n])
    n_levels = n_levels or 0
    values = np.array(" ".join(level_text).split(), dtype=float)
    if values.size != n_scans * n_levels * len(LEVEL_NAMES):
        raise ValueError(f"{path}: {values.size} level values, expected "
                         f"{n_scans} x {n_levels} x {len(LEVEL_NAMES)}")
    values = values.reshape(n_scans, n_levels, len(LEVEL_NAMES))
    values[values >= FILL] = np.nan
    out = {name: values[:, :, i] for i, name in enumerate(LEVEL_NAMES)}
    out.update(header)
    out["n_scans"], out["n_levels"], out["version"] = n_scans, n_levels, version
    # day of the year of the file's year. A file runs into the next day and
    # some start on the day before their own, so across New Year iday is
    # taken relative to the file's own day (from its name, else its first
    # scan): far below it is the next year, far above it the previous one
    day = np.asarray(header["iday"])
    stamp = _STAMP.search(os.path.basename(str(path)))
    if stamp:
        file_day = datenum(year, int(stamp.group(2)), int(stamp.group(3))) - datenum(
            year, 1, 1) + 1
    else:
        file_day = day[0] if n_scans else 0
    year_length = datenum(year + 1, 1, 1) - datenum(year, 1, 1)
    last_year_length = datenum(year, 1, 1) - datenum(year - 1, 1, 1)
    day = np.where(day < file_day - 300, day + year_length,
                   np.where(day > file_day + 300, day - last_year_length, day))
    out["time"] = (datenum(year, 1, 1) + day - 1 + header["hour"] / 24
                   + header["minute"] / 1440 + header["second"] / 86400)
    return out
