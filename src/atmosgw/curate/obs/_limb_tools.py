"""Internal helpers for ``load_limb_sounders`` (port of the group's
``get_limbsounders`` modules).

Data dicts use MATLAB variable names (``Lat``, ``Temp`` ...) and datenum
times; see ``limb.py``. Helpers shared with the nadir loader are in
``obs/_common.py``.
"""

import math
import os
import re
import warnings

import numpy as np
import pandas as pd

from atmosgw.curate.obs._common import day_label, note, record
from atmosgw.curate.profiles import concat_profiles


def conform_vars(store, settings):
    """Put settings["additional_vars"] onto the [profile x level] grid of store["Lat"]
    (port of module_conform_vars.m).

    [level x profile] arrays are transposed; per-profile or per-level vectors
    are repeated; per-profile tables kept; anything else is a ValueError unless
    settings["ignore_non_modal"] (passed through). Square grids: a matching
    field is accepted with a warning, a vector is an error (ambiguous).
    """
    n_prof, n_lev = np.shape(store["Lat"])[:2]
    for name in settings["additional_vars"]:
        if name not in store:
            raise KeyError(
                f"AdditionalVar '{name}' was not found in the "
                f"{settings['instrument']} data"
            )
        field = store[name]
        if isinstance(field, pd.DataFrame):
            if len(field) == n_prof:
                continue
        elif isinstance(field, np.ndarray) and field.dtype.kind in "biuf":
            field = np.atleast_2d(field)
            size = field.shape[:2]
            is_vector = field.ndim == 2 and min(size) == 1
            if size == (n_prof, n_lev):
                if n_prof == n_lev and n_prof > 1:
                    warnings.warn(
                        f"AdditionalVar '{name}': file has as many profiles as levels "
                        f"({n_prof}), so its orientation cannot be checked; assumed "
                        "[profiles x levels]",
                        stacklevel=2,
                    )
                continue
            if size == (n_lev, n_prof) and n_prof != n_lev:
                store[name] = np.swapaxes(field, 0, 1)
                continue
            if is_vector and field.size == n_prof and n_prof != n_lev:
                store[name] = np.tile(field.reshape(-1, 1, order="F"), (1, n_lev))
                continue
            if is_vector and field.size == n_lev and n_prof != n_lev:
                store[name] = np.tile(field.reshape(1, -1, order="F"), (n_prof, 1))
                continue
        if settings["ignore_non_modal"]:
            continue
        raise ValueError(
            f"AdditionalVar '{name}' from {settings['instrument']} has size "
            f"{list(np.shape(field))} ({type(field).__name__}), which is not "
            f"per-point [{n_prof} x {n_lev}], per-profile ({n_prof}) or per-level "
            f"({n_lev}). Set ignore_non_modal=True to pass it through without "
            "processing."
        )
    return store


def loop_days(settings, var_names, find_file, read_file, label, inst_info=None):
    """Day loop for one-file-per-day readers; returns (data, file_list).

    find_file(day) -> path or None (added to ``files_not_found`` if inst_info);
    read_file(path, file_count, day) -> conformed variables, or None if the file
    has no profiles (added to ``files_without_data`` if inst_info); file_count is
    the 1-based ``SourceFile``. Days are stacked with ``concat_profiles``.
    """
    first, last = (math.floor(t) for t in settings["time_range"])
    days, file_list = [], []
    for k, day in enumerate(range(first, last + 1), start=1):
        if settings["verbose"]:
            print(f"----> Loading {label} data: day {k} of {last - first + 1}")
        path = find_file(day)
        if path is None or not os.path.isfile(path):
            if inst_info is not None:
                record(inst_info)["files_not_found"].append(day_label(day))
            continue
        file_list.append(os.path.basename(path))
        day_data = read_file(path, len(file_list), day)
        if day_data is None:  # (no profiles in the file)
            if inst_info is not None:
                record(inst_info).setdefault("files_without_data", []).append(
                    os.path.basename(path))
            continue
        for main in ("Temp", "Temp_Residual"):
            if main in day_data and np.size(day_data[main]) and not np.any(
                    np.isfinite(np.asarray(day_data[main], dtype=float))):
                if inst_info is not None:
                    record(inst_info).setdefault("files_without_data", []).append(
                        os.path.basename(path))
                break
        days.append(day_data)
    return concat_profiles(days, var_names, consume=True), file_list


def record_if_empty(inst_info, path, main):
    """Add path to ``files_without_data`` if main has values but none finite."""
    if main is not None and np.size(main) and not np.any(
            np.isfinite(np.asarray(main, dtype=float))):
        record(inst_info).setdefault("files_without_data", []).append(
            os.path.basename(path))


_MLS_VERSION = re.compile(r"_v(\d+)-(\d+)-c(\d+)_", re.IGNORECASE)


def newest_mls_version(files):
    """File with the newest MLS version (``_v06-04-c01_``: version, then cycle);
    unversioned names oldest, ties first."""
    def version(path):
        found = _MLS_VERSION.search(os.path.basename(path))
        return tuple(int(g) for g in found.groups()) if found else (-1, -1, -1)

    return max(files, key=version)  # (max returns the first of equal keys)


# data versions in file names (Q19), for newest_version
VERSION_IN_NAME = {
    "ACE": re.compile(r"_v(\d+)p(\d+)_GLC"),  # _v5p3_GLC.nc
    "HIRDLS": re.compile(r"_v(\d+)-(\d+)-(\d+)-c(\d+)_"),  # _v07-00-20-c01_
    "SABER": re.compile(r"_v(\d+)\.(\d+)\.nc$"),  # _v2.0.nc
    "MIPAS": re.compile(r"_v(\d+)\.(\d+)\.nc$"),  # _v1.40.nc
    "SOFIE": re.compile(r"_(\d+)\.(\d+)\.nc$"),  # _01.3.nc
}


def newest_version(pattern):
    """``choose_file`` ``prefer``: the newest version in the name (regex groups
    compared as integers); unversioned oldest, ties first in search order (MATLAB takes
    the first: Q19)."""
    def version(path):
        found = pattern.search(os.path.basename(path))
        return tuple(int(g) for g in found.groups()) if found else (-1,)

    return lambda files: max(files, key=version)  # (first of equal keys)


# note for pressure computed from height
ESTIMATED_PRES = ("estimated from height with atmosphere.height_to_pressure "
                  "(U.S. Standard Atmosphere 1976 [C-R1])")


def note_estimated_pres(inst_info):
    """Record that a file's pressure was estimated from height (points: the reader's
    ``PresEstimated``)."""
    note(inst_info, "Pres", ESTIMATED_PRES + ", for files without Pres")
