"""Reader for the ALOMAR lidar (yearly HDF5 files; port of ``module_load_ALOMAR.m``).

Each day uses its own ``z_lidar`` heights (Q7). Profiles are the lidar's time
steps at the site (69.38 N, 16.08 E); pressure is estimated with
``height_to_pressure``. As in MATLAB, ``additional_vars`` bypass
``conform_vars``: one value per time step is repeated over heights, anything
else is used as it is.
"""

import os

import h5py
import numpy as np

from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.matlab_time import datenum, datenum_to_datetime
from atmosgw.curate.obs._common import note, note_sources, note_version, record
from atmosgw.curate.obs._limb_tools import ESTIMATED_PRES
from atmosgw.curate.profiles import concat_profiles

SITE_LAT, SITE_LON = 69.38, 16.08
RESOLUTION = "T1"  # the higher-resolution product
DATA_VERSION = "V2026-07-27"  # supersedes V2025-07-09


def load(settings, inst_info, var_names):
    """Read the years touched; returns (data, file_list). See limb.py."""
    h5_vars = list(dict.fromkeys([f"{RESOLUTION}_lidar", f"{RESOLUTION}_lidar_unc",
                                  "time_lidar", "z_lidar",
                                  *settings["additional_vars"]]))
    first, last = (int(str(datenum_to_datetime(t))[:4])
                   for t in (min(settings["time_range"]), max(settings["time_range"])))

    note_sources(inst_info, {"Temp": f"{RESOLUTION}_lidar", "Time": "time_lidar",
                             "Alt": "z_lidar"})
    note(inst_info, "Lat", "site latitude (fixed)")
    note(inst_info, "Lon", "site longitude (fixed)")
    note(inst_info, "Pres", ESTIMATED_PRES)

    days, file_list = [], []
    # (and the year before: a session that started in December can run into
    # the range, as load_time_height does; Q16)
    # (only for a start within 9 days of New Year: sessions last up to 8.05 days)
    start_day = min(settings["time_range"]) - datenum(first, 1, 1)
    for year in range(first - 1 if start_day < 9 else first, last + 1):
        file_name = os.path.join(inst_info["path"],
                                 f"{year}_{DATA_VERSION}_file4juli.h5")
        if not os.path.isfile(file_name):
            if year >= first:
                record(inst_info)["files_not_found"].append(str(year))
            continue
        file_list.append(os.path.basename(file_name))
        note_version(inst_info, file_name, f"{DATA_VERSION} (file name)")
        profiles_in_file = 0
        with h5py.File(file_name, "r") as f:
            for group in sorted(f.keys()):
                a = {name: np.asarray(f[group][name][()], dtype=np.float64)
                     for name in h5_vars}
                if settings["verbose"]:
                    print(f"----> Loading ALOMAR data: {group}")
                # POSIX seconds -> datenum (as datenum(datetime(...,'posixtime')))
                a["time_lidar"] = a["time_lidar"] / 86400 + 719529
                n_time = a["time_lidar"].size
                a["PN"] = profiles_in_file + np.arange(1.0, n_time + 1)
                a["FN"] = np.full(n_time, float(len(file_list)))
                profiles_in_file += n_time
                # each profile's heights, from its own day (Q7, fixed)
                a["ZP"] = np.tile(a["z_lidar"][None, :], (n_time, 1))
                days.append({k: (v[:, None] if v.ndim == 1 else v)
                             for k, v in a.items() if k != "z_lidar"})

    if not days:  # no file for the years asked for: no profiles
        return {name: np.empty((0, 0)) for name in var_names}, file_list

    store = concat_profiles(days, list(days[0]), consume=True)
    time = store["time_lidar"][:, 0]
    keep = np.flatnonzero((time >= settings["time_range"][0])
                          & (time <= settings["time_range"][1]))
    store = {k: v[keep] for k, v in store.items()}
    # the year-before file is listed only if it gave rows
    if file_list and int(os.path.basename(file_list[0])[:4]) < first and not np.any(
            store["FN"] == 1):
        file_list = file_list[1:]
        store["FN"] = store["FN"] - 1

    temp = store[f"{RESOLUTION}_lidar"]
    n_time, n_z = temp.shape
    data = {
        "Temp": temp,
        "Lat": np.full(temp.shape, SITE_LAT),
        "Lon": np.full(temp.shape, SITE_LON),
        "Time": np.tile(store["time_lidar"], (1, n_z)),
        "Alt": store["ZP"],
    }
    data["Pres"] = height_to_pressure(data["Alt"])
    data["SourceFile"] = np.tile(store["FN"], (1, n_z))
    data["SourceProf"] = np.tile(store["PN"], (1, n_z))
    for name in settings["additional_vars"]:
        value = store[name]
        if value.shape[1] == 1 and value.shape[0] == n_time:
            value = np.tile(value, (1, n_z))  # one value per time step
        data[name] = value
    return data, file_list
