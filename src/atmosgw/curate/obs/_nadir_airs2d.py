"""
Nadir-sounder reader for AIRS 2-D brightness temperatures (L. Hoffmann's
granule or daily perturbation files; which files: docs/instruments.md).

Channel groups (``channels`` option; default all, in this order): ``4mu``
(4.3 micron, 2343.94 cm-1), ``8mu`` (8.1 micron, nominal 1234.6 cm-1, no
perturbation), ``15mu_low`` and ``15mu_high`` (15 micron, low and high
altitudes, 668.53 and 667.91 cm-1), from file variables ``bt_<group>`` (K),
with ``bt_<group>_pt`` (K) and ``bt_<group>_var`` (K^2). Wavenumbers are the
means of the averaged channels from the producer's kernel files
(``kernel_clim.zip``, Hoffmann 2021,
https://doi.org/10.26165/JUELICH-DATA/LQAAJA); 8mu is
nominal (10^4 / wavelength; no kernel published).
Perturbation and variance are returned as
``brightness_temperature_perturbation`` / ``_variance``, ``origin``
"derived" (NaN for 8mu). Granules are chosen as for 3-D AIRS.
"""

import os

import numpy as np

from atmosgw.curate.obs._common import (
    FILL_VALUES,
    day_label,
    locate,
    nadir_fill_to_nan,
    note,
    note_fill_counts,
    note_sources,
    record,
    year_and_day,
)
from atmosgw.curate.obs._nadir_airs import (
    FIRST_START,
    GRANULE_DAYS,
    J2000,
    candidate_granules,
)
from atmosgw.curate.readers import read_netcdf_present

# name: (file variable, wavenumber cm-1, description); mean of the averaged
# channels from kernel_clim.zip (doi:10.26165/JUELICH-DATA/LQAAJA), 8mu nominal
CHANNELS = {
    "4mu": ("bt_4mu", 2343.94, "4.3 micron"),
    "8mu": ("bt_8mu", 1e4 / 8.1, "8.1 micron"),
    "15mu_low": ("bt_15mu_low", 668.533, "15 micron, low altitudes"),
    "15mu_high": ("bt_15mu_high", 667.909, "15 micron, high altitudes"),
}

DERIVED = {
    "BTPert": {"output": "brightness_temperature_perturbation", "suffix": "_pt",
               "units": "K",
               "long_name": "brightness temperature perturbation",
               "comment": "from the files: computed by their producer (L. "
                          "Hoffmann's processing); in the daily files of "
                          "2016-01-01 and 2019-01-01, the brightness "
                          "temperature minus a 4th-order polynomial fitted "
                          "across track to each row, to 1e-4 K"},
    "BTVar": {"output": "brightness_temperature_variance", "suffix": "_var",
              "units": "K2",
              "long_name": "brightness temperature variance",
              "comment": "from the files: computed by their producer (L. "
                         "Hoffmann's processing); method not checked"},
}


ROWS_PER_GRANULE = 135


def find_daily_file(inst_info, day):
    """Path of the day's ``pert_airs_l1_YYYY_DDD.nc`` below the folder, or
    None (cached per day)."""
    cache = inst_info.setdefault("_daily_files", {})
    if day not in cache:
        year, doy = year_and_day(day)
        name = f"pert_airs_l1_{year:04d}_{doy:03d}.nc"
        root = inst_info["path"]
        cache[day] = locate(inst_info, os.path.join(root, f"{year:04d}", name), name,
                            day_label(day), root)
    return cache[day]


def find_file(root, day, granule, inst_info=None):
    """Path of a granule file (YYYY/DDD/ or DDD/ below root, else, with
    inst_info, anywhere below root), or None."""
    year, doy = year_and_day(day)
    name = f"airs_{year:04d}_{doy:03d}_{granule:03d}.nc"
    for folder in (os.path.join(root, f"{year:04d}", f"{doy:03d}"),
                   os.path.join(root, f"{doy:03d}")):
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    if inst_info is not None:
        return locate(inst_info, os.path.join(root, name), name, day_label(day), root)
    return None


def load(settings, inst_info, var_names):
    """Read the granules; returns (data, file_list) with the reader's MATLAB
    names [cross x along x channel]."""
    channels = list(settings.get("channels") or CHANNELS)
    unknown = [c for c in channels if c not in CHANNELS]
    if unknown:
        raise ValueError(f"Unknown AIRS 2-D channel(s) {unknown}; choose from "
                         f"{', '.join(CHANNELS)}.")
    note_sources(inst_info, {"Lat": "lat", "Lon": "lon", "Time": "time",
                             "Temp": ", ".join(CHANNELS[c][0] for c in channels)})
    note(inst_info, "Time", "time: seconds since 2000-01-01T00:00Z")
    explicit = settings.get("granules") is not None
    t0, t1 = (-np.inf, np.inf) if explicit else settings["time_range"]
    rec = record(inst_info)

    granules, file_list, fill_counts = [], [], {}
    for day, g in candidate_granules(settings):
        path = find_file(inst_info["path"], day, g, inst_info)
        rows = None
        if path is None:  # (else the granule's rows of the day's file)
            path = find_daily_file(inst_info, day)
            rows = slice((g - 1) * ROWS_PER_GRANULE, g * ROWS_PER_GRANULE)
        mid = day + FIRST_START + (g - 0.5) * GRANULE_DAYS
        r0, r1 = (-np.inf, np.inf) if explicit else settings.get(
            "request_range", settings["time_range"])
        requested = r0 <= mid <= r1  # (missing granules recorded as the 3-D reader)
        if path is None:
            if requested:
                rec["files_not_found"].append(f"{day_label(day)} granule {g}")
            continue
        names = ["time", "lat", "lon"]
        for c in channels:
            base = CHANNELS[c][0]
            names += [base] + [base + d["suffix"] for d in DERIVED.values()]
        values = read_netcdf_present(path, names, rows)
        if rows is not None and not _granule_rows_match(values["time"], day, g):
            if requested:
                rec["files_not_found"].append(
                    f"{day_label(day)} granule {g} (not where expected in "
                    f"{os.path.basename(path)})")
            continue
        rec["files_opened"] = rec.get("files_opened", 0) + 1
        # fill values and bad times, as the 3-D readers (_common.nadir_fill_to_nan)
        span = ((day - J2000) * 86400, (day + 1 - J2000) * 86400)
        counts = nadir_fill_to_nan(values["lat"], values["lon"], values["time"],
                                   np.zeros(values["lat"].shape + (1,)), span)
        for name in names[3:]:
            if name in values:
                fill = np.isin(values[name], FILL_VALUES)
                counts["temp"] += int(fill.sum())
                values[name][fill] = np.nan
        for key, n in counts.items():
            fill_counts[key] = fill_counts.get(key, 0) + n
        time = J2000 + values["time"].T / 86400  # [cross x along]
        mean = np.nanmean(time) if np.any(np.isfinite(time)) else np.nan
        if not explicit and not (t0 <= mean <= t1):
            continue
        name = os.path.basename(path)
        if rows is None or name not in file_list:  # (a daily file listed once)
            file_list.append(name)
        n_along = values["lat"].shape[0]

        def stack(suffix, values=values):
            planes = []
            for c in channels:
                v = values.get(CHANNELS[c][0] + suffix)
                planes.append(np.full(values["lat"].T.shape, np.nan) if v is None
                              else v.T)
            return np.stack(planes, axis=-1)

        part = {"Lat": values["lat"].T, "Lon": values["lon"].T, "Time": time,
                "Temp": stack(""), "Granule": np.full(n_along, float(g)),
                "Day": np.full(n_along, float(day)),
                "SourceFile": np.full(n_along, float(file_list.index(name) + 1)),
                "SourceRow": np.arange(1, n_along + 1, dtype=float)}
        for key, d in DERIVED.items():
            part[key] = stack(d["suffix"])
        granules.append((mean, part))

    note_fill_counts(inst_info, fill_counts)
    granules.sort(key=lambda item: item[0])
    names = ["Lat", "Lon", "Time", "Temp", "Granule", "Day", "SourceFile",
             "SourceRow"] + list(DERIVED)
    if granules:
        data = {name: np.concatenate([p[name] for _, p in granules],
                                     axis=1 if granules[0][1][name].ndim >= 2 else 0)
                for name in names}
    else:
        data = {name: np.empty((90, 0, len(channels))) if name in ("Temp", *DERIVED)
                else (np.empty((90, 0)) if name in ("Lat", "Lon", "Time")
                      else np.empty(0)) for name in names}
    data["Channel"] = np.array([CHANNELS[c][1] for c in channels])
    data["ChannelName"] = np.array(channels)
    data["DerivedVars"] = DERIVED
    if "8mu" in channels:
        note(inst_info, "BTPert", "no perturbation or variance in the files for 8mu "
                                  "(NaN)")
    return data, file_list


def _granule_rows_match(seconds, day, granule):
    """True if daily-file rows are the granule's: mean time within 3 minutes
    of its nominal middle (daily files: 240 granules x 135 rows)."""
    with np.errstate(invalid="ignore"):
        valid = np.where(seconds > 0, seconds, np.nan)
    if seconds.shape[0] != ROWS_PER_GRANULE or not np.any(np.isfinite(valid)):
        return False
    mean = J2000 + np.nanmean(valid) / 86400
    nominal = day + FIRST_START + (granule - 0.5) * GRANULE_DAYS
    return abs(mean - nominal) < 3 / 1440
