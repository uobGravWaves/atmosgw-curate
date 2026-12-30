"""
Limb-sounder reader for model output in an instrument's layout (e.g. SWANS):
the first netCDF file below ``sample_path`` ending ``<yyyy>d<ddd>.nc``, with
[levels x profiles] ``Alt``, ``Lat``, ``Lon``, ``Time`` (datenum), ``Temp``,
``Prs``, ``ObsProf``; -9999 as NaN. ``Prs`` is hPa or, as in the SWANS files
(which do not say so), log10 of hPa: see ``pressure_hpa``. (The old MATLAB sampler's
``sampled_<datenum>.mat`` files are no longer read; ``sample_model`` output is
saved with ``to_netcdf`` and read with ``load_netcdf``.)
"""

import os

import numpy as np

from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.obs._common import (
    choose_file,
    day_label,
    find_in,
    note,
    note_sources,
    year_and_day,
)
from atmosgw.curate.obs._limb_tools import conform_vars, loop_days
from atmosgw.curate.readers import read_netcdf

# netCDF sampler output (SWANS): output names -> file names
NC_NAMES = {"Temp": "Temp", "Pres": "Prs", "Lat": "Lat", "Lon": "Lon", "Alt": "Alt",
            "Time": "Time", "SourceProf": "ObsProf"}


def pressure_hpa(prs, alt_km):
    """
    (pressure in hPa, True if prs was log10 of it).

    SWANS files hold log10(pressure in hPa) with no units. The two cannot be
    told apart by range alone (log10 is 1 at 10 hPa), so each is compared with
    the US Standard Atmosphere pressure at the file's own heights: prs is taken
    as log10 if that is the nearer. At any one point the two readings differ by
    a factor of at least 6, far more than real pressures differ from the
    standard ones.
    """
    prs = np.where(prs == -9999, np.nan, prs)
    alt_km = np.where(alt_km == -9999, np.nan, alt_km)
    standard = np.log10(height_to_pressure(alt_km))
    known = np.isfinite(prs) & np.isfinite(standard)
    if not known.any():
        return prs, False

    # distance from the standard atmosphere, in powers of ten, for each reading
    # (a pressure of 0 or below is impossible: infinitely far)
    log_of_prs = np.full(prs.shape, -np.inf)
    np.log10(prs, out=log_of_prs, where=prs > 0)
    error_if_hpa = np.median(np.abs(log_of_prs[known] - standard[known]))
    error_if_log10 = np.median(np.abs(prs[known] - standard[known]))
    if error_if_log10 < error_if_hpa:
        return 10.0 ** prs, True
    return prs, False


def load(settings, inst_info, var_names):
    """Read all days; returns (data, file_list). See limb.py for the arguments."""
    sample_path = settings["sample_path"]
    if sample_path is None or not os.path.isdir(sample_path):
        raise FileNotFoundError(f"{sample_path} does not exist")
    inst_info["path"] = str(sample_path)  # (searched for netCDF output)

    def find_file(day):
        year, doy = year_and_day(day)
        found = [f for f in find_in(inst_info, f"*{year:04d}d{doy:03d}.nc")
                 if f.endswith(f"{year:04d}d{doy:03d}.nc")]
        return choose_file(found, inst_info, day_label(day))

    def read_file(path, file_count, day):
        names = [NC_NAMES.get(n, n) for n in var_names if n != "SourceFile"]
        try:
            working = read_netcdf(path, names)
        except KeyError as error:
            raise KeyError(f"Variable {error} not found in {path}") from error
        inst_data = {n: working[NC_NAMES.get(n, n)] for n in var_names
                     if n != "SourceFile"}
        note_sources(inst_info, {n: NC_NAMES[n] for n in NC_NAMES
                                 if n != "SourceProf"})
        if "Pres" in inst_data and "Alt" in inst_data:
            inst_data["Pres"], was_log10 = pressure_hpa(inst_data["Pres"],
                                                        inst_data["Alt"])
            if was_log10:
                note(inst_info, "Pres", "10 ** Prs: the file holds log10 of hPa")
        store = {}
        for name in var_names:
            if name == "SourceFile":
                store["SourceFile"] = np.ones_like(store["SourceProf"]) * file_count
            elif name not in inst_data:
                raise KeyError(f"Variable {name} not found in {path}")
            else:
                store[name] = np.asarray(inst_data[name]).T
        return conform_vars(store, settings)

    return loop_days(settings, var_names, find_file, read_file, "Sampler", inst_info)
