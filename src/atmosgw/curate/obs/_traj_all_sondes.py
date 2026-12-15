"""Trajectory reader for all the radiosonde sets together ("ALLsondes"), each launch
once. PRELIMINARY: not reviewed.

Each set in ``SETS`` whose folder exists is read by its own reader. A launch within
20 minutes and 10 km of one already taken from another set is the same launch and is
left out (in eight days of 2015-2024 nearly all pairs were within 1 minute and 1 km).
``SETS`` is in order of preference: the national sets, so that a station's record
does not change source when the global set begins; then the global set; then
Ny-Alesund, whose own record is interpolated to 50-100 m; last the campaign sets
(TEAMx, STRAT-NAV). Repeats are only looked for between sets, so sondes launched
together within one campaign all stay. ``source_set`` says where
each flight is from. Precision, sampling and smoothing differ between sets, and the
stations change over time.

With ``file_path``, the sets are its sub-folders of those names. ``stations`` are
matched in each set by its own numbers and names: the DWD's numbers are not the WMO
ones of the US, UK and global sets, so a region is the safer choice.
"""

import os

import numpy as np

from atmosgw.curate.obs import (
    _traj_dwd_sondes,
    _traj_global_sondes,
    _traj_nya_sondes,
    _traj_stratnav_sondes,
    _traj_teamx_sondes,
    _traj_ukmo_sondes,
    _traj_us_sondes,
)
from atmosgw.curate.obs._common import note, record
from atmosgw.curate.obs._traj_dwd_sondes import _station_filter
from atmosgw.curate.paths import dataset_dir

SETS = {"USsondes": _traj_us_sondes, "UKMOsondes": _traj_ukmo_sondes,
        "DWDsondes": _traj_dwd_sondes, "BASsondes": _traj_ukmo_sondes,
        "GLOBALsondes": _traj_global_sondes, "NYAsondes": _traj_nya_sondes,
        "TEAMXsondes": _traj_teamx_sondes, "STRATNAVsondes": _traj_stratnav_sondes}
# sets of one station, whose readers take no stations: the names they answer to
ONE_STATION = {"NYAsondes": {"01004", "ny-alesund"}, "TEAMXsondes": {"sterzing"},
               "STRATNAVsondes": {"llanbedr"}}
SAME_MINUTES, SAME_KM = 20, 10


def load(settings, inst_info):
    """Flights of every set launched in settings["time_range"], without repeats.
    Returns (flights, file_list); flight dicts: see trajectory.py.
    """
    if settings["additional_vars"]:
        raise KeyError("ALLsondes takes no additional_vars: the sets' files differ.")
    start, end = settings["time_range"]
    # (a margin, so that copies either side of the start or end are recognised)
    margin = SAME_MINUTES / 1440
    flights, file_list, repeats, missing_stations = [], [], {}, None
    wanted = _station_filter(settings.get("stations"))
    for name, reader in SETS.items():
        if (name in ONE_STATION and wanted is not None
                and not wanted & ONE_STATION[name]):
            continue  # (its reader takes no stations)
        if settings["file_path"] is not None:
            path = os.path.join(str(settings["file_path"]), name)
        else:
            path = str(dataset_dir(name, "raw", must_exist=False))
        rec = record(inst_info)
        if not os.path.isdir(path):
            rec["files_not_found"].append(f"{name} (no folder)")
            continue
        info = {"path": path, "inst": name}
        found, files = reader.load(
            dict(settings, time_range=(start - margin, end + margin)), info)
        own = record(info)
        absent = {t for t in own["files_not_found"] if t.startswith("station ")}
        if wanted is not None:
            absent = absent if name not in ONE_STATION else {
                f"station {w}" for w in wanted - ONE_STATION[name]}
            missing_stations = (absent if missing_stations is None
                                else missing_stations & absent)
        for key in ("multiple_matches", "files_without_data"):
            rec.setdefault(key, []).extend(f"{name}: {t}" for t in own.get(key, []))
        rec.setdefault("versions", {}).update(own.get("versions", {}))
        for key, text in own["source_variables"].items():
            before = rec["source_variables"].get(key)
            text = f"{name}: {text}"
            rec["source_variables"][key] = f"{before}; {text}" if before else text
        new = _not_in(found, flights)
        repeats[name] = len(found) - len(new)
        for key, text in own["notes"].items() if new else ():
            before = rec["notes"].get(key)
            text = f"{name}: {text}"
            rec["notes"][key] = f"{before}; {text}" if before else text
        for flight in new:
            flight["source_file"] += len(file_list)
            flight["source_set"] = name
            flight["flight_id"] = f"{name}-{flight['flight_id']}"
        flights.extend(new)
        file_list.extend(files)
    record(inst_info)["files_not_found"].extend(sorted(missing_stations or ()))
    for key in ("Lat", "Lon", "Time", "Alt", "Pres", "Temp", "U", "V"):
        note(inst_info, key, "as from each flight's own set (source_set)")
    left_out = ", ".join(f"{n} {name}" for name, n in repeats.items() if n)
    if left_out:
        note(inst_info, "source_set", f"left out as in another set: {left_out}")
    flights = [f for f in flights if start <= f["start_time"] <= end]
    return sorted(flights, key=lambda f: (f["start_time"], f["flight_id"])), file_list


def _not_in(found, taken):
    """The flights of found that are not launches already in taken."""
    if not found or not taken:
        return list(found)
    time, lat, lon = (np.array(x) for x in zip(*map(_launch, taken), strict=True))
    order = np.argsort(time, kind="stable")
    time, lat, lon = time[order], lat[order], lon[order]
    out = []
    for flight in found:
        t, la, lo = _launch(flight)
        near = slice(*np.searchsorted(time, [t - SAME_MINUTES / 1440,
                                             t + SAME_MINUTES / 1440]))
        east = ((lon[near] - lo + 180) % 360 - 180) * np.cos(np.deg2rad(la))
        if not np.any(np.hypot(lat[near] - la, east) * 111.2 < SAME_KM):
            out.append(flight)
    return out


def _launch(flight):
    """(time, latitude, longitude) of a flight's launch: its first position."""
    good = np.flatnonzero(np.isfinite(flight["Lat"]) & np.isfinite(flight["Lon"]))
    if good.size == 0:
        return flight["start_time"], np.nan, np.nan
    return flight["start_time"], flight["Lat"][good[0]], flight["Lon"][good[0]]
