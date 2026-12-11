"""Make daily merged GNSS radio-occultation files, merged_ro_YYYY_DDD.nc.

Profiles from the AWS open-data bucket (s3://gnss-ro-data, contributed/v1.1:
UCAR, ROM SAF, JPL and any other centre with retrievals), read over HTTPS
straight into memory, interpolated onto 0-40 km in 0.2 km steps, one copy per
occultation (the finest native resolution) and written as CF netCDF that
atmosgw-curate and MATLAB get_limbsounders both read.

Usage (eepc-0184, runs at nice 19):
  python make_gnss_ro.py aws OUTDIR 2025-08-22 2026-12-01 [refresh | force]
      download and convert; existing files are skipped; with "refresh" an
      existing day is redone if the bucket now lists more files, or any listed
      file was missing or unreadable, or any profile had no refractivity file
      (counts in the attributes n_atm_missing, n_atm_unreadable,
      n_ref_missing, n_ref_unreadable); with "force" every day is redone
  python make_gnss_ro.py mat OUTDIR 2007-01-01 2007-12-31 MATDIR
      convert existing merged_ro_YYYY_DDD.mat files (MATDIR/YYYY/) without
      downloading, with the same de-duplication; days whose file has 10 %
      fewer occultations than the bucket lists, or on the old 0.1 km grid,
      are downloaded instead

Choices (see the file attributes for the record kept in each file):
- Time: the file's refTime (GPS seconds since 1980-01-06, used as UTC, i.e.
  not corrected for the 13-18 s GPS-UTC offset). JPL's global date attributes
  are rounded down to the hour and are not used. In "mat" mode the old files'
  JPL times (on the hour) are replaced by the time in the occultation id.
- Same occultation: same receiver and transmitter, times within 10 min.
  Kept: a copy with temperatures, then one placed at all (per-level or
  reference position), then one with per-level positions (a
  refractivity file; vital for wave geometry), then the smallest median native
  level spacing (PTRes), then the most temperature levels, then the newest
  processing version of a centre (where its versions are dot-separated numbers
  of one form, e.g. 2016.2430 < 2021.0390, v2.5 < v2.6), then the first centre
  in CENTRES.
- Longitude and azimuth (Azim, the ray direction transmitter to receiver,
  degrees east of north) are interpolated as unit vectors, so not across
  the dateline or 0/360.
- Bend_ang is on impact height (impact parameter - radius of curvature), not
  altitude: the grid's heights mean impact height for this variable only
  (about 2 km above altitude near the ground, under 0.1 km above 25 km).
  "mat" mode leaves it NaN: the old files put it upside down on altitude.
- Pressure in hPa. File fill values (9.97e36, -9.99e20) are NaN; no
  extrapolation and no bridging of missing native levels.
- Profiles without a readable refractivity file take the reference
  latitude/longitude at every level with a temperature (position_from_ref = 1).
"""

import concurrent.futures
import datetime
import http.client
import os
import sys
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET

import netCDF4
import numpy as np

from atmosgw.curate.matlab_time import datenum

# %% settings
BUCKET = "https://gnss-ro-data.s3.amazonaws.com/"
PREFIX = "contributed/v1.1/"
CENTRES = ["ucar", "romsaf", "jpl", "eumetsat"]  # (tie-break order)
OUT_Z = np.round(np.arange(0, 201) * 0.2, 1)  # km, 0-40 km
SAME_OCC_DAYS = 10 / 1440  # same receiver and transmitter within 10 min
N_THREADS = 64  # (downloads at once; 32 gave about 55 files/s)
FILL_ABOVE = 1e20  # |value| above this is a fill value
MEMORY_CAP = 32 * 1024**3  # bytes (RLIMIT_AS)
T1970 = datenum(1970, 1, 1)
GPS_EPOCH = datenum(1980, 1, 6)
WRITER = "atmosgw-curate scripts/make_gnss_ro.py"
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
HDF5_LOCK = threading.Lock()
HOST = "gnss-ro-data.s3.amazonaws.com"
CONNECTION = threading.local()  # (each download thread's own connection)


def main_loop(Mode, OutDir, First, Last, Extra):
    """Run the days First..Last (datetime.date) in the given mode."""
    Refresh = ""  # (aws mode: "refresh" or "force", see run_day)
    for Word in ("refresh", "force"):
        if Mode == "aws" and Word in Extra:
            Refresh = Word
    MatDir = Extra[0] if Mode == "mat" else None
    Missions = list_missions()
    Day = First
    while Day <= Last:
        Year, Doy = Day.year, Day.timetuple().tm_yday
        OutFile = os.path.join(
            OutDir, f"{Year:04d}", f"merged_ro_{Year:04d}_{Doy:03d}.nc"
        )
        Start = time.time()
        try:  # (a failed day writes nothing, so a rerun picks it up)
            Status = run_day(Day, OutFile, Missions, Mode, Refresh, MatDir)
        except Exception as E:
            Status = f"FAILED, nothing written: {E}"
        Line = f"{Day} {Status} ({time.time() - Start:.0f} s)"
        with open(os.path.join(OutDir, f"make_gnss_ro_{First}_{Last}.log"), "a") as Log:
            Log.write(Line + "\n")
        try:
            print(Line, flush=True)
        except OSError:  # (detached run: no terminal)
            pass
        Day += datetime.timedelta(days=1)


def run_day(Day, OutFile, Missions, Mode, Refresh, MatDir):
    """Make one day's file; returns a one-line status. Refresh "refresh": redo
    an existing day if the bucket lists more files, or the file was made with
    any problem (unread files, profiles without per-level positions); "force":
    redo it whatever; "": skip it."""
    if os.path.exists(OutFile) and not Refresh:
        return "exists, skipped"
    Listed = list_day(Day, Missions)
    if os.path.exists(OutFile) and Refresh == "refresh":
        Why = incomplete(OutFile, len(Listed))
        if not Why:
            return f"exists, complete ({len(Listed)} listed), skipped"
    Why = ""
    Counts = {p: 0 for p in PROBLEMS}
    if Mode == "mat":
        Profiles, Why = from_mat(Day, MatDir, Listed)
        if Profiles is not None:
            Source = (
                "merged_ro .mat file made by the MATLAB make_gnss_merged (03AWS_v2)"
            )
    if Mode == "aws" or Profiles is None:
        Profiles, Counts = from_bucket(Listed)
        Source = "AWS bucket " + BUCKET + PREFIX
    NRead = Profiles["Temp"].shape[0]
    Problems = ", ".join(f"{n} {p}" for p, n in Counts.items() if n)
    if NRead == 0:
        return f"NOTHING WRITTEN: {len(Listed)} listed, none read {Problems} {Why}"
    Keep = one_per_occultation(Profiles)
    Profiles = {k: v[Keep] for k, v in Profiles.items()}
    Order = np.argsort(Profiles["time"], kind="stable")
    Profiles = {k: v[Order] for k, v in Profiles.items()}
    write_day(
        OutFile,
        Profiles,
        {
            "n_listed": len(Listed),
            "n_read": NRead,
            "n_duplicates_removed": NRead - int(Keep.size),
            "made_from": Source,
            **{f"n_{p}": n for p, n in Counts.items()},
        },
    )
    return (
        f"{int(Keep.size)} profiles written ({len(Listed)} listed, {NRead} read, "
        f"{NRead - int(Keep.size)} repeats removed{', ' if Problems else ''}"
        f"{Problems}) {Why}"
    )


def incomplete(OutFile, NListed):
    """Why an existing day file should be redone ("" if not): the bucket lists
    more files than it used, some listed files were not read, or some profiles
    had no readable refractivity file (files made before 2026-12-11 have no
    problem counts: judged by n_read and position_from_ref)."""
    with netCDF4.Dataset(OutFile) as F:
        A = {a: F.getncattr(a) for a in F.ncattrs()}
        NoRef = int(np.sum(F["position_from_ref"][:]))
    if NListed > int(A["n_listed"]):
        return "bucket lists more files"
    if int(A["n_read"]) < int(A["n_listed"]):
        return "listed files not read"
    if int(A.get("n_ref_missing", 0)) + int(A.get("n_ref_unreadable", 0)) or NoRef:
        return "profiles without refractivity files"
    return ""


# %% the bucket


def s3_list(Prefix, Delimiter=True):
    """Keys (and common prefixes) below Prefix, all pages."""
    Keys, Prefixes, Token = [], [], None
    while True:
        Url = f"{BUCKET}?list-type=2&prefix={Prefix}" + (
            "&delimiter=/" if Delimiter else ""
        )
        if Token:
            Url += "&continuation-token=" + urllib.parse.quote(Token, safe="")
        Root = ET.fromstring(fetch(Url))
        Keys += [e.text for e in Root.findall("s:Contents/s:Key", NS)]
        Prefixes += [e.text for e in Root.findall("s:CommonPrefixes/s:Prefix", NS)]
        Next = Root.find("s:NextContinuationToken", NS)
        if Next is None:
            return Keys, Prefixes
        Token = Next.text


def fetch(Url, Tries=5):
    """Bytes at Url (in the bucket); None if it is not there (404). Retries other
    errors. One kept-alive connection per thread (1.7x faster than a new one
    per file)."""
    Path = "/" + Url[len(BUCKET):]
    for Try in range(Tries):
        try:
            if getattr(CONNECTION, "C", None) is None:
                CONNECTION.C = http.client.HTTPSConnection(HOST, timeout=60)
            CONNECTION.C.request("GET", Path)
            R = CONNECTION.C.getresponse()
            Body = R.read()
            if R.status == 200:
                return Body
            if R.status == 404:
                return None
            Error = f"HTTP {R.status}"
        except Exception as E:  # (network: start a new connection)
            Error = E
            CONNECTION.C = None
        time.sleep(2**Try)
    raise RuntimeError(f"{Url}: {Error}")


def list_missions():
    """[(centre, mission)] that have atmosphericRetrieval folders."""
    Out = []
    for Centre in CENTRES:
        _, Missions = s3_list(PREFIX + Centre + "/")
        for M in Missions:
            _, Types = s3_list(M)
            if M + "atmosphericRetrieval/" in Types:
                Out.append((Centre, M.split("/")[-2]))
    return Out


def list_day(Day, Missions):
    """Atmospheric-retrieval keys in the bucket for this day, all centres."""
    Path = f"{Day.year:04d}/{Day.month:02d}/{Day.day:02d}/"
    Prefixes = [f"{PREFIX}{c}/{m}/atmosphericRetrieval/{Path}" for c, m in Missions]
    with concurrent.futures.ThreadPoolExecutor(N_THREADS) as Pool:
        Lists = list(Pool.map(lambda p: s3_list(p, False)[0], Prefixes))
    return [k for L in Lists for k in L if k.endswith(".nc")]


def from_bucket(Keys):
    """Read and interpolate every listed profile (with its refractivity file).
    Returns (profiles, counts of each problem in PROBLEMS)."""
    with concurrent.futures.ThreadPoolExecutor(N_THREADS) as Pool:
        Results = list(Pool.map(read_pair, Keys))
    Counts = {p: sum(s == p for _, s in Results) for p in PROBLEMS}
    return stack([r for r, _ in Results if r is not None]), Counts


# what can go wrong with one listed profile (counted per day, file attributes)
PROBLEMS = ("atm_missing", "atm_unreadable", "ref_missing", "ref_unreadable")


def read_pair(AtmKey):
    """(profile, status): the profile as a dict of per-level arrays (OUT_Z) and
    scalars, None if the atmospheric file is missing or unreadable; status "ok"
    or one of PROBLEMS (a missing or unreadable refractivity file still gives a
    profile, placed at its reference point)."""
    Atm = fetch(BUCKET + AtmKey)
    if Atm is None:
        return None, "atm_missing"
    RefKey = AtmKey.replace("atmosphericRetrieval", "refractivityRetrieval")
    Ref = fetch(BUCKET + RefKey)
    with HDF5_LOCK:  # (netCDF4/HDF5 is not thread-safe: one file read at a time)
        return parse_pair(AtmKey, Atm, RefKey, Ref)


def parse_pair(AtmKey, Atm, RefKey, Ref):
    """read_pair's work on the downloaded bytes."""
    try:
        Out = read_atm(Atm)
    except Exception:  # (corrupt file)
        return None, "atm_unreadable"
    Out["source_atm"] = AtmKey
    Out["occid"] = os.path.basename(AtmKey)[:-3].split("_")[-1]
    Out["source_ref"] = ""
    Got = False
    Status = "ref_missing" if Ref is None else "ok"
    if Ref is not None:
        try:
            Out.update(read_ref(Ref))
            Out["source_ref"] = RefKey
            Got = True
        except Exception:  # (corrupt file: positions from the reference point)
            Status = "ref_unreadable"
    if not Got:
        for Name in ("Bend_ang", "Lat", "Lon", "Azim"):
            Out[Name] = np.full(OUT_Z.size, np.nan)
    Placed = np.isfinite(Out["Lat"]) & np.isfinite(Out["Lon"])
    if not Placed.any():  # (no level with both coordinates)
        Out["Lat"], Out["Lon"] = np.full((2, OUT_Z.size), np.nan)
        Has = np.isfinite(Out["Temp"])
        Out["Lat"][Has], Out["Lon"][Has] = Out["ref_lat"], Out["ref_lon"]
        Out["position_from_ref"] = 1
    else:
        Out["position_from_ref"] = 0
    return Out, Status


def read_atm(Bytes):
    """Temperature (K), pressure (hPa), native spacing (km), time and metadata."""
    with netCDF4.Dataset("atm", memory=Bytes) as F:
        F.set_auto_mask(False)
        Alt = clean(F["altitude"][:]) / 1000
        Out = {
            "Temp": interp(Alt, clean(F["temperature"][:]))[0],
            "Pres": interp(Alt, clean(F["pressure"][:]) / 100)[0],
        }
        Z = np.sort(Alt[np.isfinite(Alt)])
        Out["PTRes"] = interp(Z, np.concatenate([[np.nan], np.diff(Z)]))[0]
        RefTime = float(clean(F["refTime"][...]))
        if not np.isfinite(RefTime):  # (date attributes: JPL's are hour-rounded)
            raise ValueError("no refTime")
        Out["time"] = GPS_EPOCH + RefTime / 86400 - T1970  # days since 1970
        Out["ref_lat"] = float(clean(F["refLatitude"][...]))
        Out["ref_lon"] = float(clean(F["refLongitude"][...]))
        G = {a: F.getncattr(a) for a in F.ncattrs()}
        Out["mission"] = str(G.get("mission", ""))
        Out["receiver"] = str(G.get("leo", ""))
        Out["transmitter"] = str(G.get("occGnss", ""))
        Out["centre"] = str(G.get("processing_center", ""))
        Out["centre_version"] = str(G.get("processing_center_version", ""))
    return Out


def read_ref(Bytes):
    """Per-level positions, azimuth and bending angle on OUT_Z."""
    with netCDF4.Dataset("ref", memory=Bytes) as F:
        F.set_auto_mask(False)
        Alt = clean(F["altitude"][:]) / 1000
        Out = {
            "Lat": interp(Alt, clean(F["latitude"][:]))[0],
            "Lon": interp_angle(Alt, clean(F["longitude"][:]), -180),
            "Azim": (
                interp_angle(Alt, clean(F["orientation"][:]), 0)
                if "orientation" in F.variables
                else np.full(OUT_Z.size, np.nan)
            ),
        }
        # bending angle is on impact height (impact parameter - radius of
        # curvature), its own coordinate; not by index on altitude (the
        # files' impact dimension runs top-down, level bottom-up)
        Out["Bend_ang"] = np.full(OUT_Z.size, np.nan)
        if "bendingAngle" in F.variables and "impactParameter" in F.variables:
            Impact = (
                clean(F["impactParameter"][:])
                - float(clean(F["radiusOfCurvature"][...]))
            ) / 1000
            Out["Bend_ang"] = interp(Impact, clean(F["bendingAngle"][:]))[0]
    return Out


# %% the old MATLAB files


def from_mat(Day, MatDir, Listed):
    """Profiles from an old merged_ro .mat file, with old-file fixes; (None,
    reason) where the day should be downloaded instead."""
    from atmosgw.curate.readers import read_mat

    Year, Doy = Day.year, Day.timetuple().tm_yday
    Path = os.path.join(MatDir, f"{Year:04d}", f"merged_ro_{Year:04d}_{Doy:03d}.mat")
    if not os.path.exists(Path):
        return None, "(no .mat file: downloaded)"
    D = read_mat(Path)
    Z = np.asarray(D["MSL_alt"], dtype=float).ravel()
    if Z.size != OUT_Z.size or np.max(np.abs(Z - OUT_Z)) > 1e-6:
        return None, f"(.mat file on a {Z.size}-level grid: downloaded)"
    M = D["MetaData"]
    N = len(M)
    P = {}
    for Name in ("Temp", "Pres", "Bend_ang", "Lat", "Lon", "Azim", "PTRes"):
        V = (
            np.array(D[Name], dtype=float)
            if Name in D
            else np.full((N, Z.size), np.nan)
        )
        V[~(np.abs(V) < FILL_ABOVE)] = np.nan
        P[Name] = V
    P["Pres"] = P["Pres"] / 100  # Pa -> hPa
    P["Bend_ang"][:] = np.nan  # (upside down in the old files)
    Occ = M["occid"].fillna("").astype(str).to_numpy()
    Time = np.array(M["time"], dtype=float)
    Time[~(np.abs(Time) < FILL_ABOVE)] = np.nan
    IdTime = np.array([id_time(o) for o in Occ])
    # JPL: rounded down to the hour in these files; the id's time (to the minute)
    OnHour = np.abs(Time * 24 - np.round(Time * 24)) < 1e-7
    Bad = np.isfinite(IdTime) & (
        ~np.isfinite(Time)
        | (np.abs(Time - IdTime) > SAME_OCC_DAYS)
        | (OnHour & (np.abs(Time - IdTime) > 1 / 1440))
    )
    Time[Bad] = IdTime[Bad]
    P["time"] = Time - T1970
    P["ref_lat"] = np.array(M["latitude"], dtype=float)
    P["ref_lon"] = np.array(M["longitude"], dtype=float)
    NoPos = ~(np.isfinite(P["Lat"]) & np.isfinite(P["Lon"])).any(axis=1)
    Fill = NoPos & np.isfinite(P["ref_lat"]) & np.isfinite(P["ref_lon"])
    Has = np.isfinite(P["Temp"]) & Fill[:, None]
    P["Lat"][Has] = np.broadcast_to(P["ref_lat"][:, None], Has.shape)[Has]
    P["Lon"][Has] = np.broadcast_to(P["ref_lon"][:, None], Has.shape)[Has]
    # 1 for every copy without per-level positions, also one with no reference
    # point either (as parse_pair): it must not count as positioned
    P["position_from_ref"] = NoPos.astype(np.int8)
    P["occid"] = Occ
    for Name, Col in (
        ("mission", "mission"),
        ("receiver", "receiver"),
        ("transmitter", "transmitter"),
        ("centre", "agency"),
    ):
        P[Name] = M[Col].fillna("").astype(str).to_numpy()
    P["source_atm"] = np.array(
        [
            os.path.basename(s.replace("\\", "/"))
            for s in M["AtmSource"].fillna("").astype(str)
        ]
    )
    P["source_ref"] = np.full(N, "")  # (the old files recorded the atm file here)
    P["centre_version"] = np.array([version_from_name(s) for s in P["source_atm"]])
    # complete? the bucket's occultations (from file names) against this file's
    KeepOld = one_per_occultation(P)
    NBucket = one_per_occultation(listing_as_profiles(Listed)).size
    if NBucket > 1.1 * KeepOld.size:
        return None, (
            f"(.mat file had {KeepOld.size} occultations, bucket {NBucket}: downloaded)"
        )
    return P, ""


def id_time(Occ):
    """Datenum of the yyyymmddHHMM at the end of an occultation id; NaN if none."""
    Tail = Occ.split("-")[-1]
    if len(Tail) != 12 or not Tail.isdigit():
        return np.nan
    return datenum(
        int(Tail[:4]), int(Tail[4:6]), int(Tail[6:8]), int(Tail[8:10]), int(Tail[10:12])
    )


def version_from_name(Name):
    """Centre version from atmosphericRetrieval_<mission>_<centre>_<version>_<id>.nc."""
    Parts = Name.split("_")
    return Parts[3] if len(Parts) >= 5 else ""


def listing_as_profiles(Keys):
    """Minimal profile dict from bucket file names, for counting occultations."""
    Occ = [os.path.basename(k)[:-3].split("_")[-1] for k in Keys]
    Parts = [o.split("-") for o in Occ]
    N = len(Keys)
    return {
        "receiver": np.array([p[0] if len(p) == 3 else "" for p in Parts]),
        "transmitter": np.array([p[1] if len(p) == 3 else "" for p in Parts]),
        "time": np.array([id_time(o) for o in Occ]) - T1970,
        "Temp": np.ones((N, 1)),
        "PTRes": np.ones((N, 1)),
        "centre": np.array([k.split("/")[2] for k in Keys]),
    }


# %% shared


def one_per_occultation(P):
    """Sorted indices of the profiles kept: one per occultation (same receiver
    and transmitter, times within SAME_OCC_DAYS, chained)."""
    N = P["Temp"].shape[0]
    if N == 0:
        return np.zeros(0, dtype=int)
    HasT = np.isfinite(P["Temp"]).any(axis=1)
    # (per-level positions, not the reference point: vital for wave geometry)
    HasPos = np.asarray(P.get("position_from_ref", np.zeros(N))) == 0
    # (placed at all, if only at the reference point: else no use)
    HasAny = (np.isfinite(P["Lat"]) & np.isfinite(P["Lon"])).any(axis=1) \
        if "Lat" in P else np.ones(N, dtype=bool)
    HasPos &= HasAny
    NT = np.isfinite(P["Temp"]).sum(axis=1)
    Res = np.full(N, np.inf)
    with np.errstate(invalid="ignore"):
        R = np.where(np.isfinite(P["Temp"]), P["PTRes"], np.nan)
        Some = np.isfinite(R).any(axis=1)
        Res[Some] = np.nanmedian(R[Some], axis=1)
    Rank = np.array(
        [CENTRES.index(c) if c in CENTRES else len(CENTRES) for c in P["centre"]]
    )
    Version = [version_key(v) for v in P.get("centre_version", np.full(N, ""))]
    Time = np.where(np.isfinite(P["time"]), P["time"], np.inf)

    def Older(Group):
        """1 for a copy older than another from its centre in Group, else 0
        (versions that do not order unambiguously: all 0)."""
        Out = np.zeros(len(Group), dtype=int)
        for Centre in set(P["centre"][Group]):
            Idx = [j for j, g in enumerate(Group) if P["centre"][g] == Centre]
            Keys = [Version[Group[j]] for j in Idx]
            if len(Idx) < 2 or None in Keys or len({len(k) for k in Keys}) > 1:
                continue
            Newest = max(Keys)
            for j, Key in zip(Idx, Keys):
                Out[j] = int(Key < Newest)
        return Out

    Order = np.lexsort((Time, P["transmitter"], P["receiver"]))
    Keep = []
    Group = [Order[0]]
    for a, b in zip(Order[:-1], Order[1:]):
        Same = (
            P["receiver"][a] == P["receiver"][b]
            and P["transmitter"][a] == P["transmitter"][b]
            and P["receiver"][b] != ""
            and Time[b] - Time[a] <= SAME_OCC_DAYS
        )
        if Same:
            Group.append(b)
            continue
        Keep.append(best(Group, HasT, HasPos, Res, NT, Rank, Older(Group), HasAny))
        Group = [b]
    Keep.append(best(Group, HasT, HasPos, Res, NT, Rank, Older(Group), HasAny))
    return np.sort(np.array(Keep))


def best(Group, HasT, HasPos, Res, NT, Rank, Older=None, HasAny=None):
    """The copy kept: with temperatures, then placed at all, then with per-level
    positions, then finest spacing, most levels, the newest version of a centre,
    centre order."""
    G = np.array(Group)
    Older = np.zeros(G.size, dtype=int) if Older is None else np.asarray(Older)
    Any = np.ones(G.size, bool) if HasAny is None else np.asarray(HasAny)[G]
    return G[np.lexsort((G, Rank[G], Older, -NT[G], Res[G], ~HasPos[G], ~Any,
                         ~HasT[G]))[0]]


def version_key(Version):
    """Centre version as a tuple of integers ("2021.0390" -> (2021, 390),
    "v2.6" -> (2, 6)); None if it is not dot-separated numbers."""
    Text = str(Version).strip().lower().removeprefix("v")
    Parts = Text.split(".")
    if not Text or not all(p.isdigit() for p in Parts):
        return None
    return tuple(int(p) for p in Parts)


def clean(V):
    """float64 with fill values (|v| > 1e20) and non-finite values as NaN."""
    V = np.asarray(V, dtype=float)
    return np.where(np.abs(V) < FILL_ABOVE, V, np.nan)


def interp(Alt, V):
    """Linear interpolation onto OUT_Z: sorted by altitude, repeated altitudes
    dropped (first kept), NaN outside and next to missing native values."""
    Good = np.isfinite(Alt)
    Alt, V = Alt[Good], V[Good]
    Alt, First = np.unique(Alt, return_index=True)
    V = V[First]
    if Alt.size < 2:
        return np.full(OUT_Z.size, np.nan), Alt
    return np.interp(OUT_Z, Alt, V, left=np.nan, right=np.nan), Alt


def interp_angle(Alt, Deg, Low):
    """Angles (degrees) interpolated as unit vectors; result in [Low, Low+360)."""
    C = interp(Alt, np.cos(np.radians(Deg)))[0]
    S = interp(Alt, np.sin(np.radians(Deg)))[0]
    Out = np.degrees(np.arctan2(S, C))
    return np.mod(Out - Low, 360) + Low


def stack(Rows):
    """List of per-profile dicts -> dict of arrays [profile (x level)]."""
    Names = [
        "Temp",
        "Pres",
        "Bend_ang",
        "Lat",
        "Lon",
        "Azim",
        "PTRes",
        "time",
        "ref_lat",
        "ref_lon",
        "position_from_ref",
        "occid",
        "mission",
        "receiver",
        "transmitter",
        "centre",
        "centre_version",
        "source_atm",
        "source_ref",
    ]
    if not Rows:
        Out = {n: np.zeros(0) for n in Names}
        for n in Names[:7]:
            Out[n] = np.zeros((0, OUT_Z.size))
        return Out
    return {n: np.array([r[n] for r in Rows]) for n in Names}


def write_day(Path, P, Counts):
    """Write one day's profiles as CF netCDF (via a temporary name)."""
    os.makedirs(os.path.dirname(Path), exist_ok=True)
    Tmp = Path + ".part"
    Now = datetime.datetime.now(datetime.timezone.utc)
    with netCDF4.Dataset(Tmp, "w", format="NETCDF4") as F:
        F.createDimension("profile", P["Temp"].shape[0])
        F.createDimension("level", OUT_Z.size)
        V = F.createVariable("MSL_alt", "f4", ("level",))
        V[:] = OUT_Z
        V.setncatts(
            {
                "standard_name": "altitude",
                "units": "km",
                "positive": "up",
                "long_name": "altitude above the mean sea-level geoid",
            }
        )
        V = F.createVariable("time", "f8", ("profile",))
        V[:] = P["time"]
        V.setncatts(
            {
                "standard_name": "time",
                "units": "days since 1970-01-01 00:00:00",
                "calendar": "standard",
                "long_name": "occultation reference time",
                "comment": "refTime of the centre's file (GPS seconds) taken as UTC, "
                "not corrected for the 13-18 s GPS-UTC offset; MATLAB: "
                "datenum(1970,1,1) + time",
            }
        )
        for Name, Units, Std, Long in (
            ("ref_lat", "degrees_north", "latitude", "occultation reference latitude"),
            ("ref_lon", "degrees_east", "longitude", "occultation reference longitude"),
        ):
            V = F.createVariable(Name, "f4", ("profile",))
            V[:] = P[Name]
            V.setncatts({"units": Units, "standard_name": Std, "long_name": Long})
        V = F.createVariable("local_time", "f4", ("profile",))
        Days = P["time"]
        V[:] = np.mod(24 * (Days - np.floor(Days)) + P["ref_lon"] / 15, 24)
        V.setncatts(
            {"units": "hours", "long_name": "local solar time at the reference point"}
        )
        V = F.createVariable("position_from_ref", "i1", ("profile",))
        V[:] = np.asarray(P["position_from_ref"], dtype=np.int8)
        V.setncatts(
            {
                "long_name": "1: no per-level positions in the source; Lat and Lon "
                "are the reference point at every level"
            }
        )
        for Name, Long in (
            ("occid", "occultation id: receiver-transmitter-yyyymmddHHMM"),
            ("mission", "mission"),
            ("receiver", "receiving satellite (LEO)"),
            ("transmitter", "transmitting GNSS satellite"),
            ("centre", "processing centre"),
            ("centre_version", "processing centre version"),
            ("source_atm", "atmosphericRetrieval file"),
            ("source_ref", "refractivityRetrieval file ('' if none)"),
        ):
            V = F.createVariable(Name, str, ("profile",))
            V[:] = np.asarray(P[Name], dtype=object)
            V.long_name = Long
        for Name, Units, Std, Long in (
            ("Temp", "K", "air_temperature", "temperature"),
            ("Pres", "hPa", "air_pressure", "pressure"),
            (
                "Bend_ang",
                "rad",
                "",
                "bending angle (ionosphere-corrected, not "
                "optimised) on IMPACT HEIGHT (impact parameter "
                "minus radius of curvature), not on MSL_alt",
            ),
            ("Lat", "degrees_north", "latitude", "tangent-point latitude"),
            (
                "Lon",
                "degrees_east",
                "longitude",
                "tangent-point longitude, -180 to 180 (interpolated as a unit vector)",
            ),
            (
                "Azim",
                "degree",
                "",
                "ray direction transmitter to receiver at the "
                "tangent point, east of north, 0 to 360 "
                "(interpolated as a unit vector)",
            ),
            (
                "PTRes",
                "km",
                "",
                "native level spacing of the temperature/pressure product",
            ),
        ):
            V = F.createVariable(
                Name,
                "f4",
                ("profile", "level"),
                zlib=True,
                complevel=4,
                fill_value=np.float32(np.nan),
            )
            V[:] = np.asarray(P[Name], dtype=np.float32)
            Atts = {"units": Units, "long_name": Long, "coordinates": "time MSL_alt"}
            if Std:
                Atts["standard_name"] = Std
            V.setncatts(Atts)
        F.setncatts(
            {
                "title": "Merged GNSS radio-occultation profiles, one day",
                "Conventions": "CF-1.8",
                "source": "AWS open data, s3://gnss-ro-data/contributed/v1.1 "
                "(https://registry.opendata.aws/gnss-ro-opendata/)",
                "made_from": Counts["made_from"],
                "writer": WRITER,
                "grid": "linear interpolation onto 0-40 km every 0.2 km; "
                "no extrapolation",
                "duplicates": "one copy per occultation (same receiver and "
                "transmitter within 10 min): with temperatures, then with "
                "per-level positions, then smallest median PTRes, then most "
                "temperature levels, then centre order "
                + " ".join(CENTRES),
                "n_listed": np.int32(Counts["n_listed"]),
                "n_read": np.int32(Counts["n_read"]),
                "n_duplicates_removed": np.int32(Counts["n_duplicates_removed"]),
                **{f"n_{p}": np.int32(Counts.get(f"n_{p}", 0)) for p in PROBLEMS},
                "history": f"{Now:%Y-%m-%dT%H:%MZ} made by {WRITER}",
            }
        )
    os.replace(Tmp, Path)


# %% run
if __name__ == "__main__":
    import resource  # Unix only; imported here so tests can import this on Windows

    os.nice(19)
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_CAP, MEMORY_CAP))
    Mode, OutDir = sys.argv[1], sys.argv[2]
    First = datetime.date.fromisoformat(sys.argv[3])
    Last = datetime.date.fromisoformat(sys.argv[4])
    if Mode not in ("aws", "mat") or (Mode == "mat" and len(sys.argv) < 6):
        sys.exit(__doc__)
    main_loop(Mode, OutDir, First, Last, sys.argv[5:])
