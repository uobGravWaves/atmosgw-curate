"""limb_triplets: horizontal wavevectors from groups of three or more nearby
limb profiles, and the helpers around it: ``find_profile_groups``
(which profiles form a group) and ``combine_profiles`` (several instruments,
each detrended on its own, in one profile Dataset).

Selection: ``select="cluster"`` takes any profiles close in space and time
(Faber et al. 2013, https://doi.org/10.5194/amt-6-3169-2013; Schmidt et al.
2016, https://doi.org/10.1002/2015JD024135); ``select="anchor"`` takes each
profile of another instrument with the nearest profile of a fixed-track one and
that profile's neighbours along the track (Alexander 2015,
https://doi.org/10.1002/2015GL065234). Equations and sources: docs/theory.md.
"""

import itertools
import json
import warnings
from time import perf_counter

import numpy as np
import xarray as xr
from scipy.spatial import cKDTree

from atmosgw.curate.data import states
from atmosgw.curate.data.formats import COMMON_ATTRS
from atmosgw.curate.geodesy import EARTH_RADIUS_KM, azimuth, haversine
from atmosgw.curate.grid._common import gridding_attr, read_gridding

SELECTS = ("cluster", "anchor")
WAVE_MATCHES = ("cospectrum", "per_profile")
# per-mode defaults of the options left at None: (cluster, anchor)
# cluster: Schmidt et al. (2016) Sect. 2 and eq. 4; anchor: Alexander (2015)
# Sect. 3.1 (300 km, 20 min chosen from 200-600 km, 10-20 min)
MODE_DEFAULTS = {
    "max_distance_km": (250.0, 300.0),
    "max_time_s": (900.0, 1200.0),
    "min_separation_km": ("schmidt16", 0.0),
    "reuse": (False, True),
}
# a judgement (UNVERIFIED): Faber et al. (2013) say only "non-collinear"
MIN_ANGLE_DEG = 20.0
# subsets of groups of 4+ with a smaller angle are not reported (judgement: three
# profiles along one limb track are within about 1 deg of a line)
MIN_SUBSET_ANGLE_DEG = 5.0
# phase error of a pair: Schmidt et al. (2016) Sect. 3.3 give 17 deg for RO (line
# of sight about 12, time about 5); 24 so the 3-member subsets of HIRDLS+GNSS
# groups of 4 scatter as predicted (median; 2007, docs/validation.md)
PHASE_ERROR_DEG = 24.0
# added in quadrature for groups of more than one instrument: mean phase offsets
# of HIRDLS, MLS and SABER against GNSS of 7.6-9.7 deg at 20-35 km (pairs within
# 150 km and 20 min, 2007; docs/validation.md)
MIXED_PHASE_ERROR_DEG = 8.0
# groups of 4+: a subset's solution that misfits the group's phases (rms over the
# pairs) by more than this is an alias and used only if every subset's does (three
# phase errors; a judgement)
MAX_CANDIDATE_MISFIT_DEG = 3 * PHASE_ERROR_DEG

GROUP_OPTIONS = {
    "select": "cluster", "max_distance_km": None, "max_time_s": None,
    "min_separation_km": None, "min_angle_deg": MIN_ANGLE_DEG,
    "reference_height_km": 30.0, "reuse": None, "group_size": 3,
    "track_instrument": None, "groups": None,
}
ANALYSIS_OPTIONS = {
    "wave_match": "cospectrum", "max_wavelength_difference_km": 2.0,
    "max_residual_deg": None, "phase_error_deg": PHASE_ERROR_DEG,
    "mixed_phase_error_deg": MIXED_PHASE_ERROR_DEG,
}
# wave_flag bits of this preset (shared bits from waves.FLAG_BITS);
# 64..8192 are taken by the noise floor, wave_parameters and sonde_bands
INCONSISTENT = 16384  # member wavelengths disagree (per_profile), or the fit
#                       residual of a group of 4+ is above max_residual_deg
ILL_CONDITIONED = 32768  # geometry at this level: angle or separation too small
GROUP_BITS = (("inconsistent_group", INCONSISTENT),
              ("ill_conditioned", ILL_CONDITIONED))


def schmidt16_min_separation(latitude):
    """Minimum spacing of two RO profiles, km: 70 + 30 cos(2 latitude)
    (Schmidt et al. 2016, eq. 4: about 40 km at the poles, 100 at the equator)."""
    return 70.0 + 30.0 * np.cos(np.deg2rad(2 * np.asarray(latitude, float)))


# public: selection


def find_profile_groups(ds, *, select="cluster", max_distance_km=None,
                        max_time_s=None, min_separation_km=None,
                        min_angle_deg=MIN_ANGLE_DEG, reference_height_km=30.0,
                        reuse=None, group_size=3, track_instrument=None):
    """Groups of nearby profiles for ``analyse_waves(..., "limb_triplets")``.

    Positions and times are those at the level nearest ``reference_height_km``
    (a profile with none there: its first level that has them); the analysis
    rechecks the geometry at every level.

    Parameters
    ----------
    ds : xarray.Dataset
        A "profile" Dataset (``latitude``, ``longitude``, ``time``, ``altitude``
        on (profile, level)); for ``select="anchor"`` also ``instrument`` on
        ``profile`` (``combine_profiles`` adds it).
    select : "cluster" or "anchor"
        "cluster": every set of ``group_size`` profiles all within
        ``max_distance_km`` and ``max_time_s`` of each other (Faber et al. 2013,
        Schmidt et al. 2016). "anchor" (Alexander 2015): each profile not of
        ``track_instrument`` with the nearest track profile within the limits
        and that profile's neighbours before and after along the track (in
        time): two triplets each (``group_size=3``) or one group of four
        (``group_size=4``).
    max_distance_km, max_time_s : float, optional
        Largest separation and time difference of any two members. None: 250 km
        and 900 s (cluster; Schmidt et al. 2016) or 300 km and 1200 s (anchor;
        Alexander 2015).
    min_separation_km : float, callable or "schmidt16", optional
        Smallest separation of any two members, a number or a function of the
        group's latitude (degrees); "schmidt16": 70 + 30 cos(2 lat) km. None:
        "schmidt16" (cluster) or 0 (anchor).
    min_angle_deg : float
        Smallest interior angle of a triplet (groups of 4+: of the best of
        their triangles); 20 (UNVERIFIED: the papers say only non-collinear).
    reference_height_km : float
        Height of the positions used to select.
    reuse : bool, optional
        False: each profile in one group at most, best-conditioned groups first;
        True: every group. None: False (cluster) or True (anchor, as Alexander
        2015, whose two triplets share two profiles).
    group_size : int
        Profiles per group, 3 or more (anchor: 3 or 4).
    track_instrument : str, optional
        anchor: the fixed-track instrument. None: the only instrument other
        than GNSS.

    Returns
    -------
    xarray.DataArray
        ``profile_index`` on (group, member): 1-based positions in ``ds``, with
        ``smallest_angle`` (degrees, at the reference height) as a coordinate.
    """
    opt = _group_options(dict(select=select, max_distance_km=max_distance_km,
                              max_time_s=max_time_s,
                              min_separation_km=min_separation_km,
                              min_angle_deg=min_angle_deg,
                              reference_height_km=reference_height_km,
                              reuse=reuse, group_size=group_size,
                              track_instrument=track_instrument, groups=None))
    lat, lon, t_s = _reference_positions(ds, opt["reference_height_km"])
    if opt["select"] == "cluster":
        cand = _cluster(lat, lon, t_s, opt)
    else:
        cand = _anchor(lat, lon, t_s, _instruments(ds), opt)
    groups, score = _screen(cand, lat, lon, opt)
    return xr.DataArray(
        groups + 1, dims=("group", "member"), name="profile_index",
        coords={"smallest_angle": ("group", score, {
            "units": "degrees", "long_name": "smallest interior angle at the "
            "reference height (groups of 4+: of their best triangle)"})},
        attrs={"long_name": "members of each group, 1-based positions in the "
                            "input", "selection": json.dumps(_jsonable(opt),
                                                         default=_plain)})


# public: several instruments in one Dataset


def combine_profiles(datasets):
    """Several detrended profile Datasets (one per instrument, each loaded,
    gridded and detrended on its own) as one, for ``limb_triplets``.

    All must share one height grid (``grid_limb_sounders`` with the same
    ``height_scale``). Variables not in every Dataset are dropped (listed in the
    ``dropped_variables`` attribute). Adds ``instrument`` on ``profile`` (from
    each Dataset's ``instrument`` attribute or variable); the perturbation's
    ``detrending`` attribute becomes a JSON object by instrument, and so does
    ``instrument_attributes``, which holds each input's own attributes. Only
    attributes identical in every input are kept as they are; ``time_range``,
    ``availability``, ``state_counts`` and ``gridding`` are made for the
    whole, and the other format attributes that differ read "differs by
    instrument" (variables' own attributes likewise: ``origin`` "mixed", the
    inputs' in the variable's ``instrument_attributes``). With ``file_source``,
    ``original_files`` lists every input's files and ``source_file`` points
    into it.
    """
    datasets = list(datasets)
    if len(datasets) < 1:
        raise ValueError("combine_profiles needs at least one Dataset.")
    for d in datasets:
        if d.attrs.get("format") != "profile":
            raise ValueError("combine_profiles needs 'profile' Datasets from "
                             "load_limb_sounders/grid_limb_sounders/detrend.")
    alt0 = np.nanmedian(np.asarray(datasets[0]["altitude"].transpose(
        "profile", "level").values, float), axis=0)
    dz = np.nanmean(np.abs(np.diff(alt0)))
    for d in datasets[1:]:
        alt = np.nanmedian(np.asarray(d["altitude"].transpose(
            "profile", "level").values, float), axis=0)
        if alt.size != alt0.size or np.nanmax(np.abs(alt - alt0)) > 0.01 * dz:
            raise ValueError("combine_profiles needs one height grid: grid every "
                             "instrument with grid_limb_sounders and the same "
                             "height_scale first.")
    names = [_instrument_names(d) for d in datasets]
    keys = _input_keys(names)
    common = set.intersection(*(set(d.data_vars) for d in datasets)) - {"instrument"}
    # source files: only if every input can say which file each profile came from
    files = all("original_files" in d.coords for d in datasets)
    if not files:
        common -= {"source_file", "source_profile"}
    dropped = sorted(set().union(*(set(d.data_vars) for d in datasets))
                     - common - {"instrument"})
    parts, offset = [], 0
    for d, inst in zip(datasets, names):
        part = d[sorted(common)]
        part = part.drop_vars([c for c in part.coords if "profile" in
                               part[c].dims and c != "level"], errors="ignore")
        if files and "source_file" in part:  # (1-based into the joined list)
            part["source_file"] = part["source_file"] + offset
            offset += d.sizes["file"]
        part["instrument"] = ("profile", inst)
        parts.append(part)
    out = xr.concat(parts, dim="profile", data_vars="all", coords="minimal",
                    compat="override", combine_attrs="override")
    if files and "source_file" in out:
        out = out.assign_coords(original_files=xr.concat(
            [d["original_files"] for d in datasets], dim="file"))
        if all("original_file_version" in d.coords for d in datasets):
            out = out.assign_coords(original_file_version=xr.concat(
                [d["original_file_version"] for d in datasets], dim="file"))
    out.attrs = _combined_attrs(datasets, names, keys, out)
    for name in out.variables:  # (variables' own attributes, the same way)
        every = [d[name].attrs for d in datasets if name in d.variables]
        if len(every) == len(datasets) and not all(
                _same_attrs(a, every[0]) for a in every[1:]):
            attrs = {k: v for k, v in every[0].items()
                     if all(k in a and _same(a[k], v) for a in every)}
            if "origin" in every[0]:
                attrs["origin"] = "mixed"
            attrs["instrument_attributes"] = json.dumps(
                dict(zip(keys, every)), default=_plain)
            out[name].attrs = attrs
    if dropped:
        out.attrs["dropped_variables"] = " ".join(dropped)
    for name in out.data_vars:
        if name.endswith("_perturbation"):
            per = {key: d[name].attrs.get("detrending", d.attrs.get("detrending", ""))
                   for d, key in zip(datasets, keys)}
            out[name].attrs["detrending"] = json.dumps(per)
    return out


DIFFERS = "differs by instrument: see instrument_attributes"


def _input_keys(names):
    """One key per input: its instruments joined by '+', '(input n)' added if
    two inputs have the same."""
    keys = []
    for i, inst in enumerate(names):
        key = "+".join(dict.fromkeys(inst))
        keys.append(f"{key} (input {i + 1})" if key in keys else key)
    return keys


def _same(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    try:
        return bool(a == b) and type(a) is type(b)
    except (TypeError, ValueError):
        return False


def _same_attrs(a, b):
    return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)


def _plain(value):
    """numpy values as JSON ones."""
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def _combined_attrs(datasets, names, keys, out):
    """The combined Dataset's attributes (see combine_profiles)."""
    every = [dict(d.attrs) for d in datasets]
    attrs = {}
    for name in dict.fromkeys(k for a in every for k in a):
        if all(name in a and _same(a[name], every[0][name]) for a in every):
            attrs[name] = every[0][name]
    attrs["instrument"] = "+".join(dict.fromkeys(np.concatenate(names)))
    # the whole time span (each 'first to last', ISO text)
    spans = [str(a.get("time_range", "")).split(" to ") for a in every]
    if all(len(s) == 2 for s in spans):
        attrs["time_range"] = (f"{min(s[0] for s in spans)} to "
                               f"{max(s[1] for s in spans)}")
    # availability of what the whole does not hold: as the inputs say if they
    # agree, otherwise not provided
    listed = [states.parse_availability(a.get("availability", "")) for a in every]
    merged = {}
    for name in dict.fromkeys(k for m in listed for k in m):
        if name in out.variables:
            continue
        found = {m.get(name, "present") for m in listed}
        merged[name] = found.pop() if len(found) == 1 else "not_provided"
    merged.update({name: "not_provided" for d in datasets for name in d.data_vars
                   if name not in out.variables and name not in merged})
    attrs["availability"] = states.format_availability(merged)
    attrs["state_counts"] = states.counts_text(
        {n[:-5]: out[n].values for n in out.data_vars
         if n.endswith("_flag") and n[:-5] in out.data_vars})
    if "gridding" not in attrs and all("gridding" in a for a in every):
        records = [read_gridding(d) for d in datasets]
        common = {k: v for k, v in records[0]["settings"].items()
                  if all(k in r["settings"] and r["settings"][k] == v
                         for r in records)}
        native = {"combined_from": keys}
        outliers = {r["native"].get("keep_outliers") for r in records}
        if len(outliers) == 1:
            native["keep_outliers"] = outliers.pop()
        attrs["gridding"] = gridding_attr(records[0]["gridder"], common, native)
    for name in COMMON_ATTRS:
        if name not in attrs and any(name in a for a in every):
            attrs[name] = "combined/0" if name == "characterisation" else DIFFERS
    attrs["combined_from"] = json.dumps([a.get("instrument", "") for a in every])
    attrs["instrument_attributes"] = json.dumps(
        dict(zip(keys, every)), default=_plain)
    return attrs


# the analysis (called by analyse_waves)


def analyse_groups(data, scales, opt, ds, transform, choose, say):
    """limb_triplets: wavevectors of groups. data: waves._prepare output (with
    taper); transform(i): profile i's spectrum or None; choose(size): the peak
    index [level] of size [scale x level]. Returns (output variables, members).
    """
    if opt["groups"] is not None:
        groups = np.asarray(opt["groups"], dtype=np.int64) - 1
        if groups.ndim != 2 or groups.shape[1] < 3:
            raise ValueError("groups must be an array (group, member) of 1-based "
                             "profile positions, 3 or more members.")
        if groups.size and (groups.min() < 0 or groups.max() >= data["tp"].shape[0]):
            raise ValueError("groups holds positions outside the input (1-based).")
    else:
        sel = {k: opt[k] for k in GROUP_OPTIONS if k != "groups"}
        groups = find_profile_groups(ds, **sel).values - 1
    n_grp, size = groups.shape
    n_lev = data["tp"].shape[1]
    say(f"--> limb_triplets: {n_grp} groups of {size}")
    lat, lon, time = data["latitude"], data["longitude"], data["time"]
    t_s = _seconds(time)
    pairs = list(itertools.combinations(range(size), 2))
    subsets = list(itertools.combinations(range(size), 3)) if size > 3 else []

    def full(*shape):
        return np.full(shape, np.nan)
    out = {
        "amplitude_voice": full(n_grp, n_lev, size),
        "amplitude_covarying": full(n_grp, n_lev),
        "amplitude_covarying_max": full(n_grp, n_lev),
        "amplitude_voice_max": full(n_grp, n_lev),
        "wavenumber_level": full(n_grp, n_lev),
        "phase": full(n_grp, n_lev, size),
        "wavenumber_east": full(n_grp, n_lev),
        "wavenumber_north": full(n_grp, n_lev),
        "wavenumber_east_uncertainty": full(n_grp, n_lev),
        "wavenumber_north_uncertainty": full(n_grp, n_lev),
        "wavenumber_horizontal_uncertainty": full(n_grp, n_lev),
        "separation": full(n_grp, n_lev, len(pairs)),
        "time_difference": full(n_grp, n_lev, len(pairs)),
        "smallest_angle": full(n_grp, n_lev),
        "unwrapped_baselines": full(n_grp, n_lev),
        "latitude": full(n_grp, n_lev), "longitude": full(n_grp, n_lev),
        "altitude": full(n_grp, n_lev),
    }
    if opt["wave_match"] == "per_profile":
        out["wavelength_spread"] = full(n_grp, n_lev)
    if subsets:
        out["fit_residual"] = full(n_grp, n_lev)
        out["wavenumber_east_subsets"] = full(n_grp, n_lev, len(subsets))
        out["wavenumber_north_subsets"] = full(n_grp, n_lev, len(subsets))
    times = np.full((n_grp, n_lev), np.datetime64("NaT", "us"), dtype=time.dtype)
    from atmosgw.curate.analysis._waves_common import _BIT
    flag = np.zeros((n_grp, n_lev), dtype=np.uint16)
    cache = {}
    level = np.arange(n_lev)
    began = perf_counter()
    # per-member phase error: a pair's over sqrt(2); groups of more than one
    # instrument add mixed_phase_error_deg in quadrature (instrument altitude offsets)
    sigma_one = np.deg2rad(float(opt["phase_error_deg"])) / np.sqrt(2)
    sigma_mixed = np.deg2rad(np.hypot(float(opt["phase_error_deg"]),
                                      float(opt["mixed_phase_error_deg"]))) / np.sqrt(2)
    inst = (np.asarray(ds["instrument"].values).astype(str) if "instrument" in ds
            else None)
    min_sep = _min_separation_function(opt)
    for g in range(n_grp):
        idx = groups[g]
        mixed = inst is not None and np.unique(inst[idx]).size > 1
        sigma_p = sigma_mixed if mixed else sigma_one
        if n_grp and (g + 1) % 1000 == 0:
            say(f"    group {g + 1} of {n_grp} ({perf_counter() - began:.0f} s)")
        # geometry at every level: centroid, local east/north (km), checks
        clat, clon = _centroid(lat[idx], lon[idx])
        out["latitude"][g], out["longitude"][g] = clat, clon
        out["altitude"][g] = np.mean(data["altitude"][idx], axis=0)
        times[g] = _mean_time(time[idx])
        dist = haversine(clat[None], clon[None], lat[idx], lon[idx])
        az = np.deg2rad(azimuth(clat[None], clon[None], lat[idx], lon[idx]))
        x, y = dist * np.sin(az), dist * np.cos(az)  # [member x level]
        for p, (a, b) in enumerate(pairs):
            out["separation"][g, :, p] = haversine(lat[idx[a]], lon[idx[a]],
                                                   lat[idx[b]], lon[idx[b]])
            out["time_difference"][g, :, p] = t_s[idx[b]] - t_s[idx[a]]
        angle = _best_angle(x, y)
        out["smallest_angle"][g] = angle
        # subsets near collinear (e.g. three profiles along one track): no
        # meaningful wavevector, so not reported (they still compete as candidates)
        with np.errstate(invalid="ignore"):
            sub_ok = [_triangle_min_angle(x[list(t)], y[list(t)])
                      >= MIN_SUBSET_ANGLE_DEG for t in subsets]
        missing = data["missing"][idx].any(axis=0)
        flag[g, missing] |= _BIT["input_missing_or_filled"]
        sep, dt = out["separation"][g], out["time_difference"][g]
        with np.errstate(invalid="ignore"):
            if opt["check_link"]:
                bad = ((np.nanmax(sep, axis=1) > opt["max_distance_km"])
                       | (np.nanmax(np.abs(dt), axis=1) > opt["max_time_s"])
                       | ~np.isfinite(sep).all(axis=1) | ~np.isfinite(dt).all(axis=1))
                bad &= ~missing
                flag[g, bad] |= _BIT["link_too_far_or_late"]
                if np.count_nonzero(bad) / n_lev > 1 - opt["min_fraction"]:
                    flag[g] |= _BIT["too_few_linked_levels"]
            ill = (~(angle >= opt["min_angle_deg"])
                   | (np.nanmin(sep, axis=1) < min_sep(clat)))
        flag[g, ill & ~missing] |= ILL_CONDITIONED

        # the spectra; the wave at each level
        specs = []
        for i in idx:
            if i not in cache:
                cache[i] = transform(i)
            specs.append(cache[i])
        if any(s is None for s in specs):
            flag[g] |= _BIT["not_analysed"]
            continue
        st = np.stack([s["ST"] for s in specs])  # [member x scale x level]
        freqs = specs[0]["freqs"]
        if opt["wave_match"] == "cospectrum":
            co = sum(np.abs(st[a] * np.conj(st[b])) for a, b in pairs)
            peak = choose(co)
            found = co[peak, level] > 0
            voices = st[:, peak, level]  # [member x level]
            m = np.where(found, freqs[peak], np.nan)
        else:  # each profile's own dominant voice; wavelengths must agree
            own = np.stack([choose(np.abs(s)) for s in st])  # [member x level]
            voices = np.take_along_axis(st, own[:, None, :], axis=1)[:, 0, :]
            found = (np.abs(voices) > 0).all(axis=0)
            with np.errstate(divide="ignore"):
                lam = 1 / freqs[own]
            spread = lam.max(axis=0) - lam.min(axis=0)
            out["wavelength_spread"][g] = np.where(found, spread, np.nan)
            m = np.where(found, 1 / lam.mean(axis=0), np.nan)  # mean wavelength
            flag[g, found & (spread > opt["max_wavelength_difference_km"])] |= \
                INCONSISTENT
        flag[g, ~found] |= _BIT["no_peak"]
        amp = np.abs(voices)
        out["amplitude_voice"][g] = np.where(found, amp, np.nan).T
        with np.errstate(divide="ignore"):
            out["amplitude_covarying"][g] = np.where(
                found, np.exp(np.mean(np.log(amp), axis=0)), np.nan)
        out["amplitude_covarying_max"][g] = np.where(found, np.max(
            [np.sqrt(amp[a] * amp[b]) for a, b in pairs], axis=0), np.nan)
        out["amplitude_voice_max"][g] = np.where(found, amp.max(axis=0), np.nan)
        out["wavenumber_level"][g] = m
        phi = np.angle(voices).astype(np.float64)
        out["phase"][g] = np.where(found, phi, np.nan).T

        # the horizontal wavevector at each level
        for j in np.flatnonzero(found):
            res = _solve(phi[:, j], x[:, j], y[:, j], subsets, sigma_p)
            if res is None:
                flag[g, j] |= ILL_CONDITIONED
                continue
            k_e, k_n, sk, sl, skh, wrapped, small, residual, sub = res
            out["wavenumber_east"][g, j], out["wavenumber_north"][g, j] = k_e, k_n
            out["wavenumber_east_uncertainty"][g, j] = sk
            out["wavenumber_north_uncertainty"][g, j] = sl
            out["wavenumber_horizontal_uncertainty"][g, j] = skh
            out["unwrapped_baselines"][g, j] = wrapped
            if small < opt["min_phase_cycles"]:
                flag[g, j] |= _BIT["phase_difference_too_small"]
            if subsets:
                out["fit_residual"][g, j] = residual
                keep = np.array([ok[j] for ok in sub_ok])
                out["wavenumber_east_subsets"][g, j] = np.where(keep, sub[:, 0],
                                                                np.nan)
                out["wavenumber_north_subsets"][g, j] = np.where(keep, sub[:, 1],
                                                                 np.nan)
                if opt["max_residual_deg"] is not None and \
                        residual > opt["max_residual_deg"]:
                    flag[g, j] |= INCONSISTENT
    out["time"] = times
    out["wave_flag"] = flag
    say(f"    {len(cache)} profiles transformed in {perf_counter() - began:.1f} s")
    return out, groups


def resolve_group_options(given):
    """Selection and analysis options of limb_triplets, defaults by mode."""
    analysis = {k: given.pop(k, v) for k, v in ANALYSIS_OPTIONS.items()}
    if analysis["wave_match"] not in WAVE_MATCHES:
        raise ValueError(f"wave_match is {analysis['wave_match']!r}; use "
                         f"{' or '.join(map(repr, WAVE_MATCHES))}.")
    if not float(analysis["max_wavelength_difference_km"]) >= 0:
        raise ValueError("max_wavelength_difference_km must be 0 or more.")
    for key in ("phase_error_deg", "mixed_phase_error_deg"):
        if not float(analysis[key]) >= 0:
            raise ValueError(f"{key} must be 0 or more.")
    if given.get("groups") is not None:
        for key, value in _recorded_selection(given["groups"], given).items():
            given.setdefault(key, value)
        given["groups"] = np.asarray(given["groups"])
    sel = _group_options({k: given.pop(k, v) for k, v in GROUP_OPTIONS.items()})
    return {**sel, **analysis}


# supporting functions


def _recorded_selection(groups, given):
    """The options that find_profile_groups recorded on the groups it returned (its
    ``selection`` attribute); empty for groups without it (a list, plain array)."""
    text = getattr(groups, "attrs", {}).get("selection")
    if text is None:
        return {}
    recorded = json.loads(text)
    del recorded["groups"]
    spacing = recorded["min_separation_km"]
    if (isinstance(spacing, str) and spacing != "schmidt16"
            and given.get("min_separation_km") is None):
        raise ValueError("groups were selected with a function as min_separation_km, "
                         "which they do not carry: give min_separation_km again.")
    return recorded


def _group_options(opt):
    opt = dict(opt)
    if opt["select"] not in SELECTS:
        raise ValueError(f"select is {opt['select']!r}; use "
                         f"{' or '.join(map(repr, SELECTS))}.")
    mode = SELECTS.index(opt["select"])
    for key, defaults in MODE_DEFAULTS.items():
        if opt[key] is None:
            opt[key] = defaults[mode]
    size = opt["group_size"]
    if isinstance(size, bool) or int(size) != size or size < 3:
        raise ValueError(f"group_size is {size!r}; it must be a whole number, 3 "
                         "or more.")
    opt["group_size"] = int(size)
    if opt["select"] == "anchor" and opt["group_size"] > 4:
        raise ValueError("select='anchor' makes groups of 3 or 4.")
    for key in ("max_distance_km", "max_time_s"):
        if not float(opt[key]) > 0:
            raise ValueError(f"{key} must be above 0.")
        opt[key] = float(opt[key])
    ms = opt["min_separation_km"]
    if not (ms == "schmidt16" or callable(ms) or (np.ndim(ms) == 0
                                                   and float(ms) >= 0)):
        raise ValueError("min_separation_km must be a number (km), a function of "
                         "latitude or 'schmidt16'.")
    if not 0 <= float(opt["min_angle_deg"]) < 60:
        raise ValueError("min_angle_deg must be in [0, 60): no triangle has a "
                         "smallest angle above 60.")
    return opt


def _min_separation_function(opt):
    ms = opt["min_separation_km"]
    if ms == "schmidt16":
        return schmidt16_min_separation
    if callable(ms):
        return lambda lat: np.asarray(ms(lat), float)
    return lambda lat: np.full(np.shape(lat), float(ms))


def _jsonable(opt):
    out = {}
    for k, v in opt.items():
        if callable(v):
            v = getattr(v, "__name__", "function")
        elif isinstance(v, np.ndarray):
            v = "array"
        out[k] = v
    return out


def _seconds(time):
    """datetime64 -> float seconds (NaN for NaT)."""
    t = np.asarray(time)
    if np.issubdtype(t.dtype, np.datetime64):
        sec = (t - np.datetime64("1970-01-01", "us")) / np.timedelta64(1, "us") / 1e6
        return np.where(np.isnat(t), np.nan, sec)
    return np.asarray(t, float)


def _mean_time(times):
    """Mean of datetime64 [member x level] over members (NaT if any is NaT)."""
    base = times[0]
    offs = (times - base) / np.timedelta64(1, "us")
    mean = np.mean(offs, axis=0)
    good = np.isfinite(mean) & ~np.isnat(times).any(axis=0)
    result = np.full(base.shape, np.datetime64("NaT", "us"), dtype=times.dtype)
    result[good] = base[good] + np.round(mean[good]).astype("timedelta64[us]")
    return result


def _centroid(lat, lon):
    """Mean of unit vectors over the first axis, degrees."""
    p, q = np.deg2rad(lat), np.deg2rad(lon)
    x = np.mean(np.cos(p) * np.cos(q), axis=0)
    y = np.mean(np.cos(p) * np.sin(q), axis=0)
    z = np.mean(np.sin(p), axis=0)
    return np.rad2deg(np.arctan2(z, np.hypot(x, y))), np.rad2deg(np.arctan2(y, x))


def _triangle_min_angle(x, y):
    """Smallest interior angle (degrees) of triangles with vertices x, y
    [3 x ...]; NaN for a degenerate one."""
    sides = []
    for a, b in ((1, 2), (0, 2), (0, 1)):
        sides.append(np.hypot(x[a] - x[b], y[a] - y[b]))
    a, b, c = sides
    with np.errstate(invalid="ignore", divide="ignore"):
        angles = [np.arccos(np.clip((b * b + c * c - a * a) / (2 * b * c), -1, 1)),
                  np.arccos(np.clip((a * a + c * c - b * b) / (2 * a * c), -1, 1))]
        angles.append(np.pi - angles[0] - angles[1])
    return np.rad2deg(np.min(angles, axis=0))


def _best_angle(x, y):
    """Smallest interior angle of a triplet, or of the best triangle of a group
    of 4+; x, y [member x ...]."""
    best = None
    for tri in itertools.combinations(range(x.shape[0]), 3):
        a = _triangle_min_angle(x[list(tri)], y[list(tri)])
        best = a if best is None else np.fmax(best, a)
    return best


def _solve(phi, x, y, subsets, sigma_p):
    """(k, l) km^-1 from the phases phi (rad) of members at x, y (km).

    Triplet: of the solutions that fit the phases (each difference to member 0
    up to whole cycles), the one with the smallest |k| (no reference profile is
    preferred). Groups of 4+: of the triplet solutions (every subset) with a misfit
    up to MAX_CANDIDATE_MISFIT_DEG (all of them if none has), the one with the
    fewest member pairs wrapped past pi, then the smallest misfit, refined by least
    squares; residual = rms phase misfit over
    all pairs, degrees. Returns None for collinear members, else (k, l, sigma k,
    sigma l, sigma |k|, number of member pairs whose phase change passes pi,
    largest phase change in cycles, residual, subset solutions [subset x 2]).
    """
    if subsets:
        subs = np.full((len(subsets), 2), np.nan)
        for s, tri in enumerate(subsets):
            r = _triplet(phi[list(tri)], x[list(tri)], y[list(tri)])
            if r is not None:
                subs[s] = r
        # solutions that do not fit the whole group last; then the fewest baselines
        # wrapped (with 4+ members an alias with a short wavelength can fit any
        # phases); then the smallest misfit
        limit = np.deg2rad(MAX_CANDIDATE_MISFIT_DEG)
        best, best_key = None, (np.inf, np.inf, np.inf)
        for cand in subs:
            if not np.isfinite(cand).all():
                continue
            misfit = _residual(cand, phi, x, y)
            key = (misfit > limit, _n_wrapped(cand, x, y), misfit)
            if key < best_key:
                best, best_key = cand, key
        if best is None:
            return None
        # least squares on the differences to member 0, unwrapped to the candidate
        dx, dy = x[1:] - x[0], y[1:] - y[0]
        pred = 2 * np.pi * (best[0] * dx + best[1] * dy)
        d = pred + _wrap(phi[1:] - phi[0] - pred)
        a = 2 * np.pi * np.column_stack([dx, dy])
        kl = np.linalg.lstsq(a, d, rcond=None)[0]
        residual = np.rad2deg(_residual(kl, phi, x, y))
    else:
        kl = _triplet(phi, x, y)
        if kl is None:
            return None
        subs, residual = None, np.nan
    # wrapping and size of the phase changes the solution implies
    wrapped = _n_wrapped(kl, x, y)
    small = np.max(np.abs(_changes(kl, x, y))) / (2 * np.pi)
    # 1-sigma from an independent phase error per member [C-R16]
    design = np.column_stack([np.ones(phi.size), 2 * np.pi * x, 2 * np.pi * y])
    try:
        cov = sigma_p ** 2 * np.linalg.inv(design.T @ design)
    except np.linalg.LinAlgError:
        return None
    sk, sl = np.sqrt(cov[1, 1]), np.sqrt(cov[2, 2])
    kh = np.hypot(*kl)
    with np.errstate(invalid="ignore", divide="ignore"):
        skh = np.sqrt(max(kl[0] ** 2 * cov[1, 1] + kl[1] ** 2 * cov[2, 2]
                          + 2 * kl[0] * kl[1] * cov[1, 2], 0)) / kh
    return kl[0], kl[1], sk, sl, skh, wrapped, small, residual, subs


def _triplet(phi, x, y):
    """Smallest-|k| (k, l) fitting three phases; None if collinear."""
    b = 2 * np.pi * np.array([[x[1] - x[0], y[1] - y[0]],
                              [x[2] - x[0], y[2] - y[0]]])
    if not np.isfinite(b).all() or not np.isfinite(phi).all():
        return None
    det = np.linalg.det(b)
    if abs(det) < 1e-9 * (np.abs(b).max() ** 2 + 1e-300):
        return None
    inv = np.linalg.inv(b)
    d = _wrap(np.array([phi[1] - phi[0], phi[2] - phi[0]]))
    base = inv @ d
    step = inv * 2 * np.pi  # columns: one more cycle on baseline 1 or 2
    best, size = base, np.hypot(*base)
    for n1, n2 in itertools.product((-2, -1, 0, 1, 2), repeat=2):
        cand = base + step[:, 0] * n1 + step[:, 1] * n2
        s = np.hypot(*cand)
        if s < size - 1e-15:
            best, size = cand, s
    return best


def _changes(kl, x, y):
    """Phase change (rad) the wavevector implies over every member pair."""
    return np.array([2 * np.pi * (kl[0] * (x[b] - x[a]) + kl[1] * (y[b] - y[a]))
                     for a, b in itertools.combinations(range(x.size), 2)])


def _n_wrapped(kl, x, y):
    """Member pairs whose implied phase change exceeds pi."""
    return int(np.count_nonzero(np.abs(_changes(kl, x, y)) > np.pi * (1 + 1e-9)))


def _residual(kl, phi, x, y):
    """rms over all pairs of the wrapped misfit of phase differences, rad."""
    r = []
    for a, b in itertools.combinations(range(phi.size), 2):
        pred = 2 * np.pi * (kl[0] * (x[b] - x[a]) + kl[1] * (y[b] - y[a]))
        r.append(_wrap(phi[b] - phi[a] - pred))
    return float(np.sqrt(np.mean(np.square(r))))


def _wrap(a):
    return np.mod(np.asarray(a) + np.pi, 2 * np.pi) - np.pi


def _instrument_names(d):
    n = d.sizes["profile"]
    if "instrument" in d.data_vars or "instrument" in d.coords:
        return np.asarray(d["instrument"].values).astype(str).reshape(n)
    name = d.attrs.get("instrument")
    if not name:
        raise ValueError("combine_profiles: a Dataset has no instrument attribute "
                         "or variable.")
    return np.full(n, str(name))


def _instruments(ds):
    if "instrument" not in ds:
        raise ValueError("select='anchor' needs an 'instrument' variable on "
                         "profile: combine instruments with combine_profiles.")
    return np.asarray(ds["instrument"].values).astype(str)


def _reference_positions(ds, height_km):
    """lat, lon (degrees) and time (s) of each profile at the level nearest
    height_km, or at the first level that has all three."""
    dims = ("profile", "level")
    lat = np.asarray(ds["latitude"].transpose(*dims).values, float)
    lon = np.asarray(ds["longitude"].transpose(*dims).values, float)
    t = _seconds(ds["time"].transpose(*dims).values)
    alt = np.asarray(ds["altitude"].transpose(*dims).values, float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        row = np.nanmedian(alt, axis=0)
    order = np.argsort(np.abs(row - height_km), kind="stable")
    ok = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(t)
    ok_sorted = ok[:, order]
    first = np.argmax(ok_sorted, axis=1)
    col = order[first]
    rows = np.arange(lat.shape[0])
    has = ok_sorted[rows, first]

    def pick(a):
        return np.where(has, a[rows, col], np.nan)
    return pick(lat), pick(lon), pick(t)


def _points(lat, lon, t_s, distance, time):
    """4-D coordinates (km) in which both limits become one radius."""
    p, q = np.deg2rad(lat), np.deg2rad(lon)
    xyz = EARTH_RADIUS_KM * np.column_stack([np.cos(p) * np.cos(q),
                                             np.cos(p) * np.sin(q), np.sin(p)])
    t0 = np.nanmin(t_s) if np.isfinite(t_s).any() else 0.0
    return np.column_stack([xyz, (t_s - t0) * distance / time])


def _close(lat, lon, t_s, i, j, opt):
    """True where profiles i, j (arrays) are within both limits."""
    with np.errstate(invalid="ignore"):
        return ((haversine(lat[i], lon[i], lat[j], lon[j]) <= opt["max_distance_km"])
                & (np.abs(t_s[i] - t_s[j]) <= opt["max_time_s"]))


def _cluster(lat, lon, t_s, opt):
    """Every set of group_size profiles, all pairs within the limits."""
    good = np.flatnonzero(np.isfinite(lat) & np.isfinite(lon) & np.isfinite(t_s))
    size = opt["group_size"]
    if good.size < size:
        return np.zeros((0, size), dtype=np.int64)
    tree = cKDTree(_points(lat[good], lon[good], t_s[good], opt["max_distance_km"],
                           opt["max_time_s"]))
    raw = tree.query_pairs(np.sqrt(2) * opt["max_distance_km"] * 1.001,
                           output_type="ndarray")
    if raw.size == 0:
        return np.zeros((0, size), dtype=np.int64)
    i, j = good[raw[:, 0]], good[raw[:, 1]]
    keep = _close(lat, lon, t_s, i, j, opt)
    i, j = np.minimum(i[keep], j[keep]), np.maximum(i[keep], j[keep])
    nbrs = {}
    for a, b in zip(i.tolist(), j.tolist()):
        nbrs.setdefault(a, set()).add(b)
        nbrs.setdefault(b, set()).add(a)
    found = []

    def extend(clique, cands):
        if len(clique) == size:
            found.append(clique)
            return
        for c in sorted(cands):
            if c > clique[-1]:
                extend(clique + [c], cands & nbrs[c])
    for a in sorted(nbrs):
        extend([a], {b for b in nbrs[a] if b > a})
    return np.array(found, dtype=np.int64).reshape(-1, size)


def _anchor(lat, lon, t_s, instrument, opt):
    """Each non-track profile with its nearest track profile and that profile's
    neighbours along the track (Alexander 2015)."""
    track_name = opt["track_instrument"]
    names = [str(n) for n in dict.fromkeys(instrument)]
    if track_name is None:
        others = [n for n in names if n.upper() != "GNSS"]
        if len(others) != 1:
            raise ValueError("select='anchor': give track_instrument (the "
                             f"fixed-track one of {names}).")
        track_name = others[0]
    if track_name not in names:
        raise ValueError(f"track_instrument {track_name!r} has no profiles in this "
                         f"Dataset, which holds {names}: no data on the days loaded, "
                         "or a misspelt name.")
    ok = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(t_s)
    track = np.flatnonzero((instrument == track_name) & ok)
    anchors = np.flatnonzero((instrument != track_name) & ok)
    size = opt["group_size"]
    if track.size < 2 or anchors.size == 0:
        return np.zeros((0, size), dtype=np.int64)
    track = track[np.argsort(t_s[track], kind="stable")]  # along the track
    pts = _points(np.concatenate([lat[track], lat[anchors]]),
                  np.concatenate([lon[track], lon[anchors]]),
                  np.concatenate([t_s[track], t_s[anchors]]),
                  opt["max_distance_km"], opt["max_time_s"])
    tree = cKDTree(pts[:track.size])
    # candidates within both limits (the 4-D query weighs time in), then the
    # nearest in distance alone, as Alexander (2015)
    _, near = tree.query(pts[track.size:], k=min(16, track.size),
                         distance_upper_bound=np.sqrt(2) * opt["max_distance_km"]
                         * 1.001)
    near = near.reshape(anchors.size, -1)
    found = []
    for a, row in zip(anchors, near):
        row = row[row < track.size]
        if row.size == 0:
            continue
        cand = track[row]
        ok = _close(lat, lon, t_s, np.full(cand.size, a), cand, opt)
        if not ok.any():
            continue
        dist = haversine(lat[a], lon[a], lat[cand], lon[cand])
        n = row[ok][np.argmin(dist[ok])]
        c = track[n]
        side = []
        for m in (n - 1, n + 1):
            if 0 <= m < track.size:
                side.append(track[m])
        # (a repeated track profile is not its own neighbour)
        side = [s for s in side if _close(lat, lon, t_s, np.array([s, s]),
                                          np.array([a, c]), opt).all()
                and haversine(lat[s], lon[s], lat[c], lon[c]) > 0]
        if size == 3:
            found += [[a, c, s] for s in side]
        elif len(side) == 2:
            found.append([a, side[0], c, side[1]])
    return np.array(found, dtype=np.int64).reshape(-1, size)


def _screen(cand, lat, lon, opt):
    """Groups passing the separation and angle limits at the reference height,
    and (reuse=False) disjoint, best smallest angle first."""
    size = opt["group_size"]
    if cand.shape[0] == 0:
        return cand.reshape(0, size), np.zeros(0)
    min_sep = _min_separation_function(opt)
    clat, clon = _centroid(lat[cand].T, lon[cand].T)
    dist = haversine(clat[None], clon[None], lat[cand].T, lon[cand].T)
    az = np.deg2rad(azimuth(clat[None], clon[None], lat[cand].T, lon[cand].T))
    x, y = dist * np.sin(az), dist * np.cos(az)
    angle = _best_angle(x, y)
    smallest = np.full(cand.shape[0], np.inf)
    for a, b in itertools.combinations(range(size), 2):
        smallest = np.minimum(smallest, haversine(lat[cand[:, a]], lon[cand[:, a]],
                                                  lat[cand[:, b]], lon[cand[:, b]]))
    with np.errstate(invalid="ignore"):
        keep = (angle >= opt["min_angle_deg"]) & (smallest >= min_sep(clat))
    cand, angle = cand[keep], angle[keep]
    order = np.argsort(-angle, kind="stable")
    cand, angle = cand[order], angle[order]
    if not opt["reuse"]:
        used = set()
        pick = []
        for g, members in enumerate(cand.tolist()):
            if used.isdisjoint(members):
                pick.append(g)
                used.update(members)
        cand, angle = cand[pick], angle[pick]
    return cand, angle
