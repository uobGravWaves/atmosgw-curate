"""
Nadir sounders (AIRS): the cross-track scan geometry, the vertical kernels
and the measurements of a native swath.

Inputs and outputs
------------------
``swath_measurements(obs, char, line_of_sight=None)`` -> ``(dims, out, extra,
rule)``, used by ``plan.make_plan`` for observations of format "swath"
(``load_nadir_sounders``, native pixels): ``dims`` the observations' own,
(``along_track``, ``cross_track``, ``level``) for 3-D or (..., ``channel``) for
2-D; ``out`` the plan's per-measurement arrays (as ``plan.make_plan``);
``extra`` the further plan variables and attributes below; ``rule`` the
line-of-sight rule used. A 2-D swath must have ``channel_name``; a channel
without a kernel (AIRS "8mu") is refused: load the others with
``load_nadir_sounders(..., channels=[...])``.

Plan contents for "along_line_of_sight" kernels: ``vertical_viewing_angle``
beta (degree, 0-90), ``sigma_x`` across track (along the look direction),
``sigma_y`` along track; for a "gaussian" kernel (3-D) ``sigma_z`` (km); for a
"tabulated" kernel (2-D) ``sigma_z`` NaN, ``kernel_index`` (int, the channel's
row of ``kernel_table``) and ``kernel_coefficients`` (..., ``kernel_region``),
with the weighting functions ``kernel_table`` (``kernel_channel``,
``kernel_region``, ``kernel_altitude``; km). ``altitude`` is the level's (3-D)
or the kernel's median height (2-D), ``pressure`` its standard-atmosphere
pressure. Attributes ``vertical_kernel``, ``kernel``, ``slant`` ("spherical";
"flat", the older MATLAB shear before Model-Sampling 42bf4c2, is private)
and ``altitude_range_km``.

Geometry, for scan position i (1-based: ``cross_track`` index + 1) and the
characterisation's ``[scan]`` (``positions``, ``centre_position`` c,
``step_degrees`` s, ``orbit_height_km`` H) on a sphere of radius R = 6371 km:

- ``zenith_angle(i, scan)``: theta = s (i - c), the scan angle at the satellite;
  zeta = asin((R + H) / R sin theta) (signed, degree), the zenith angle of the
  line of sight at the footprint (sine rule; oif_airs.m). beta = |zeta|.
- ``slant_range(zeta, scan)``: L = (R + H) cos theta - R cos zeta (km; oif_airs.m).
- ``footprint_fwhm(i, char)`` -> ``(along, across)`` the look direction (km):
  across = F_across L / H, along = F_along L / (H cos beta), F the nadir FWHMs
  of ``[widths_fwhm_km]`` (oif_airs.m: 13.5 km, 22.3 x 40.9 km at the edge).
- ``look_azimuth(lat, lon, scan)``: alpha, the bearing (degree, [0, 360)) at
  each footprint of the great circle away from the sub-satellite point, taken
  as the midpoint of positions floor(c) and ceil(c) of the same scan (the
  satellite position is not in the files).
- ``slant_offset(z, beta, flat=False)``: horizontal distance (km, on the
  ground) from the footprint, towards the satellite, of the point of the line
  of sight at altitude z (km): s solves |r| = R + z on the straight line from
  the ground footprint, s = (2 R z + z^2) / (R cos beta + sqrt(R^2 cos^2 beta +
  2 R z + z^2)), and the distance is R atan2(s sin beta, R + s cos beta).
  ``flat=True``: z tan(beta), the older MATLAB shear (``sampling_core_v3.m``
  before 42bf4c2, lines 664-671), 0.82 km more at 40 km for beta 56.9 degrees;
  42bf4c2 traces the same spherical line.

Kernels:

- ``fwhm_from_table(table, day_of_year, latitude, day, altitude, nearest=False)``:
  the 3-D vertical FWHM (km), bilinear in day of year (cyclic) and latitude
  (end values held), the day or night retrieval, linear in altitude, NaN
  outside the table's altitudes. ``nearest=True`` takes the nearest cell
  (first on ties) as ``airs_resolution.m`` (format 3) does; that gives steps
  in the sampled field at every multiple of 10 degrees latitude (cell edges).
- ``blend_coefficients(latitude, day_of_year, kernels, regions)`` -> (..., R):
  the 2-D kernel at a footprint as a combination of the R regional kernels of
  its channel (``airs_resolution.m`` format 4): latitude weights polar
  max(sin(|2 phi| - 90), 0), midlatitudes max(sin |2 phi|, 0), tropics
  max(cos 2 phi, 0), at the nearest 0.1 degree, normalised; the polar kernel is
  (1 - T) K_DJF + T K_JJA divided by its sum, T the seasonal taper (0 in
  Dec-Feb, 1 in Jun-Aug, linear in Mar-May and Sep-Nov, day of year 1-365, the
  calendar of a non-leap year), K_JJA the "PolarSummer" kernel north of the
  equator and "PolarWinter" south of it; the other two kernels are used as
  stored (not normalised: their sums are 0.93-0.96, as the MATLAB).
- ``median_altitude(coefficients, index, table)``: the first height of
  0:0.5:100 km where the cumulative kernel reaches half its total (oif_airs_2d.m).
- ``slant_setup(plan, fine_grid)`` and ``vertical_weights`` / ``supports``:
  the engine's view of a plan: nz nodes evenly spaced over
  ``altitude_range_km``, shared by every measurement; a Gaussian (3-D) or the
  blended table (2-D, linear in altitude, 0 outside it) at those nodes, cut at
  +/- ``extent_sigma`` sigma (Gaussian), normalised over the nodes kept.

Science
-------
The look direction is from the instrument to the footprint (D2', decided by
the maintainer 2026-12-04): alpha its horizontal bearing at the footprint,
beta its angle from the local downward vertical. The blob frame is the usual
one (x along alpha, so across track for AIRS; y across it). An
"along_line_of_sight" kernel's node at altitude z lies on the line of sight:
moved ``slant_offset(z, beta)`` along -x (towards the satellite), traced as a
straight line in spherical geometry (D1b). Altitudes are standard-atmosphere
km (as the limb sampler, quirks K5), heights above the footprint, which is at
0 km. The single-point value (``temperature_simple``) is the model at the
footprint and the centre pressure, without the slant (as MATLAB's TSimple).
3-D day/night: ``atmosgw.curate.solar.day_retrieval`` (solar zenith angle <
96 degrees). Day of year: the footprint's date (1 on 1 January).

Origin
------
Port of the geometry of ``CreateTracks/oif_airs.m`` and ``oif_airs_2d.m``
(Model-Sampling, the user's copy fixed 2026-12-02) and of ``airs_resolution.m``
formats 3 and 4 (MatlabFunctions); per footprint (latitude, day of year,
day/night) where the MATLAB uses one value per granule or a 1-degree band
and the most common kernel of each row. The spherical slant, alpha and beta at
the footprint, and the shared vertical grid are new.

Validation
----------
``tests/sample/test_nadir.py``: geometry numbers, the format-4 blend against an
independent computation, analytic waves through the slanted blob, the native
chain through ``grid_nadir_sounders(..., like=)``.

Status
------
New and preliminary (AIRS stages 1 and 2). AI-written (Claude); not yet reviewed
line by line. Compared with the MATLAB on three ERA5 granules
(docs/sample/validation.md).

Usage
-----
>>> from atmosgw.sample.nadir import zenith_angle
>>> scan = {"centre_position": 45.5, "step_degrees": 1.1, "orbit_height_km": 705.0}
>>> round(float(zenith_angle(1, scan)), 2)
-56.89

Change log
----------
2026/12/04 [Claude] first version (AIRS stage 1)
2026/12/04 [Claude] 3-D widths bilinear in day of year and latitude (no 10-degree seams)
"""

from typing import NamedTuple

import numpy as np
import xarray as xr

from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.geodesy import EARTH_RADIUS_KM, azimuth, haversine, km2deg, reckon
from atmosgw.curate.solar import day_retrieval
from atmosgw.sample.blob import DEFAULT_EXTENT_SIGMA, fwhm_to_sigma
from atmosgw.sample.characterisation import table_path

R = EARTH_RADIUS_KM
DEFAULT_ALTITUDE_RANGE_KM = (0.0, 100.0)
MEDIAN_GRID_KM = np.arange(0.0, 100.25, 0.5)  # oif_airs_2d.m's ZScale


class Slant(NamedTuple):
    """The engine's view of an along-line-of-sight plan (``slant_setup``)."""
    altitude: np.ndarray  # (nz,) km, the shared vertical nodes
    kernel: str  # "gaussian" or "tabulated"
    table: np.ndarray  # tabulated: (channels, regions, nz) on the nodes; else None
    index: np.ndarray  # tabulated: (n,) kernel_index of every measurement
    coefficients: np.ndarray  # tabulated: (n, regions)
    flat: bool  # MATLAB's flat shear instead of the spherical line


# geometry


def zenith_angle(position, scan):
    """Signed zenith angle (degree) of the line of sight at the footprint."""
    theta = np.deg2rad(scan["step_degrees"] * (np.asarray(position, float)
                                               - scan["centre_position"]))
    ratio = (R + scan["orbit_height_km"]) / R
    return np.rad2deg(np.arcsin(ratio * np.sin(theta)))


def slant_range(zeta, scan):
    """Distance (km) from the satellite to the footprint."""
    h = scan["orbit_height_km"]
    zeta = np.deg2rad(np.asarray(zeta, float))
    theta = np.arcsin(R / (R + h) * np.sin(zeta))
    return (R + h) * np.cos(theta) - R * np.cos(zeta)


def footprint_fwhm(position, char):
    """FWHM (km) along and across the look direction at scan positions."""
    scan = char["scan"]
    zeta = zenith_angle(position, scan)
    growth = slant_range(zeta, scan) / scan["orbit_height_km"]
    widths = char["widths_fwhm_km"]
    across = float(widths["across"]) * growth
    along = float(widths["along"]) * growth / np.cos(np.deg2rad(zeta))
    return along, across


def look_azimuth(lat, lon, scan):
    """alpha (degree) at every footprint of (along, cross) arrays."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    a = int(np.floor(scan["centre_position"])) - 1
    b = int(np.ceil(scan["centre_position"])) - 1
    half = km2deg(np.asarray(haversine(lat[:, a], lon[:, a], lat[:, b], lon[:, b]))
                  / 2.0)
    nadir_lat, nadir_lon = reckon(lat[:, a], lon[:, a], half,
                                  azimuth(lat[:, a], lon[:, a], lat[:, b], lon[:, b]))
    towards = azimuth(lat, lon, np.asarray(nadir_lat)[:, None],
                      np.asarray(nadir_lon)[:, None])
    return np.mod(np.asarray(towards) + 180.0, 360.0)


def slant_offset(z_km, beta_deg, flat=False):
    """Horizontal distance (km) of the line of sight from the footprint at
    altitude z, towards the satellite (see the module docstring)."""
    z = np.asarray(z_km, float)
    beta = np.deg2rad(np.asarray(beta_deg, float))
    if flat:
        return z * np.tan(beta)
    c = R * np.cos(beta)
    s = (2 * R * z + z * z) / (c + np.sqrt(c * c + 2 * R * z + z * z))
    return R * np.arctan2(s * np.sin(beta), R + s * np.cos(beta))


# kernels


def read_fwhm_table(path):
    """The 3-D resolution table (``characterisations/airs-3d-resolution.nc``)."""
    with xr.open_dataset(path) as ds:
        return {name: ds[name].values.astype(float) for name in
                ("vertical_resolution", "day_of_year", "latitude", "day", "altitude")}


def fwhm_from_table(table, day_of_year, latitude, day, altitude, nearest=False):
    """3-D vertical FWHM (km): footprint arrays (any shape S) and the level
    altitudes (L,) -> S + (L,). Bilinear in day of year (cyclic, 365 days)
    and latitude (end values held beyond the table); ``nearest=True``: the
    nearest cell, as airs_resolution.m (for the MATLAB comparison)."""
    day = np.asarray(day, float)
    i_day = _nearest(table["day"], np.where(np.isfinite(day), day, 0.0))
    res = table["vertical_resolution"]
    if nearest:
        i_doy = _nearest(table["day_of_year"], day_of_year)
        i_lat = _nearest(table["latitude"], latitude)
        profile = res[i_doy, i_lat, i_day]  # S + (Z,)
    else:
        (d0, d1), fd = _cyclic_bracket(table["day_of_year"], day_of_year, 365.0)
        (l0, l1), fl = _bracket(table["latitude"], latitude)
        fd, fl = fd[..., None], fl[..., None]
        profile = ((1 - fd) * ((1 - fl) * res[d0, l0, i_day] + fl * res[d0, l1, i_day])
                   + fd * ((1 - fl) * res[d1, l0, i_day] + fl * res[d1, l1, i_day]))
    profile = np.where(np.isfinite(day)[..., None], profile, np.nan)
    z = table["altitude"]
    altitude = np.asarray(altitude, float)
    j = np.clip(np.searchsorted(z, altitude, side="right") - 1, 0, z.size - 2)
    f = (altitude - z[j]) / (z[j + 1] - z[j])
    out = (1.0 - f) * profile[..., j] + f * profile[..., j + 1]
    inside = (altitude >= z[0]) & (altitude <= z[-1])
    return np.where(inside, out, np.nan)


def read_kernel_table(path):
    """The 2-D weighting functions (``characterisations/airs-2d-kernels.nc``)."""
    with xr.open_dataset(path) as ds:
        return {"kernel": ds["kernel"].values.astype(float),
                "channel": [str(c) for c in ds["channel"].values],
                "region": [str(r) for r in ds["region"].values],
                "altitude": ds["altitude"].values.astype(float)}


def seasonal_taper():
    """airs_resolution.m's taper T by day of year 1-365 (index 0 is day 1)."""
    taper = np.zeros(365)
    taper[59:151] = np.linspace(0.0, 1.0, 92)  # 1 March - 31 May
    taper[151:243] = 1.0  # June - August
    taper[243:334] = np.linspace(1.0, 0.0, 91)  # 1 September - 30 November
    return taper


def blend_coefficients(latitude, day_of_year, kernels, regions):
    """Coefficients (..., R) of the R regional kernels ``kernels`` (R, Z) of
    one channel, named ``regions`` (see the module docstring)."""
    latitude = np.asarray(latitude, float)
    q = (latitude + 90.0) / 0.1
    grid_lat = -90.0 + 0.1 * np.clip(np.ceil(q - 0.5), 0, 1800)  # nearest, first
    two = np.deg2rad(2.0 * grid_lat)
    weights = np.stack([np.maximum(np.sin(np.abs(two) - np.pi / 2), 0.0),
                        np.maximum(np.sin(np.abs(two)), 0.0),
                        np.maximum(np.cos(two), 0.0)], axis=-1)
    weights /= weights.sum(axis=-1, keepdims=True)
    doy = np.clip(np.asarray(day_of_year, int), 1, 365)
    taper = seasonal_taper()[doy - 1]
    sums = np.sum(kernels, axis=1)
    winter, summer = regions.index("PolarWinter"), regions.index("PolarSummer")
    north = latitude > 0
    djf = np.where(north, winter, summer)
    jja = np.where(north, summer, winter)
    polar = weights[..., 0] / ((1 - taper) * sums[djf] + taper * sums[jja])
    out = np.zeros(latitude.shape + (len(regions),))
    for r in range(len(regions)):
        out[..., r] = (np.where(djf == r, (1 - taper) * polar, 0.0)
                       + np.where(jja == r, taper * polar, 0.0))
    out[..., regions.index("Midlatitudes")] = weights[..., 1]
    out[..., regions.index("Equatorial")] = weights[..., 2]
    return out


def on_altitudes(table, altitude):
    """The weighting functions (C, R, Z) at ``altitude`` (km): linear, 0
    outside the table (oif_airs_2d.m: NaN set to 0)."""
    z = table["altitude"]
    kernel = table["kernel"]
    out = np.empty(kernel.shape[:2] + (np.size(altitude),))
    for c in range(kernel.shape[0]):
        for r in range(kernel.shape[1]):
            out[c, r] = np.interp(altitude, z, kernel[c, r], left=0.0, right=0.0)
    return out


def median_altitude(coefficients, index, table):
    """Median height (km) of blended kernels: ``coefficients`` (n, R),
    ``index`` (n,) the channel; computed once per distinct kernel."""
    fine = on_altitudes(table, MEDIAN_GRID_KM)
    keys, inverse = np.unique(np.column_stack([index, coefficients]), axis=0,
                              return_inverse=True)
    medians = np.empty(keys.shape[0])
    for k, key in enumerate(keys):
        if not np.all(np.isfinite(key)):
            medians[k] = np.nan
            continue
        profile = key[1:] @ fine[int(key[0])]
        cumulative = np.cumsum(profile)
        medians[k] = MEDIAN_GRID_KM[np.argmax(cumulative >= cumulative[-1] / 2)]
    return medians[inverse.reshape(-1)]


# the measurements of a swath


def swath_measurements(obs, char, line_of_sight=None):
    """The plan's arrays for a native swath (see the module docstring)."""
    if char.get("vertical_kernel") != "along_line_of_sight":
        raise ValueError(f"characterisation {char['id']!r} is not for a nadir "
                         "sounder (vertical_kernel must be 'along_line_of_sight').")
    three_d = "altitude" in obs.variables
    main = "temperature" if three_d else "brightness_temperature"
    if main not in obs.variables or obs[main].dims[:2] != ("along_track",
                                                         "cross_track"):
        raise ValueError(f"the swath has no {main!r} on (along_track, cross_track, "
                         "...).")
    if three_d != (char["kernel"] == "gaussian"):
        raise ValueError(f"characterisation {char['id']!r} (kernel "
                         f"{char['kernel']!r}) is not for a "
                         f"{'3-D' if three_d else '2-D'} swath.")
    dims = obs[main].dims
    if len(dims) != 3:
        raise ValueError(f"{main!r} needs a {'level' if three_d else 'channel'} "
                         f"dimension; its dimensions are {dims}.")
    if char["line_of_sight"]["rule"] != "across_track":
        raise ValueError(f"a swath needs the line-of-sight rule 'across_track', not "
                         f"{char['line_of_sight']['rule']!r}.")
    scan = char["scan"]
    if obs.sizes["cross_track"] != scan["positions"]:
        raise ValueError(f"the swath has {obs.sizes['cross_track']} cross-track "
                         f"positions; {char['id']!r} scans {scan['positions']}.")
    shape = obs[main].shape
    lat = obs["latitude"].transpose(*dims[:2]).values.astype(float)
    lon = obs["longitude"].transpose(*dims[:2]).values.astype(float)
    time = obs["time"].transpose(*dims[:2]).values.astype("datetime64[us]")
    position = np.arange(1, shape[1] + 1)
    beta = np.abs(zenith_angle(position, scan))
    along, across = footprint_fwhm(position, char)
    if line_of_sight is None:
        alpha, rule = look_azimuth(lat, lon, scan), "across_track"
    else:
        alpha = np.broadcast_to(np.asarray(line_of_sight, float), shape[:2])
        rule = "across_track (replaced by the line_of_sight argument)"

    def full(a):  # (along, cross) or (cross,) -> the swath's shape
        a = np.asarray(a)
        a = np.broadcast_to(a, shape[:2]) if a.ndim < 2 else a
        return np.broadcast_to(a[..., None], shape).copy()

    doy = (time.astype("datetime64[D]") - time.astype("datetime64[Y]")).astype(
        "timedelta64[D]").astype(float) + 1.0
    doy = np.where(np.isnat(time), 1.0, doy).astype(int)
    out = {"latitude": full(lat), "longitude": full(lon), "time": full(time),
           "horizontal_viewing_angle": full(alpha),
           "vertical_viewing_angle": full(beta),
           "sigma_x": full(fwhm_to_sigma(along)),
           "sigma_y": full(fwhm_to_sigma(across))}
    extra = {"variables": {}, "attrs": {}}
    if three_d:
        altitude = obs["altitude"].values.astype(float)
        table = read_fwhm_table(table_path(char, char["widths_fwhm_km"]["vertical"]
                                           ["file"]))
        day = np.asarray(day_retrieval(time, lat, lon), float)
        day[np.isnat(time)] = np.nan
        out["altitude"] = np.broadcast_to(altitude, shape).copy()
        out["pressure"] = np.asarray(height_to_pressure(out["altitude"]), float)
        out["sigma_z"] = fwhm_to_sigma(fwhm_from_table(table, doy, lat, day,
                                                       altitude))
    else:
        out_2d = _tabulated(obs, char, lat, doy, shape)
        out.update(out_2d.pop("out"))
        extra = out_2d
    extra["attrs"].update(vertical_kernel="along_line_of_sight", kernel=char["kernel"],
                          slant="spherical")
    return dims, out, extra, rule


def _tabulated(obs, char, lat, doy, shape):
    """The 2-D kernels of a swath: plan arrays, variables and the table."""
    table = read_kernel_table(table_path(char, char["kernel_file"]))
    if "channel_name" not in obs.variables:
        raise ValueError("a 2-D swath needs 'channel_name' to choose the kernels.")
    names = [str(c) for c in obs["channel_name"].values]
    missing = [c for c in names if c not in table["channel"]]
    if missing:
        raise ValueError(f"no vertical kernel for the channel(s) {missing} in "
                         f"{char['kernel_file']} (kernels: {table['channel']}); load "
                         f"the others with load_nadir_sounders(..., channels="
                         f"{[c for c in names if c in table['channel']]}).")
    channel = np.array([table["channel"].index(c) for c in names])
    regions = table["region"]
    coefficients = np.empty(shape + (len(regions),))
    for k, c in enumerate(channel):
        coefficients[:, :, k] = blend_coefficients(lat, doy, table["kernel"][c],
                                                   regions)
    index = np.broadcast_to(channel, shape).copy()
    median = median_altitude(coefficients.reshape(-1, len(regions)),
                             index.reshape(-1), table).reshape(shape)
    dims = ("along_track", "cross_track", "channel")
    variables = {
        "kernel_index": (dims, index.astype(np.int64), {
            "long_name": "row of kernel_table (the channel's weighting functions)"}),
        "kernel_coefficients": (dims + ("kernel_region",), coefficients, {
            "long_name": "weights of the regional kernels (airs_resolution.m "
                         "format 4)"}),
        "kernel_table": (("kernel_channel", "kernel_region", "kernel_altitude"),
                         table["kernel"], {"units": "1"}),
        "kernel_altitude": (("kernel_altitude",), table["altitude"], {"units": "km"}),
        "kernel_channel_name": (("kernel_channel",), np.array(table["channel"])),
        "kernel_region_name": (("kernel_region",), np.array(regions)),
    }
    out = {"altitude": median,
           "pressure": np.asarray(height_to_pressure(median), float),
           "sigma_z": np.full(shape, np.nan)}
    return {"out": out, "variables": variables, "attrs": {}}


# the engine's view of a plan


def slant_setup(plan, fine_grid):
    """``Slant`` of an along-line-of-sight plan, with ``fine_grid[2]`` nodes."""
    low, high = (float(v) for v in plan.attrs.get("altitude_range_km",
                                                  DEFAULT_ALTITUDE_RANGE_KM))
    altitude = np.linspace(low, high, int(fine_grid[2]))
    kernel = plan.attrs.get("kernel", "gaussian")
    table = index = coefficients = None
    if kernel == "tabulated":
        dims = tuple(plan["latitude"].dims)
        table = on_altitudes({"altitude": plan["kernel_altitude"].values,
                              "kernel": plan["kernel_table"].values}, altitude)
        index = plan["kernel_index"].transpose(*dims).values.reshape(-1)
        coefficients = plan["kernel_coefficients"].transpose(
            *dims, "kernel_region").values.reshape(index.size, -1)
    return Slant(altitude, kernel, table, index, coefficients,
                 plan.attrs.get("slant", "spherical") == "flat")


def supports(slant, members, z_centre, sigma_z, extent_sigma=DEFAULT_EXTENT_SIGMA):
    """``(k0, k1)``: the nodes ``altitude[k0:k1]`` where each measurement's
    kernel may be non-zero (``members``: flat positions in the plan)."""
    z = slant.altitude
    if slant.kernel == "gaussian":
        k0 = np.searchsorted(z, z_centre - extent_sigma * sigma_z, side="left")
        k1 = np.searchsorted(z, z_centre + extent_sigma * sigma_z, side="right")
        bad = ~(np.isfinite(z_centre) & np.isfinite(sigma_z))
        return np.where(bad, 0, k0), np.where(bad, 0, k1)
    nonzero = slant.table != 0  # (C, R, nz)
    first = np.where(nonzero.any(-1), np.argmax(nonzero, axis=-1), z.size)
    last = np.where(nonzero.any(-1), z.size - np.argmax(nonzero[..., ::-1], axis=-1),
                    0)
    used = slant.coefficients[members] != 0
    channel = slant.index[members]
    k0 = np.where(used, first[channel], z.size).min(axis=1)
    k1 = np.where(used, last[channel], 0).max(axis=1)
    return k0, np.maximum(k1, k0)


def vertical_weights(slant, members, z_centre, sigma_z, extent_sigma, k0, k1):
    """Normalised weights (m, k1 - k0) of the nodes ``altitude[k0:k1]``."""
    z = slant.altitude[k0:k1]
    if slant.kernel == "gaussian":
        u = (z[None, :] - z_centre[:, None]) / sigma_z[:, None]
        w = np.where(np.abs(u) <= extent_sigma, np.exp(-0.5 * u * u), 0.0)
    else:
        w = np.einsum("mr,mrk->mk", slant.coefficients[members],
                      slant.table[slant.index[members], :, k0:k1])
    with np.errstate(invalid="ignore", divide="ignore"):
        return w / w.sum(axis=1, keepdims=True)


# supporting functions


def _nearest(axis, values):
    """Index of the nearest axis value (the first on ties), as MATLAB's min."""
    values = np.asarray(values, float)
    return np.argmin(np.abs(values[..., None] - axis), axis=-1)


def _bracket(axis, values):
    """((i0, i1), f): the ascending axis cells either side of values and the
    weight of i1; end values held beyond the axis."""
    values = np.clip(np.asarray(values, float), axis[0], axis[-1])
    i0 = np.clip(np.searchsorted(axis, values, side="right") - 1, 0, axis.size - 2)
    return (i0, i0 + 1), (values - axis[i0]) / (axis[i0 + 1] - axis[i0])


def _cyclic_bracket(axis, values, period):
    """As _bracket on a cyclic axis (e.g. day of year): values between the last
    and the first axis value (across the year's end) interpolate between them."""
    extended = np.concatenate([[axis[-1] - period], axis, [axis[0] + period]])
    values = np.mod(np.asarray(values, float) - extended[0], period) + extended[0]
    (j0, j1), f = _bracket(extended, values)
    n = axis.size
    return ((j0 - 1) % n, (j1 - 1) % n), f
