"""
Nadir sounders (AIRS): cross-track scan geometry, vertical kernels and the
plan measurements of a native swath (used by ``make_plan``).

Conventions: the look direction is from the instrument to the footprint;
alpha is its bearing at the footprint, beta its angle from the downward
vertical (= |zeta|). Blob x is along alpha (across track for AIRS). A node at
altitude z (standard-atmosphere km above the footprint at 0 km) is moved
``slant_offset(z, beta)`` along -x, towards the satellite.
``temperature_simple`` is the model at the footprint without the slant, as
MATLAB's TSimple. Day/night (3-D): ``curate.solar.day_retrieval``. Geometry
from Model-Sampling ``oif_airs.m``/``oif_airs_2d.m`` and ``airs_resolution.m``,
evaluated per footprint (MATLAB: per granule or band). Differences from
MATLAB: docs/matlab_differences.md (AIRS).

>>> from atmosgw.sample.nadir import zenith_angle
>>> scan = {"centre_position": 45.5, "step_degrees": 1.1, "orbit_height_km": 705.0}
>>> round(float(zenith_angle(1, scan)), 2)
-56.89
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
    """Signed zenith angle zeta (degree) at the footprint for 1-based scan
    position i: theta = s (i - c), zeta = asin((R + H) / R sin theta), with
    ``scan`` keys ``centre_position`` c, ``step_degrees`` s,
    ``orbit_height_km`` H; R = 6371 km."""
    theta = np.deg2rad(scan["step_degrees"] * (np.asarray(position, float)
                                               - scan["centre_position"]))
    ratio = (R + scan["orbit_height_km"]) / R
    return np.rad2deg(np.arcsin(ratio * np.sin(theta)))


def slant_range(zeta, scan):
    """Slant range L = (R + H) cos theta - R cos zeta (km)."""
    h = scan["orbit_height_km"]
    zeta = np.deg2rad(np.asarray(zeta, float))
    theta = np.arcsin(R / (R + h) * np.sin(zeta))
    return (R + h) * np.cos(theta) - R * np.cos(zeta)


def footprint_fwhm(position, char):
    """(along, across) FWHM (km) of the look direction: across = F_across L /
    H, along = F_along L / (H cos beta), F the nadir FWHMs of the
    characterisation's ``[widths_fwhm_km]``."""
    scan = char["scan"]
    zeta = zenith_angle(position, scan)
    growth = slant_range(zeta, scan) / scan["orbit_height_km"]
    widths = char["widths_fwhm_km"]
    across = float(widths["across"]) * growth
    along = float(widths["along"]) * growth / np.cos(np.deg2rad(zeta))
    return along, across


def look_azimuth(lat, lon, scan):
    """alpha (degree, [0, 360)) at every footprint of (along, cross) arrays:
    bearing away from the sub-satellite point, taken as the midpoint of
    positions floor(c) and ceil(c) of the same scan."""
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
    """Ground distance (km) from the footprint, towards the satellite, of the
    line of sight at altitude z: s = (2 R z + z^2) / (R cos beta +
    sqrt(R^2 cos^2 beta + 2 R z + z^2)), distance R atan2(s sin beta, R + s
    cos beta). ``flat=True``: z tan(beta), MATLAB's earlier flat shear."""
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
    """3-D vertical FWHM (km), footprint arrays (shape S) and altitudes (L,)
    -> S + (L,): bilinear in day of year (cyclic) and latitude (ends held),
    day or night retrieval, linear in altitude (NaN outside).
    ``nearest=True``: nearest cell as airs_resolution.m (steps every 10
    degrees latitude)."""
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
    """Taper T by day of year 1-365 (index 0 is day 1): 0 in Dec-Feb, 1 in
    Jun-Aug, linear between (airs_resolution.m)."""
    taper = np.zeros(365)
    taper[59:151] = np.linspace(0.0, 1.0, 92)  # 1 March - 31 May
    taper[151:243] = 1.0  # June - August
    taper[243:334] = np.linspace(1.0, 0.0, 91)  # 1 September - 30 November
    return taper


def blend_coefficients(latitude, day_of_year, kernels, regions):
    """Coefficients (..., R) of the R regional kernels ``kernels`` (R, Z) of
    one channel, named ``regions`` (airs_resolution.m format 4). Latitude
    weights (nearest 0.1 degree, normalised): polar max(sin(|2 phi| - 90), 0),
    midlatitude max(sin |2 phi|, 0), tropics max(cos 2 phi, 0). The polar
    kernel is (1 - T) K_DJF + T K_JJA over its sum (T: ``seasonal_taper``;
    K_JJA "PolarSummer" in the north, "PolarWinter" in the south); the others
    are used as stored (sums 0.93-0.96, as MATLAB)."""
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
    """Median height (km) of blended kernels (``coefficients`` (n, R),
    channel ``index`` (n,)): first height of 0:0.5:100 km where the
    cumulative kernel reaches half its total."""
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
    """``(dims, out, extra, rule)`` of a native swath for ``make_plan``: the
    swath's dims, per-measurement arrays, further plan variables (beta,
    sigma_x across, sigma_y along, sigma_z or tabulated kernels) and
    attributes, and the line-of-sight rule. 2-D swaths need
    ``channel_name``; a channel without a kernel (AIRS "8mu") is refused."""
    if char.get("vertical_kernel") != "along_line_of_sight":
        raise ValueError(f"characterisation {char['id']!r} is not for a nadir "
                         "sounder (vertical_kernel must be 'along_line_of_sight').")
    if "gridding" in obs.attrs:  # (scan angles come from the column number)
        raise ValueError("a gridded swath cannot be sampled: sample the native "
                         "swath, then grid_nadir_sounders(sampled, like=obs_g).")
    three_d ="altitude" in obs.variables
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
    """``Slant`` of a plan: ``fine_grid[2]`` nodes evenly over
    ``altitude_range_km``, shared by every measurement."""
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
    """``(k0, k1)``: nodes where each measurement's kernel may be non-zero."""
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
    """Weights (m, k1 - k0) at ``altitude[k0:k1]``: Gaussian cut at
    +-extent_sigma, or the blended table; normalised over the nodes kept."""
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
    """As _bracket on a cyclic axis (wrapping between last and first)."""
    extended = np.concatenate([[axis[-1] - period], axis, [axis[0] + period]])
    values = np.mod(np.asarray(values, float) - extended[0], period) + extended[0]
    (j0, j1), f = _bracket(extended, values)
    n = axis.size
    return ((j0 - 1) % n, (j1 - 1) % n), f
