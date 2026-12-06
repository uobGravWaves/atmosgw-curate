"""Physical gravity-wave properties from wave records (PRELIMINARY minimal
version): wavelengths, east/north wavevector with upward propagation assumed,
direction, potential energy and momentum flux, each wave at each point on its
own. See ``help(wave_parameters)``; equations [C-R6]-[C-R8] in docs/theory.md.

Ported from ``gwanalyse_limb.m`` (lines 597-617), ``gwanalyse_airs_3d.m``
(348-397) and ``wave_properties.m`` (152-254). Not done: observational-filter
corrections, merging waves at one point, packet extents, anything needing winds.
"""

import json
import warnings

import numpy as np
import xarray as xr

from atmosgw.curate import __version__
from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.geodesy import azimuth, haversine
from atmosgw.curate.parameters import background as bg

LIMB_PRESETS = ("limb_1d", "limb_pairs")
SWATH_PRESETS = ("swath_3d", "swath_2dp1", "swath_2d")
VERTICAL_SWATHS = ("swath_3d", "swath_2dp1")


def wave_parameters(records, background=None, *, var="temperature",
                    amplitude="voice", matlab_compat=False,
                    buoyancy_frequency=None, gravity=None, temperature=None,
                    pressure=None, density=None):
    """Add physical wave properties to wave records.

    Parameters
    ----------
    records : xarray.Dataset
        Output of ``analyse_waves`` ("wave_record" or "wave_record_swath"). Every
        variable is kept and passed through.
    background : xarray.Dataset, optional
        The detrended Dataset given to ``analyse_waves``: supplies
        ``<var>_background`` and, if present, ``pressure``. Not needed if
        ``temperature`` is given.
    var : str, default "temperature"
    amplitude : {"voice", "boosted"}
        voice: ``amplitude_covarying`` (``limb_pairs``) or ``amplitude_voice``;
        boosted: ``amplitude_boosted`` (``limb_1d`` and swaths with ``boost=True``,
        single wave only; else ValueError). Energy and flux scale as amplitude
        squared (one AIRS case: amplitudes differed by about 3x).
    matlab_compat : bool, default False
        True reproduces the MATLAB choices in Notes.
    buoyancy_frequency, gravity, temperature, pressure, density : optional
        Number, array on the records' point dimensions, or broadcastable
        DataArray. Defaults: N 0.02 s^-1; g 9.81 m s^-2; temperature (K) the
        detrender's ``<var>_background`` (never raw temperature); pressure (hPa)
        ``background.pressure`` else ``height_to_pressure(altitude)``; density
        (kg m^-3) ideal gas [C-R8]. ``limb_pairs``: mean temperature and
        geometric-mean pressure of the two profiles (matlab_compat: the first's).

    Returns
    -------
    xarray.Dataset
        Copy of ``records`` plus (float32): ``background_temperature`` (K),
        ``background_pressure`` (hPa), ``background_density`` (kg m^-3);
        ``potential_energy`` (J kg^-1, not ``swath_2d``: a warning says so);
        ``vertical_wavelength`` (km, not ``swath_2d``);
        ``horizontal_wavelength`` (km, not ``limb_1d``; for
        ``limb_pairs`` along the link, an overestimate); swaths:
        ``wavenumber_zonal``, ``wavenumber_meridional`` (km^-1, positive
        east/north) and ``direction`` (degrees clockwise from north, [0, 360));
        ``swath_3d``/``swath_2dp1``: ``wavenumber_vertical``, with (k, l, m)
        negated where m > 0 so that m <= 0 (upward propagation [C-R7]), and
        ``momentum_flux_zonal``/``_meridional`` (mPa). ``momentum_flux`` (mPa,
        >= 0): ``limb_pairs`` (projected kh, a lower limit [C-R6]) and
        ``swath_3d``/``swath_2dp1``. ``swath_2d`` (k, l) are ambiguous by 180
        degrees. Computed at every point, flagged or not; NaN in gives NaN out.
        Attribute ``parameters`` (JSON) records the inputs and choices.

    Notes
    -----
    Grid wavenumbers are rotated to east/north by solving the 2 x 2 system with
    the local along- and cross-track directions at each point (centred,
    step-weighted bearings taken at the point; one-sided at grid and segment
    ends; NaN where the directions are parallel). Wavenumbers are 1/wavelength
    (no 2 pi).

    Differences from MATLAB (matlab_compat=True reverts the first three):
    rotation from one bearing per row, from the middle column, cross-track at
    +90 degrees (Q24 in docs/matlab_differences.md); ``limb_pairs`` background
    from the first profile; R_d 286.9 instead of 287.05 (fluxes 0.05 % larger).
    Swath flux uses
    ``wave_properties.m``'s formula with data temperature and pressure (not its
    250 K, 3 hPa). ``direction`` is the bearing of +(k, l) after the flip, not
    ``wave_properties.m``'s ``Theta = atan2d(-l, -k)``.

    >>> rec = analyse_waves(det, "limb_pairs")  # doctest: +SKIP
    >>> par = wave_parameters(rec, det, buoyancy_frequency=n_model)  # doctest: +SKIP
    """
    preset = records.attrs.get("preset")
    if preset not in LIMB_PRESETS + SWATH_PRESETS:
        raise ValueError(f"not wave records of a known preset: {preset!r}")
    if not isinstance(matlab_compat, (bool, np.bool_)):
        raise TypeError("matlab_compat must be True or False.")
    legacy = bool(matlab_compat)
    n_value = (bg.BUOYANCY_FREQUENCY if buoyancy_frequency is None
               else buoyancy_frequency)
    g_value = bg.GRAVITY if gravity is None else gravity

    # amplitude
    amp_name = _amplitude_name(records, preset, amplitude)
    amp = records[amp_name].astype(float)
    point_dims = tuple(d for d in amp.dims if d != "wave")

    # background state on the records' points
    temp = _given(temperature, point_dims)
    if temp is None:
        temp = _from_background(background, f"{var}_background", records, preset,
                                point_dims, legacy, geometric=False)
    pres = _given(pressure, point_dims)
    if pres is None:
        if background is not None and "pressure" in background:
            pres = _from_background(background, "pressure", records, preset,
                                    point_dims, legacy, geometric=True)
        else:
            alt = records["altitude"]
            if legacy and preset == "limb_pairs" and background is not None:
                alt = _from_background(background, "altitude", records, preset,
                                       point_dims, legacy, geometric=False)
            pres = alt.copy(data=height_to_pressure(alt.values))
    rho = _given(density, point_dims)
    gas_constant = (bg.GAS_CONSTANT_DRY_AIR_LEGACY if legacy
                    else bg.GAS_CONSTANT_DRY_AIR)
    if rho is None:
        rho = xr.apply_ufunc(bg.air_density, pres, temp,
                             kwargs={"gas_constant": gas_constant})
    n_freq = _given(n_value, point_dims)
    grav = _given(g_value, point_dims)

    out = records.copy()
    points = amp.isel(wave=0, drop=True) if "wave" in amp.dims else amp
    out["background_temperature"] = _f32(_on(temp, points), "K")
    out["background_pressure"] = _f32(_on(pres, points), "hPa")
    out["background_density"] = _f32(_on(rho, points), "kg m-3")

    # energy [C-R6]; not for swath_2d (brightness-temperature amplitudes)
    if preset == "swath_2d":
        warnings.warn(
            "swath_2d: potential energy and momentum flux are not computed; "
            "2-D swath amplitudes are brightness-temperature amplitudes with no "
            "vertical wavenumber.", UserWarning, stacklevel=2)
    else:
        ep = 0.5 * (grav / n_freq) ** 2 * (amp / temp) ** 2
        out["potential_energy"] = _f32(ep, "J kg-1",
                                       "potential energy per unit mass [C-R6]")

    upward = False
    if preset != "swath_2d":
        m_grid = records["wavenumber_level"].astype(float)
        out["vertical_wavelength"] = _f32(1 / np.abs(m_grid), "km")

    if preset == "limb_pairs":
        kh = np.abs(records["wavenumber_link"].astype(float))
        out["horizontal_wavelength"] = _f32(
            1 / kh, "km", "along the line joining the two profiles: an overestimate")
        out["momentum_flux"] = _f32(
            rho * ep * kh / np.abs(m_grid) * 1e3, "mPa",
            "absolute, from the projected horizontal wavenumber: a lower limit [C-R6]")

    if preset in SWATH_PRESETS:
        k_east, k_north = _rotate(records, legacy)
        if preset in VERTICAL_SWATHS:
            upward = True
            flip = xr.where(m_grid > 0, -1.0, 1.0)
            k_east, k_north, m = k_east * flip, k_north * flip, m_grid * flip
            out["wavenumber_vertical"] = _f32(
                m, "km-1", "1/wavelength; m <= 0: upward propagation assumed [C-R7]")
            # [Mz, Mm] = rho/2 ((k, l) / |m|) (g/N)^2 (A/T)^2, in mPa [C-R7]
            scale = rho / 2 * (grav / n_freq) ** 2 * (amp / temp) ** 2 * 1e3
            mz = scale * k_east / np.abs(m)
            mm = scale * k_north / np.abs(m)
            out["momentum_flux_zonal"] = _f32(mz, "mPa", "positive eastward [C-R7]")
            out["momentum_flux_meridional"] = _f32(mm, "mPa",
                                                   "positive northward [C-R7]")
            out["momentum_flux"] = _f32(np.hypot(mz, mm), "mPa",
                                        "magnitude [C-R6, C-R7]")
        note = ("" if upward else
                "; no vertical wavenumber, so ambiguous by 180 degrees")
        out["wavenumber_zonal"] = _f32(k_east, "km-1",
                                       "1/wavelength, positive eastward" + note)
        out["wavenumber_meridional"] = _f32(k_north, "km-1",
                                            "1/wavelength, positive northward" + note)
        out["horizontal_wavelength"] = _f32(1 / np.hypot(k_east, k_north), "km")
        direction = np.mod(np.degrees(np.arctan2(k_east, k_north)), 360.0)
        out["direction"] = _f32(direction, "degrees",
                                "of (k, l), clockwise from north" + note)

    # new variables in the records' dimension order
    for name in set(out.data_vars) - set(records.data_vars):
        value = out[name]
        out[name] = value.transpose(*[d for d in amp.dims if d in value.dims], ...)

    out.attrs["parameters"] = json.dumps({
        "amplitude": amplitude, "amplitude_variable": amp_name,
        "matlab_compat": legacy,
        "buoyancy_frequency": _describe(n_value), "gravity": _describe(g_value),
        "temperature": "given" if temperature is not None else f"{var}_background",
        "pressure": ("given" if pressure is not None else
                     "pressure of background" if background is not None
                     and "pressure" in background else "height_to_pressure(altitude)"),
        "density": ("given" if density is not None else
                    f"air_density, R_d {gas_constant}"),
        "upward_propagation_assumed": upward,
        "corrections": "none (no observational filter, no attenuation)",
        "package_version": __version__,
    })
    return out


def _amplitude_name(records, preset, amplitude):
    """The records' variable for the chosen amplitude."""
    if amplitude == "voice":
        return "amplitude_covarying" if preset == "limb_pairs" else "amplitude_voice"
    if amplitude != "boosted":
        raise ValueError(
            f'amplitude must be "voice" or "boosted", not {amplitude!r}')
    if "amplitude_boosted" not in records:
        raise ValueError(
            "these records hold no boosted amplitude (limb_pairs never do; "
            "the other presets only with boost=True)")
    if "wave" in records.dims:
        raise ValueError("the boosted amplitude is defined for the dominant wave "
                         "only: use n_waves=1 or amplitude='voice'")
    return "amplitude_boosted"


def _given(value, point_dims):
    """A given number or array as something that broadcasts to the points."""
    if value is None or isinstance(value, xr.DataArray):
        return value
    value = np.asarray(value, dtype=float)
    if value.ndim == 0:
        return float(value)
    return xr.DataArray(value, dims=point_dims)


def _from_background(background, name, records, preset, point_dims, legacy,
                     geometric):
    """A variable of the detrended Dataset on the records' points. Pairs: the
    mean of the two profiles (geometric for pressure), legacy the first."""
    if background is None or name not in background:
        raise ValueError(f"{name} not found: pass the detrended Dataset as "
                         f"`background`, or give the values explicitly")
    field = background[name].astype(float)
    if preset != "limb_pairs":
        dims = tuple(d for d in point_dims if d in field.dims)
        return xr.DataArray(field.transpose(*dims).values, dims=dims)
    values = field.transpose("profile", "level").values
    first = values[records["profile_a"].values - 1]  # stored indices are 1-based
    if legacy:
        return xr.DataArray(first, dims=("pair", "level"))
    second = values[records["profile_b"].values - 1]
    pair = np.sqrt(first * second) if geometric else 0.5 * (first + second)
    return xr.DataArray(pair, dims=("pair", "level"))


def _rotate(records, legacy):
    """Grid wavenumbers (along, cross track) -> (zonal, meridional), km^-1."""
    f_along = records["wavenumber_along_track"].astype(float)
    f_cross = records["wavenumber_cross_track"].astype(float)
    lat = records["latitude"].transpose("along_track", "cross_track").values
    lon = records["longitude"].transpose("along_track", "cross_track").values
    segment = records["segment"].values if "segment" in records else None
    dims = ("along_track", "cross_track")
    if legacy:
        mid = lat.shape[1] // 2 - 1  # MATLAB floor(n/2), 1-based
        az = _forward_bearing(lat[:, mid], lon[:, mid], segment)
        az = xr.DataArray(np.broadcast_to(az[:, None], lat.shape), dims=dims)
        angle = np.radians(az) + np.arctan2(f_cross, f_along)
        kh = np.hypot(f_along, f_cross)
        return kh * np.sin(angle), kh * np.cos(angle)
    a = np.radians(xr.DataArray(_centred_bearing(lat, lon, 0, segment), dims=dims))
    x = np.radians(xr.DataArray(_centred_bearing(lat, lon, 1, None), dims=dims))
    det = np.sin(a - x)
    det = det.where(np.abs(det) > 1e-6)  # parallel grid directions: NaN, not inf
    k_east = (f_along * np.cos(x) - f_cross * np.cos(a)) / det
    k_north = (f_cross * np.sin(a) - f_along * np.sin(x)) / det
    return k_east, k_north


def _centred_bearing(lat, lon, axis, segment):
    """Bearing at each point along one axis of a 2-D grid: step-weighted sum of the
    unit vectors to the next and from the previous point, bearings taken at the
    point. One-sided at grid and segment ends; NaN for single-point runs.
    """
    n = lat.shape[axis]
    index = np.arange(n)
    before = np.maximum(index - 1, 0)
    after = np.minimum(index + 1, n - 1)
    if segment is not None:
        segment = np.asarray(segment)
        before = np.where(segment[before] == segment, before, index)
        after = np.where(segment[after] == segment, after, index)

    def step_to(other):
        """(bearing in radians, length in km) from each point to another."""
        lat2 = np.take(lat, other, axis=axis)
        lon2 = np.take(lon, other, axis=axis)
        return (np.radians(np.asarray(azimuth(lat, lon, lat2, lon2), dtype=float)),
                np.asarray(haversine(lat, lon, lat2, lon2), dtype=float))

    shape = [1, 1]
    shape[axis] = n
    has_after = (after != index).reshape(shape)
    has_before = (before != index).reshape(shape)
    forward, d_after = step_to(after)
    backward, d_before = step_to(before)
    backward = backward + np.pi
    # each direction weighted by its step length: the centred difference in the
    # local tangent plane, so a near-zero step (AIRS edge scans that almost
    # coincide) adds almost nothing
    east = (np.where(has_after, d_after * np.sin(forward), 0.0)
            + np.where(has_before, d_before * np.sin(backward), 0.0))
    north = (np.where(has_after, d_after * np.cos(forward), 0.0)
             + np.where(has_before, d_before * np.cos(backward), 0.0))
    az = np.mod(np.degrees(np.arctan2(east, north)), 360.0)
    return np.where(np.broadcast_to(has_after | has_before, az.shape), az, np.nan)


def _forward_bearing(lat, lon, segment):
    """MATLAB's along-track bearing: row to next row, last row of each segment
    repeating the one before.
    """
    n = lat.size
    index = np.arange(n)
    segment = np.zeros(n) if segment is None else np.asarray(segment)
    nxt = np.minimum(index + 1, n - 1)
    prev = np.maximum(index - 1, 0)
    has_next = (nxt != index) & (segment[nxt] == segment)
    has_prev = (prev != index) & (segment[prev] == segment)
    start = np.where(has_next, index, prev)
    end = np.where(has_next, nxt, index)
    az = np.asarray(azimuth(lat[start], lon[start], lat[end], lon[end]), dtype=float)
    return np.where(has_next | has_prev, az, np.nan)


def _on(value, points):
    """value (number or DataArray) broadcast to the records' points."""
    if not isinstance(value, xr.DataArray):
        return xr.full_like(points, value, dtype=float)
    return xr.broadcast(value, points)[0]


def _f32(value, units, comment=None):
    """A float32 DataArray with units (and a comment)."""
    value = value if isinstance(value, xr.DataArray) else xr.DataArray(value)
    attrs = {"units": units}
    if comment:
        attrs["comment"] = comment
    return value.astype(np.float32).assign_attrs(attrs)


def _describe(value):
    return float(value) if np.ndim(value) == 0 and not isinstance(
        value, xr.DataArray) else "array"
