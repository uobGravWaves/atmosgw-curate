"""
Physical gravity-wave properties from wave records (the Parameter Engine).

``wave_parameters(records, background)`` takes the output of
``analysis.analyse_waves`` (signal processing only: amplitudes and wavenumbers
in the data's own grid directions) and adds the physical quantities: wavelengths,
the horizontal wavevector rotated to east/north, the upward-propagation choice
of sign, its direction, potential energy and momentum flux. Minimal version
(PRELIMINARY): every wave at every point is treated on its own, as a point.

Inputs and outputs
------------------
``wave_parameters(records, background=None, *, var="temperature",
amplitude="unboosted", options="default", buoyancy_frequency=None,
gravity=None, temperature=None, pressure=None, density=None)`` -> a copy of
``records`` with the variables below added. Every variable of ``records`` is
kept unchanged, so anything the analysis attaches to a wave (a packet extent,
say) travels on.

- ``records``: a "wave_record" (``limb_1d``, ``limb_pairs``) or
  "wave_record_swath" (``swath_3d``, ``swath_2dp1``, ``swath_2d``) Dataset.
- ``background``: the detrended Dataset the records were made from (the input
  of ``analyse_waves``). Used for ``<var>_background`` and, where present,
  ``pressure``; not needed if ``temperature`` is given (pressure then comes
  from the height unless given too).
- ``amplitude``: ``"unboosted"`` (default) or ``"boosted"``. Unboosted is
  ``amplitude_covarying`` for ``limb_pairs`` and ``amplitude_voice`` for the
  other presets; boosted is ``amplitude_boosted``, which exists only for the
  dominant wave of ``limb_1d`` and the swath presets made with ``boost=True``
  (a ValueError otherwise, and with a ``wave`` dimension). See
  ``help(atmosgw.curate.analysis.waves)``, "Amplitudes", for what each means.
  Energy and flux go as amplitude squared, so the choice matters (a factor of
  about 3 in amplitude was seen on one AIRS case).
- ``options``: ``"default"`` or ``"legacy"``. Legacy reproduces the MATLAB
  choices listed under "Differences from MATLAB".
- Replaceable background state. Each is a number, a NumPy array on the
  records' point dimensions, or a DataArray that broadcasts to them; None uses
  the default:

  ======================  ======================================================
  argument                default
  ======================  ======================================================
  ``buoyancy_frequency``  ``background.BUOYANCY_FREQUENCY``, 0.02 s^-1
  ``gravity``             ``background.GRAVITY``, 9.81 m s^-2
  ``temperature`` (K)     ``<var>_background`` of ``background`` (the
                          detrender's wave-free part, never the raw
                          temperature, so the waves do not enter it)
  ``pressure`` (hPa)      ``pressure`` of ``background`` if it has one, else
                          ``atmosphere.height_to_pressure(altitude)``
  ``density`` (kg m^-3)   ``background.air_density(pressure, temperature)``
  ======================  ======================================================

  For ``limb_pairs`` the default temperature is the mean of the two profiles
  and the pressure their geometric mean (legacy: the first profile's).

Output variables (float32, on the records' dimensions):

- ``background_temperature`` (K), ``background_pressure`` (hPa),
  ``background_density`` (kg m^-3): the values used.
- ``potential_energy`` (J kg^-1), every preset.
- ``vertical_wavelength`` (km): ``1 / |wavenumber_level|``; not ``swath_2d``.
- ``horizontal_wavelength`` (km): ``limb_pairs``: ``1 / |wavenumber_link|``,
  along the line joining the two profiles, so an overestimate of the true
  wavelength; swaths: ``1 / |(k, l)|``. Not ``limb_1d``.
- ``wavenumber_zonal``, ``wavenumber_meridional`` (km^-1, positive
  eastward/northward), swaths. For ``swath_3d`` and ``swath_2dp1`` also
  ``wavenumber_vertical``: the whole vector (k, l, m) is multiplied by -1
  wherever m > 0, so that m <= 0 (upward propagation assumed [C-R7], recorded in
  the ``parameters`` attribute). ``swath_2d`` has no vertical wavenumber and so
  no such choice: its (k, l) keep the sign of the transform and are
  ambiguous by 180 degrees.
- ``direction`` (degrees clockwise from north, [0, 360)): of (k, l), swaths.
  For ``swath_3d`` and ``swath_2dp1``, the direction of horizontal propagation
  of an upward-propagating wave.
- ``momentum_flux`` (mPa, >= 0): ``limb_pairs``: absolute, from the projected
  horizontal wavenumber, so a lower limit [C-R6]; ``swath_3d``, ``swath_2dp1``:
  the magnitude of the vector below. Not ``limb_1d`` or ``swath_2d``.
- ``momentum_flux_zonal``, ``momentum_flux_meridional`` (mPa, positive
  eastward/northward): ``swath_3d``, ``swath_2dp1`` [C-R7].

Values are computed at every point, including flagged ones; ``wave_flag`` is
passed through and says which to trust. NaN in gives NaN out.

Dataset attribute ``parameters`` (JSON): amplitude and the variable used,
option set, buoyancy frequency and gravity (the number, or "array"), the source
of temperature, pressure and density, whether upward propagation was assumed,
the corrections applied (none) and the package version.

Not done (by decision, 2026-12-04): observational-filter and attenuation
corrections (boosting is the only amplitude choice); combining or
de-duplicating several waves at one point (that belongs earlier in the chain);
packet extents (points only); frequencies, phase and group velocities (they
need winds).

Science
-------
- [C-R6] Potential energy per unit mass and absolute momentum flux in the
  mid-frequency approximation (N >> omega >> f):
  Ep = 1/2 (g/N)^2 (T'/T)^2 and MF = rho Ep kh / |m|, so
  MF = 1/2 rho (kh/m) (g/N)^2 (T'/T)^2 (Ern et al. 2004, eq. 7; Alexander et
  al. 2008, eq. 6, with kh the projected wavenumber). Ern's E_pot includes the
  density; Ep here is E_pot / rho. Fluxes are converted from Pa to mPa.
- [C-R7] Signed components [Mz, Mm] = rho/2 ((k, l) / |m|) (g/N)^2 (T'/T)^2
  (Wright et al. 2017, eq. 7). A measurement fixes (k, l, m) only up to an
  overall sign; upward propagation, m < 0, is assumed to break it (Wright et
  al. 2017, Sect. 4.7.1). Flipping the whole vector leaves kh/|m| and so the
  flux magnitude unchanged; it decides the direction.
- [C-R8] Density of dry air from the ideal-gas law (``background``).
- Rotation to east/north: a grid wavenumber is the component of (k, l) along
  that grid direction, f_along = (k, l) . d_along and f_cross = (k, l) .
  d_cross, with d the unit vectors of the local grid directions (bearings from
  the points' latitude and longitude). The 2 x 2 system is solved at each point,
  so the grid need not be orthogonal. Wright et al. (2017, Sect. 4.3) project
  "by considering the geographic azimuths of the along-track and cross-track
  directions at each location". The direction of a grid line at a point is the
  centred difference in the local tangent plane: the bearings, taken at the
  point itself, towards the next point and away from the previous one, as
  vectors weighted by the step lengths (one-sided at the ends of the grid and
  of each along-track ``segment``), on a sphere (``geodesy.azimuth``,
  ``geodesy.haversine``). Taking the bearings at the point matters at high
  latitude, where a great-circle bearing turns along the step (about 1 degree
  over 40 km at 75 degrees); the weighting matters where two neighbouring
  points almost coincide (native AIRS geolocation at the swath edges). Where
  the two grid directions are parallel (a degenerate grid) the wavenumbers are
  NaN.
- Units: wavenumbers are 1/wavelength in km^-1 (no 2 pi); only their ratios
  enter the flux.

Differences from MATLAB (``options="legacy"`` reproduces them)
--------------------------------------------------------------
- Rotation (``gwanalyse_airs_3d.m`` before 2026-12-04, lines 355-376 at
  corwin365/MatlabFunctions 670f33c; fixed there in 3d00f4d to match the
  default here, to 1e-7): one bearing per along-track
  row, from the middle cross-track column (MATLAB index ``floor(n/2)``) to the
  next row, the last row repeating the one before; the cross-track direction
  taken as 90 degrees clockwise from it. Clean: both directions at each point,
  centred. Legacy here restarts at each ``segment``. On wide swaths at high
  latitude the two differ by tens of degrees at the edges (Q24 in
  ``docs/quirks.md``).
- ``limb_pairs``: MATLAB uses the first profile's background temperature and
  pressure (``gwanalyse_limb.m`` lines 599-614); clean: the pair's mean
  temperature and geometric-mean pressure.
- Density: MATLAB's ``cjw_airdensity.m`` uses R_d = 286.9 J kg^-1 K^-1;
  clean: 287.05 [C-R8], so densities and fluxes are 0.05 % smaller.
- MATLAB computes no flux for swaths in ``gwanalyse_airs_3d.m``; the formula is
  ``wave_properties.m``'s (lines 243-245), whose fixed defaults (T 250 K,
  P 3 hPa) are not used here: temperature and pressure come from the data.
- ``direction`` is the bearing (clockwise from north) of +(k, l) after the
  flip, the direction of the flux. ``wave_properties.m``'s ``Theta``
  (line 231) is ``atan2d(-l, -k)``, a mathematical angle of -(k, l): not
  comparable without conversion.
- ``wave_properties.m``'s ``ForceUp`` did not flip the wavevector before
  2026-12-04 (fixed there in 1608864); its Ep and flux were never affected.

Origin
------
``gwanalyse_limb.m`` (uobGravWaves/MultiInstrumentFunctions) lines 597-617;
``gwanalyse_airs_3d.m`` lines 348-397 and ``wave_properties.m`` lines 152-254
(corwin365/MatlabFunctions, Personal). The group's own code.

Validation
----------
``tests/test_parameters.py`` (synthetic: known plane waves, a rotated grid,
the flip, pass-through, replaceable inputs) and ``tests/test_parameters_matlab.py``
(``legacy`` against ``gwanalyse_limb.m``'s MF and Ep, and against
``gwanalyse_airs_3d.m`` + ``wave_properties.m`` on two AIRS granules); see
``docs/validation.md``, "Parameter Engine", for tolerances and results.

Status
------
PRELIMINARY (minimal version). AI-written (Claude), 2026-12-04; equations
[C-R6]-[C-R7] checked against the papers by Claude and by C. Wright (2026-12-05).

Usage
-----
>>> from atmosgw.curate.analysis import analyse_waves, detrend  # doctest: +SKIP
>>> from atmosgw.curate.parameters import wave_parameters  # doctest: +SKIP
>>> det = detrend(gridded, fill_nan="zero", fill_ends=True)  # doctest: +SKIP
>>> rec = analyse_waves(det, "limb_pairs")  # doctest: +SKIP
>>> par = wave_parameters(rec, det)  # doctest: +SKIP
>>> par = wave_parameters(rec, det, buoyancy_frequency=n_model)  # doctest: +SKIP

Change log
----------
2026/12/04 [Claude] created
2026/12/05 [Claude] R_d 287.05 by default (legacy 286.9)
"""

import json

import numpy as np
import xarray as xr

from atmosgw.curate import __version__
from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.geodesy import azimuth, haversine
from atmosgw.curate.parameters import background as bg

LIMB_PRESETS = ("limb_1d", "limb_pairs")
SWATH_PRESETS = ("swath_3d", "swath_2dp1", "swath_2d")
VERTICAL_SWATHS = ("swath_3d", "swath_2dp1")
OPTION_SETS = ("default", "legacy")


def wave_parameters(records, background=None, *, var="temperature",
                    amplitude="unboosted", options="default",
                    buoyancy_frequency=None, gravity=None, temperature=None,
                    pressure=None, density=None):
    """Add physical wave properties to wave records; see the module docstring."""
    preset = records.attrs.get("preset")
    if preset not in LIMB_PRESETS + SWATH_PRESETS:
        raise ValueError(f"not wave records of a known preset: {preset!r}")
    if options not in OPTION_SETS:
        raise ValueError(f"options must be one of {OPTION_SETS}, not {options!r}")
    legacy = options == "legacy"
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

    # energy [C-R6]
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
        "amplitude": amplitude, "amplitude_variable": amp_name, "options": options,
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
    if amplitude == "unboosted":
        return "amplitude_covarying" if preset == "limb_pairs" else "amplitude_voice"
    if amplitude != "boosted":
        raise ValueError(
            f'amplitude must be "unboosted" or "boosted", not {amplitude!r}')
    if "amplitude_boosted" not in records:
        raise ValueError(
            "these records hold no boosted amplitude (limb_pairs never do; "
            "the other presets only with boost=True)")
    if "wave" in records.dims:
        raise ValueError("the boosted amplitude is defined for the dominant wave "
                         "only: use n_waves=1 or amplitude='unboosted'")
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
    """Bearing at each point of a 2-D grid along one axis: the step-length
    weighted sum of the unit vectors towards the next point and away from the
    previous one, both bearings taken at the point itself (see the module
    docstring, Science). One-sided at the ends of the grid and of each
    segment; NaN where a run has a single point."""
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
    """MATLAB's along-track bearing: from each row to the next, the last row
    of each segment repeating the one before."""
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
