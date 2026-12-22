"""Physical gravity-wave properties from wave records (PRELIMINARY): each
quantity is computed from whichever inputs the records hold, not from the
preset that made them. See ``help(wave_parameters)``; equations [C-R6]-[C-R8],
[C-R11] in docs/theory.md.

Amplitude and wavevector parts ported from ``gwanalyse_limb.m`` (lines
597-617), ``gwanalyse_airs_3d.m`` (348-397) and ``wave_properties.m``
(152-254); hodograph parts (``parameters.hodograph``) new. Not done:
observational-filter corrections, merging waves at one point, packet extents.
"""

import itertools
import json
import warnings

import numpy as np
import xarray as xr

from atmosgw.curate import __version__
from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.geodesy import azimuth, haversine
from atmosgw.curate.parameters import background as bg
from atmosgw.curate.parameters.hodograph import (
    HIGH_FREQUENCY,
    NO_FREQUENCY,
    hodograph_parameters,
)
from atmosgw.curate.parameters.trajectory import trajectory_parameters

UNSTABLE = 4096  # wave_flag bit: background N < 0.005 (N and what uses it NaN)
SPANS_TROPOPAUSE = 8192  # wave_flag bit: a sonde band contains the tropopause
NOT_UPWARD = 2048  # wave_flag bit: grid_3dp1 intrinsic frequency < 0 after the
# upward flip: downward energy, aliasing or wrong background winds. The flux
# (k_h/|m| after the flip = -k_h/m raw) is flip-invariant, so its sign stands;
# wavevector direction and phase speeds are what may be reversed.

# (names of the wave_flag bits set here; cleared at the start of each run)
_OWN_FLAGS = ("unstable_background", "band_contains_tropopause",
              "frequency_not_upward", "high_frequency", "no_intrinsic_frequency")
_WHERE = ("latitude", "longitude", "time", "altitude")
# (variables added here: those of an earlier run are dropped at the start, so a
# rerun with other inputs holds what a fresh run would)
_OUTPUTS = (
    "background_temperature", "background_pressure", "background_density",
    "buoyancy_frequency", "tropopause_altitude", "potential_energy",
    "kinetic_energy", "vertical_wavelength", "horizontal_wavelength",
    "momentum_flux", "momentum_flux_zonal", "momentum_flux_meridional",
    "wavenumber_vertical", "wavenumber_zonal", "wavenumber_meridional",
    "direction", "period", "phase_speed", "intrinsic_frequency",
    "intrinsic_phase_speed", "shear_term", "intrinsic_frequency_ratio",
    "coriolis_parameter", "upward_fraction")

_AMPLITUDES = ("amplitude_voice", "amplitude_covarying", "amplitude_boosted")
_N_WARNING = (
    "buoyancy_frequency is the fixed 0.02 s-1, not from the data. "
    "In the troposphere N is nearer 0.01 s-1, so there potential_energy is about "
    "4x too low and horizontal_wavelength about 2x too long. Leave "
    "buoyancy_frequency at its default (from the background temperature) or "
    "pass your own values.")


def wave_parameters(records, background=None, *, var="temperature",
                    amplitude="voice", matlab_compat=False,
                    buoyancy_frequency=None, gravity=None,
                    background_temperature=None, pressure=None, density=None,
                    shear_correction=False, max_frequency_ratio=10.0,
                    check_units=True, buoyancy_window_km=bg.BUOYANCY_WINDOW_KM,
                    temperature_gradient=None, n_bands=3, pseudo_momentum=False):
    """Add physical wave properties to wave records.

    Each quantity is computed wherever the records hold its inputs, whichever
    ``analyse_waves`` preset made them (table in Returns).

    Parameters
    ----------
    records : xarray.Dataset
        Output of ``analyse_waves``. Every variable is kept and passed through.
    background : xarray.Dataset, optional
        The detrended Dataset given to ``analyse_waves``: supplies
        ``<var>_background``, ``pressure`` if present and, for band records,
        ``eastward_wind_background``/``northward_wind_background``. Not needed
        if both ``background_temperature`` and ``buoyancy_frequency`` are given
        (or ``matlab_compat=True``, whose N is 0.02). Its profiles must be those
        analysed, in the same order: a latitude, longitude, time or altitude
        that differs from the records' is a ValueError (pairs and groups: also
        the separation or time difference of their profiles).
    var : str, default "temperature"
    amplitude : {"voice", "boosted", "hilbert"}
        voice: ``amplitude_covarying`` (profile pairs) or ``amplitude_voice``;
        boosted: ``amplitude_boosted`` (``limb_1d``, swaths, ``grid_3dp1``,
        ``grid_4dst`` with ``boost=True``, single wave only; else ValueError); hilbert:
        ``amplitude_hilbert`` (ndst's HA; same presets, single wave only), the
        envelope of all waves at the point. Energy and flux scale as amplitude
        squared (one AIRS case: amplitudes differed by about 3x).
    matlab_compat : bool, default False
        True reproduces the MATLAB choices in Notes (not for hodograph records,
        which have no MATLAB version).
    buoyancy_frequency : None, "background", number, array or DataArray
        N, angular (rad s^-1). None: "background", or 0.02 with
        ``matlab_compat=True``. "background": from ``background``'s
        ``<var>_background`` [C-R14]: pressure form where ``pressure`` is
        measured or retrieved (or the heights are pressure altitudes), height
        form where it was estimated from height or is absent; N^2 averaged
        over ``buoyancy_window_km`` (point records), the band (sonde_bands)
        or the packet (zink01), then over the two profiles (pairs); NaN and
        wave_flag bit 4096 where that N < 0.005 rad s^-1 (unstable or near
        neutral: Ep ~ 1/N^2 would blow up). A number or array overrides
        it (0.02: the values before v0.18; a reanalysis: ``buoyancy_frequency()``
        in ``parameters.background``); a fixed number warns for band records.
        Given values <= 0: NaN and bit 4096 (one number: ValueError).
    buoyancy_window_km : float, default 5
        Vertical averaging of N^2 from the background (point records), at
        least 3 levels; 0: none. UNVERIFIED choice (ours).
    gravity, background_temperature, pressure, density : optional
        Number, array on the records' point dimensions, or DataArray with some
        of them (others, e.g. ``profile`` for pair records, are a ValueError).
        Defaults: g 9.81 m s^-2 (N from the background uses the same g, so a g
        varying over pairs, groups, bands or packets needs N given too);
        background_temperature (K) the detrender's ``<var>_background`` (the
        background, never the raw or perturbation temperature);
        pressure (hPa) ``background.pressure`` else ``height_to_pressure``;
        density (kg m^-3) ideal gas [C-R8]. Profile pairs: mean temperature and
        geometric-mean pressure of the two profiles (matlab_compat: the
        first's). Bands: means over the band's levels (pressure geometric);
        packets ("zink01"): over packet_bottom to packet_top. A finite value
        outside N 0.005-0.1 (N: the median of its values above 0 below 0.005), g
        9-10, background
        temperature 100-500 K,
        p 1e-6-1100 hPa or density 0-2 kg m^-3 (given or from ``background``)
        is a ValueError (wrong unit).
    shear_correction : bool, default False
        Hodograph records: correct omega-hat/|f| for the transverse shear
        ``shear_term`` as Hines (1989,
        https://doi.org/10.1175/1520-0469(1989)046%3C0476:TMWOAA%3E2.0.CO;2) eq. 9,
        using the hodograph's sense of
        rotation [C-R11].
    max_frequency_ratio : float, default 10
        Hodograph records: omega-hat/|f| above this sets wave_flag bit 256
        (values kept). Wang et al. exclude them from means.
    temperature_gradient, n_bands, pseudo_momentum : trajectory_wavelet only
        dT/dz at the balloon (K/km; number or (flight, sample) DataArray, e.g.
        from ``parameters.trajectory.colocated_profiles``), needed for balloons
        to scale their vertical motion to isentropes [C-R18]; flux sub-bands
        (3, Green et al. 2024 Sect. 6); multiply by (1 - f^2/omega^2).
        Trajectory records give ``momentum_flux_east``/``_west``/``_north``/
        ``_south`` (and ``_band``), ``momentum_flux_zonal``/``_meridional``,
        ``momentum_flux`` (mPa), ``kinetic_energy``, ``background_density``,
        ``isentrope_factor`` (balloons), ``temperature_perturbation_variance``
        (aircraft) [C-R17]; ``background_temperature``, ``pressure`` and
        ``density`` replace the measured values.
    check_units : bool, default True
        Refuse values clearly in a wrong unit for Earth's atmosphere (N median
        below 0.005 or any value above 0.1 rad s-1, g outside 9-10 m s-2, background
        temperature outside 100-500 K, p outside 1e-6-1100 hPa, density
        outside 0-2 kg m-3). False skips the check (e.g. another planet); the
        units are still those above.

    Returns
    -------
    xarray.Dataset
        Copy of ``records`` (without the variables and flags of an earlier
        ``wave_parameters`` run) plus (float32) ``background_temperature`` (K),
        ``background_pressure`` (hPa), ``background_density`` (kg m^-3),
        ``buoyancy_frequency`` (rad s^-1); band records (sonde_bands) with the
        temperature in ``background`` also ``tropopause_altitude`` (km, WMO
        lapse-rate [C-R15]) and wave_flag bit 8192 where a band contains it;
        and, from the inputs present:

        ===========================  ============================================
        input                        adds
        ===========================  ============================================
        amplitude + wavenumber_level ``potential_energy`` = 1/2 (g/N)^2 (A/T)^2
        temperature_variance         ``potential_energy`` = 1/2 (g/N)^2 var
                                     (Wang et al. eq. 2; for one sinusoid half
                                     the amplitude form)
        wind_variance                ``kinetic_energy`` = var / 2
        wavenumber_level             ``vertical_wavelength`` (km)
        wavenumber_link              ``horizontal_wavelength`` along the link (an
                                     overestimate), ``momentum_flux`` (a lower
                                     limit) [C-R6]
        frequency (grid_3dp1/4dst)   ``period`` (h), ``phase_speed`` (ground-
                                     based); with ``eastward_wind_background``
                                     and ``northward_wind_background`` in
                                     ``background`` also
                                     ``intrinsic_frequency`` (angular) and
                                     ``intrinsic_phase_speed``; wave_flag bit
                                     2048 where intrinsic_frequency < 0
                                     (downward energy, aliasing or wrong
                                     winds: direction may be reversed; the
                                     flux is flip-invariant)
        grid wavenumbers             ``wavenumber_zonal``/``_meridional``,
                                     ``direction``, ``horizontal_wavelength``;
                                     with wavenumber_level also
                                     ``wavenumber_vertical`` (m <= 0: upward
                                     assumed [C-R7]) and ``momentum_flux``,
                                     ``_zonal``, ``_meridional`` (mPa)
        axial_ratio (hodograph)      ``direction``, ``shear_term``,
                                     ``intrinsic_frequency_ratio``,
                                     ``intrinsic_frequency``,
                                     ``coriolis_parameter``,
                                     ``horizontal_wavelength``,
                                     ``upward_fraction``; wave_flag bits 256
                                     (above max_frequency_ratio) and 512 (no
                                     omega-hat >= f) [C-R11]
        ===========================  ============================================

        Amplitudes not in K (winds, airglow emission): energy and flux are NaN,
        with a warning. Amplitudes without wavenumber_level (``swath_2d``, brightness
        temperature): no energy or flux, with a warning. Grid wavenumbers
        without wavenumber_level are ambiguous by 180 degrees. Directions are
        degrees clockwise from north, [0, 360). Units: wavenumbers km^-1
        (1/wavelength, no 2 pi); ``frequency`` s^-1 (1/period); but
        ``intrinsic_frequency``, ``coriolis_parameter`` and
        ``buoyancy_frequency`` angular, rad s^-1; momentum flux mPa;
        energies J kg^-1; ``period`` h. Computed at every point,
        flagged or not; NaN in gives NaN out. Attribute ``parameters`` (JSON)
        records the inputs and choices.

    Notes
    -----
    Grid wavenumbers are rotated to east/north by solving the 2 x 2 system with
    the local along- and cross-track directions at each point (centred,
    step-weighted bearings taken at the point; one-sided at grid and segment
    ends; NaN where the directions are parallel). Wavenumbers are 1/wavelength
    (no 2 pi).

    Differences from MATLAB (matlab_compat=True reverts the first three):
    rotation from one bearing per row, from the middle column, cross-track at
    +90 degrees (Q24 in docs/matlab_differences.md); pair background
    from the first profile; R_d 286.9 instead of 287.05 (fluxes 0.05 % larger).
    Swath flux uses
    ``wave_properties.m``'s formula with data temperature and pressure (not its
    250 K, 3 hPa). ``direction`` is the bearing of +(k, l) after the flip, not
    ``wave_properties.m``'s ``Theta = atan2d(-l, -k)``.

    >>> rec = analyse_waves(det, "limb_pairs")  # doctest: +SKIP
    >>> par = wave_parameters(rec, det, buoyancy_frequency=n_model)  # doctest: +SKIP
    """
    if not isinstance(matlab_compat, (bool, np.bool_)):
        raise TypeError("matlab_compat must be True or False.")
    if records.attrs.get("preset") == "trajectory_wavelet":
        if matlab_compat:
            raise ValueError("trajectory_wavelet records have no MATLAB version.")
        return trajectory_parameters(
            records, temperature_gradient=temperature_gradient,
            background_temperature=background_temperature, pressure=pressure,
            density=density, gravity=gravity, n_bands=n_bands,
            pseudo_momentum=pseudo_momentum, check_units=check_units)
    legacy = bool(matlab_compat)
    if "parameters" in records.attrs:  # (already run: start from the wave records)
        records = records.drop_vars([n for n in _OUTPUTS if n in records])
    has_amplitude = any(name in records for name in _AMPLITUDES)
    has_variance = "temperature_variance" in records
    hodograph = "axial_ratio" in records
    if not (has_amplitude or has_variance):
        raise ValueError("no wave amplitude or temperature_variance: not wave "
                         "records from analyse_waves (or of a known preset)")
    if has_variance and not has_amplitude:
        if legacy:
            raise ValueError("these records (temperature_variance) have no MATLAB "
                             "version: matlab_compat=True does not apply.")
        if amplitude != "voice":
            raise ValueError("these records hold a variance, not an amplitude: "
                             "leave amplitude at its default")
        wave = records["temperature_variance"].astype(float)
    else:
        amp_name = _amplitude_name(records, amplitude)
        wave = records[amp_name].astype(float)
    point_dims = tuple(d for d in wave.dims if d != "wave")
    # the energy and flux relations [C-R6] hold for temperature amplitudes only
    units = None if not has_amplitude else records[amp_name].attrs.get("units")
    not_temperature = units not in (None, "", "K", "kelvin", "Kelvin")
    if not_temperature:
        warnings.warn(
            f"{amp_name} is in {units}, not K: potential_energy and momentum_flux "
            "are NaN (their relations need a temperature amplitude).",
            UserWarning, stacklevel=2)
        wave = wave.where(False)
    geometry = ("pairs" if "pair" in point_dims else
                "groups" if "group" in point_dims else
                "bands" if "band" in point_dims or "packet" in point_dims
                else "points")
    n_mode = buoyancy_frequency
    if n_mode is None:
        n_mode = bg.BUOYANCY_FREQUENCY if legacy else "background"
    from_background = isinstance(n_mode, str)
    if from_background and n_mode != "background":
        raise ValueError('buoyancy_frequency must be None, "background", a number '
                         f'or an array, not {n_mode!r}')
    n_fixed = not from_background and np.ndim(n_mode) == 0 and not isinstance(
        n_mode, xr.DataArray)
    g_value = bg.GRAVITY if gravity is None else gravity
    if n_fixed and geometry == "bands":
        warnings.warn(_N_WARNING, UserWarning, stacklevel=2)

    # a 2-D field (swath_2d on brightness temperature, no level): only the
    # horizontal wavevector is used, so no background state is needed
    two_d = (records.attrs.get("preset") == "swath_2d" and "level" not in point_dims
             and "wavenumber_level" not in records)
    gas_constant = (bg.GAS_CONSTANT_DRY_AIR_LEGACY if legacy
                    else bg.GAS_CONSTANT_DRY_AIR)
    if two_d:
        temp = pres = rho = n_freq = None
        grav = _given(g_value, point_dims, records, "gravity")
        out = records.copy()
        _clear_flags(out)
        n_note = ""
    else:
        # background state on the records' points
        sample = _Sampler(records, background, geometry, point_dims, legacy)
        if background is not None:
            _check_same_profiles(records, background, geometry, legacy)
        temp = _given(background_temperature, point_dims, records,
                      "background_temperature")
        if temp is None:
            temp = sample(f"{var}_background", geometric=False)
            if not_temperature and background[f"{var}_background"].attrs.get(
                    "units") == units:
                temp = temp.where(False)  # (a wind or emission, no temperature)
        pres = _given(pressure, point_dims, records, "pressure")
        if pres is None:
            if background is not None and "pressure" in background:
                pres = sample("pressure", geometric=True)
            else:
                alt = sample.altitude()
                pres = alt.copy(data=height_to_pressure(alt.values))
        rho = _given(density, point_dims, records, "density")
        if rho is None:
            rho = xr.apply_ufunc(bg.air_density, pres, temp,
                                 kwargs={"gas_constant": gas_constant})
        grav = _given(g_value, point_dims, records, "gravity")
        unstable = None
        if from_background:
            n_freq, unstable, n_how = _background_n(
                records, background, var, geometry, point_dims, legacy, grav,
                gas_constant, float(buoyancy_window_km))
        else:
            n_freq = _given(n_mode, point_dims, records, "buoyancy_frequency")
        if check_units:
            _check_plausible(None if from_background else n_freq, grav, temp, pres,
                             None if density is None else rho)
        if not from_background:  # (N <= 0 is no wave-supporting layer)
            if np.ndim(n_freq) == 0:
                if float(n_freq) <= 0:
                    raise ValueError(f"buoyancy_frequency {float(n_freq):g}: must "
                                     "be above 0 rad s-1")
            elif bool((n_freq <= 0).any()):
                unstable = n_freq <= 0
                n_freq = n_freq.where(~unstable)

        out = records.copy()
        _clear_flags(out)
        points = wave.isel(wave=0, drop=True) if "wave" in wave.dims else wave
        out["background_temperature"] = _f32(_on(temp, points), "K")
        out["background_pressure"] = _f32(_on(pres, points), "hPa")
        out["background_density"] = _f32(_on(rho, points), "kg m-3")
        out["buoyancy_frequency"] = _f32(
            _on(n_freq, points), "rad s-1",
            n_how if from_background else
            f"fixed {float(n_mode):g} rad s-1, not from the data" if n_fixed
            else "given")
        n_note = f"; N is a fixed {float(n_mode):g} rad s-1" if n_fixed else ""
        if unstable is not None:
            _add_flags(out, xr.where(unstable, UNSTABLE, 0),
                       ((UNSTABLE, "unstable_background"),))
        if geometry == "bands" and "band" in point_dims:
            _add_tropopause(out, records, background, var)

    # energy [C-R6]: amplitude form, variance form (Wang et al. eq. 2)
    has_m = "wavenumber_level" in records
    ep = None
    if has_amplitude and not has_m:
        warnings.warn(
            "no vertical wavenumber in these records (swath_2d): potential energy "
            "and momentum flux are not computed; 2-D swath amplitudes are "
            "brightness-temperature amplitudes.", UserWarning, stacklevel=2)
    elif has_amplitude:
        ep = 0.5 * (grav / n_freq) ** 2 * (wave / temp) ** 2
        out["potential_energy"] = _f32(ep, "J kg-1",
                                       "potential energy per unit mass, amplitude "
                                       "form [C-R6]" + n_note)
    else:
        ep = 0.5 * (grav / n_freq) ** 2 * wave
        out["potential_energy"] = _f32(
            ep, "J kg-1", "1/2 (g/N)^2 band mean (T'/T)^2, variance form (Wang et "
            "al. eq. 2): half the amplitude form for one sinusoid" + n_note)
    if "wind_variance" in records:
        out["kinetic_energy"] = _f32(0.5 * records["wind_variance"].astype(float),
                                     "J kg-1", "1/2 band mean (u'^2 + v'^2) (Wang "
                                     "et al. eq. 1)")

    upward = False
    if has_m:
        m_grid = records["wavenumber_level"].astype(float)
        out["vertical_wavelength"] = _f32(1 / np.abs(m_grid), "km")

    if "wavenumber_link" in records:
        kh = np.abs(records["wavenumber_link"].astype(float))
        out["horizontal_wavelength"] = _f32(
            1 / kh, "km", "along the line joining the two profiles: an overestimate")
        if ep is not None:
            out["momentum_flux"] = _f32(
                rho * ep * kh / np.abs(m_grid) * 1e3, "mPa",
                "absolute, from the projected horizontal wavenumber: a lower "
                "limit [C-R6]")

    grid = "wavenumber_x" in records
    fitted = "wavenumber_east" in records  # (limb_triplets)
    if "wavenumber_along_track" in records or grid or fitted:
        if fitted:
            k_east = records["wavenumber_east"].astype(float)
            k_north = records["wavenumber_north"].astype(float)
        else:
            k_east, k_north = (_rotate_grid(records) if grid
                               else _rotate(records, legacy))
        if has_m:
            upward = True
            flip = xr.where(m_grid > 0, -1.0, 1.0)
            k_east, k_north, m = k_east * flip, k_north * flip, m_grid * flip
            out["wavenumber_vertical"] = _f32(
                m, "km-1", "1/wavelength; m <= 0: upward propagation assumed [C-R7]")
            # [Mz, Mm] = rho/2 ((k, l) / |m|) (g/N)^2 (A/T)^2, in mPa [C-R7]
            scale = rho / 2 * (grav / n_freq) ** 2 * (wave / temp) ** 2 * 1e3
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
        if "frequency" in records and has_m:  # (grid_3dp1)
            _add_frequency(out, records["frequency"].astype(float) * flip,
                           k_east, k_north, sample, background)

    if hodograph:
        state = {"temperature": temp, "buoyancy_frequency": n_freq,
                 "gravity": grav, "gas_constant": gas_constant}
        winds = [f"{w}_wind_background" for w in ("eastward", "northward")]
        if background is not None and all(w in background for w in winds):
            for w in winds:
                state[w.replace("_background", "_shear")] = sample.slope(w)
        elif shear_correction:
            raise ValueError("shear_correction=True needs eastward_wind_background "
                             "and northward_wind_background in `background`.")
        found, bits = hodograph_parameters(
            records, state, shear_correction=bool(shear_correction),
            max_frequency_ratio=float(max_frequency_ratio))
        for name, (value, units, comment) in found.items():
            if name == "horizontal_wavelength":
                comment += n_note
            out[name] = _f32(value, units, comment)
        _add_flags(out, bits)

    # new variables in the records' dimension order
    for name in set(out.data_vars) - set(records.data_vars):
        value = out[name]
        out[name] = value.transpose(*[d for d in wave.dims if d in value.dims], ...)

    record = {
        "amplitude": amplitude,
        "amplitude_variable": None if not has_amplitude else amp_name,
        "matlab_compat": legacy,
        "buoyancy_frequency": (f"{var}_background, N^2 averaged over "
                               + (f"{float(buoyancy_window_km):g} km"
                                  if geometry != "bands" else "the band or "
                                  "packet") + " [C-R14]"
                               if from_background else _describe(n_mode)),
        "gravity": _describe(g_value),
        "temperature": ("given" if background_temperature is not None
                        else f"{var}_background"),
        "pressure": ("given" if pressure is not None else
                     "pressure of background" if background is not None
                     and "pressure" in background else "height_to_pressure(altitude)"),
        "density": ("given" if density is not None else
                    f"air_density, R_d {gas_constant}"),
        "upward_propagation_assumed": upward,
        "corrections": "none (no observational filter, no attenuation)",
        "package_version": __version__,
    }
    if has_variance and not has_amplitude:
        record["potential_energy_form"] = "variance (Wang et al. 2005 eq. 2)"
    if hodograph:
        record.update(shear_correction=bool(shear_correction),
                      max_frequency_ratio=float(max_frequency_ratio),
                      direction="upward energy assumed")
    if two_d:
        for key in ("buoyancy_frequency", "temperature", "pressure", "density"):
            record[key] = "not used (2-D field: no energy or flux)"
    out.attrs["parameters"] = json.dumps(record)
    return out


def _background_n(records, background, var, geometry, point_dims, legacy,
                  gravity, gas_constant, window_km):
    """(N on the records' points, N < 0.005 mask, comment) from the detrended
    Dataset's background temperature [C-R14]."""
    from atmosgw.curate.analysis.detrend import _heights
    from atmosgw.curate.data import states

    name = f"{var}_background"
    if background is None or name not in background:
        raise ValueError(
            f'buoyancy_frequency="background" (the default) needs the detrended '
            f"Dataset holding {name} as `background`; or pass buoyancy_frequency= "
            "(a number such as 0.02, or values from a reanalysis: "
            "parameters.background.buoyancy_frequency)")
    field = background[name].astype(float)
    units = field.attrs.get("units")
    if units not in (None, "K"):  # (e.g. airglow emission, winds): no N
        warnings.warn(
            f"{name} is in {units}, not K: buoyancy_frequency and what uses it "
            "(potential energy, momentum flux, hodograph horizontal wavelength) "
            "are NaN. Pass buoyancy_frequency= (e.g. a reanalysis temperature "
            "sampled to these points, through gw.buoyancy_frequency) for them.",
            UserWarning, stacklevel=3)
        return np.nan, None, f"NaN: {name} is in {units}, not a temperature"
    if "level" not in field.dims:
        raise ValueError(f"{name} has no level dimension: N needs profiles; "
                         "pass buoyancy_frequency=")
    dims = field.dims
    axis = dims.index("level")
    altitude = _heights(background, dims)
    pres, use_p, form = None, None, "height form"
    # pressure estimated from height: the height is the measurement, so the
    # height form; grid_4d heights are pressure altitudes (pressure exact).
    # Pressure-height data with estimated pressure (none known in the readers)
    # would take the height form: the N^2 lapse term off by T_std/T, ~1-3 % of
    # N^2 in the stratosphere.
    pressure_altitude = "pressure altitude" in (
        str(background.attrs.get("altitude_comment", ""))
        + str(background["altitude"].attrs.get("comment", ""))).lower()
    if "pressure" in background or pressure_altitude:
        pres = (np.asarray(background["pressure"].broadcast_like(field)
                           .transpose(*dims).values, dtype=float)
                if "pressure" in background else height_to_pressure(altitude))
        use_p = np.isfinite(pres)
        if not pressure_altitude and "pressure_flag" in background:
            flag = background["pressure_flag"].broadcast_like(field).transpose(*dims)
            use_p &= ~states.has_state(np.asarray(flag.values), "derived")
        share = float(np.mean(use_p[np.isfinite(field.values)])) if np.any(
            np.isfinite(field.values)) else 0.0
        form = ("pressure form" if share == 1.0 else "height form" if share == 0.0
                else f"pressure form at {100 * share:.0f} % of points, height "
                     "form elsewhere")
    g = _profile_gravity(gravity, field)
    n2 = bg.buoyancy_frequency_squared(field.values, altitude, pres, use_p,
                                       axis=axis, gravity=g,
                                       gas_constant=gas_constant)
    how = f"from {name} [C-R14], {form}"
    if geometry != "bands" and window_km > 0:
        n2 = bg.smooth_levels(n2, altitude, window_km, axis=axis)
        how += f", N^2 averaged over {window_km:g} km"
    elif geometry == "bands":
        how += ", N^2 averaged over the band or packet"
    work = background.assign(_buoyancy_n2=(dims, n2))
    n2 = _Sampler(records, work, geometry, point_dims, legacy)(
        "_buoyancy_n2", geometric=False)
    floor = bg.MIN_BUOYANCY_FREQUENCY ** 2
    unstable = np.isfinite(n2) & (n2 < floor)
    n_freq = np.sqrt(n2.where(n2 >= floor))
    return n_freq, unstable, how + (f"; NaN where N < {bg.MIN_BUOYANCY_FREQUENCY:g} "
                                    "rad s-1 (wave_flag 4096)")


def _profile_gravity(gravity, field):
    """gravity (from _given) as a number or an array on field's dimensions, for N
    on the background's profiles."""
    if np.ndim(gravity) == 0:
        return float(gravity)
    values = gravity.values
    finite = values[np.isfinite(values)]
    if finite.size and np.all(finite == finite[0]):
        return float(finite[0])
    if set(gravity.dims) <= set(field.dims):
        return xr.Variable(gravity.dims, values).set_dims(
            dict(field.sizes)).transpose(*field.dims).values
    raise ValueError(
        f"gravity varies over {gravity.dims}, which N from the background "
        f"{field.dims} cannot use: pass buoyancy_frequency= too, or one gravity.")


def _add_tropopause(out, records, background, var):
    """Band records: tropopause_altitude per profile [C-R15] from the raw
    temperature, and wave_flag bit 8192 where a band contains it."""
    from atmosgw.curate.analysis.detrend import _heights

    if background is None or var not in background or "profile" not in out.dims:
        return
    t = background[var].astype(float).transpose("profile", "level")
    alt = _heights(background, ("profile", "level"))
    tp = bg.find_tropopause(alt, t.values)
    out["tropopause_altitude"] = _f32(
        xr.DataArray(tp, dims=("profile",)), "km",
        "WMO lapse-rate tropopause of the profile's temperature, 5-20 km [C-R15]")
    inside = ((records["band_bottom"] < out["tropopause_altitude"])
              & (out["tropopause_altitude"] < records["band_top"]))
    _add_flags(out, xr.where(inside, SPANS_TROPOPAUSE, 0),
               ((SPANS_TROPOPAUSE, "band_contains_tropopause"),))


def _amplitude_name(records, amplitude):
    """The records' variable for the chosen amplitude."""
    if amplitude == "voice":
        pairs = "pair" in records.dims or "group" in records.dims
        return "amplitude_covarying" if pairs else "amplitude_voice"
    if amplitude in ("amplitude_covarying_max", "amplitude_voice_max"):
        if amplitude not in records:
            raise ValueError(f"these records hold no {amplitude} (limb_triplets "
                             "only)")
        return amplitude
    if amplitude == "hilbert":
        if "amplitude_hilbert" not in records:
            raise ValueError("these records hold no amplitude_hilbert (limb_1d with "
                             "ndst, swaths, grid_3dp1 and grid_4dst only)")
        if "wave" in records.dims:
            raise ValueError("amplitude_hilbert is one envelope per point, not per "
                             "wave: use n_waves=1 or amplitude='voice'")
        return "amplitude_hilbert"
    if amplitude != "boosted":
        raise ValueError(
            f'amplitude must be "voice", "boosted" or "hilbert", not {amplitude!r}')
    if "amplitude_boosted" not in records:
        raise ValueError(
            "these records hold no boosted amplitude (limb_pairs never do; "
            "the other presets only with boost=True)")
    if "wave" in records.dims:
        raise ValueError("the boosted amplitude is defined for the dominant wave "
                         "only: use n_waves=1 or amplitude='voice'")
    return "amplitude_boosted"


def _clear_flags(out):
    """Clear the wave_flag bits an earlier wave_parameters set, and their names
    (found by name: the bits of the detection and noise floor are kept)."""
    if "wave_flag" not in out:
        return
    flag = out["wave_flag"]
    masks = np.atleast_1d(flag.attrs.get("flag_masks", []))
    names = flag.attrs.get("flag_meanings", "").split()
    owned = sum(int(b) for b, name in zip(masks, names) if name in _OWN_FLAGS)
    if owned:
        kept = [(b, name) for b, name in zip(masks, names) if name not in _OWN_FLAGS]
        out["wave_flag"] = (flag & ~flag.dtype.type(owned)).assign_attrs({
            **flag.attrs, "flag_masks": np.array([b for b, _ in kept], flag.dtype),
            "flag_meanings": " ".join(name for _, name in kept)})


def _add_flags(out, bits, owned_bits=((HIGH_FREQUENCY, "high_frequency"),
                                       (NO_FREQUENCY, "no_intrinsic_frequency"))):
    """Set the owned_bits of wave_flag to bits (those of an earlier run are
    cleared; the other bits kept) and name them in its attributes."""
    flag = out["wave_flag"]
    owned = flag.dtype.type(sum(b for b, _ in owned_bits))
    bits = bits.astype(flag.dtype).broadcast_like(flag).transpose(*flag.dims)
    out["wave_flag"] = ((flag & ~owned) | bits).astype(flag.dtype)
    out["wave_flag"].attrs = dict(flag.attrs)
    masks = [int(b) for b in np.atleast_1d(flag.attrs.get("flag_masks", []))]
    names = flag.attrs.get("flag_meanings", "").split()
    for bit, name in owned_bits:
        if bit not in masks:
            masks.append(bit)
            names.append(name)
    out["wave_flag"].attrs.update(flag_masks=np.array(masks, dtype=flag.dtype),
                                  flag_meanings=" ".join(names))


# (low, high, likely mistake): bounds wide enough for any real atmosphere (up to
# the lower thermosphere), so only a wrong unit or convention falls outside
_PLAUSIBLE = {
    "buoyancy_frequency": (0.005, 0.1, "N must be angular (rad s-1), not cyclic "
                           "(N/2pi) or N^2"),
    "gravity": (9.0, 10.0, "gravity must be in m s-2"),
    "background_temperature": (100.0, 500.0, "the background temperature must be in K, "
                    "not degC (and not a perturbation)"),
    "pressure": (1e-6, 1100.0, "pressure must be in hPa, not Pa"),
    "density": (0.0, 2.0, "density must be in kg m-3, not g m-3"),
}


def _check_plausible(n_freq, grav, temp, pres, rho):
    """ValueError naming the likely unit mistake if a finite value lies outside
    ``_PLAUSIBLE`` (NaN ignored; a density must also be above 0)."""
    for name, value in (("buoyancy_frequency", n_freq), ("gravity", grav),
                        ("background_temperature", temp), ("pressure", pres),
                        ("density", rho)):
        if value is None:
            continue
        v = np.asarray(getattr(value, "values", value), dtype=float)
        v = v[np.isfinite(v)]
        if name == "buoyancy_frequency":
            v = v[v > 0]  # (N <= 0 is refused or masked by the caller)
        if v.size == 0:
            continue
        low, high, hint = _PLAUSIBLE[name]
        lo, hi = float(v.min()), float(v.max())
        if name == "buoyancy_frequency":
            # (the median of the values above 0, so weakly stable or mixed layers
            # in an N profile pass; cyclic N or N^2 moves the whole profile below
            # 0.005)
            lo = float(np.median(v))
        if lo < low or hi > high or (name == "density" and lo <= 0.0):
            what = "median" if name == "buoyancy_frequency" else "lowest"
            raise ValueError(f"{name} {what} {lo:g}, highest {hi:g}: outside the "
                             f"plausible {low:g} to {high:g}: {hint}. If the values "
                             "are right (e.g. another planet), pass "
                             "check_units=False.")


def _given(value, point_dims, records, name):
    """A given number or array as something that broadcasts to the points; a
    DataArray with other dimensions, sizes or labels than the records' is a
    ValueError (xarray would pair every record with every value)."""
    if value is None:
        return None
    if isinstance(value, xr.DataArray):
        extra = [d for d in value.dims if d not in point_dims]
        if extra:
            raise ValueError(
                f"{name} has dimension {', '.join(map(str, extra))}, which the "
                f"records' points {point_dims} do not: give it on those (pairs: "
                "e.g. the mean of profiles profile_a and profile_b).")
        for d in value.dims:
            if value.sizes[d] != records.sizes[d]:
                raise ValueError(f"{name} has {value.sizes[d]} values along {d}, "
                                 f"the records {records.sizes[d]}.")
            if (d in value.indexes and d in records.indexes
                    and not value.indexes[d].equals(records.indexes[d])):
                raise ValueError(f"{name} has other {d} labels than the records.")
        return value
    value = np.asarray(value, dtype=float)
    if value.ndim == 0:
        return float(value)
    return xr.DataArray(value, dims=point_dims)


# largest difference between the records' and the background's positions: rounding
# (float32, MATLAB datenums), far below the spacing of profiles or levels
_SAME_KM = 1.0
_SAME_ALTITUDE_KM = 0.01
_SAME_TIME = np.timedelta64(100, "ms")


def _check_same_profiles(records, background, geometry, legacy):
    """ValueError if the background's latitude, longitude, time or altitude, put on
    the records' points as analyse_waves does, differ from the records'. A variable
    missing from either is not checked; NaN and NaT are ignored."""
    from atmosgw.curate.analysis._groups import _centroid, _mean_time

    def both(name):
        return name in records and name in background

    def refuse(what):
        raise ValueError(
            f"`background` does not match the records: {what}. Pass the Dataset "
            "given to analyse_waves, with the same profiles in the same order.")

    # (Variables: labels must not reorder anything)
    ours = {n: records[n].variable for n in _WHERE if both(n)}
    theirs = {n: background[n].variable for n in _WHERE if both(n)}
    if geometry in ("pairs", "groups"):
        members = (records["profile_index"].values.T if geometry == "groups" else
                   np.stack([records["profile_a"].values,
                             records["profile_b"].values])) - 1  # [member x record]
        n_prof = background.sizes.get("profile", 0)
        if members.size and members.max() >= n_prof:
            refuse(f"it has {n_prof} profiles, the records use profile "
                   f"{members.max() + 1}")
        dim = "pair" if geometry == "pairs" else "group"
        on = {n: v.set_dims({"profile": n_prof, **v.sizes})
              .transpose("profile", ...).values[members] for n, v in theirs.items()}
        dims = {n: (dim, *(d for d in v.dims if d != "profile"))
                for n, v in theirs.items()}
        # the members themselves (a midpoint is the same for a reversed pair):
        # separation and signed time difference of each member pair, as stored
        if geometry == "pairs":
            first, second = np.array([0]), np.array([1])
        else:
            first, second = np.array(list(itertools.combinations(
                range(members.shape[0]), 2))).T
        between = {}
        if "latitude" in on and "longitude" in on and "separation" in records:
            between["separation"] = (dims["latitude"], haversine(
                on["latitude"][first], on["longitude"][first],
                on["latitude"][second], on["longitude"][second]), _SAME_KM)
        if "time" in on and "time_difference" in records and np.issubdtype(
                on["time"].dtype, np.datetime64):
            step = on["time"][second] - on["time"][first]
            seconds = np.where(np.isnat(step), np.nan,
                               step / np.timedelta64(1, "us") / 1e6)
            # (stored as float32: 1e-6 relative)
            between["time_difference"] = (dims["time"], seconds,
                                          0.1 + 1e-6 * np.abs(seconds))
        for name, (dims_b, values, limit) in between.items():
            stored = records[name].variable.astype(float)
            if geometry == "pairs":
                found, limit = values[0], np.broadcast_to(limit, values.shape)[0]
            else:
                dims_b = (*dims_b, "member_pair")
                found = np.moveaxis(values, 0, -1)
                limit = np.moveaxis(np.broadcast_to(limit, values.shape), 0, -1)
            if set(dims_b) <= set(stored.dims) and all(
                    stored.sizes[d] == n for d, n in zip(dims_b, found.shape)):
                with np.errstate(invalid="ignore"):
                    wrong = abs(stored - xr.Variable(dims_b, found)) > xr.Variable(
                        dims_b, limit)
                if bool(wrong.any()):
                    refuse(f"the {name} of the profiles of a {dim} differs (other "
                           "profiles, or in another order)")
        if "latitude" in on and "longitude" in on:
            on["latitude"], on["longitude"] = _centroid(on["latitude"],
                                                        on["longitude"])
        if "time" in on:
            on["time"] = _mean_time(on["time"].astype("datetime64[us]"))
        if "altitude" in on:
            on["altitude"] = np.mean(on["altitude"], axis=0)
        theirs = {n: xr.Variable(dims[n], v) for n, v in on.items()}
    for name in ours:
        for d in set(ours[name].dims) & set(theirs[name].dims):
            if ours[name].sizes[d] != theirs[name].sizes[d]:
                refuse(f"{theirs[name].sizes[d]} values along {d}, not "
                       f"{ours[name].sizes[d]}")
    # bands and packets: at one of the profile's levels
    reduce = ("level",) if geometry == "bands" else ()

    def apart(difference, limit):
        difference = abs(difference)
        if reduce:
            difference = difference.min(reduce)  # (skips NaN, NaT)
        return bool((difference > limit).any())

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # (all-NaN profiles)
        if "latitude" in ours and "longitude" in ours:
            lat1, lon1, lat2, lon2 = xr.broadcast(*(
                xr.DataArray(v[n]) for v in (ours, theirs)
                for n in ("latitude", "longitude")))
            distance = lat1.copy(data=haversine(
                *(np.asarray(v.values, float) for v in (lat1, lon1, lat2, lon2))))
            if apart(distance, _SAME_KM):
                refuse("the latitudes and longitudes differ")
        if "time" in ours and np.issubdtype(ours["time"].dtype, np.datetime64) \
                and np.issubdtype(theirs["time"].dtype, np.datetime64):
            if apart(ours["time"] - theirs["time"], _SAME_TIME):
                refuse("the times differ")
        if "altitude" in ours and geometry != "bands":
            if apart(ours["altitude"].astype(float) - theirs["altitude"],
                     _SAME_ALTITUDE_KM):
                refuse("the altitudes (km) differ")


class _Sampler:
    """Variables of the detrended Dataset on the records' points: the same
    points, profile pairs (mean of the two profiles, geometric for pressure;
    legacy the first) or height bands (mean over the band's levels)."""

    def __init__(self, records, background, geometry, point_dims, legacy):
        self.records, self.background = records, background
        self.geometry, self.point_dims, self.legacy = geometry, point_dims, legacy

    def _field(self, name):
        if self.background is None or name not in self.background:
            raise ValueError(f"{name} not found: pass the detrended Dataset as "
                             f"`background`, or give the values explicitly")
        return self.background[name].astype(float)

    def __call__(self, name, geometric):
        field = self._field(name)
        if self.geometry == "points":
            dims = tuple(d for d in self.point_dims if d in field.dims)
            return xr.DataArray(field.transpose(*dims).values, dims=dims)
        values = field.transpose("profile", "level").values
        if self.geometry == "bands":
            reduce = _geometric_mean if geometric else np.mean
            return self._bands(values, reduce)
        if self.geometry == "groups":  # mean over the members (1-based indices)
            members = values[self.records["profile_index"].values - 1]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                group = (np.exp(np.mean(np.log(members), axis=1)) if geometric
                         else np.mean(members, axis=1))
            return xr.DataArray(group, dims=("group", "level"))
        first = values[self.records["profile_a"].values - 1]  # 1-based indices
        if self.legacy:
            return xr.DataArray(first, dims=("pair", "level"))
        second = values[self.records["profile_b"].values - 1]
        pair = np.sqrt(first * second) if geometric else 0.5 * (first + second)
        return xr.DataArray(pair, dims=("pair", "level"))

    def altitude(self):
        """Altitude (km) on the points, for the pressure fallback."""
        if self.geometry == "bands":
            lo, hi, dims = _extents(self.records)
            mid = 0.5 * (lo + hi)
            return xr.DataArray(mid[0] if dims == ("band",) else mid, dims=dims)
        if self.legacy and self.geometry == "pairs" and self.background is not None:
            return self("altitude", geometric=False)
        return self.records["altitude"]

    def slope(self, name):
        """Least-squares slope (per metre) over each band's levels."""
        values = self._field(name).transpose("profile", "level").values

        def fit(z_km, y):
            z = (z_km - z_km.mean()) * 1e3
            return float(np.sum(z * (y - y.mean())) / np.sum(z * z))
        return self._bands(values, fit, with_height=True)

    def _bands(self, values, reduce, with_height=False):
        from atmosgw.curate.analysis.detrend import BAND_TOLERANCE_KM, _heights
        alt = np.asarray(_heights(self.background, ("profile", "level")), float)
        lo, hi, dims = _extents(self.records)
        lo = np.broadcast_to(lo, (values.shape[0], lo.shape[-1]))
        hi = np.broadcast_to(hi, lo.shape)
        result = np.full(lo.shape, np.nan)
        for b in range(lo.shape[1]):
            for p in range(values.shape[0]):
                ok = ((alt[p] >= lo[p, b] - BAND_TOLERANCE_KM)
                      & (alt[p] <= hi[p, b] + BAND_TOLERANCE_KM)
                      & np.isfinite(values[p]))
                if np.count_nonzero(ok) < 2:
                    continue
                result[p, b] = (reduce(alt[p, ok], values[p, ok]) if with_height
                                else reduce(values[p, ok]))
        return xr.DataArray(result, dims=("profile", dims[-1]))


def _extents(records):
    """(bottom, top, dims) in km of the records' height ranges: band_bottom/top
    on band (sonde_bands), or packet_bottom/top on (profile, packet) (zink01)."""
    if "packet_bottom" in records:
        return (records["packet_bottom"].transpose("profile", "packet").values,
                records["packet_top"].transpose("profile", "packet").values,
                ("profile", "packet"))
    return (records["band_bottom"].values[None, :].astype(float),
            records["band_top"].values[None, :].astype(float), ("band",))


def _geometric_mean(x):
    return float(np.exp(np.mean(np.log(x))))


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


def _rotate_grid(records):
    """grid_4d wavenumbers (x, y) -> (zonal, meridional), km^-1, with the local
    directions of +x and +y (the tangent plane turns away from its centre)."""
    lat = records["latitude"].transpose("x", "y").values
    lon = records["longitude"].transpose("x", "y").values
    dims = ("x", "y")
    a = np.radians(xr.DataArray(_centred_bearing(lat, lon, 0, None), dims=dims))
    b = np.radians(xr.DataArray(_centred_bearing(lat, lon, 1, None), dims=dims))
    det = np.sin(a - b)
    det = det.where(np.abs(det) > 1e-6)
    f_x = records["wavenumber_x"].astype(float)
    f_y = records["wavenumber_y"].astype(float)
    return (f_x * np.cos(b) - f_y * np.cos(a)) / det, (f_y * np.sin(a)
                                                         - f_x * np.sin(b)) / det


def _add_frequency(out, frequency, k_east, k_north, sample, background):
    """grid_3dp1: period and ground-based phase speed; with background winds
    also the intrinsic frequency and phase speed [C-R13]. frequency (1/period, s^-1)
    is signed for the wavevector after the upward flip."""
    kh = np.hypot(k_east, k_north)  # km^-1
    out["period"] = _f32(1 / np.abs(frequency) / 3600.0, "h", "ground-based")
    out["phase_speed"] = _f32(
        frequency / kh * 1e3, "m s-1",
        "ground-based, along direction (negative: phase moves the other way)")
    winds = ("eastward_wind_background", "northward_wind_background")
    if background is None or not all(w in background for w in winds):
        return
    u, v = (sample(w, geometric=False) for w in winds)
    intrinsic = frequency - (k_east * u + k_north * v) / 1e3  # 1/period, s^-1
    out["intrinsic_frequency"] = _f32(
        2 * np.pi * intrinsic, "rad s-1",
        "angular, Doppler-shifted by the background wind; negative "
        "(wave_flag 2048): inconsistent with the assumed upward energy "
        "(downward energy, aliasing or background-wind errors); direction may "
        "then be reversed, the momentum flux sign is unaffected")
    _add_flags(out, xr.where(intrinsic < 0, NOT_UPWARD, 0), (
        (NOT_UPWARD, "frequency_not_upward"),))
    out["intrinsic_phase_speed"] = _f32(intrinsic / kh * 1e3, "m s-1",
                                        "along direction")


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
    """A float32 DataArray with units (and a comment) and no other attributes:
    arithmetic keeps the first operand's, which describe another quantity."""
    value = value if isinstance(value, xr.DataArray) else xr.DataArray(value)
    attrs = {"units": units}
    if comment:
        attrs["comment"] = comment
    out = value.astype(np.float32)
    out.attrs = attrs
    return out


def _describe(value):
    return float(value) if np.ndim(value) == 0 and not isinstance(
        value, xr.DataArray) else "array"
