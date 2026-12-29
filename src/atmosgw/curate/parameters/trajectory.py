"""``wave_parameters`` for ``"trajectory_wavelet"`` records (balloons, aircraft):
momentum flux from wavelet cospectra [C-R17], the balloon's isopycnal vertical
velocity scaled to isentropes [C-R18], kinetic energy and temperature variance.
After Green et al. (2024, https://doi.org/10.1029/2023JD039927), Sect. 2.
New (no MATLAB version); established; interfaces may change.

``colocated_profiles`` gives the background temperature and its gradient at
the balloon from nearby profiles (e.g. GNSS RO, as Green et al. used COSMIC).
"""

import json
import warnings

import numpy as np
import xarray as xr

from atmosgw.curate import __version__
from atmosgw.curate.parameters import background as bg

EARTH_ROTATION = 7.2921e-5  # rad s^-1


def trajectory_parameters(records, *, temperature_gradient=None,
                          background_temperature=None, pressure=None, density=None,
                          gravity=None, n_bands=3, pseudo_momentum=False,
                          check_units=True):
    """See wave_parameters (trajectory_wavelet records)."""
    info = json.loads(records.attrs["analysis"])
    balloon = records.attrs.get("platform") == "balloon"
    g = bg.GRAVITY if gravity is None else float(gravity)
    r_d = bg.GAS_CONSTANT_DRY_AIR
    cp = r_d / bg.KAPPA
    ts = ("flight", "sample")
    segment = records["segment"].values
    lat = records["latitude"].values

    def field(value, name):
        """value (number or (flight, sample) DataArray/array) as an array."""
        if value is None:
            return None
        if isinstance(value, xr.DataArray):
            value = value.transpose(*ts).values
        return np.broadcast_to(np.asarray(value, dtype=float), segment.shape)

    temp = field(background_temperature, "background_temperature")
    if temp is None:
        temp = records["temperature"].values.astype(float)
    pres = field(pressure, "pressure")
    if pres is None:
        pres = records["pressure"].values.astype(float)
    rho = field(density, "density")
    if rho is None:
        rho = bg.air_density(pres, temp, gas_constant=r_d)
    rho = _segment_mean(rho, segment)  # (Green et al.: segment-mean density)
    if check_units and np.nanmax(np.abs(rho), initial=0) > 2:
        raise ValueError("density above 2 kg m-3: pressure not in hPa?")
    factor = np.ones(segment.shape)
    if balloon:
        if temperature_gradient is None:
            raise ValueError(
                "balloon records need temperature_gradient (dT/dz, K/km, at the "
                "balloon; e.g. from colocated_profiles with GNSS RO) to scale the "
                "balloon's vertical motion to isentropes [C-R18]; 0 (isothermal) "
                "gives the factor c_p/R = 3.5.")
        gamma = field(temperature_gradient, "temperature_gradient") / 1e3  # K m-1
        if check_units and np.nanmax(np.abs(gamma), initial=0) > 0.05:
            raise ValueError("temperature_gradient beyond 50 K/km: not K/km?")
        # [C-R18]: isentrope / isopycnal displacement, segment mean (Green et al.)
        factor = _segment_mean((g / r_d + gamma) / (gamma + g / cp), segment)

    scale_name = "period" if balloon else "wavelength"
    scales = records[scale_name].values.astype(float)
    weight = info["dln_scale"] / (2 * info["cospectrum_k2"])
    # scales used per sample: balloons 10 min to min(1 day, inertial period)
    lo = np.full(segment.shape, scales[0])
    hi = np.full(segment.shape, scales[-1])
    if balloon:
        lo[:] = info["min_period_s"]
        f = 2 * EARTH_ROTATION * np.abs(np.sin(np.deg2rad(lat)))
        with np.errstate(divide="ignore"):
            hi = np.minimum(info["max_period_s"], 2 * np.pi / f)
    use = (scales[None, None, :] >= lo[..., None] * (1 - 1e-9)) & (
        scales[None, None, :] <= hi[..., None] * (1 + 1e-9))
    # band of each (sample, scale): equal steps in log(scale) between lo and hi
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.log(scales[None, None, :] / lo[..., None]) / np.log(
            hi[..., None] / lo[..., None])
    band = np.clip(np.floor(frac * n_bands), 0, n_bands - 1)
    pseudo = np.ones(use.shape)
    if balloon and pseudo_momentum:
        omega = 2 * np.pi / scales
        coriolis = 2 * EARTH_ROTATION * np.sin(np.deg2rad(lat))
        pseudo = 1 - coriolis[..., None] ** 2 / omega[None, None, :] ** 2

    out = records.copy()
    out["background_density"] = (ts, rho.astype(np.float32), {
        "units": "kg m-3", "comment": "segment mean of p / (R_d T) [C-R8]"})
    if balloon:
        out["isentrope_factor"] = (ts, factor.astype(np.float32), {
            "units": "1", "comment": "isentrope over isopycnal displacement, segment "
            "mean [C-R18]"})
    nan_coef = np.full(use.shape, np.nan + 0j)
    wavelet = {n: (records[f"wavelet_{n}"].values.astype(np.complex128)
                   if f"wavelet_{n}" in records else nan_coef)
               for n in ("eastward_wind", "northward_wind", "upward_velocity",
                         "temperature")}
    # (no factor or density, e.g. no nearby profiles: NaN, not zero flux)
    missing = ((records["wave_flag"].values > 0) | ~np.isfinite(factor)
               | ~np.isfinite(rho))

    def available(*names):
        """Scales used where every named coefficient is finite."""
        ok = use.copy()
        for n in names:
            ok &= np.isfinite(wavelet[n])
        return ok

    def summed(values, ok):
        """Sum over the available scales; NaN where none is available (missing
        data are not zero power or flux)."""
        out = np.sum(np.where(ok, values, 0.0), axis=-1)
        out[missing | ~ok.any(axis=-1)] = np.nan
        return out

    total = {}
    if "wavelet_upward_velocity" in records:
        ww = np.conj(wavelet["upward_velocity"]) * factor[..., None]
        both = available("eastward_wind", "northward_wind", "upward_velocity")
        with np.errstate(invalid="ignore", divide="ignore"):
            fraction = both.sum(axis=-1) / use.sum(axis=-1)
        out["momentum_flux_scale_fraction"] = (ts, fraction.astype(np.float32), {
            "units": "1", "comment": "fraction of the scales used where u, v and w "
            "coefficients all exist (below 1 near leg or segment ends, from the cone "
            "of influence: the flux there is a sum over fewer scales)"})
        for comp, name in (("eastward_wind", ("east", "west")),
                           ("northward_wind", ("north", "south"))):
            ok = available(comp, "upward_velocity")
            co = (wavelet[comp] * ww).real * weight * pseudo
            for sign, label in ((1, name[0]), (-1, name[1])):
                part = np.where(sign * co > 0, co, 0.0)
                flux = rho * summed(part, ok) * 1e3  # mPa
                total[label] = flux
                per_band = np.stack([rho * summed(part, ok & (band == b)) * 1e3
                                     for b in range(n_bands)], axis=-1)
                out[f"momentum_flux_{label}"] = (ts, flux.astype(np.float32), {
                    "units": "mPa", "comment": f"sum of the {label}ward (sign "
                    f"{'+' if sign > 0 else '-'}) cospectrum coefficients; upward "
                    "propagation assumed [C-R17]"})
                out[f"momentum_flux_{label}_band"] = (ts + ("band",),
                                                      per_band.astype(np.float32),
                                                      {"units": "mPa"})
        zonal = total["east"] + total["west"]
        merid = total["north"] + total["south"]
        out["momentum_flux_zonal"] = (ts, zonal.astype(np.float32), {
            "units": "mPa", "comment": "east + west (positive eastward) [C-R17]"})
        out["momentum_flux_meridional"] = (ts, merid.astype(np.float32), {
            "units": "mPa", "comment": "north + south (positive northward)"})
        out["momentum_flux"] = (ts, np.hypot(zonal, merid).astype(np.float32),
                                {"units": "mPa", "comment": "magnitude"})
    power = sum(np.abs(wavelet[n]) ** 2 for n in ("eastward_wind", "northward_wind"))
    ke = 0.5 * summed(power, available("eastward_wind", "northward_wind")) * weight
    out["kinetic_energy"] = (ts, ke.astype(np.float32), {
        "units": "J kg-1", "comment": "1/2 (u'^2 + v'^2) over the scales used"})
    if "wavelet_temperature" in records:
        tv = summed(np.abs(wavelet["temperature"]) ** 2,
                    available("temperature")) * weight
        out["temperature_perturbation_variance"] = (ts, tv.astype(np.float32), {
            "units": "K2", "comment": "T'^2 over the scales used"})
    out = out.assign_coords(band=np.arange(1, n_bands + 1))
    out["band"].attrs["comment"] = ("equal steps in log(scale) between the "
                                    "sample's scale limits, 1 = shortest")
    out.attrs["parameters"] = json.dumps({
        "preset": "trajectory_wavelet", "platform": records.attrs.get("platform"),
        "temperature_gradient": "given" if balloon else "not used",
        "temperature": "given" if background_temperature is not None
        else "measured, regridded",
        "density": "given" if density is not None else
        f"segment mean of p / (R_d T), R_d {r_d}",
        "scale_limits": ("10 min to min(1 day, inertial period)" if balloon
                         else "as analysed"),
        "n_bands": n_bands, "pseudo_momentum": bool(pseudo_momentum),
        "upward_propagation_assumed": True, "package_version": __version__})
    return out


def _segment_mean(value, segment):
    """value replaced by its mean (NaN ignored) over each (flight, segment)."""
    out = np.full(segment.shape, np.nan)
    for k in range(segment.shape[0]):
        for s in np.unique(segment[k][segment[k] > 0]):
            sel = segment[k] == s
            v = value[k][sel]
            if np.isfinite(v).any():
                out[k][sel] = np.nanmean(v)
    return out


def colocated_profiles(records, profiles, *, max_days=1.0, max_lat=2.5,
                       max_lon=60.0, every=30):
    """Background temperature (K) and its vertical gradient (K/km) at the
    balloon from the mean of nearby profiles (Green et al. 2024 Sect. 2: COSMIC
    within 1 day, 2.5 degrees latitude and 60 degrees longitude).

    records : trajectory_wavelet records.
    profiles : profile Dataset (e.g. load_limb_sounders(..., "GNSS")) with
        ``temperature``, ``altitude`` (km), ``latitude``, ``longitude``, ``time``.
    every : evaluate at every n-th sample (30: hourly at 2 min) and interpolate
        in time between; the flux uses segment means anyway.

    Returns (temperature, temperature_gradient) DataArrays on (flight, sample),
    NaN where an evaluated sample either side has no profile within the limits.
    """
    ts = ("flight", "sample")
    if not np.isfinite(records["altitude"].values).any():
        raise ValueError(
            "no analysed samples in these trajectory_wavelet records (balloons: no "
            "passive-drift segment of at least 2 days in the time range): nothing "
            "to colocate.")
    p_t = _seconds(profiles["time"].values)
    p_lat = np.asarray(profiles["latitude"].values, dtype=float)
    p_lon = np.asarray(profiles["longitude"].values, dtype=float)
    temp = profiles["temperature"].transpose("profile", "level").values.astype(float)
    alt = profiles["altitude"]
    alt = np.broadcast_to(alt.transpose(*[d for d in ("profile", "level")
                                          if d in alt.dims]).values.astype(float),
                          temp.shape)
    if p_t.ndim > 1:  # (time per level: the mid-profile one)
        p_t = np.nanmean(p_t, axis=-1)
        p_lat, p_lon = np.nanmean(p_lat, axis=-1), _mean_longitude(p_lon)
    # (0.1 km grid over the records' heights, 2 km margin)
    r_alt = records["altitude"].values
    grid = np.arange(np.floor(np.nanmin(r_alt)) - 2, np.ceil(np.nanmax(r_alt)) + 2.05,
                     0.1)
    order = np.argsort(p_t)
    p_t, p_lat, p_lon, temp, alt = (a[order] for a in (p_t, p_lat, p_lon, temp, alt))
    on_grid = np.full((temp.shape[0], grid.size), np.nan)
    for i in range(temp.shape[0]):
        ok = np.isfinite(temp[i]) & np.isfinite(alt[i])
        if ok.sum() > 2:
            order = np.argsort(alt[i][ok])
            on_grid[i] = np.interp(grid, alt[i][ok][order], temp[i][ok][order],
                                   left=np.nan, right=np.nan)
    gradient = np.gradient(on_grid, grid, axis=1)  # K/km
    r_t = _seconds(records["time"].values)
    r_lat, r_lon = records["latitude"].values, records["longitude"].values
    t_out = np.full(r_t.shape, np.nan)
    g_out = np.full(r_t.shape, np.nan)
    for k in range(r_t.shape[0]):
        todo = np.flatnonzero(np.isfinite(r_t[k]))
        if todo.size == 0:
            continue
        # every n-th sample, and the last one
        idx = np.unique(np.append(todo[::every], todo[-1]))
        for i in idx:
            a, b = np.searchsorted(p_t, [r_t[k, i] - max_days * 86400,
                                         r_t[k, i] + max_days * 86400 + 1e-6])
            near = ((np.abs(p_lat[a:b] - r_lat[k, i]) <= max_lat)
                    & (np.abs((p_lon[a:b] - r_lon[k, i] + 180) % 360 - 180)
                       <= max_lon))
            if not near.any():
                continue
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mean_t = np.nanmean(on_grid[a:b][near], axis=0)
                mean_g = np.nanmean(gradient[a:b][near], axis=0)
            t_out[k, i] = np.interp(r_alt[k, i], grid, mean_t, left=np.nan,
                                    right=np.nan)
            g_out[k, i] = np.interp(r_alt[k, i], grid, mean_g, left=np.nan,
                                    right=np.nan)
        # between the evaluated samples; one without profiles is NaN and so are the
        # samples up to the next (max_days, max_lat and max_lon hold everywhere)
        for out in (t_out, g_out):
            out[k, todo] = np.interp(r_t[k, todo], r_t[k, idx], out[k, idx])
    return (xr.DataArray(t_out, dims=ts, attrs={"units": "K"}),
            xr.DataArray(g_out, dims=ts, attrs={"units": "K km-1"}))


def _mean_longitude(lon):
    """Mean longitude (degrees, -180 to 180) of each profile [profile x level], NaN
    ignored: the direction of the mean unit vector, so that a profile across the
    dateline is placed there and not near 0."""
    angle = np.deg2rad(lon)
    east = np.nanmean(np.sin(angle), axis=-1)
    north = np.nanmean(np.cos(angle), axis=-1)
    return np.rad2deg(np.arctan2(east, north))


def _seconds(t):
    t = np.asarray(t, dtype="datetime64[us]")
    out = t.astype("int64").astype(float) / 1e6
    out[np.isnat(t)] = np.nan
    return out
