"""Background state for ``wave_parameters``: buoyancy frequency from a
temperature profile [C-R14], a lapse-rate tropopause [C-R15], air density
[C-R8], and the constants.

``BUOYANCY_FREQUENCY`` 0.02 s^-1 and ``GRAVITY`` 9.81 m s^-2 are the group's
MATLAB values; 0.02 is used only with ``matlab_compat=True`` or when given.
"""

import numpy as np

BUOYANCY_FREQUENCY = 0.02  # s^-1
GRAVITY = 9.81  # m s^-2
GAS_CONSTANT_DRY_AIR = 287.05  # J kg^-1 K^-1, R* / M0 of [C-R1]
GAS_CONSTANT_DRY_AIR_LEGACY = 286.9  # J kg^-1 K^-1, as cjw_airdensity.m
KAPPA = 2.0 / 7.0  # R_d / c_p, dry air (ideal diatomic gas)
MIN_BUOYANCY_FREQUENCY = 0.005  # rad s^-1: N from data below this is NaN (near-
# neutral layers would give Ep ~ 1/N^2 without bound); the unit check's floor
BUOYANCY_WINDOW_KM = 5.0  # N^2 running mean, UNVERIFIED (ours; no paper gives one)


def air_density(pressure, temperature, gas_constant=GAS_CONSTANT_DRY_AIR):
    """Dry-air density (kg m^-3, float64) rho = p / (R_d T) [C-R8] from pressure (hPa)
    and temperature (K), broadcast.

    R_d (J kg^-1 K^-1) 287.05 (U.S. Standard Atmosphere 1976 [C-R1]);
    ``matlab_compat=True`` uses 286.9 (MATLAB ``cjw_airdensity.m``; densities
    0.05 % larger).
    """
    pressure = np.asarray(pressure, dtype=float)
    temperature = np.asarray(temperature, dtype=float)
    return pressure * 1e2 / (gas_constant * temperature)


def buoyancy_frequency_squared(temperature, altitude, pressure=None,
                               use_pressure=None, axis=-1, gravity=GRAVITY,
                               gas_constant=GAS_CONSTANT_DRY_AIR):
    """N^2 (rad^2 s^-2, float64) from temperature (K) along ``axis`` [C-R14].

    Height form (g/T)(dT/dz + g/c_p) with ``altitude`` (km); pressure form
    g^2/(R_d T)(kappa - dlnT/dlnp) with ``pressure`` (hPa) where ``use_pressure``
    (bool, broadcast; default: wherever pressure is given and finite).
    Centred differences, one-sided where a neighbour is missing; NaN where
    both are. Not smoothed (``smooth_levels``).
    """
    t = np.asarray(temperature, dtype=float)
    z = np.broadcast_to(np.asarray(altitude, dtype=float), t.shape) * 1e3
    cp = gas_constant / KAPPA
    n2 = gravity / t * (_derivative(t, z, axis) + gravity / cp)
    if pressure is None:
        return n2
    lnp = np.log(np.broadcast_to(np.asarray(pressure, dtype=float), t.shape))
    n2_p = gravity ** 2 / (gas_constant * t) * (
        KAPPA - _derivative(np.log(t), lnp, axis))
    if use_pressure is None:
        use_pressure = np.isfinite(lnp)
    return np.where(np.broadcast_to(use_pressure, t.shape), n2_p, n2)


def _derivative(f, x, axis):
    """df/dx along axis: centred, else one-sided; NaN at single points."""
    f, x = np.moveaxis(f, axis, -1), np.moveaxis(x, axis, -1)
    out = np.full(f.shape, np.nan)
    if f.shape[-1] < 2:
        return np.moveaxis(out, -1, axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        fwd = (f[..., 1:] - f[..., :-1]) / (x[..., 1:] - x[..., :-1])
    before = np.concatenate([np.full(f.shape[:-1] + (1,), np.nan), fwd], -1)
    after = np.concatenate([fwd, np.full(f.shape[:-1] + (1,), np.nan)], -1)
    with np.errstate(invalid="ignore", divide="ignore"):
        centred = np.full(f.shape, np.nan)
        centred[..., 1:-1] = ((f[..., 2:] - f[..., :-2])
                              / (x[..., 2:] - x[..., :-2]))
    out = np.where(np.isfinite(centred), centred,
                   np.where(np.isfinite(before), before, after))
    out = np.where(np.isfinite(f), out, np.nan)
    return np.moveaxis(out, -1, axis)


def smooth_levels(values, altitude, window_km, axis=-1):
    """Running mean along ``axis`` over levels within window_km / 2 of each
    level (always at least the two neighbours); NaN ignored, NaN kept where
    the value itself is NaN."""
    v = np.moveaxis(np.asarray(values, dtype=float), axis, -1)
    z = np.moveaxis(np.broadcast_to(np.asarray(altitude, dtype=float),
                                    np.shape(values)), axis, -1)
    if v.size == 0:  # (no profiles)
        return np.array(values, dtype=float)
    n = v.shape[-1]
    index = np.arange(n)
    finite = np.isfinite(v)
    filled = np.where(finite, v, 0.0)
    if np.all(z == z.reshape(-1, n)[0]):  # one height grid: a weight matrix
        z1 = z.reshape(-1, n)[0]
        w = ((np.abs(z1[None, :] - z1[:, None]) <= window_km / 2 + 1e-9)
             | (np.abs(index[None, :] - index[:, None]) <= 1)).astype(float)
        total, count = filled @ w.T, finite.astype(float) @ w.T
    else:
        total, count = np.zeros(v.shape), np.zeros(v.shape)
        for i in range(n):
            w = ((np.abs(z - z[..., i:i + 1]) <= window_km / 2 + 1e-9)
                 | (np.abs(index - i) <= 1))
            total[..., i] = np.sum(np.where(w, filled, 0.0), axis=-1)
            count[..., i] = np.sum(w & finite, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(finite, total / count, np.nan)
    return np.moveaxis(out, -1, axis)


def buoyancy_frequency(temperature, altitude, pressure=None, *, dim="level",
                       window_km=BUOYANCY_WINDOW_KM, gravity=GRAVITY):
    """Buoyancy frequency N (rad s^-1) from temperature profiles [C-R14], e.g. a
    reanalysis sampled to the data, for ``wave_parameters(buoyancy_frequency=)``.

    temperature : xarray.DataArray (K) with dimension ``dim``.
    altitude : km, broadcastable (geometric unless pressure is given).
    pressure : hPa or None. Given: the pressure form, which needs no geometric
        height (right for pressure-altitude grids); None: the height form.
    window_km : N^2 is averaged over this many km (at least 3 levels) before
        the square root; 0 for none.

    NaN where N < 0.005 rad s^-1 (unstable, neutral or near-neutral) or the
    input is missing.
    """
    import xarray as xr  # (kept out of the module's import time)

    t = temperature.astype(float)
    axis = t.dims.index(dim)

    def on_grid(value):
        if not isinstance(value, xr.DataArray):
            value = np.asarray(value, dtype=float)
            value = xr.DataArray(value, dims=(dim,) if value.ndim == 1 else
                                 t.dims[t.ndim - value.ndim:])
        return np.asarray(xr.broadcast(value, t)[0].transpose(*t.dims), dtype=float)

    z = on_grid(altitude)
    p = None if pressure is None else on_grid(pressure)
    n2 = buoyancy_frequency_squared(t.values, z, p, axis=axis, gravity=gravity)
    if window_km:
        n2 = smooth_levels(n2, z, window_km, axis=axis)
    with np.errstate(invalid="ignore"):
        ok = n2 >= MIN_BUOYANCY_FREQUENCY ** 2
        n = np.where(ok, np.sqrt(np.where(ok, n2, 1.0)), np.nan)
    return t.copy(data=n).assign_attrs(
        units="rad s-1", long_name="buoyancy frequency",
        comment=f"from temperature, {'pressure' if p is not None else 'height'} "
                f"form, N^2 averaged over {window_km:g} km [C-R14]")


def find_tropopause(altitude, temperature, *, lapse_rate=2.0, depth_km=2.0,
                    min_km=5.0, max_km=20.0):
    """WMO lapse-rate tropopause (km) of each profile [C-R15]: the lowest height
    between min_km and max_km where -dT/dz falls to ``lapse_rate`` (K/km) and
    the mean lapse rate from there to every level within ``depth_km`` above
    stays at or below it. altitude (km) and temperature (K): [..., level];
    NaN where none is found. Crossing heights interpolated linearly between
    half levels.
    """
    t = np.asarray(temperature, dtype=float)
    z = np.broadcast_to(np.asarray(altitude, dtype=float), t.shape)
    flat_t, flat_z = t.reshape(-1, t.shape[-1]), z.reshape(-1, t.shape[-1])
    out = np.full(flat_t.shape[0], np.nan)
    for k in range(flat_t.shape[0]):
        ok = np.isfinite(flat_t[k]) & np.isfinite(flat_z[k])
        zz, tt = flat_z[k][ok], flat_t[k][ok]
        if zz.size < 3:
            continue
        order = np.argsort(zz, kind="stable")
        zz, tt = zz[order], tt[order]
        gamma = -np.diff(tt) / np.diff(zz)  # K/km at half levels
        zh = 0.5 * (zz[1:] + zz[:-1])
        for i in range(gamma.size):
            if not (min_km <= zh[i] <= max_km) or gamma[i] > lapse_rate:
                continue
            if i > 0 and gamma[i - 1] > lapse_rate:  # crossing between half levels
                f = (gamma[i - 1] - lapse_rate) / (gamma[i - 1] - gamma[i])
                z_tp = zh[i - 1] + f * (zh[i] - zh[i - 1])
            else:
                z_tp = zh[i]
            t_tp = np.interp(z_tp, zz, tt)
            above = (zz > z_tp) & (zz <= z_tp + depth_km)
            if zz[-1] < z_tp + depth_km or not above.any():
                break  # (profile too short to test the depth)
            mean_rate = (t_tp - tt[above]) / (zz[above] - z_tp)
            if np.all(mean_rate <= lapse_rate):
                out[k] = z_tp
                break
    return out.reshape(t.shape[:-1])
