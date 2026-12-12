"""Wave properties from wind hodographs (records with ``axial_ratio``, e.g.
``analyse_waves(..., "sonde_bands")``): propagation direction, intrinsic
frequency, horizontal wavelength and upward energy fraction [C-R11], after
Wang, Geller & Alexander (2005, JAS 62, 125,
https://doi.org/10.1175/JAS-3364.1), Sect. 2b. New (no MATLAB
version); PRELIMINARY.
"""

import numpy as np
import xarray as xr

EARTH_ROTATION = 7.292115e-5  # s^-1
HIGH_FREQUENCY, NO_FREQUENCY = 256, 512  # wave_flag bits (64, 128: noise floor)


def hodograph_parameters(records, state, *, shear_correction, max_frequency_ratio):
    """Variables computed from the hodograph quantities of ``records``, and the
    wave_flag bits to add. ``state``: background on the records' points
    (temperature, buoyancy_frequency, gravity, gas_constant and, if the
    background winds were found, eastward/northward wind shear in s^-1)."""
    out = {}
    lat = records["latitude"].astype(float)
    f = 2 * EARTH_ROTATION * np.sin(np.radians(lat))
    n_freq, grav = state["buoyancy_frequency"], state["gravity"]

    # direction: the major axis, turned by 180 degrees where the wind along it
    # and the Hilbert transform of T' anticorrelate (upward energy assumed)
    axis = records["major_axis_angle"].astype(float)
    cov = records["parallel_wind_temperature_covariance"].astype(float)
    anticlockwise = (axis + xr.where(cov < 0, 180.0, 0.0)).where(np.isfinite(cov))
    out["direction"] = (np.mod(90.0 - anticlockwise, 360.0), "degrees",
                        "propagation direction clockwise from north, upward energy "
                        "assumed [C-R11]")

    # shear across the direction: V_T is the background wind 90 degrees
    # anticlockwise of the direction (as Hines 1989, Fig. 2; [C-R11])
    phi = np.radians(anticlockwise)
    if "eastward_wind_shear" in state:
        across = (-np.sin(phi) * state["eastward_wind_shear"]
                  + np.cos(phi) * state["northward_wind_shear"])
        shear = across / n_freq
    else:
        shear = xr.full_like(axis, np.nan)
    out["shear_term"] = (shear, "1", "(1/N) dV_T/dz, V_T the background wind 90 "
                         "degrees anticlockwise of the direction (Hines 1989; "
                         "[C-R11])")

    # intrinsic frequency from the axial ratio. With shear_correction, Hines
    # (1989) eq. 9: v/u = i (f/omega + s), so the signed minor/major r (+ when
    # the wind turns clockwise with height) is f/omega + s, and
    # omega/|f| = sign(f) / (r - s); a negative value has no upward solution
    ratio = records["axial_ratio"].astype(float)
    if shear_correction:
        sense = xr.where(records["rotary_clockwise"] >= records["rotary_anticlockwise"],
                         1.0, -1.0)
        ratio = np.sign(f) / (sense / ratio - shear)
    ratio = ratio.where(ratio >= 1)
    omega = ratio * np.abs(f)
    out["intrinsic_frequency_ratio"] = (
        ratio, "1", "omega-hat / |f| from the axial ratio" +
        (" corrected for shear_term (Hines 1989 eq. 9)" if shear_correction
         else " (no shear correction)") +
        f"; flagged above {max_frequency_ratio:g} [C-R11]")
    out["intrinsic_frequency"] = (omega, "rad s-1", "angular intrinsic frequency "
                                  "omega-hat = intrinsic_frequency_ratio |f|")
    out["coriolis_parameter"] = (f, "rad s-1", "2 Omega sin(latitude), angular")

    # horizontal wavelength from the dispersion relation (Wang et al. eq. 4),
    # angular wavenumbers in m^-1; alpha = 1 / (2 H_rho), H_rho = R T / g
    m = 2 * np.pi * records["wavenumber_level"].astype(float) * 1e-3
    alpha = grav / (2 * state["gas_constant"] * state["temperature"])
    k2 = (m ** 2 + alpha ** 2) * (omega ** 2 - f ** 2) / (n_freq ** 2 - omega ** 2)
    out["horizontal_wavelength"] = (
        2 * np.pi / np.sqrt(k2.where(k2 > 0)) * 1e-3, "km",
        "from omega-hat, m and N (Wang et al. eq. 4); NaN where omega-hat >= N")

    # upward energy fraction from the rotary variances: upward energy turns
    # clockwise with height in the north, anticlockwise in the south
    cw = records["rotary_clockwise"].astype(float)
    acw = records["rotary_anticlockwise"].astype(float)
    up = (xr.where(lat >= 0, cw, acw) / (cw + acw)).where(np.isfinite(lat))
    out["upward_fraction"] = (up, "1", "rotary CW/(CW+ACW) north, ACW/(CW+ACW) "
                              "south; underestimates when omega-hat >> f [C-R11]")

    flags = (xr.where(ratio > max_frequency_ratio, HIGH_FREQUENCY, 0)
             | xr.where(np.isfinite(records["axial_ratio"]) & ~np.isfinite(ratio),
                        NO_FREQUENCY, 0))
    return out, flags.astype(np.uint16)
