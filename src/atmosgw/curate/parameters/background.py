"""Placeholder background state for ``wave_parameters`` (buoyancy frequency, gravity,
air density), meant to be replaced.

``BUOYANCY_FREQUENCY`` 0.02 s^-1 and ``GRAVITY`` 9.81 m s^-2 are the group's
MATLAB values. Kept in one module so a better source can replace them; the
engine also accepts arrays as arguments.
"""

import numpy as np

BUOYANCY_FREQUENCY = 0.02  # s^-1
GRAVITY = 9.81  # m s^-2
GAS_CONSTANT_DRY_AIR = 287.05  # J kg^-1 K^-1, R* / M0 of [C-R1]
GAS_CONSTANT_DRY_AIR_LEGACY = 286.9  # J kg^-1 K^-1, as cjw_airdensity.m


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
