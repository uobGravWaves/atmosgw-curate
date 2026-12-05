"""
Background state used by the Parameter Engine: placeholders, meant to be replaced.

The physical quantities that ``wave_parameters`` needs besides the wave
records: buoyancy frequency, gravity and air density. Each is a constant or a
simple function here, kept in this one module so that it can be swapped for a
better source (the global context, GC) without touching the engine. The engine
also takes each as an argument, so a caller can pass arrays instead.

Inputs and outputs
------------------
- ``BUOYANCY_FREQUENCY`` = 0.02 s^-1, ``GRAVITY`` = 9.81 m s^-2: the values of
  the group's MATLAB code (``gwanalyse_limb.m``, ``wave_properties.m``).
- ``air_density(pressure, temperature)``: pressure in hPa, temperature in K
  (any shapes that broadcast) -> density in kg m^-3, float64.

Science
-------
Ideal-gas density of dry air, rho = p / (R_d T) [C-R8], with
R_d = 287.05 J kg^-1 K^-1 = R* / M0 (8314.32 / 28.9644, U.S. Standard
Atmosphere 1976 [C-R1]; dry air is well mixed below about 86 km).
``options="legacy"`` uses 286.9, the value of ``cjw_airdensity.m`` (origin
unknown), so legacy densities are 0.05 % larger.

Origin
------
``cjw_airdensity.m`` (corwin365/MatlabFunctions, Personal/GeophysicalAndTime),
itself a reimplementation of an IDL routine (``air_density.pro``, D. Brunner,
ETH Zurich; not read). The group's own code.

Status
------
Placeholder until the global context provides N, density and background
temperature. AI-written (Claude), 2026-12-04; not yet reviewed by the group.

Change log
----------
2026/12/04 [Claude] created
2026/12/05 [Claude] R_d 287.05 (was 286.9, kept for legacy)
"""

import numpy as np

BUOYANCY_FREQUENCY = 0.02  # s^-1
GRAVITY = 9.81  # m s^-2
GAS_CONSTANT_DRY_AIR = 287.05  # J kg^-1 K^-1, R* / M0 of [C-R1]
GAS_CONSTANT_DRY_AIR_LEGACY = 286.9  # J kg^-1 K^-1, as cjw_airdensity.m


def air_density(pressure, temperature, gas_constant=GAS_CONSTANT_DRY_AIR):
    """Air density in kg m^-3 from pressure (hPa), temperature (K) and the gas
    constant of dry air (J kg^-1 K^-1) [C-R8]."""
    pressure = np.asarray(pressure, dtype=float)
    temperature = np.asarray(temperature, dtype=float)
    return pressure * 1e2 / (gas_constant * temperature)
