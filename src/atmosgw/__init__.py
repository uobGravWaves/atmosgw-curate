"""AtmosGW: gravity-wave observations in common formats, and models sampled as
the instruments see them.

Everything you normally need is importable from here:

>>> import atmosgw as gw  # doctest: +SKIP
>>> ds = gw.load_limb_sounders("2020-01-20", "SABER")  # doctest: +SKIP

or ``from atmosgw import load_limb_sounders, detrend, sample_model``. Names are
imported on first use, so ``import atmosgw`` is fast. The code lives in
``atmosgw.curate`` (observations and analysis) and ``atmosgw.sample`` (model
sampling); each module's docstring describes its options, science and
validation.
"""

import importlib

from atmosgw.curate import __version__

# name -> module it lives in; imported on first use (PEP 562)
_CURATE = ["load_limb_sounders", "load_nadir_sounders", "load_time_height",
           "load_trajectories", "grid_limb_sounders", "grid_nadir_sounders",
           "grid_time_height", "grid_trajectories", "to_profiles", "to_netcdf",
           "load_netcdf", "detrend", "analyse_waves", "make_noise_floor",
           "apply_noise_floor", "wave_parameters"]
_SAMPLE = ["sample_model", "open_model", "open_era5", "open_jawara", "open_jra3q",
           "open_merra2", "make_plan", "check_plan", "save_plan", "load_plan",
           "build_weights", "apply_weights", "save_weights", "load_weights",
           "read_characterisation", "find_characterisation", "choose_fine_grid"]
_EXPORTS = {**{n: "atmosgw.curate" for n in _CURATE},
            **{n: "atmosgw.sample" for n in _SAMPLE}}

__all__ = ["__version__", *_EXPORTS]


def __getattr__(name):
    """Import an exported name from its module when first asked for."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(_EXPORTS[name]), name)
    globals()[name] = value  # later look-ups skip this function
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
