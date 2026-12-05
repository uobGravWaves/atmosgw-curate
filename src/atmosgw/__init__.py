"""AtmosGW: gravity-wave observations in common formats, and models sampled as
the instruments see them.

Everything you normally need is importable from here:

>>> import atmosgw as gw  # doctest: +SKIP
>>> ds = gw.load_limb_sounders("2020-01-20", "SABER")  # doctest: +SKIP

or ``from atmosgw import load_limb_sounders, detrend, sample_model``. This is
the one public route; names are imported on first use, so ``import atmosgw`` is
fast. The code lives in ``atmosgw.curate`` (observations and analysis) and
``atmosgw.sample`` (model sampling); each module's docstring describes its
options, science and validation.
"""

import importlib

from atmosgw.curate import __version__

# name -> module it lives in; imported on first use (PEP 562)
_EXPORTS = {
    **dict.fromkeys(["load_limb_sounders", "load_nadir_sounders", "load_time_height",
                     "load_trajectories"], "atmosgw.curate.obs"),
    **dict.fromkeys(["grid_limb_sounders", "grid_nadir_sounders", "grid_time_height",
                     "grid_trajectories"], "atmosgw.curate.grid"),
    **dict.fromkeys(["to_profiles", "to_netcdf", "load_netcdf"], "atmosgw.curate.data"),
    **dict.fromkeys(["detrend", "analyse_waves", "make_noise_floor",
                     "apply_noise_floor"], "atmosgw.curate.analysis"),
    "wave_parameters": "atmosgw.curate.parameters",
    "sample_model": "atmosgw.sample.output",
    **dict.fromkeys(["open_model", "open_era5", "open_jawara", "open_jra3q",
                     "open_merra2", "from_dataset", "synthetic_field", "PlaneWave",
                     "field_on_grid"], "atmosgw.sample.fields"),
    **dict.fromkeys(["make_plan", "check_plan"], "atmosgw.sample.plan"),
    **dict.fromkeys(["save_plan", "load_plan", "save_weights", "load_weights"],
                    "atmosgw.sample.files"),
    **dict.fromkeys(["build_weights", "apply_weights"], "atmosgw.sample.weights"),
    **dict.fromkeys(["read_characterisation", "find_characterisation"],
                    "atmosgw.sample.characterisation"),
    "choose_fine_grid": "atmosgw.sample.auto_fine_grid",
}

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
