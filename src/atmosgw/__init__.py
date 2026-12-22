"""AtmosGW: gravity-wave observations in common formats, and models sampled as
the instruments see them.

>>> import atmosgw as gw  # doctest: +SKIP
>>> ds = gw.load_limb_sounders("2020-01-20", "SABER")  # doctest: +SKIP

``import atmosgw as gw`` is the public route.
"""

# ordinary imports: MATLAB can't see names a module only defines on first use
from atmosgw.curate import __version__
from atmosgw.curate.analysis import (
    analyse_waves,
    apply_noise_floor,
    combine_profiles,
    detrend,
    find_profile_groups,
    make_noise_floor,
)
from atmosgw.curate.data import load_netcdf, to_netcdf, to_profiles
from atmosgw.curate.data.select import match_gaps, select_profiles
from atmosgw.curate.grid import (
    grid_4d,
    grid_limb_sounders,
    grid_nadir_sounders,
    grid_time_height,
    grid_trajectories,
)
from atmosgw.curate.obs import (
    fetch_sondehub,
    list_stations,
    load_limb_sounders,
    load_nadir_sounders,
    load_time_height,
    load_trajectories,
)
from atmosgw.curate.parameters import buoyancy_frequency, wave_parameters
from atmosgw.sample.auto_fine_grid import choose_fine_grid
from atmosgw.sample.characterisation import find_characterisation, read_characterisation
from atmosgw.sample.fields import (
    PlaneWave,
    field_on_grid,
    from_dataset,
    open_era5,
    open_jawara,
    open_jra3q,
    open_merra2,
    open_model,
    synthetic_field,
)
from atmosgw.sample.files import load_plan, load_weights, save_plan, save_weights
from atmosgw.sample.output import sample_model
from atmosgw.sample.plan import check_plan, make_plan
from atmosgw.sample.weights import apply_weights, build_weights, mask_from_field

__all__ = [
    "__version__",
    "load_limb_sounders", "load_nadir_sounders", "load_time_height",
    "load_trajectories", "list_stations", "fetch_sondehub",
    "grid_limb_sounders", "grid_nadir_sounders", "grid_time_height",
    "grid_trajectories", "grid_4d",
    "to_profiles", "select_profiles", "match_gaps", "to_netcdf", "load_netcdf",
    "detrend", "analyse_waves", "make_noise_floor", "apply_noise_floor",
    "find_profile_groups", "combine_profiles",
    "wave_parameters", "buoyancy_frequency",
    "sample_model",
    "open_model", "open_era5", "open_jawara", "open_jra3q", "open_merra2",
    "from_dataset", "synthetic_field", "PlaneWave", "field_on_grid",
    "make_plan", "check_plan",
    "save_plan", "load_plan", "save_weights", "load_weights",
    "build_weights", "apply_weights", "mask_from_field",
    "read_characterisation", "find_characterisation",
    "choose_fine_grid",
]
