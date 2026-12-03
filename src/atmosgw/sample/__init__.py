"""
AtmosGW Sample: model fields as a satellite instrument would observe them.

The public interface; see each module's docstring for details. ``atmosgw`` is
a namespace package shared with ``atmosgw-curate``: there is no
``atmosgw/__init__.py``.
"""

from atmosgw.sample import matlab
from atmosgw.sample.auto_fine_grid import choose_fine_grid
from atmosgw.sample.budget import DEFAULT_MEMORY_BUDGET, MemoryBudgetError
from atmosgw.sample.characterisation import (
    find_characterisation,
    read_characterisation,
    widths_at,
)
from atmosgw.sample.engine import (
    linear_time_index,
    nearest_time_index,
    sample_direct,
    sample_factored,
)
from atmosgw.sample.fields import (
    GriddedField,
    HybridLevels,
    PlaneWave,
    StoredPressure,
    as_matlab_model,
    field_on_grid,
    from_dataset,
    gaussian_response,
    open_era5,
    open_jawara,
    open_jra3q,
    open_merra2,
    open_model,
    synthetic_field,
)
from atmosgw.sample.files import load_plan, load_weights, save_plan, save_weights
from atmosgw.sample.geometry import fwhm_to_sigma, place_nodes
from atmosgw.sample.output import __version__, sample_model
from atmosgw.sample.plan import check_plan, make_plan
from atmosgw.sample.quadrature import (
    DEFAULT_FINE_GRID,
    fine_grid_required,
    gaussian_axis,
)
from atmosgw.sample.templates import group_by_template, make_template
from atmosgw.sample.weights import (
    WeightTable,
    apply_weights,
    build_weights,
    mask_from_field,
)

__all__ = [
    "DEFAULT_MEMORY_BUDGET", "DEFAULT_FINE_GRID", "GriddedField", "HybridLevels",
    "MemoryBudgetError", "PlaneWave", "StoredPressure", "WeightTable", "__version__",
    "apply_weights", "as_matlab_model", "build_weights", "check_plan",
    "choose_fine_grid",
    "field_on_grid", "find_characterisation", "from_dataset", "fwhm_to_sigma",
    "gaussian_axis", "gaussian_response", "group_by_template", "linear_time_index",
    "load_plan", "load_weights", "make_plan", "make_template", "mask_from_field",
    "matlab", "nearest_time_index", "save_plan", "save_weights",
    "fine_grid_required", "open_era5", "open_jawara", "open_jra3q", "open_merra2",
    "open_model", "place_nodes", "read_characterisation", "sample_direct",
    "sample_factored", "sample_model", "synthetic_field", "widths_at",
]
