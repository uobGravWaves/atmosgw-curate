"""Gridders: native observations onto regular grids.

The loaders in ``atmosgw.curate.obs`` return data where they were measured
(native); a gridder puts a native Dataset onto a regular grid, records how
in its ``gridding`` attribute, and with ``like=`` grids another Dataset at
the same positions (e.g. a sampled model) exactly the same way
(``docs/design/gridding.md``).

``grid_limb_sounders``: each profile of a ``load_limb_sounders`` Dataset
interpolated to one height scale.

``grid_nadir_sounders``: a ``load_nadir_sounders`` swath with gaps filled
along track, on a regular grid in distance and, for 3-D products, on
regular heights.

``grid_time_height`` (preliminary): a ``load_time_height`` series averaged
in regular time bins, on regular heights.

``grid_trajectories`` (preliminary): each flight of a ``load_trajectories``
Dataset on a regular axis (altitude, distance along the flight, or time).

All four can also be imported from ``atmosgw.curate`` (the same functions).
"""

from atmosgw.curate.grid.limb import grid_limb_sounders
from atmosgw.curate.grid.nadir import grid_nadir_sounders
from atmosgw.curate.grid.time_height import grid_time_height
from atmosgw.curate.grid.trajectory import grid_trajectories

__all__ = ["grid_limb_sounders", "grid_nadir_sounders", "grid_time_height",
           "grid_trajectories"]
