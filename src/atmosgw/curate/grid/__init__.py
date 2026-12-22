"""Gridders: native observations onto regular grids, recorded in a ``gridding``
attribute.

``grid_limb_sounders``, ``grid_nadir_sounders``, ``grid_time_height``
(preliminary), ``grid_trajectories`` (radiosondes, to profiles) and
``grid_4d`` (fields already on a 4-D grid, preliminary), also importable from
``atmosgw``. With ``like=`` another Dataset at the same native positions
(e.g. a sampled model) is gridded identically (docs/formats.md).
"""

from atmosgw.curate.grid.grid_4d import grid_4d
from atmosgw.curate.grid.limb import grid_limb_sounders
from atmosgw.curate.grid.nadir import grid_nadir_sounders
from atmosgw.curate.grid.time_height import grid_time_height
from atmosgw.curate.grid.trajectories import grid_trajectories

__all__ = ["grid_4d", "grid_limb_sounders", "grid_nadir_sounders",
           "grid_time_height", "grid_trajectories"]
