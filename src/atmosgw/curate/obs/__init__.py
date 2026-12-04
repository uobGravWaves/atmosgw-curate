"""Instrument loaders: observations in a common format.

``load_limb_sounders``: limb sounders, radio occultation, lidar, Aeolus
winds and sampler output as [profile x level] arrays on their own levels
(port of the MATLAB ``get_limbsounders``, with new readers for LIMS, ROMEX
and Aeolus); ``atmosgw.curate.grid.grid_limb_sounders`` grids them.

``load_nadir_sounders``: nadir-sounder swaths (AIRS, IASI, CrIS) in the swath
format on their native pixels (port of the MATLAB ``prep_airs_3d``);
``atmosgw.curate.grid.grid_nadir_sounders`` grids them.

``load_time_height``: ground-based [time x level] series at one site (the
ALOMAR lidar) in the time_height format (new code).

``load_trajectories``: in-situ measurements along a path (DWD radiosondes,
IAGOS and FAAM aircraft) in the trajectory format (new code).

All four can also be imported from ``atmosgw.curate`` (the same functions).
"""

from atmosgw.curate.obs.limb import load_limb_sounders
from atmosgw.curate.obs.nadir import load_nadir_sounders
from atmosgw.curate.obs.time_height import load_time_height
from atmosgw.curate.obs.trajectory import load_trajectories

__all__ = ["load_limb_sounders", "load_nadir_sounders", "load_time_height",
           "load_trajectories"]
