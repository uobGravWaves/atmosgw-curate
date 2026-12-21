"""Instrument loaders (also exported from ``atmosgw``).

``load_limb_sounders`` (profiles), ``load_nadir_sounders`` (swaths),
``load_time_height`` (ALOMAR lidar) and ``load_trajectories`` (radiosondes,
aircraft; ``fetch_sondehub`` downloads SondeHub sondes).
Files per instrument: docs/instruments.md; formats: docs/formats.md.
"""

from atmosgw.curate.obs._traj_sondehub import fetch_sondehub
from atmosgw.curate.obs.limb import load_limb_sounders
from atmosgw.curate.obs.nadir import load_nadir_sounders
from atmosgw.curate.obs.time_height import load_time_height
from atmosgw.curate.obs.trajectory import list_stations, load_trajectories

__all__ = ["load_limb_sounders", "load_nadir_sounders", "load_time_height",
           "load_trajectories", "list_stations", "fetch_sondehub"]
