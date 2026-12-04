"""Gridders: native observations onto regular grids.

The loaders in ``atmosgw.curate.obs`` return data where they were measured
(native); a gridder puts a native Dataset onto a regular grid, records how
in its ``gridding`` attribute, and with ``like=`` grids another Dataset at
the same positions (e.g. a sampled model) exactly the same way
(``docs/design/gridding.md``).

``grid_limb_sounders``: each profile of a ``load_limb_sounders`` Dataset
interpolated to one height scale.
"""

from atmosgw.curate.grid.limb import grid_limb_sounders

__all__ = ["grid_limb_sounders"]
