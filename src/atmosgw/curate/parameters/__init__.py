"""Parameter Engine: physical wave properties from wave records.

``wave_parameters`` turns the records of ``atmosgw.curate.analysis.analyse_waves``
into wavelengths, directions, potential energy and momentum flux. The
background state it uses (buoyancy frequency, gravity, density) is in
``atmosgw.curate.parameters.background``.
See ``help(atmosgw.curate.parameters.engine)``.
``wave_parameters`` can also be imported from ``atmosgw.curate`` (the same
function).
"""

from atmosgw.curate.parameters.background import (
    BUOYANCY_FREQUENCY,
    GRAVITY,
    air_density,
)
from atmosgw.curate.parameters.engine import wave_parameters

__all__ = ["BUOYANCY_FREQUENCY", "GRAVITY", "air_density", "wave_parameters"]
