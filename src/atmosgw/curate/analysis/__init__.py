"""Analysis steps applied to loader output: detrending, smoothing and waves.

``detrend`` (``analysis.detrend``) removes the background with the group's
current methods; ``smooth_array`` (``analysis.smooth``) is its box or
Gaussian smoothing step; ``find_tropopause_kink`` finds the tropopause
kinks (sharp reversals of the temperature gradient, most likely the
tropopause) that ``detrend`` masks around; ``analyse_waves``
(``analysis.waves``, new and preliminary) measures the dominant wave in
detrended limb profiles and nadir swaths with the Stockwell transform.

``detrend`` and ``analyse_waves`` can also be imported from ``atmosgw.curate``
(the same functions).
"""

from atmosgw.curate.analysis.detrend import (
    FilledValuesWarning,
    TropopauseKinkWarning,
    detrend,
    find_tropopause_kink,
)
from atmosgw.curate.analysis.smooth import smooth_array
from atmosgw.curate.analysis.waves import analyse_waves

__all__ = ["FilledValuesWarning", "TropopauseKinkWarning", "analyse_waves",
           "detrend", "find_tropopause_kink", "smooth_array"]
