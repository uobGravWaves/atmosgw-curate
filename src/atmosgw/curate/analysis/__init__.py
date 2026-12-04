"""Analysis steps applied to loader output: detrending, smoothing and waves.

``detrend`` (``analysis.detrend``) removes the background with the group's
current methods; ``smooth_array`` (``analysis.smooth``) is its box or
Gaussian smoothing step; ``find_tropopause_kink`` finds the tropopause
kinks (sharp reversals of the temperature gradient, most likely the
tropopause) that ``detrend`` masks around; ``analyse_waves``
(``analysis.waves``, new and preliminary) measures the dominant wave in
detrended limb profiles and nadir swaths with the Stockwell transform;
``make_noise_floor`` and ``apply_noise_floor`` (``analysis.noise_floor``, new
and preliminary) give the noise floor of the adjacent-profile amplitudes from
pairs of unrelated profiles.

``detrend``, ``analyse_waves``, ``make_noise_floor`` and ``apply_noise_floor``
can also be imported from ``atmosgw.curate`` (the same functions).
"""

from atmosgw.curate.analysis.detrend import (
    FilledValuesWarning,
    TropopauseKinkWarning,
    detrend,
    find_tropopause_kink,
)
from atmosgw.curate.analysis.noise_floor import apply_noise_floor, make_noise_floor
from atmosgw.curate.analysis.smooth import smooth_array
from atmosgw.curate.analysis.waves import analyse_waves

__all__ = ["FilledValuesWarning", "TropopauseKinkWarning", "analyse_waves",
           "apply_noise_floor", "detrend", "find_tropopause_kink",
           "make_noise_floor", "smooth_array"]
