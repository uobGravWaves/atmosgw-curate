"""Analysis steps on loader output: ``detrend`` (with ``smooth_array`` and
``find_tropopause_kink``), ``analyse_waves`` (Stockwell transform) and
``make_noise_floor``/``apply_noise_floor`` (PRELIMINARY). Public ones are
exported by ``atmosgw``.
"""

from atmosgw.curate.analysis._groups import combine_profiles, find_profile_groups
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
           "apply_noise_floor", "combine_profiles", "detrend",
           "find_profile_groups", "find_tropopause_kink",
           "make_noise_floor", "smooth_array"]
