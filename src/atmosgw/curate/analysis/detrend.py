"""
Remove the background from loader output, leaving gravity-wave perturbations.

``detrend(ds)`` takes the Dataset of any loader and applies the group's
current detrending methods: a Savitzky-Golay filter in height (profiles,
time-height series), a polynomial across the scan (swaths), the Hindley23
planetary-wave files already read by the loader, and an optional box or
Gaussian pre-smoothing. Methods can be chained. Every number is an option,
and the values used are recorded in the output.

Inputs and outputs
------------------
``detrend(ds, method=None, var=None, *, steps=None, skip_nan=False,
require_regular=True, mask_tropopause_kink=None, tropopause_kink_km=None,
mask_half_width_km=2.0, tropopause_kink_options=None, overwrite=False,
keep_steps=False, fill_nan=None, fill_dim=None, fill_max_points=None,
fill_ends=False, verbose=False, **params)``
-> a new ``xarray.Dataset`` (the input is not altered) with two added
variables, ``<var>_perturbation`` and ``<var>_background``, each with a
``_flag`` variable.

``method`` (str, None): one of the methods below; None chooses by the data:

==============================================  ================================
Data (``format``, ``product``, ``data``)        Default
==============================================  ================================
profile, planetary-wave-filtered                ``"hindley23"``
profile (limb, GNSS ...)                        ``"savgol"``, 18 km, order 2
profile converted from radiosondes              ``"savgol"``, 5 km, order 2
                                                (5 km: confirmed by the group
                                                (2026-11-28), see
                                                ``SONDE_LENGTH_KM``)
time_height                                     ``"savgol"``, 18 km, order 2
                                                (the limb default; not a
                                                lidar-community method)
swath, 3-D or 2-D                               ``"polynomial"``, order 4,
                                                across track
trajectory                                      refused: convert radiosondes
                                                with ``data.to_profiles`` first
==============================================  ================================

``var`` (str, None): the variable to detrend; None is ``temperature``
(``brightness_temperature`` for 2-D swaths). Any variable on the same grid
can be named (e.g. a wind); only temperature has defaults.

Methods and their options (``**params`` for a single method; defaults in
``DEFAULTS``):

- ``"savgol"``: Savitzky-Golay low-pass along ``level`` as the background.
  ``order`` (2), ``length_km`` (18; 5 for radiosondes, as Wright et al.
  2016; confirmed by the group (2026-11-28)),
  ``min_points`` (None; ``skip_nan`` only: valid points needed in a frame,
  default just over half the frame). The frame is ``length_km`` divided by
  the mean level spacing, rounded, and raised to the next odd number if even
  (for a descending grid, lowered: MATLAB's arithmetic), so 18 km at 0.5 km
  spacing is 37 levels, 18.5 km. The filter works in level index, not
  height, so the level spacing must be regular (``require_regular``); with
  ``require_regular=False`` a grid whose spacing varies by 1 % or more gets
  a frame per profile from that profile's mean spacing (still in index).
- ``"polynomial"``: a polynomial fitted along ``dim`` ("cross_track") for
  every other index, as the background. ``order`` (4), ``abscissa``
  ("index": pixel number 1..N as MATLAB; or the name of a 1-D coordinate
  along ``dim``, e.g. "distance_cross"), ``min_points`` (None; ``skip_nan``
  only: default half the row, and at least order + 2).
- ``"hindley23"``: for Datasets loaded with ``hindley_pws=True``: the
  perturbation is ``temperature_residual`` and the background the sum of
  ``temperature_pw`` over modes. ``outlier_removal`` (True, MATLAB's
  ``H23_OutRem``): both are NaN (``outside_physical_range``) where that sum
  is below 100 K, or above 400 K below 100 km. Must be the first step.
- ``"smooth"`` (also ``"boxcar"``, ``"gaussian"``): smooth what the
  earlier steps left; not a background. ``size`` (odd points per dimension,
  as a dict by dimension name, e.g. ``{"cross_track": 3, "along_track":
  3}``, or a tuple in the variable's dimension order; required),
  ``kernel`` ("box" or "gaussian"), ``sigma`` (0.65; Gaussian standard
  deviation as a fraction of the half-width, a number or a dict by
  dimension). Swaths are smoothed within each along-track segment.
  See ``analysis.smooth``.

``steps`` (list, None): a chain, in place of ``method``: names or
``(name, options)`` pairs, e.g. ``[("smooth", {"size": {"cross_track": 3,
"along_track": 3}}), "polynomial"]`` or ``["hindley23", ("savgol",
{"length_km": 18})]``. Each step acts on what the previous one left; the
backgrounds are added. The order matters. After a smoothing step,
perturbation + background is the smoothed input, not the input.

``skip_nan`` (bool, False): how missing values are treated.

- False (MATLAB): a polynomial row with any NaN is all NaN; a
  Savitzky-Golay value is NaN if any value in its frame is NaN (so one NaN
  removes half a frame either side); smoothing spreads NaN over the kernel.
- True: each fit uses the values present in the same row or frame, if
  there are at least ``min_points`` of them; a missing value stays missing,
  and a value present is NaN (``not_computed``) only where its row or frame
  has fewer (smoothing has no ``min_points``: there only the missing values
  stay missing). Where nothing is missing the result is the same as with False
  (identical for the fits; to rounding, 1e-13 K, for smoothing). New
  behaviour, not in MATLAB.

``require_regular`` (bool, True): methods that work in index need evenly
spaced data. A ValueError is raised if the spacing spread (std / mean of
the steps) is 1 % or more (``REGULAR_GRID_TOLERANCE``, MATLAB's test in
``func_filter_sgolay.m``) along a dimension used: ``"savgol"`` along
``level`` (``altitude``, every profile together); ``"polynomial"`` with
``abscissa="index"`` along ``dim``; ``"smooth"`` along each dimension whose
kernel ``size`` is above 1. Spacing is taken from ``altitude`` for ``level``,
``distance_cross`` for ``cross_track`` and ``distance_along`` for
``along_track`` (within each segment, as it restarts at each); along other
dimensions (``time``, ``channel``), in swaths without these coordinates
(``grid`` "native"), or where fewer than two steps are known, nothing is
checked. A polynomial in a named coordinate needs no check. The fix: load
on a regular height grid (the limb loaders' default grid, or a
``height_scale``), radiosondes through ``data.to_profiles``, swaths
regridded (the default); or pass False (the old behaviour, see
``"savgol"``).

Tropopause kink mask (``"savgol"`` steps; off by default): a tropopause kink is a
sharp reversal of the temperature gradient (cooling with height below, warming
above), most likely the tropopause. A vertical filter leaves a spike in the
perturbation there, which then reaches the spectral analysis. With the mask,
the perturbation and background within ``mask_half_width_km`` (2 km) of each
profile's tropopause kink are set to NaN, with a warning
(``TropopauseKinkWarning``) saying how much was removed.

- ``mask_tropopause_kink`` (None): None masks only at heights given as
  ``tropopause_kink_km`` (a number, or one per profile, km; e.g. your own
  tropopause), and otherwise leaves the values; True also finds the
  strongest tropopause kink of each profile where no heights are given; False
  never masks. ``tropopause_kink_km`` or ``tropopause_kink_options`` with the
  mask off is a ValueError.
- Finding: in the values given to the first ``"savgol"`` step
  (``find_tropopause_kink``; its options through ``tropopause_kink_options``:
  ``min_strength`` 3 K/km, ``depth_km`` 2, ``search_km`` (5, 22),
  ``resolution_km`` 0.25), only for variables in K.
- With the mask off by default (None, no heights given), a variable in K
  and data reaching below 15 km (``UNMASKED_WARN_BELOW_KM``), a
  ``TropopauseKinkWarning`` says the tropopause region is not masked: wave
  amplitudes within about 4-6 km of a sharp tropopause are dominated by the
  filter's spike there (S-transform amplitude about 4-5 K at the kinks of
  HIRDLS on a 5-60 km grid).
- Where the mask is applied, ``tropopause_kink_altitude`` (one per profile,
  km) is returned: the height found (NaN where none) or the height given;
  and, only where the heights were found rather than given,
  ``tropopause_kink_strength`` (K/km, NaN where none). Neither is returned
  without the mask (off, no ``"savgol"`` step, or a variable not in K and no
  heights given).

Why off by default: the finding rule also fires on gravity waves, and so
removes the strongest of them. A wave of amplitude A and vertical wavelength
L on a background gradient g fires it when, roughly, A > max(3, 2|g|) d /
(4 sin^2(pi d / L)) with d = 2 km: 1.5-3 K for L of 3-8 km where |g| <= 1.5
K/km, as in much of the lower stratosphere (new derivation, checked against
simulations, not a source). On the 18-60 km limb grid all 230 HIRDLS
triggers (2007-01-01 and 2007-07-01) and 52 of 69 SABER triggers
(2007-01-01) were more than 1.5 km from the lapse-rate tropopause: the mask
mostly removed the largest lower-stratospheric amplitudes. On 5-60 km grids
81-92 % of triggers are at the tropopause. The rule also misses a sharp
kink into an isothermal layer, which leaves the same spike. And with the
S-transform's amplitude boosting (``ndst``), masking (with zero filling)
changes amplitudes far from the hole too (median +0.09 K at 40-60 km). This
is a guard for the filter, not a tropopause product: it finds tropopause kinks
wherever they are in the data, including noise and waves that look like one
(kink-mask study, 2026-11-30, HIRDLS and SABER 2007).

Filling NaN (``fill_nan``, off by default): the S-transform cannot take
NaN, and the perturbation keeps them (the tropopause kink mask, a NaN in a
frame or row, gaps in the input). Applied last, to the final
``<var>_perturbation`` and ``<var>_background`` (the fits and the mask
never see filled values; ``keep_steps`` outputs are not filled):

- ``fill_nan`` (None): ``"linear"``: linear in index between the nearest
  values either side; ``"zero"``: 0 in the perturbation (as MATLAB's
  ``gwanalyse_limb`` before its S-transform), with the background not
  filled (NaN there unless it already has a value, as with ``"hindley23"``;
  a zero background would be wrong). Only interior NaN are filled:
  those between two finite values of the same row along ``fill_dim`` (a
  profile, or a row within one along-track ``segment`` of a swath: never
  across a change of ``segment``). NaN above the top or below the bottom
  value stay NaN (nothing is extrapolated), unless ``fill_ends``. Points
  with ``bad_geolocation`` are never filled. Even spacing is assumed, as
  everywhere in ``detrend``.
- ``fill_dim`` (None): the dimension filled along; None is ``level`` for
  profiles and time-height data and ``along_track`` for swaths. Allowed:
  ``level`` (profiles, time-height); ``along_track``, ``cross_track`` or
  ``level`` (swaths, if the variable has it); anything else is a
  ValueError.
- ``fill_max_points`` (None: no limit): a run of more than this many
  successive NaN along ``fill_dim`` (``bad_geolocation`` points included)
  is left as it is, all of it.
- ``fill_ends`` (False; needs ``fill_nan``): also set to 0, with either
  method, every NaN of the perturbation beyond a row's first or last
  finite value (within a segment, as above), as MATLAB before its
  S-transform: 0 is "no wave"; nothing is extrapolated. The background is
  not filled there. A row (or segment) with no perturbation value is left
  NaN (MATLAB skips such profiles). ``fill_max_points`` (counting from the
  row's end) and ``bad_geolocation`` apply as above. With no run limit and
  no ``bad_geolocation``, no NaN is left in a row that has a value.

Filled values have the states ``filled`` and ``derived`` and none of the
"no value" states; a value still NaN never has ``filled`` (nor one the
input had, with or without ``fill_nan``). A
``FilledValuesWarning`` gives the counts, which are also in the
``detrending`` attribute (``fill_nan``) and the variables' ``comment``; the
end values are counted separately (``perturbation_end_values_filled``,
``perturbation_end_nan_left``; ``perturbation_values_filled`` is the
interior only).

``overwrite`` (bool, False): replace an existing ``<var>_perturbation`` or
``<var>_background`` (e.g. the producer's perturbation in AIRS 2-D files);
otherwise that is an error.

``keep_steps`` (bool, False): also return ``<var>_perturbation_step<k>``,
what was left after step k (1-based).

``verbose`` (bool, False): print progress: what is done, each step of the
chain, about every 10 % of a long loop (rows with gaps under ``skip_nan``,
segments smoothed) with the elapsed seconds, and the total time. Not a method
option and not recorded in the output.

**Output variables** (float32; computed in float64), with the dimensions
and units of ``var``:

- ``<var>_perturbation``: what the chain left; ``<var>_background``: the
  sum of the backgrounds removed. ``origin`` "derived"; the ``detrending``
  attribute is the chain as JSON, with every option and the frame used.
- flags: the input's states (so a nadir ``filled`` value stays ``filled``
  where the output has a value, and loses it where the output is NaN;
  without ``missing``, ``no_observation`` and
  ``outside_requested_range`` where the output has a value), plus
  ``derived`` on every value, and ``not_computed`` where the input has a
  value but none could be computed (a NaN in the frame or row, the
  tropopause kink mask); with ``fill_nan``, ``filled`` on filled values.
- ``<var>_perturbation_uncertainty`` and ``<var>_background_uncertainty``
  are listed in ``availability`` as ``not_provided``.

``find_tropopause_kink(altitude, temperature, min_strength=3.0,
depth_km=2.0, search_km=(5, 22), resolution_km=0.25)`` -> (height in km,
strength in K/km) of the strongest tropopause kink of each profile
([profile x level] arrays, any level order); NaN where there is none.

Differences from MATLAB
-----------------------
- ``hindley23``: with ``outlier_removal=False`` the background is NaN where
  every mode is NaN (MATLAB: ``nansum``, so 0). MATLAB's outlier removal
  also removes points with latitude or longitude out of range; here the
  loader has already done that.
- ``savgol`` in a chain subtracts the background from the current residual
  on regular and irregular grids alike (MATLAB's regular branch subtracts
  it from the temperature; the same for a single filter).
- MATLAB's ``gwanalyse_limb`` interpolates the data to a regular height
  grid (``RegulariseZ``, ``func_regularise_data_z.m``) before the
  Savitzky-Golay filter, and for Hindley23 after the filter and its outlier
  removal. This function has no such step: it requires regular input
  (``require_regular``).
- A profile whose heights are all NaN (or that has no two adjacent heights)
  gives NaN, ``not_computed`` where the input has a value (MATLAB stops).
- ``fill_nan="zero"``: ``gwanalyse_limb`` (lines 398-402) sets every NaN
  of the perturbation to 0 before its S-transform, the ends of a profile
  included, and puts NaN back in its results afterwards; here only
  interior NaN are set to 0, the ends stay NaN, and the output keeps the
  zeros (flagged ``filled``). With ``fill_nan="zero", fill_ends=True``, no
  ``fill_max_points`` and no ``bad_geolocation`` points, the perturbation
  equals MATLAB's zeroed array wherever a row has any value (a row with
  none stays NaN here, all 0 in MATLAB, which skips it).
- Outputs are float32.

MATLAB -> Python: ``Tp`` -> ``<var>_perturbation``; ``BG`` ->
``<var>_background``; ``SGOrder``, ``SGLength`` -> ``order``,
``length_km``; ``PreSmooth`` -> a ``"smooth"`` step before ``"polynomial"``.

Science
-------
- Savitzky-Golay: least-squares polynomial of the given order over a
  sliding frame; the first and last half-frames take the fit to the first
  and last full frame (as MATLAB ``sgolayfilt``).
- Tropopause kink (new, defined here): at each level between 5 and
  22 km the mean gradient dT/dz over the ``depth_km`` (2 km) below and
  above is taken (each must span at least three quarters of that depth); a
  tropopause kink is a level with a negative gradient below and a positive one
  above, its strength the difference of the two (K/km); the strongest in
  the profile counts if it reaches ``min_strength``. Profiles finer than
  0.25 km are first averaged to 0.25 km, against noise.
- Why 3 K/km and 2 km (HIRDLS, 2007-01-01, 5-60 km grid every 0.5 km,
  18 km filter, no mask; median |perturbation| at the levels at a given
  distance from the tropopause kink; 1.14 K more than 8 km from any):
  tropopause kinks weaker than 3 K/km leave no spike (1.05 K at the
  tropopause kink); 3-5 K/km give 3.3 K, 5-8 K/km 5.8 K, 8-12 K/km 8.5 K
  at the tropopause kink, falling to 1.4, 1.6 and 2.7 K at 2 km from it.
  A weaker second lobe remains at 5 km from it (1.5, 2.3, 3.9 K), outside
  the default mask (``docs/validation.md``).
- A lapse-rate tropopause (the lowest level with a lapse rate of 2 K/km or
  less) was tried first and rejected: in data starting above the
  tropopause (the default 18-60 km grid) it lies at 18.5-22 km in 352 of
  5553 HIRDLS profiles, 321 of them north of 50 N, where the winter polar
  stratosphere cools with height.

Origin
------
The group's own MATLAB (port freely): ``func_filter_sgolay.m`` and
``func_filter_hindley23.m`` (gwanalyse_limb,
uobGravWaves/MultiInstrumentFunctions 52518fc) and ``airs_4dp_detrend`` in
``prep_airs_3d.m`` (corwin365/MatlabFunctions 5112703). The Savitzky-Golay
filter itself is written from its documented behaviour (MathWorks
``sgolayfilt`` was not copied). ``skip_nan``, chaining, the tropopause kink mask,
``find_tropopause_kink`` and ``fill_nan`` are new code (``"zero"`` follows
``gwanalyse_limb.m`` lines 398-402, at interior points only, or also at
the ends with ``fill_ends``).

Validation
----------
``tests/test_detrend_matlab.py``: Savitzky-Golay, Hindley23 and smoothing
against MATLAB R2024b outputs for HIRDLS and SABER, 2007-01-01; the
polynomial against the ``Tp`` and ``BG`` of ``prep_airs_3d_reference.mat``
(tolerances stated there). ``tests/test_detrend.py``: known answers,
``skip_nan``, chains, the tropopause kink mask, ``fill_nan``, formats and
flags.

Status
------
Matching MATLAB for the ported methods (see Validation); ``skip_nan``, the
tropopause kink mask, chains and ``fill_nan`` are new and preliminary.
AI-ported (Claude); not yet reviewed line by line.

Usage
-----
>>> from atmosgw.curate.analysis import detrend  # doctest: +SKIP
>>> out = detrend(load_limb_sounders("2007-01-01", "HIRDLS"))  # doctest: +SKIP
>>> out = detrend(swath, steps=[("smooth", {"size": {"cross_track": 3,
...     "along_track": 3}}), "polynomial"])  # doctest: +SKIP
>>> out = detrend(ds, fill_nan="linear")  # doctest: +SKIP
>>> out = detrend(ds, fill_nan="zero", fill_ends=True)  # doctest: +SKIP

Change log
----------
2026/11/28 [Claude] initial version
2026/11/28 [Claude] hindley23 outlier removal (H23_OutRem); kept outliers keep states
2026/11/28 [Claude] tropopause kink mask (sharp gradient reversal, 2 km),
    not a tropopause mask
2026/11/28 [Claude] require_regular; all-NaN-height profiles NaN; kink figures redone
2026/11/28 [Claude] fill_nan ("linear", "zero"): interior NaN of outputs, state filled
2026/11/28 [Claude] no filled on NaN outputs (inherited from the nadir gap fill)
2026/11/28 [Claude] fill_ends: perturbation NaN beyond a row's first/last value set to 0
2026/11/30 [Claude] kink mask off by default (it fires on waves); warns below 15 km
2026/12/01 [Claude] verbose: progress lines

"""

import json
import time
import warnings

import numpy as np
import scipy.linalg

from atmosgw.curate.analysis.smooth import smooth_array
from atmosgw.curate.data import states

DEFAULTS = {
    "savgol": {"order": 2, "length_km": 18.0, "min_points": None},
    "polynomial": {"order": 4, "dim": "cross_track", "abscissa": "index",
                   "min_points": None},
    "hindley23": {"outlier_removal": True},
    "smooth": {"size": None, "kernel": "box", "sigma": 0.65},
}
# Savitzky-Golay frame for radiosondes (as Wright et al. 2016, AMT 9, 877;
# confirmed by the group (2026-11-28))
SONDE_LENGTH_KM = 5.0
REGULAR_GRID_TOLERANCE = 0.01  # spacing spread below which a grid is regular (MATLAB)
TROPOPAUSE_KINK_DEFAULTS = {"min_strength": 3.0, "depth_km": 2.0,
                     "search_km": (5.0, 22.0), "resolution_km": 0.25}
# with the mask off by default: warn when the filtered data reach below this (km)
UNMASKED_WARN_BELOW_KM = 15.0
_ALIASES = {"boxcar": ("smooth", {"kernel": "box"}),
            "gaussian": ("smooth", {"kernel": "gaussian"})}
_BACKGROUND_METHODS = ("savgol", "polynomial", "hindley23")
# "no value" states that cannot stay on a value that exists (the states of
# values removed as bad are kept, as with keep_outliers=True)
_ABSENT_BITS = states.FLAG_DTYPE(sum(s.bit for s in states.STATES if s.no_value
                                     and s.group != "removed as bad"))
_CHUNK_VALUES = 2.0e7  # values per block of sliding frames (memory)
# fill_nan: the dimensions it may work along, and the default, by format
_FILL_DIMS = {"profile": ("level",), "time_height": ("level",),
              "swath": ("along_track", "cross_track", "level")}
_FILL_DEFAULT_DIM = {"profile": "level", "time_height": "level",
                     "swath": "along_track"}
_NO_VALUE_BITS = states.FLAG_DTYPE(sum(s.bit for s in states.STATES if s.no_value))


def _noop(*args, **kwargs):
    """Stands in for print when verbose is off."""


def _progress(say, label, done, total, start):
    """Print a progress line about every 10 % of total (each item if few)."""
    step = max(1, total // 10)
    if done == total or (done % step == 0 and total - done >= step):
        say(f"------> {label} {done} of {total} "
            f"({time.perf_counter() - start:.1f} s)", flush=True)


class TropopauseKinkWarning(UserWarning):
    """Values near a tropopause kink (a sharp reversal of the temperature gradient, most
    likely the tropopause) were removed after a vertical filter."""


class FilledValuesWarning(UserWarning):
    """NaN in the detrended outputs were filled (fill_nan)."""


def detrend(ds, method=None, var=None, *, steps=None, skip_nan=False,
            require_regular=True, mask_tropopause_kink=None, tropopause_kink_km=None,
            mask_half_width_km=2.0, tropopause_kink_options=None, overwrite=False,
            keep_steps=False, fill_nan=None, fill_dim=None, fill_max_points=None,
            fill_ends=False, verbose=False, **params):
    """Add ``<var>_perturbation`` and ``<var>_background`` to a copy of ds.
    See the module docstring."""
    say = print if verbose else _noop
    start = time.perf_counter()
    kind = ds.attrs.get("format")
    if kind == "trajectory":
        raise ValueError(
            "detrend has no method for data along a path. Radiosondes: put the "
            "ascents on a height grid with data.to_profiles(ds) first. There is "
            "no current method for aircraft.")
    if kind not in ("profile", "swath", "time_height"):
        raise ValueError(f"detrend needs a Dataset from a loader; its 'format' "
                         f"attribute is {kind!r}.")
    if fill_nan not in (None, "linear", "zero"):
        raise ValueError(f"fill_nan is {fill_nan!r}; it must be None, 'linear' or "
                         "'zero'.")
    if not isinstance(fill_ends, (bool, np.bool_)):
        raise ValueError(f"fill_ends is {fill_ends!r}; it must be True or False.")
    fill_ends = bool(fill_ends)
    if fill_nan is None and (fill_dim is not None or fill_max_points is not None
                             or fill_ends):
        raise ValueError("fill_dim, fill_max_points and fill_ends need fill_nan "
                         "('linear' or 'zero').")
    if fill_max_points is not None and (isinstance(fill_max_points, bool) or not
                                        isinstance(fill_max_points, (int, np.integer))
                                        or fill_max_points < 1):
        raise ValueError(f"fill_max_points is {fill_max_points!r}; it must be None "
                         "or a whole number of at least 1.")
    if fill_max_points is not None:
        fill_max_points = int(fill_max_points)  # (e.g. np.int64: for the JSON record)
    # the tropopause kink mask: off by default; None turns it on only for given heights
    mask_by_default = mask_tropopause_kink is None
    mask_tropopause_kink = (tropopause_kink_km is not None if mask_by_default
                            else bool(mask_tropopause_kink))
    if not mask_tropopause_kink and (tropopause_kink_km is not None
                                     or tropopause_kink_options is not None):
        raise ValueError("tropopause_kink_km and tropopause_kink_options need the "
                         "tropopause kink mask: pass mask_tropopause_kink=True (or "
                         "leave it None with tropopause_kink_km).")
    chain = _chain(ds, method, steps, params)
    first_is_pw = chain[0][0] == "hindley23"
    if any(name == "hindley23" for name, _ in chain[1:]):
        raise ValueError("'hindley23' must be the first step of a chain.")
    if not any(name in _BACKGROUND_METHODS for name, _ in chain):
        raise ValueError("The chain removes no background: add 'savgol', "
                         "'polynomial' or 'hindley23' (smoothing alone: "
                         "analysis.smooth.smooth_array).")

    # the values the chain starts from (float64 copies)
    if first_is_pw:
        (base, current, flag, attrs, dims, background,
         pw_info) = _planetary_wave_start(ds, var, chain[0][1])
    else:
        base = var or _default_variable(ds)
        if base not in ds:
            hint = (" This Dataset holds planetary-wave-filtered data: use "
                    "method='hindley23' (or make it the first step)."
                    if "temperature_residual" in ds else "")
            raise ValueError(f"Variable {base!r} is not in the Dataset.{hint}")
        dims, attrs = ds[base].dims, ds[base].attrs
        current = np.array(ds[base].values, dtype=np.float64)
        flag = _input_flag(ds, base, current)
        background = np.zeros_like(current)
    names = (f"{base}_perturbation", f"{base}_background")
    present = [n for n in names if n in ds]
    if present and not overwrite:
        raise ValueError(f"{' and '.join(present)} already in the Dataset (e.g. the "
                         "producer's own perturbation); pass overwrite=True to "
                         "replace.")
    if fill_nan is not None:
        fill_dim = _FILL_DEFAULT_DIM[kind] if fill_dim is None else fill_dim
        valid = [d for d in _FILL_DIMS[kind] if d in dims]
        if fill_dim not in valid:
            raise ValueError(f"fill_dim {fill_dim!r} is not valid for {kind} data "
                             f"with dimensions {dims}; valid: "
                             f"{', '.join(repr(d) for d in valid)}.")

    say(f"--> Detrending {base} ({kind}, "
        + " x ".join(f"{n} {d}" for d, n in zip(dims, current.shape))
        + "): " + ", ".join(
            f"{name}(" + ", ".join(f"{k}={v}" for k, v in options.items()
                                   if v is not None) + ")" for name, options in chain))

    # apply the chain
    record, kept, frames_km, filtered = [], [], [], None
    for k, (name, options) in enumerate(chain, start=1):
        say(f"--> Step {k} of {len(chain)}: {name}")
        if name == "hindley23":
            info = pw_info
        elif name == "savgol":
            _need_dim(dims, "level", name)
            if filtered is None:
                filtered = current.copy()  # (what the vertical filter is given)
            removed, info = _savgol_step(_heights(ds, dims), current, dims,
                                         options, skip_nan, require_regular, say)
            current, background = current - removed, background + removed
            frames_km.append(info["frame_km"])
        elif name == "polynomial":
            _need_dim(dims, options["dim"], name)
            removed, info = _polynomial_step(ds, current, dims, options, skip_nan,
                                             require_regular, say)
            current, background = current - removed, background + removed
        else:  # smooth
            current, info = _smooth_step(ds, current, dims, options, skip_nan,
                                         require_regular, say)
        record.append({"method": name, **_plain(options), **info})
        kept.append(current.copy())

    # the tropopause kink mask, for vertical filters
    extra = {}
    mask_note = None
    if frames_km and mask_tropopause_kink:
        say("--> Masking tropopause kinks")
        current, background, extra, mask_note = _mask_tropopause_kink(
            ds, dims, current, background, filtered, attrs.get("units"),
            tropopause_kink_km, float(mask_half_width_km),
            {**TROPOPAUSE_KINK_DEFAULTS, **(tropopause_kink_options or {})})
    elif frames_km and mask_by_default and attrs.get("units") == "K":
        _warn_low_unmasked(_heights(ds, dims), filtered)

    # NaN filled in the final outputs (fill_nan), last: the fits never see them
    was_filled = {}
    fill_info = None
    if fill_nan is not None:
        say(f"--> Filling NaN ({fill_nan}) along {fill_dim}")
        segment = (np.asarray(ds["segment"].values) if fill_dim == "along_track"
                   and "segment" in ds and ds["segment"].dims == ("along_track",)
                   else None)
        axis = dims.index(fill_dim)
        current, was_filled[names[0]], left, end_filled, end_left = _fill_gaps(
            current, flag, axis, fill_nan, fill_max_points, segment, fill_ends)
        n_background = 0
        if fill_nan == "linear":  # ("zero": the background stays NaN there)
            # (the background's ends are never filled)
            background, was_filled[names[1]], *_ = _fill_gaps(
                background, flag, axis, fill_nan, fill_max_points, segment)
            n_background = int(np.count_nonzero(was_filled[names[1]]))
        n_end = int(np.count_nonzero(end_filled))
        n_filled = int(np.count_nonzero(was_filled[names[0]])) - n_end  # (interior)
        fill_info = {"method": fill_nan, "dim": fill_dim,
                     "max_points": fill_max_points,
                     "within_segments": segment is not None,
                     "perturbation_values_filled": n_filled,
                     "background_values_filled": n_background,
                     "perturbation_interior_nan_left": left}
        if fill_ends:  # (absent when off: the record as before)
            fill_info.update({"fill_ends": True,
                              "perturbation_end_values_filled": n_end,
                              "perturbation_end_nan_left": end_left})
        _warn_filled(fill_info, int(np.count_nonzero(np.isfinite(current))))

    # assemble the output
    out = ds.copy()
    if overwrite:
        out = out.drop_vars([n for n in out.variables
                             if n in names or n in [f"{m}_flag" for m in names]])
    detrending = {"variable": base, "steps": record, "skip_nan": bool(skip_nan),
                  "require_regular": bool(require_regular),
                  "tropopause_kink_mask": mask_note}
    if fill_info is not None:  # (absent when off: the record as before)
        detrending["fill_nan"] = fill_info
    detrending = json.dumps(detrending)
    flags = {}
    for name, values, what in ((names[0], current, "perturbation"),
                               (names[1], background, "background")):
        this_flag = flag.copy()
        # (a value that exists is not "missing": e.g. a Hindley23 background
        # where the residual is missing; "removed as bad" states are kept)
        this_flag[np.isfinite(values)] &= ~_ABSENT_BITS
        states.set_state(this_flag, np.isfinite(values), "derived")
        states.set_state(this_flag,
                         np.isnan(values) & ~states.no_value_mask(flag),
                         "not_computed")
        comment = (f"{what} from analysis.detrend ("
                   + ", ".join(step["method"] for step in record) + ")")
        if name in was_filled:
            # (a filled value: "filled" and "derived", no "no value" state,
            # as the nadir loader's fill_gaps)
            here = was_filled[name]
            this_flag[here] = (this_flag[here] & ~_NO_VALUE_BITS) | states.FLAG_DTYPE(
                states.state("filled").bit)
            n_interior = (fill_info["perturbation_values_filled"]
                          if what == "perturbation"
                          else int(np.count_nonzero(here)))
            comment += (f"; {n_interior} NaN between two values "
                        f"along {fill_dim} filled ({fill_nan}), state 'filled'"
                        + (f", {fill_info['perturbation_interior_nan_left']} left"
                           if what == "perturbation" else ""))
            if fill_ends and what == "perturbation":
                comment += (f"; {fill_info['perturbation_end_values_filled']} NaN "
                            f"beyond the first or last value along {fill_dim} set "
                            f"to 0 (fill_ends), state 'filled', "
                            f"{fill_info['perturbation_end_nan_left']} left")
            elif fill_ends:
                comment += "; the ends not filled (fill_ends: perturbation only)"
        elif fill_info is not None and (fill_info["perturbation_values_filled"]
                                        or fill_info.get(
                                            "perturbation_end_values_filled", 0)):
            comment += "; background not filled (fill_nan='zero')"
        # (no "filled" on a NaN output: e.g. an input value filled by the nadir
        # loader but NaN here; it keeps a "no value" state: the input's, or
        # not_computed)
        this_flag[np.isnan(values)] &= ~states.FLAG_DTYPE(states.state("filled").bit)
        flags[name] = this_flag
        out[name] = (dims, values.astype(np.float32), {
            "units": attrs.get("units", ""),
            "long_name": f"{base.replace('_', ' ')} {what}",
            "origin": "derived",
            "ancillary_variables": f"{name}_flag",
            "detrending": detrending,
            "comment": comment})
        out[f"{name}_flag"] = (dims, this_flag, states.flag_attrs())
    if keep_steps:
        for k, values in enumerate(kept, start=1):
            out[f"{names[0]}_step{k}"] = (dims, values.astype(np.float32), {
                "units": attrs.get("units", ""),
                "comment": f"what was left after step {k} "
                           f"({record[k - 1]['method']}) of analysis.detrend; "
                           "before any tropopause kink mask"})
    for name, (var_dims, values, var_attrs) in extra.items():
        out[name] = (var_dims, values, var_attrs)
    listed = states.parse_availability(out.attrs.get("availability", ""))
    listed.update({f"{n}_uncertainty": "not_provided" for n in names})
    out.attrs["availability"] = states.format_availability(listed)
    counts = [part.strip() for part in str(out.attrs.get("state_counts", "")).split(";")
              if part.strip() and part.split(":")[0].strip() not in names]
    out.attrs["state_counts"] = "; ".join(counts + [states.counts_text(flags)])
    say(f"--> Detrending done in {time.perf_counter() - start:.1f} s")
    return out


def find_tropopause_kink(altitude, temperature, min_strength=3.0, depth_km=2.0,
                           search_km=(5.0, 22.0), resolution_km=0.25):
    """(height in km, strength in K/km) of each profile's strongest tropopause kink (a
    sharp gradient reversal: cooling with height below, warming above); NaN
    where none.

    altitude (km), temperature (K): [profile x level], levels in any order.
    See the module docstring (Science) for the rule.
    """
    altitude = np.atleast_2d(np.asarray(altitude, dtype=np.float64))
    temperature = np.atleast_2d(np.asarray(temperature, dtype=np.float64))
    altitude = np.broadcast_to(altitude, temperature.shape)
    height = np.full(temperature.shape[0], np.nan)
    strength = np.full(temperature.shape[0], np.nan)
    span = 0.75 * depth_km  # the least depth a gradient may be taken over
    for p in range(temperature.shape[0]):
        z, t = _clean_profile(altitude[p], temperature[p], resolution_km)
        if z.size < 3:
            continue
        low = np.searchsorted(z, z - depth_km, side="left")
        high = np.searchsorted(z, z + depth_km, side="right") - 1
        with np.errstate(invalid="ignore", divide="ignore"):
            below = (t - t[low]) / (z - z[low])
            above = (t[high] - t) / (z[high] - z)
        change = above - below
        ok = ((z >= search_km[0]) & (z <= search_km[1]) & (z - z[low] >= span)
              & (z[high] - z >= span) & (below < 0) & (above > 0)
              & (change >= min_strength))
        if np.any(ok):
            best = np.flatnonzero(ok)[np.argmax(change[ok])]
            height[p], strength[p] = z[best], change[best]
    return height, strength


# supporting functions: the chain and its starting values


def _chain(ds, method, steps, params):
    """The chain as [(name, options)], aliases resolved and defaults filled."""
    if steps is not None:
        if method is not None or params:
            raise TypeError("Give either steps, or method with its options, "
                            "not both.")
        raw = [(s, {}) if isinstance(s, str) else (s[0], dict(s[1])) for s in steps]
        if not raw:
            raise ValueError("steps is empty.")
    else:
        raw = [(method if method is not None else _default_method(ds), dict(params))]
    chain = []
    for name, options in raw:
        name = str(name).lower()
        if name in _ALIASES:
            name, fixed = _ALIASES[name]
            options = {**options, **fixed}
        if name not in DEFAULTS:
            raise ValueError(f"Unknown method {name!r}; known: "
                             f"{', '.join(list(DEFAULTS) + list(_ALIASES))}")
        unknown = set(options) - set(DEFAULTS[name])
        if unknown:
            raise TypeError(f"{name!r} has no option(s) {sorted(unknown)}; it has: "
                            f"{', '.join(DEFAULTS[name]) or 'none'}")
        filled = {**DEFAULTS[name], **options}
        if (name == "savgol" and "length_km" not in options
                and ds.attrs.get("converted_from") == "trajectory"):
            filled["length_km"] = SONDE_LENGTH_KM
        chain.append((name, filled))
    return chain


def _default_method(ds):
    """The current method for this kind of data (module docstring table)."""
    kind = ds.attrs.get("format")
    if kind == "swath":
        return "polynomial"
    if kind == "profile" and str(ds.attrs.get("data", "")).lower().startswith(
            "planetary"):
        return "hindley23"
    return "savgol"


def _default_variable(ds):
    """temperature, or brightness_temperature for 2-D swaths."""
    if (ds.attrs.get("format") == "swath"
            and str(ds.attrs.get("product", "")).lower() == "2d"):
        return "brightness_temperature"
    if str(ds.attrs.get("product", "")).lower() == "hlos_wind":
        raise ValueError("No default variable for the 'hlos_wind' product: name "
                         "one (e.g. var='hlos_wind').")
    return "temperature"


def _planetary_wave_start(ds, var, options):
    """Hindley23: the stored residual as the perturbation so far, the sum of
    the stored waves as the background (func_filter_hindley23.m)."""
    if var not in (None, "temperature"):
        raise ValueError("'hindley23' applies to temperature only.")
    if "temperature_residual" not in ds or "temperature_pw" not in ds:
        raise ValueError(
            "'hindley23' needs temperature_residual and temperature_pw: load the "
            "planetary-wave files (load_limb_sounders(..., hindley_pws=True)).")
    current = np.array(ds["temperature_residual"].values, dtype=np.float64)
    waves = np.asarray(ds["temperature_pw"].values, dtype=np.float64)
    some = np.any(np.isfinite(waves), axis=-1)
    background = np.where(some, np.nansum(waves, axis=-1), np.nan)
    flag = _input_flag(ds, "temperature_residual", current)
    removed = 0
    if options["outlier_removal"]:
        # MATLAB H23_OutRem (default true): no perturbation or background where
        # the summed waves are below 100 K, or above 400 K below 100 km (the
        # sum is 0 where every mode is missing, so those points go too)
        total = np.nansum(waves, axis=-1)
        altitude = _heights(ds, ds["temperature_residual"].dims)
        bad = (total < 100.0) | ((total > 400.0) & (altitude < 100.0))
        states.set_state(flag, bad & some & np.isfinite(current),
                         "outside_physical_range")
        removed = int(np.count_nonzero(bad & np.isfinite(current)))
        current[bad] = np.nan
        background = np.where(bad, np.nan, background)
    return ("temperature", current, flag, ds["temperature_residual"].attrs,
            ds["temperature_residual"].dims, background,
            {"values_removed_as_outliers": removed})


def _input_flag(ds, name, values):
    """A copy of the variable's flag; for a variable without one, 'missing'
    at its NaN values."""
    if f"{name}_flag" in ds and ds[f"{name}_flag"].dims == ds[name].dims:
        return np.array(ds[f"{name}_flag"].values, dtype=states.FLAG_DTYPE)
    flag = states.new_flags(values.shape)
    return states.set_state(flag, np.isnan(values), "missing")


def _need_dim(dims, dim, method):
    if dim not in dims:
        raise ValueError(f"{method!r} works along {dim!r}, which this variable "
                         f"(dimensions {dims}) does not have.")


def _plain(options):
    """Options as JSON-ready values."""
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in options.items()}


def _heights(ds, dims):
    """Altitude (km) broadcast to the variable's shape (float64)."""
    altitude = ds["altitude"]
    shape = tuple(ds.sizes[d] for d in dims)
    order = [d for d in dims if d in altitude.dims]
    values = np.asarray(altitude.transpose(*order).values, dtype=np.float64)
    index = tuple(slice(None) if d in altitude.dims else None for d in dims)
    return np.broadcast_to(values[index], shape)


def _level_last(values, dims):
    """values as [everything else x level], and how to undo it."""
    axis = dims.index("level")
    moved = np.moveaxis(values, axis, -1)
    return moved.reshape(-1, moved.shape[-1]), moved.shape, axis


def _level_back(rows, shape, axis):
    return np.moveaxis(rows.reshape(shape), -1, axis)


# supporting functions: regular spacing

_SPACING_COORDS = {"cross_track": "distance_cross", "along_track": "distance_along"}


def _spread(steps):
    """Spread of the steps, std / mean (NaN ignored; NaN if fewer than two)."""
    return np.nanstd(steps, ddof=1) / np.nanmean(steps)


def _spacing_spread(ds, dims, dim):
    """(spread of the steps along dim, the coordinate used), or (None, None)
    where no spacing is known. level: altitude, every profile together (the
    savgol test); cross_track: distance_cross; along_track: distance_along,
    the largest spread within one segment (it restarts at each segment)."""
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)  # (all-NaN, one step)
        if dim == "level" and "altitude" in ds:
            alt = _level_last(_heights(ds, dims), dims)[0]
            return _spread(np.diff(alt, axis=1)), "altitude"
        name = _SPACING_COORDS.get(dim)
        if name is None or name not in ds or ds[name].dims != (dim,):
            return None, None
        steps = np.diff(np.asarray(ds[name].values, dtype=np.float64))
        if dim == "along_track" and "segment" in ds and ds["segment"].dims == (dim,):
            segment = np.asarray(ds["segment"].values)
            spreads = [_spread(steps[(segment[1:] == s) & (segment[:-1] == s)])
                       for s in np.unique(segment)]
            spreads = [s for s in spreads if np.isfinite(s)]
            return (max(spreads, key=abs) if spreads else np.nan), name
        return _spread(steps), name


def _require_regular(ds, dims, dim, method):
    """ValueError if the spacing along dim is known (_spacing_spread) and
    varies by REGULAR_GRID_TOLERANCE or more."""
    spread, source = _spacing_spread(ds, dims, dim)
    if (spread is not None and np.isfinite(spread)
            and not abs(spread) < REGULAR_GRID_TOLERANCE):
        raise ValueError(_irregular_message(method, dim, source, spread))


def _irregular_message(method, dim, source, spread):
    fix = ("load the data on a regular height grid (the limb loaders' default "
           "grid, or a height_scale), or put radiosonde ascents on one with "
           "data.to_profiles" if dim == "level" else
           "use a regridded swath (load_nadir_sounders' default)")
    within = " within a segment" if dim == "along_track" else ""
    then = ("a frame per profile from its own mean spacing, still filtering in "
            "level index" if method == "savgol" else "the index used as it is")
    return (f"detrend: {method!r} works in index along {dim!r}, so it needs "
            f"even spacing, but the spacing ({source}) varies by "
            f"{100 * abs(spread):.2g} %{within} (std / mean of the steps; "
            f"regular: below {100 * REGULAR_GRID_TOLERANCE:g} %). To fix: {fix}; "
            f"or pass require_regular=False ({then}).")


# supporting functions: Savitzky-Golay


def _savgol_step(altitude, current, dims, options, skip_nan, require_regular=False,
                 say=_noop):
    """The Savitzky-Golay background of current along level, and what was
    used. Frame lengths follow func_filter_sgolay.m. require_regular: a
    ValueError if the level spacing is not regular (spread known and
    REGULAR_GRID_TOLERANCE or more)."""
    order, length = int(options["order"]), float(options["length_km"])
    alt, shape, axis = _level_last(altitude, dims)
    values = _level_last(current, dims)[0]
    n_levels = values.shape[1]
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)  # (all-NaN rows)
        steps = np.diff(alt, axis=1)
        spread = _spread(steps)
        regular = bool(abs(spread) < REGULAR_GRID_TOLERANCE)
        if require_regular and np.isfinite(spread) and not regular:
            raise ValueError(_irregular_message("savgol", "level", "altitude",
                                                spread))
        spacing = (np.full(alt.shape[0], np.nanmean(steps)) if regular
                   else np.nanmean(steps, axis=1))
        # (a profile without two adjacent heights, e.g. all NaN, has no
        # spacing, so no frame: NaN, also on a regular grid)
        spacing = np.where(np.any(np.isfinite(steps), axis=1), spacing, np.nan)
    frames = _frame_levels(length, spacing)  # one per profile (NaN: no heights)
    background = np.full(values.shape, np.nan)
    for frame in np.unique(frames[np.isfinite(frames)]).astype(int):
        if frame > n_levels or frame <= order:
            raise ValueError(
                f"Savitzky-Golay frame of {frame} levels ({length} km) does not "
                f"suit {n_levels} levels and order {order}: it must be longer "
                "than the order and no longer than the profile.")
        rows = np.flatnonzero(frames == frame)
        background[rows] = _savgol_rows(values[rows], order, frame, skip_nan,
                                        options["min_points"], say)
    used = frames[np.isfinite(frames)]
    info = {"regular_grid": regular,
            "frame_levels": ([int(used.min()), int(used.max())] if used.size
                             else None),
            "frame_km": (float(used.max() * abs(np.nanmean(steps))) if regular
                         and used.size else length)}
    return _level_back(background, shape, axis), info


def _frame_levels(length_km, spacing_km):
    """Frame length in levels: abs(make_odd(round(length / spacing))), with
    MATLAB's rounding (half away from zero) and make_odd (even: +1)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = length_km / np.asarray(spacing_km, dtype=np.float64)
        frame = np.sign(ratio) * np.floor(np.abs(ratio) + 0.5)
        frame = np.where(np.mod(frame, 2) == 0, frame + 1, frame)
    return np.where(np.isfinite(frame), np.abs(frame), np.nan)


def _savgol_rows(values, order, frame, skip_nan, min_points, say=_noop):
    """Savitzky-Golay smoothing of each row ([row x level]) with one frame.

    Interior points take the centre value of the least-squares polynomial
    over their frame; the first and last half-frames take the fit to the
    first and last full frame. A NaN in a frame gives NaN, unless skip_nan.
    """
    half = (frame - 1) // 2
    offsets = np.arange(-half, half + 1, dtype=np.float64) / max(half, 1)
    design = np.vander(offsets, order + 1, increasing=True)
    project = design @ np.linalg.pinv(design)  # fitted values from frame values
    n_rows, n_levels = values.shape
    out = np.full(values.shape, np.nan)
    block = max(1, int(_CHUNK_VALUES // (n_levels * frame)))
    for start in range(0, n_rows, block):
        part = values[start:start + block]
        frames = np.lib.stride_tricks.sliding_window_view(part, frame, axis=1)
        out[start:start + block, half:n_levels - half] = frames @ project[half]
        out[start:start + block, :half] = part[:, :frame] @ project[:half].T
        out[start:start + block, n_levels - half:] = (part[:, -frame:]
                                                      @ project[half + 1:].T)
    if skip_nan:
        needed = (frame + 1) // 2 if min_points is None else int(min_points)
        needed = max(needed, order + 1)
        gappy = np.flatnonzero(np.any(np.isnan(values), axis=1))
        began = time.perf_counter()
        for done, row in enumerate(gappy, start=1):
            out[row] = _savgol_gappy(values[row], out[row], order, frame, needed)
            _progress(say, "profiles with gaps", done, gappy.size, began)
    return out


def _savgol_gappy(values, plain, order, frame, needed):
    """One row with gaps: every point whose frame holds a NaN is refitted
    from the frame's valid values (at least `needed` of them); points that
    are NaN stay NaN. plain: the ordinary result, kept where frames are full."""
    n_levels = values.size
    half = (frame - 1) // 2
    valid = np.isfinite(values)
    centre = np.arange(n_levels)
    first = np.clip(centre - half, 0, n_levels - frame)  # the frame MATLAB uses
    index = first[:, None] + np.arange(frame)[None, :]
    present = valid[index]
    redo = np.flatnonzero(valid & ~np.all(present, axis=1))
    out = plain.copy()
    out[~valid] = np.nan
    if redo.size == 0:
        return out
    weight = present[redo].astype(np.float64)
    offsets = (index[redo] - centre[redo, None]) / max(half, 1)
    powers = offsets[:, :, None] ** np.arange(order + 1)[None, None, :]
    filled = np.where(present[redo], values[index[redo]], 0.0)
    normal = np.einsum("nf,nfj,nfk->njk", weight, powers, powers)
    right = np.einsum("nf,nfj->nj", weight * filled, powers)
    enough = weight.sum(axis=1) >= needed
    result = np.full(redo.size, np.nan)
    if np.any(enough):
        coefficients = np.linalg.solve(normal[enough], right[enough][:, :, None])
        result[enough] = coefficients[:, 0, 0]  # the fit at the point itself
    out[redo] = result
    return out


# supporting functions: polynomial


def _polynomial_step(ds, current, dims, options, skip_nan, require_regular=False,
                     say=_noop):
    """The polynomial background along options['dim'] (airs_4dp_detrend).
    require_regular: with abscissa "index", a ValueError if the spacing
    along dim is known and not regular (_require_regular)."""
    dim, order = options["dim"], int(options["order"])
    if require_regular and options["abscissa"] == "index":
        _require_regular(ds, dims, dim, "polynomial")
    axis = dims.index(dim)
    moved = np.moveaxis(current, axis, -1)
    rows = moved.reshape(-1, moved.shape[-1])
    n = rows.shape[1]
    if n <= order:
        raise ValueError(f"A polynomial of order {order} needs more than {order} "
                         f"points along {dim!r}; there are {n}.")
    if options["abscissa"] == "index":
        x = np.arange(1, n + 1, dtype=np.float64)  # pixel number, as MATLAB
    else:
        if options["abscissa"] not in ds or ds[options["abscissa"]].dims != (dim,):
            raise ValueError(f"abscissa {options['abscissa']!r} is not a "
                             f"coordinate along {dim!r} in the Dataset.")
        x = np.asarray(ds[options["abscissa"]].values, dtype=np.float64)
        if not np.all(np.isfinite(x)):
            raise ValueError(f"abscissa {options['abscissa']!r} has missing values.")
    design = x[:, None] ** np.arange(order + 1)[None, :]
    background = np.full(rows.shape, np.nan)
    complete = np.all(np.isfinite(rows), axis=1)
    if np.any(complete):
        coefficients = _least_squares(design, rows[complete].T)
        background[complete] = (design @ coefficients).T
    refitted = 0
    if skip_nan:
        needed = (max(order + 2, (n + 1) // 2) if options["min_points"] is None
                  else max(int(options["min_points"]), order + 1))
        gappy = np.flatnonzero(~complete)
        start = time.perf_counter()
        for done, row in enumerate(gappy, start=1):
            here = np.isfinite(rows[row])
            if here.sum() >= needed:
                coefficients = _least_squares(design[here], rows[row, here])
                background[row, here] = design[here] @ coefficients
                refitted += 1
            _progress(say, "rows with gaps", done, gappy.size, start)
    info = {"points": int(n), "rows_with_gaps_fitted": int(refitted)}
    return np.moveaxis(background.reshape(moved.shape), -1, axis), info


def _least_squares(design, values):
    """Least-squares coefficients by QR with column pivoting, as MATLAB's
    backslash. (The design matrix of pixel numbers to the 4th power has a
    condition number of 1e8 to 1e9; the SVD route differs from MATLAB by up
    to 2.4e-7 K in the fitted values, this one by under 2e-12 K.)"""
    return scipy.linalg.lstsq(design, values, lapack_driver="gelsy")[0]


# supporting functions: smoothing


def _smooth_step(ds, current, dims, options, skip_nan, require_regular=False,
                 say=_noop):
    """Smooth current (within each along-track segment of a swath).
    require_regular: a ValueError if the spacing along a dimension smoothed
    over (size > 1) is known and not regular (_require_regular)."""
    if options["size"] is None:
        raise TypeError("'smooth' needs size: odd points per dimension, e.g. "
                        "{'cross_track': 3, 'along_track': 3}.")
    size = _by_dimension(options["size"], dims, 1, "size")
    sigma = _by_dimension(options["sigma"], dims, 0.65, "sigma")
    if "profile" in dims and size[dims.index("profile")] != 1:
        raise ValueError("Profiles are not neighbours on a grid: smooth along "
                         "'level' only.")
    if require_regular:
        for dim, points in zip(dims, size):
            if points > 1:
                _require_regular(ds, dims, dim, "smooth")
    kernel = options["kernel"]
    if ("along_track" in dims and "segment" in ds
            and size[dims.index("along_track")] > 1):
        axis = dims.index("along_track")
        segment = np.asarray(ds["segment"].values)
        out = np.full(current.shape, np.nan)
        values = np.unique(segment)
        start = time.perf_counter()
        for done, value in enumerate(values, start=1):
            index = [slice(None)] * current.ndim
            index[axis] = np.flatnonzero(segment == value)
            out[tuple(index)] = smooth_array(current[tuple(index)], size, kernel,
                                             sigma, skip_nan)
            _progress(say, "segments", done, values.size, start)
    else:
        out = smooth_array(current, size, kernel, sigma, skip_nan)
    return out, {"size_by_dimension": dict(zip(dims, [int(s) for s in size]))}


def _by_dimension(value, dims, default, name):
    """A per-dimension option as a list in the variable's dimension order."""
    if isinstance(value, dict):
        unknown = set(value) - set(dims)
        if unknown:
            raise ValueError(f"{name}: no dimension(s) {sorted(unknown)} in {dims}")
        return [value.get(d, default) for d in dims]
    if np.ndim(value) == 0:
        return [value] * len(dims)
    if len(value) != len(dims):
        raise ValueError(f"{name} needs one value per dimension {dims}")
    return list(value)


# supporting functions: the tropopause kink mask


def _mask_tropopause_kink(ds, dims, current, background, filtered, units,
                          tropopause_kink_km, half_width, options):
    """NaN within half_width (km) of each profile's strongest tropopause kink, with a
    warning. filtered: the values the first vertical filter
    was given. Returns (current, background, extra variables, a note)."""
    altitude = _heights(ds, dims)
    alt, shape, axis = _level_last(altitude, dims)
    strength = None
    if tropopause_kink_km is not None:
        height = np.broadcast_to(
            np.asarray(tropopause_kink_km, dtype=np.float64).ravel(),
            (alt.shape[0],)).copy()
        source = "given"
    elif units != "K":
        return current, background, {}, "not applied: the variable is not in K"
    else:
        height, strength = find_tropopause_kink(
            alt, _level_last(filtered, dims)[0], **options)
        source = "found"
    near = np.abs(alt - height[:, None]) <= half_width
    values = _level_last(current, dims)[0]
    removed = int(np.count_nonzero(near & np.isfinite(values)))
    affected = int(np.count_nonzero(np.any(near & np.isfinite(values), axis=1)))
    note = {"half_width_km": float(half_width), "tropopause_kink": source,
            "profiles_masked": affected, "values_masked": removed,
            **({k: (list(v) if isinstance(v, tuple) else v)
                for k, v in options.items()} if source == "found" else {})}
    lead = tuple(d for d in dims if d != "level")
    extra = {"tropopause_kink_altitude": (
        lead, height.reshape(shape[:-1]),
        {"units": "km",
         "long_name": "height of the tropopause kink masked by analysis.detrend",
         "comment": f"strongest sharp reversal of the temperature gradient, most "
                    f"likely the tropopause ({source}); NaN: none"})}
    if strength is not None:
        extra["tropopause_kink_strength"] = (
            lead, strength.reshape(shape[:-1]),
            {"units": "K km-1",
             "long_name": "change of gradient across the tropopause kink",
             "comment": "gradient above minus gradient below "
                        "(find_tropopause_kink)"})
    if removed:
        total = int(np.count_nonzero(np.isfinite(values)))
        warnings.warn(
            f"detrend: TROPOPAUSE KINK MASK: {removed} values "
            f"({100 * removed / total:.1f} % of those computed) in {affected} of "
            f"{alt.shape[0]} profiles lie within {half_width:g} km of a "
            "tropopause kink (a sharp reversal of the temperature gradient, "
            "most likely the tropopause) and were set to NaN, because a "
            "vertical filter leaves a spike there. Change the width with "
            "mask_half_width_km or the "
            "detection with tropopause_kink_options; without the mask "
            "(mask_tropopause_kink=False, no tropopause_kink_km) they are kept.",
            TropopauseKinkWarning, stacklevel=3)
        mask = _level_back(near, shape, axis)
        current = np.where(mask, np.nan, current)
        background = np.where(mask, np.nan, background)
    return current, background, extra, note


def _warn_low_unmasked(altitude, filtered):
    """Warn (once) when the mask is off by default and the values given to the
    vertical filter reach below UNMASKED_WARN_BELOW_KM, where a tropopause is
    likely to be in the data."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # (all-NaN)
        lowest = np.nanmin(np.where(np.isfinite(filtered), altitude, np.nan))
    if lowest < UNMASKED_WARN_BELOW_KM:
        warnings.warn(
            f"detrend: the data reach {lowest:g} km, and the tropopause kink mask "
            "is off (the default): a vertical filter leaves a spike of several K "
            "in the perturbation at a sharp tropopause, so wave amplitudes within "
            "about 4-6 km of the tropopause are unreliable. Pass your tropopause "
            "heights as tropopause_kink_km to mask them, or "
            "mask_tropopause_kink=True to find them (it also removes strong waves); "
            "mask_tropopause_kink=False silences this.",
            TropopauseKinkWarning, stacklevel=3)


def _clean_profile(altitude, temperature, resolution_km):
    """One profile's valid points in ascending height, averaged into layers
    of resolution_km if it is finer than that."""
    keep = np.isfinite(altitude) & np.isfinite(temperature)
    z, t = altitude[keep], temperature[keep]
    order = np.argsort(z, kind="stable")
    z, t = z[order], t[order]
    if z.size >= 3 and np.median(np.diff(z)) < resolution_km:
        layer = np.floor((z - z[0]) / resolution_km).astype(int)
        count = np.bincount(layer)
        used = count > 0
        z = np.bincount(layer, weights=z)[used] / count[used]
        t = np.bincount(layer, weights=t)[used] / count[used]
    distinct = np.diff(z, prepend=-np.inf) > 0  # (empty profile: empty)
    return z[distinct], t[distinct]


# supporting functions: filling NaN (fill_nan)


def _fill_gaps(values, flags, axis, method, max_points, segment=None, ends=False):
    """Fill the interior NaN of values along axis (a filled copy).

    Interior: between two finite values of the same row along axis, and,
    with segment (one label per index along axis), of the same run of equal
    labels (never across a change of label). method "linear": linear in
    index between those two values; "zero": 0. Points whose flags (same
    shape) have bad_geolocation are never filled. max_points (None: no
    limit): a run of more than this many successive NaN (bad_geolocation
    points included) is left, all of it. ends (fill_ends): also 0, under
    either method, at the NaN beyond the first or last finite value of a
    row (or segment run) that has one, with the same two rules.
    Returns (values, filled (bool, same shape; ends included), interior NaN
    left unfilled, end values filled (bool, same shape), end NaN left
    unfilled in rows with a value).
    """
    if values.size == 0:  # (e.g. an empty fill axis: nothing to fill)
        none = np.zeros(values.shape, dtype=bool)
        return values.copy(), none, 0, none.copy(), 0
    moved = np.moveaxis(values, axis, -1)
    rows = moved.reshape(-1, moved.shape[-1]).copy()  # [row x points along axis]
    geo = np.moveaxis(states.has_state(flags, "bad_geolocation"), axis,
                      -1).reshape(rows.shape)
    n = rows.shape[1]
    starts = ([0] if segment is None
              else np.flatnonzero(np.r_[True, segment[1:] != segment[:-1]]))
    edges = np.r_[starts, n].astype(int)
    filled = np.zeros(rows.shape, dtype=bool)
    end_filled = np.zeros(rows.shape, dtype=bool)
    left = end_left = 0
    for first, last in zip(edges[:-1], edges[1:]):
        v = rows[:, first:last]  # (a view: filled in place)
        m = last - first
        index = np.arange(m)
        good = np.isfinite(v)
        before = np.maximum.accumulate(np.where(good, index, -1), axis=1)
        after = np.minimum.accumulate(np.where(good, index, m)[:, ::-1],
                                      axis=1)[:, ::-1]
        inside = ~good & (before >= 0) & (after < m)
        fill = inside & ~geo[:, first:last]
        # (the ends: NaN outside the first..last value of a row that has one;
        # their run length below is after - before - 1 too, as before = -1
        # at the start and after = m at the end)
        outside = (~good & ~inside & np.any(good, axis=1, keepdims=True) if ends
                   else np.zeros(v.shape, dtype=bool))
        end_fill = outside & ~geo[:, first:last]
        if max_points is not None:
            fill &= (after - before - 1) <= max_points  # (the run's length)
            end_fill &= (after - before - 1) <= max_points
        left += int(np.count_nonzero(inside & ~fill))
        end_left += int(np.count_nonzero(outside & ~end_fill))
        v[end_fill] = 0.0  # (both methods: nothing is extrapolated)
        end_filled[:, first:last] = end_fill
        filled[:, first:last] = end_fill
        if not fill.any():
            continue
        if method == "linear":
            v_before = np.take_along_axis(v, np.clip(before, 0, m - 1), axis=1)
            v_after = np.take_along_axis(v, np.clip(after, 0, m - 1), axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                new = v_before + (v_after - v_before) * (index - before) / (after
                                                                           - before)
        else:  # zero
            new = np.zeros(v.shape)
        v[fill] = new[fill]
        filled[:, first:last] = fill | end_fill
    return (np.moveaxis(rows.reshape(moved.shape), -1, axis),
            np.moveaxis(filled.reshape(moved.shape), -1, axis), left,
            np.moveaxis(end_filled.reshape(moved.shape), -1, axis), end_left)


def _warn_filled(info, present):
    """FilledValuesWarning with the counts of info (fill_nan record);
    present: finite perturbation values after filling."""
    n = info["perturbation_values_filled"]
    n_end = info.get("perturbation_end_values_filled", 0)
    end_left = info.get("perturbation_end_nan_left", 0)
    if not (n or info["perturbation_interior_nan_left"] or n_end or end_left):
        return
    background = ("the background not filled" if info["method"] == "zero"
                  else f"{info['background_values_filled']} in the background")
    ends = (f" fill_ends: {n_end} NaN of the perturbation beyond a row's first "
            f"or last value were set to 0 ({100 * n_end / max(present, 1):.2f} % "
            "of its values now present, which include them; the background "
            "not filled there); "
            f"{end_left} were left (runs longer than fill_max_points, or "
            "bad_geolocation)." if info.get("fill_ends") else "")
    warnings.warn(
        f"detrend: FILLED VALUES: {n} NaN in the perturbation "
        f"({100 * n / max(present, 1):.2f} % of its values now present) were "
        f"filled ({info['method']!r}, along {info['dim']!r}, only between two "
        f"values; {background}); {info['perturbation_interior_nan_left']} "
        "interior NaN were left (runs longer than fill_max_points, or "
        f"bad_geolocation).{ends} Filled values have the state 'filled'.",
        FilledValuesWarning, stacklevel=3)
