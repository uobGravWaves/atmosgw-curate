"""Remove the background from gridded data, leaving gravity-wave perturbations.

One family of least-squares polynomial fits (Savitzky-Golay in height, one
fit across the scan, fits in height bands, box/Gaussian smoothing) as
highpass or lowpass steps, plus planetary-wave backgrounds fitted across
profiles ("ern18", "hindley23", "pwgrid": analysis._pw_fit); steps can
be chained. Options: see help(detrend). Output variables and
flags: docs/formats.md.

Port of the group's MATLAB ``func_filter_sgolay.m``,
``func_filter_hindley23.m`` (gwanalyse_limb) and ``airs_4dp_detrend``
(``prep_airs_3d.m``); ``sgolayfilt`` was written from its documented
behaviour. ``skip_nan``, chaining, the tropopause kink mask and ``fill_nan``
are new and preliminary.
"""

import json
import os
import re
import time
import warnings

import numpy as np
import scipy.linalg

from atmosgw.curate.analysis import _detrend_uncertainty, _pw_fit
from atmosgw.curate.analysis._pw_fit import IncompleteFitWindowWarning  # noqa: F401
from atmosgw.curate.analysis.smooth import smooth_array
from atmosgw.curate.data import states
from atmosgw.curate.data.convert import is_radiosondes
from atmosgw.curate.data.formats import swath_main_variable

# presets: the options of the polynomial-fit family (the planetary-wave fits,
# "zink01" and "none" stand apart).
# filter: "highpass" subtracts the fit (the background), "lowpass" keeps it
# (smoothing); window: "all" (one fit per row), a sliding length (km along level,
# odd points along other dimensions), (low, high) km bands along level, or a dict
# by dimension (order 0 only)
GAUSSIAN_SIGMA = 0.65  # Gaussian kernel sd, fraction of the half-width (smoothn)
_FIT = {"filter": "highpass", "order": 2, "dim": None, "window": None,
        "kernel": "box", "sigma": GAUSSIAN_SIGMA, "min_points": None}
PRESETS = {
    "savgol": {**_FIT, "dim": "level", "window": 18.0},
    "polynomial": {**_FIT, "order": 4, "window": "all"},
    "smooth": {**_FIT, "filter": "lowpass", "order": 0},
    "boxcar": {**_FIT, "filter": "lowpass", "order": 0},
    "gaussian": {**_FIT, "filter": "lowpass", "order": 0, "kernel": "gaussian"},
    # Wang, Geller & Alexander (2005, JAS 62, 125), section 2b,
    # https://doi.org/10.1175/JAS-3364.1
    "wang05": {**_FIT, "dim": "level", "window": ((2.0, 8.9), (18.0, 24.9))},
    # Allen & Vincent (1995, JGR 100, 1327), section 3,
    # https://doi.org/10.1029/94JD02688
    "allen95": {**_FIT, "dim": "level", "window": ((2.0, 9.0), (17.0, 24.0))},
    # planetary-wave backgrounds, fitted across profiles (analysis._pw_fit)
    **_pw_fit.PRESETS,
    # Zink & Vincent (2001, JGR 106, 10275, https://doi.org/10.1029/2000JD900847),
    # sect. 3.2: Butterworth band-pass
    # in height from 12 km (stands apart)
    # min_levels: fewer levels from bottom_km up are not filtered (filtfilt
    # edge effects dominate short profiles); 40 is our choice, not the
    # paper's: UNVERIFIED
    "zink01": {"order": 5, "wavelengths_km": (0.45, 11.0), "bottom_km": 12.0,
               "min_levels": 40},
    # data already detrended by the user: the variable is the perturbation
    "none": {},
}
ZINK_MIN_LEVELS = PRESETS["zink01"]["min_levels"]
# options of earlier versions, and what replaced them
_RENAMED = {"length_km": "window (km along level)",
            "size": "window (odd points per dimension, km along level)",
            "abscissa": "nothing: fits use the index (the grids are regular)"}
BAND_TOLERANCE_KM = 1e-6  # a level this close to a band end is inside it
# largest abscissa ** order fitted as raw powers by window="all" (the AIRS default,
# 135 ** 4, is 3e8: unchanged, as MATLAB); above it the abscissa is scaled
POLYNOMIAL_RAW_LIMIT = 1e10
# Savitzky-Golay frame for radiosondes (as Wright et al. 2016, AMT 9, 877,
# https://doi.org/10.5194/amt-9-877-2016)
SONDE_LENGTH_KM = 5.0
REGULAR_GRID_TOLERANCE = 0.01  # spacing spread below which a grid is regular (MATLAB)
TROPOPAUSE_KINK_DEFAULTS = {"min_strength": 3.0, "depth_km": 2.0,
                     "search_km": (5.0, 22.0), "resolution_km": 0.25}
# with the mask off by default: warn when the filtered data reach below this (km)
UNMASKED_WARN_BELOW_KM = 15.0
# "no value" states that cannot stay on a value that exists (the states of
# values removed as bad are kept, as with keep_outliers=True)
_ABSENT_BITS = states.FLAG_DTYPE(sum(s.bit for s in states.STATES if s.no_value
                                     and s.group != "removed as bad"))
_CHUNK_VALUES = 2.0e7  # values per block of sliding frames (memory)
# the formats detrend takes, and the gridder (atmosgw.curate.grid) of each
_GRIDDERS = {"profile": "grid_limb_sounders", "swath": "grid_nadir_sounders",
             "time_height": "grid_time_height", "grid_4d": "grid_4d"}
# fill_nan: the dimensions it may work along, and the default, by format
_FILL_DIMS = {"profile": ("level",), "time_height": ("level",),
              "swath": ("along_track", "cross_track", "level"),
              "grid_4d": ("level", "x", "y", "time")}
_FILL_DEFAULT_DIM = {"profile": "level", "time_height": "level",
                     "swath": "along_track", "grid_4d": "level"}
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
    """Values near a tropopause kink were removed (or not masked) after a vertical
    filter."""


class FilledValuesWarning(UserWarning):
    """NaN in the detrended outputs were filled (fill_nan)."""


def detrend(ds, preset=None, var=None, *, steps=None, skip_nan=False,
            mask_tropopause_kink=None, tropopause_kink_km=None,
            mask_half_width_km=2.0, tropopause_kink_options=None, overwrite=False,
            keep_steps=False, fill_nan=None, fill_dim=None, fill_max_points=None,
            fill_ends=False, verbose=False, check_units=True, **params):
    """Add ``<var>_perturbation`` and ``<var>_background`` to a copy of ``ds``.

    ``ds`` must be gridded (have the ``gridding`` attribute of a gridder);
    native data are a ValueError naming the gridder.
    ``altitude`` must be in km (a maximum above 1000 is refused as metres).

    Every preset except the planetary-wave fits (``"ern18"``,
    ``"hindley23"``, ``"pwgrid"``), ``"zink01"`` and ``"none"`` is a
    least-squares polynomial fit along one dimension; they differ in the window
    (docs/usage.md, "Detrending").

    preset : str or None
        A preset name (table); None chooses by the data:

        ============================  =====================================
        profile (limb, GNSS ...)      ``"savgol"``, 18 km
        profile from radiosondes      ``"savgol"``, 5 km (``SONDE_LENGTH_KM``)
        time_height                   ``"savgol"``, 18 km
        swath (3-D or 2-D)            ``"polynomial"``, cross-track
        grid_4d                       none: name a preset or steps
        trajectory                    refused: ``grid_trajectories`` first
        ============================  =====================================

        ======================  ========  =====  ===============================
        preset                  filter    order  window
        ======================  ========  =====  ===============================
        ``"savgol"``            highpass  2      18 km sliding, along level
        ``"polynomial"``        highpass  4      "all" (cross_track; swaths)
        ``"smooth"``,           lowpass   0      required (box; ``"gaussian"``:
        ``"boxcar"``,                            Gaussian kernel)
        ``"gaussian"``
        ``"wang05"``            highpass  2      bands 2-8.9, 18-24.9 km
        ``"allen95"``           highpass  2      bands 2-9, 17-24 km
        ======================  ========  =====  ===============================

        ``"ern18"``, ``"hindley23"``, ``"pwgrid"``: planetary-wave
        backgrounds, fitted to temperature across profiles (limb profile data
        only; heights: the grid's levels). The Dataset must hold the whole globe
        and the days around each day that the fit's window needs (the caller
        loads them): ``"ern18"`` 15 days either side (``window_days`` 31),
        ``"hindley23"`` 1 (time FWHM 1 day), ``"pwgrid"`` none (``window_days``
        1). A day whose window is not all in the data is fitted with what is
        there, named in an ``IncompleteFitWindowWarning``, and its values get
        the state ``incomplete_fit_window``. Every day with data is fitted (the
        padding days too, with that state), or only ``fit_days``.

        - ``"ern18"``: Ern et al. (2018, ESSD 10, 857,
          https://doi.org/10.5194/essd-10-857-2018): zonal waves 0-6 fitted in
          longitude and time over a 31-day window, then stationary waves for
          ascending and descending orbit legs separately (tides; legs from the
          latitude change between profiles within 10 minutes, so GNSS needs
          ``tides=False``), then the strongest oscillation with vertical
          wavelength >= 40 km in each profile. Modes: planetary waves, tides,
          long vertical. Options: ``analysis._pw_ern18.DEFAULTS``.
        - ``"hindley23"``: zonal waves 1-9 and the mean, fitted daily with
          Gaussian weights; ``fwhm`` ((4, 2, 1): degrees latitude, km, days),
          ``interval_hours`` (24: time between fits; must divide 24). Modes:
          waves 1-9, the last with the mean.
        - ``"pwgrid"``: the zonal mean and waves 1-3 fitted daily to 20-degree
          longitude bin means in 5-degree latitude bands. Modes: mean, waves 1-3.
          Options: ``analysis._pw_pwgrid.DEFAULTS``.

        Options of all three: ``outlier_removal`` (True, MATLAB
        ``H23_OutRem``: NaN where the background is < 100 K, or > 400 K below
        100 km); ``fit_days`` (None, or (first, last) dates: fit only these
        days, the rest NaN); ``save_fit`` (a file to write the fits to);
        ``fit`` (a file written by ``save_fit``: its fits are evaluated, not
        made again; options and heights must match, and every day must be in
        it; the ``incomplete_fit_window`` state comes from the file). The
        output also holds ``<var>_background_modes`` (dimension ``mode``,
        names in its ``modes`` attribute). Points whose fit is badly
        constrained are NaN (``not_computed``). One planetary-wave step per
        chain; it fits what the steps before it leave (e.g. after a lowpass
        step that reduces the data to another instrument's resolution).

        ``"none"``: no detrending, for data already detrended: the
        perturbation is the variable as given and the background is NaN (so
        ``wave_parameters`` gives NaN for N and what needs a background
        temperature unless given ``buoyancy_frequency`` and
        ``background_temperature``). Must be the only step.

        ``"zink01"`` (radiosondes, Zink & Vincent 2001, for
        ``analyse_waves(..., "zink01")``) is not a fit: a zero-phase
        Butterworth band-pass along level, options ``order`` (5),
        ``wavelengths_km`` (half-power wavelengths, (0.45, 11.0); the long one
        is cut to the profile's extent if shorter, as in the paper) and
        ``bottom_km`` (12.0: only data above are filtered, NaN below) and
        ``min_levels`` (40, UNVERIFIED, ours: profiles with fewer levels from
        bottom_km up are not filtered; ``analyse_waves`` always needs 40).
        Background = input - perturbation. UNVERIFIED (the paper does not
        say): zero phase (filtfilt, so the response is squared), a linear fit
        removed first, and filtering from bottom_km rather than the whole
        profile (which would ring at the tropopause). The 11 km cut-off rings
        for a few km at the ends and at sharp gradient changes. Needs a
        regular height grid; interior NaN are bridged linearly for the filter
        and stay NaN (``skip_nan=False``: the profile is not filtered).
    var : str or None
        Variable to detrend; None is ``temperature`` (``brightness_temperature``
        for 2-D swaths without it). Any variable on the grid may be named.
    **params
        Override single options of the preset (``PRESETS``):

        - ``filter``: "highpass" subtracts the fit as the background; "lowpass"
          keeps the fit (smoothing), leaving the background unchanged.
        - ``order``: polynomial order (0: moving mean).
        - ``dim``: dimension to fit along; None: ``level``, or ``cross_track``
          for swaths.
        - ``window``: ``"all"`` (one fit per row, as ``airs_4dp_detrend``);
          a sliding length, keeping each fit's centre value (Savitzky-Golay; km
          along level, made an odd number of levels as MATLAB, per profile if
          the spacing varies by 1 % or more; odd points along other
          dimensions; order >= 1 along level only); a list of ``(low, high)``
          km bands along level (one fit per band, in height; NaN outside the
          bands and in a band whose lowest or highest level has no value);
          or a dict of sliding lengths by dimension (order 0 only).
        - ``kernel``: "box" or "gaussian" (order-0 sliding windows).
        - ``sigma``: Gaussian kernel sd as a fraction of the window half-width
          (0.65, as MATLAB ``smoothn``; ``kernel="gaussian"`` only).
        - ``min_points``: with ``skip_nan``, the fewest values a gappy fit
          uses (default: half the frame, row or band, at least order + 2).

        Order-0 sliding windows use the smoothing code (edges repeat the end
        value; swaths smoothed within each along-track segment); order >= 1
        sliding windows the Savitzky-Golay code (the ends take the end frame's
        fit, as ``sgolayfilt``).
    steps : list or None
        A chain instead of ``preset``: names or ``(name, options)`` pairs, e.g.
        ``[("smooth", {"window": {"cross_track": 3, "along_track": 3}}),
        "polynomial"]``. Each step acts on the previous residual; backgrounds
        are summed. After a lowpass step, perturbation + background is the
        smoothed input.
    skip_nan : bool, default False
        False (MATLAB): any NaN in a row, band or Savitzky-Golay frame gives
        NaN (one NaN removes half a frame either side); smoothing spreads NaN.
        True: fits use the values present if at least ``min_points``; else
        ``not_computed``. Identical where nothing is missing. Not in MATLAB.
    mask_tropopause_kink : bool or None, default None
        Highpass sliding fits of order >= 1 along level (``"savgol"``) only.
        A tropopause kink (cooling below, warming above) leaves a filter spike
        in the perturbation. None: mask only at heights given in
        ``tropopause_kink_km``; True: also find the strongest kink per profile
        (``find_tropopause_kink``, variables in K); False: never. Masked
        values (within ``mask_half_width_km``) are NaN, with a
        ``TropopauseKinkWarning``. Off by default because the finding rule also
        fires on waves of 1.5-3 K amplitude (L 3-8 km) and so removes the
        strongest waves. With the mask off, a variable in K reaching below 15 km
        (``UNMASKED_WARN_BELOW_KM``) gives a warning: amplitudes within about
        4-6 km of a sharp tropopause are dominated by the spike. Masking adds
        ``tropopause_kink_altitude`` (km) and, when found,
        ``tropopause_kink_strength`` (K/km).
    tropopause_kink_km : float, array or None
        Heights to mask (km; one, or one per profile).
    mask_half_width_km : float, default 2.0
    tropopause_kink_options : dict or None
        Options of ``find_tropopause_kink``. With the mask off, this or
        ``tropopause_kink_km`` is a ValueError.
    fill_nan : {None, "linear", "zero"}
        Fill NaN (the S-transform cannot take them) in the final outputs, after
        the fits and mask. Only interior NaN (between two finite values of one
        row along ``fill_dim``, never across a swath ``segment`` change); never
        at ``bad_geolocation`` points. "linear": in index; "zero": 0 in the
        perturbation (as MATLAB ``gwanalyse_limb`` before its S-transform), the
        background left NaN. Filled values get ``filled`` + ``derived``; counts
        in a ``FilledValuesWarning``, the ``detrending`` attribute and
        ``comment``. ``keep_steps`` outputs are not filled.
    fill_dim : str or None
        None: ``level`` (profile, time_height, grid_4d), ``along_track``
        (swath).
        Swaths also allow ``cross_track`` and ``level``; grid_4d ``x``,
        ``y``, ``time``.
    fill_max_points : int or None
        Leave a run of more NaN than this (all of it); None: no limit.
    fill_ends : bool, default False
        Needs ``fill_nan``. Also set the perturbation to 0 beyond a row's first
        and last value (MATLAB does this; nothing is extrapolated). A row with
        no value stays NaN (MATLAB skips it).
    overwrite : bool, default False
        Replace an existing ``<var>_perturbation``/``_background`` (e.g. in
        AIRS 2-D files); otherwise an error.
    keep_steps : bool, default False
        Also return ``<var>_perturbation_step<k>`` after each step k (1-based).
    verbose : bool, default False
        Print progress and timings.
    check_units : bool, default True
        Refuse an ``altitude`` reaching above 1000 (metres given for km).
        False skips the check.

    Returns
    -------
    xarray.Dataset
        New Dataset (input unchanged) with float32 ``<var>_perturbation`` and
        ``<var>_background`` (dims and units of ``var``), their flags, and the
        ``detrending`` attribute (the chain as JSON, with frames used). If
        the input has ``<var>_uncertainty``: ``<var>_perturbation_uncertainty``
        and ``<var>_background_uncertainty`` (not for chains along different
        dimensions). Input errors are taken as independent between grid levels;
        for data interpolated to a finer grid (e.g. MLS) the background's is
        too small, by about 2x for MLS (docs/usage.md, "Detrending").

    Differences from MATLAB (not elsewhere documented): Hindley23 with
    ``outlier_removal=False`` gives NaN where every mode is NaN (MATLAB 0);
    ``savgol`` in a chain subtracts from the current residual; there is no
    ``RegulariseZ`` step (gridded input required); a profile with no usable
    heights gives NaN (MATLAB stops); ``fill_nan="zero"`` alone fills interior
    NaN only (with ``fill_ends=True`` it equals MATLAB's zeroed array). Outputs
    are float32.

    >>> out = detrend(grid_limb_sounders(load_limb_sounders("2007-01-01",
    ...                                                    "HIRDLS")))  # doctest: +SKIP
    >>> out = detrend(ds, fill_nan="zero", fill_ends=True)  # doctest: +SKIP
    """
    say = print if verbose else _noop
    start = time.perf_counter()
    kind = ds.attrs.get("format")
    if kind == "trajectory":
        if is_radiosondes(ds):
            raise ValueError(
                "detrend has no method for data along a path: put the radiosonde "
                "ascents on a height grid with grid_trajectories(ds) first.")
        raise ValueError(
            "detrend has no method for data along a path. Aircraft and balloon "
            "trajectories go as loaded to analyse_waves(ds, "
            "\"trajectory_wavelet\"), which does its own detrending.")
    if kind not in _GRIDDERS:
        raise ValueError(f"detrend needs a Dataset from a loader; its 'format' "
                         f"attribute is {kind!r}.")
    _require_gridded(ds, kind)
    if check_units:
        check_altitude_km(ds)
    fill_ends, fill_max_points = _check_fill(fill_nan, fill_dim, fill_max_points,
                                             fill_ends)
    # the tropopause kink mask: off by default; None turns it on only for given heights
    mask_by_default = mask_tropopause_kink is None
    mask_tropopause_kink = (tropopause_kink_km is not None if mask_by_default
                            else bool(mask_tropopause_kink))
    if not mask_tropopause_kink and (tropopause_kink_km is not None
                                     or tropopause_kink_options is not None):
        raise ValueError("tropopause_kink_km and tropopause_kink_options need the "
                         "tropopause kink mask: pass mask_tropopause_kink=True (or "
                         "leave it None with tropopause_kink_km).")
    chain = _chain(ds, preset, steps, params)
    pw_steps = [name for name, _ in chain if name in _pw_fit.METHODS]
    if len(pw_steps) > 1:
        raise ValueError("A chain may hold one planetary-wave step ('ern18', "
                         "'hindley23' or 'pwgrid').")
    if not any(name in ("zink01", "none", *_pw_fit.METHODS)
               or o["filter"] == "highpass" for name, o in chain):
        raise ValueError("The chain removes no background: add a highpass step "
                         "(e.g. 'savgol', 'polynomial', 'ern18') (smoothing "
                         "alone: analysis.smooth.smooth_array).")

    # the values the chain starts from (float64 copies)
    base = var or _default_variable(ds)
    if base not in ds:
        raise ValueError(f"Variable {base!r} is not in the Dataset.")
    if pw_steps and base != "temperature":
        raise ValueError(f"{pw_steps[0]!r} fits temperature only.")
    dims, attrs = ds[base].dims, ds[base].attrs
    current = np.array(ds[base].values, dtype=np.float64)
    flag = _input_flag(ds, base, current)
    background = np.zeros_like(current)
    source = base
    start_values = current.copy()  # (their NaN fix the uncertainty operator)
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
    extra = {}
    record, kept, frames_km, filtered, outside = [], [], [], None, None
    for k, (name, options) in enumerate(chain, start=1):
        say(f"--> Step {k} of {len(chain)}: {name}")
        if name in _pw_fit.METHODS:
            current, background, info = _planetary_wave_step(
                ds, name, options, current, background, flag, dims, extra, say)
        elif name == "none":  # (perturbation = input; background unknown)
            info = {}
            background = np.full(current.shape, np.nan)
        elif name == "zink01":
            fit, info, inside = _butterworth_step(_heights(ds, dims), current, dims,
                                                  options, skip_nan, say)
            current, background = current - fit, background + fit
            outside = ~inside if outside is None else outside | ~inside
        else:
            kind = _window_kind(options["window"])
            sliding_vertical = (kind == "sliding" and options["order"] > 0
                                and options["filter"] == "highpass")
            if sliding_vertical and filtered is None:
                filtered = current.copy()  # (what the vertical filter is given)
            fit, info, inside = _fit_step(ds, current, dims, name, options,
                                          skip_nan, say)
            if kind != "dict":  # (the dimension used, when the preset left it None)
                info = {"dim": options["dim"] or _default_dim(ds), **info}
            if options["filter"] == "highpass":
                current, background = current - fit, background + fit
            else:  # lowpass: what is left is smoothed; the background unchanged
                current = fit
            if sliding_vertical:
                frames_km.append(info["frame_km"])
            if inside is not None:  # (band windows: NaN outside the bands fitted)
                outside = ~inside if outside is None else outside | ~inside
        record.append({"preset": name, **_plain(options), **info})
        kept.append(current.copy())

    # the tropopause kink mask, for vertical filters
    mask_note = None
    if frames_km and mask_tropopause_kink:
        say("--> Masking tropopause kinks")
        current, background, kink_extra, mask_note = _mask_tropopause_kink(
            ds, dims, current, background, filtered, attrs.get("units"),
            tropopause_kink_km, float(mask_half_width_km),
            {**TROPOPAUSE_KINK_DEFAULTS, **(tropopause_kink_options or {})})
        extra.update(kink_extra)
    elif frames_km and mask_by_default and attrs.get("units") == "K":
        _warn_low_unmasked(_heights(ds, dims), filtered)

    # NaN filled in the final outputs (fill_nan), last: the fits never see them
    was_filled = {}
    fill_info = None
    if fill_nan is not None:
        say(f"--> Filling NaN ({fill_nan}) along {fill_dim}")
        current, background, was_filled, fill_info = _fill_outputs(
            ds, current, background, flag, dims, names, outside, fill_nan,
            fill_dim, fill_max_points, fill_ends)
        _warn_filled(fill_info, int(np.count_nonzero(np.isfinite(current))))
    if np.isfinite(start_values).any() and not np.isfinite(current).any():
        warnings.warn(
            f"detrend: the perturbation of {base} is NaN everywhere, although the "
            "input has values: " + ", ".join(name for name, _ in chain)
            + " could not be computed at any point. Planetary-wave fits need more "
            "profiles than sparse instruments (e.g. ACE, SOFIE) have; vertical "
            "filters need profiles without gaps (try skip_nan=True or a shorter "
            "window).", UserWarning, stacklevel=2)

    # the input's per-point uncertainty, propagated exactly (independent errors)
    sds, uncertainty_note = {}, None
    given = f"{source}_uncertainty"
    if given in ds and ds[given].dims == tuple(dims):
        say("--> Propagating " + given)
        sds, uncertainty_note = _propagate_uncertainty(
            ds, given, dims, chain, start_values, skip_nan, names, current,
            background, was_filled)

    # assemble the output
    out = ds.copy()
    if overwrite:
        # (with the earlier run's planetary-wave modes and keep_steps outputs)
        out = out.drop_vars([n for n in out.variables
                             if n in names or n in [f"{m}_{s}" for m in names
                                                    for s in ("flag", "uncertainty")]
                             or n == f"{names[1]}_modes"
                             or re.fullmatch(rf"{re.escape(names[0])}_step\d+", n)])
    detrending = {"variable": base, "steps": record, "skip_nan": bool(skip_nan),
                  "tropopause_kink_mask": mask_note}
    if uncertainty_note is not None:  # (absent without an input uncertainty)
        detrending["uncertainty"] = uncertainty_note
    if fill_info is not None:  # (absent when off: the record as before)
        detrending["fill_nan"] = fill_info
    detrending = json.dumps(detrending)
    flags = {}
    for name, values, what in ((names[0], current, "perturbation"),
                               (names[1], background, "background")):
        this_flag, comment = _output_flag(flag, values, name, what, record,
                                          was_filled, fill_info, fill_nan,
                                          fill_dim, fill_ends)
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
                           f"({record[k - 1]['preset']}) of analysis.detrend; "
                           "before any tropopause kink mask"})
    for name, (var_dims, values, var_attrs) in extra.items():
        out[name] = (var_dims, values, var_attrs)
    _add_uncertainties(out, ds, given, sds, names, dims, attrs)
    listed = states.parse_availability(out.attrs.get("availability", ""))
    listed.update({f"{n}_uncertainty": "not_provided" for n in names
                   if n not in sds})
    out.attrs["availability"] = states.format_availability(listed)
    counts = [part.strip() for part in str(out.attrs.get("state_counts", "")).split(";")
              if part.strip() and part.split(":")[0].strip() not in names]
    out.attrs["state_counts"] = "; ".join(counts + [states.counts_text(flags)])
    say(f"--> Detrending done in {time.perf_counter() - start:.1f} s")
    return out


def find_tropopause_kink(altitude, temperature, min_strength=3.0, depth_km=2.0,
                           search_km=(5.0, 22.0), resolution_km=0.25):
    """Strongest tropopause kink of each profile: (height km, strength K/km), NaN where
    none.

    altitude (km), temperature (K): [profile x level], any level order.
    Rule: at each level in ``search_km`` the mean dT/dz over ``depth_km`` below
    and above (each spanning at least 3/4 of it); a kink has a negative gradient
    below and positive above, strength = their difference; the strongest counts
    if >= ``min_strength``. Profiles finer than ``resolution_km`` are first
    averaged to it. A guard for the filter, not a tropopause product: it also
    fires on waves and misses a kink into an isothermal layer.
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


# supporting functions: the stages of detrend, in the order they run


def _check_fill(fill_nan, fill_dim, fill_max_points, fill_ends):
    """ValueError for fill options that do not go together. Returns fill_ends
    as a bool and fill_max_points as an int (or None)."""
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
    return fill_ends, fill_max_points


def _fill_outputs(ds, current, background, flag, dims, names, outside, fill_nan,
                  fill_dim, fill_max_points, fill_ends):
    """fill_nan: fill NaN of the perturbation (current) and, for "linear", of the
    background along fill_dim; never outside the bands fitted (outside).
    Returns (current, background, the points filled by output name, the fill
    record of the detrending attribute)."""
    was_filled = {}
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
    if outside is not None:  # (never fill outside the bands fitted)
        current = np.where(outside, np.nan, current)
        background = np.where(outside, np.nan, background)
        for mask in list(was_filled.values()) + [end_filled]:
            mask[outside] = False
        # (NaN outside the fitted bands are not gaps left unfilled)
        left = int(np.count_nonzero(np.isnan(current) & ~outside))
    if fill_nan == "linear":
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
    return current, background, was_filled, fill_info


def _propagate_uncertainty(ds, given, dims, chain, start_values, skip_nan, names,
                           current, background, was_filled):
    """The input uncertainty (variable given) through the chain. Returns
    (1-sigma arrays by output name: none if it cannot be propagated, the note for
    the detrending attribute or None)."""
    sds = {}
    if chain[0][0] == "none":  # (copied: nothing done to the values)
        sd_p = np.asarray(ds[given].values, dtype=np.float64)
        sd_b, uncertainty_note = np.full(sd_p.shape, np.nan), None
    else:
        sd_p, sd_b, uncertainty_note = _detrend_uncertainty.propagate(
            ds, tuple(dims), chain, start_values,
            np.asarray(ds[given].values, dtype=np.float64), skip_nan)
    if sd_p is not None:
        for name, values, sd in ((names[0], current, sd_p),
                                 (names[1], background, sd_b)):
            keep = np.isfinite(values) & ~was_filled.get(
                name, np.zeros(values.shape, dtype=bool))
            sds[name] = np.where(keep, sd, np.nan)
        uncertainty_note = (f"propagated from {given} (independent errors, "
                            "exact for the linear steps)")
    return sds, uncertainty_note


def _output_flag(flag, values, name, what, record, was_filled, fill_info, fill_nan,
                 fill_dim, fill_ends):
    """(flag, comment) of an output: values of name, what "perturbation" or
    "background"; flag is the input's (copied)."""
    this_flag = flag.copy()
    # (a value that exists is not "missing": e.g. a Hindley23 background
    # where the residual is missing; "removed as bad" states are kept)
    this_flag[np.isfinite(values)] &= ~_ABSENT_BITS
    states.set_state(this_flag, np.isfinite(values), "derived")
    states.set_state(this_flag,
                     np.isnan(values) & ~states.no_value_mask(flag),
                     "not_computed")
    comment = (f"{what} from analysis.detrend ("
               + ", ".join(step["preset"] for step in record) + ")")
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
    return this_flag, comment


def _add_uncertainties(out, ds, given, sds, names, dims, attrs):
    """Add <name>_uncertainty for each output in sds to out (in place)."""
    given_attrs = ds[given].attrs if given in ds else {}
    for name, sd in sds.items():
        what = "perturbation" if name == names[0] else "background"
        out[f"{name}_uncertainty"] = (dims, sd.astype(np.float32), {
            "units": attrs.get("units", ""),
            "long_name": f"uncertainty of {name.replace('_', ' ')}",
            "uncertainty_kind": given_attrs.get("uncertainty_kind", "unknown"),
            "uncertainty_source": given,
            "comment": (f"1-sigma uncertainty of the {what}: {given} propagated "
                        "through the detrending steps, input errors assumed "
                        "independent between grid levels (output errors are correlated "
                        "along the fit dimension); NaN at filled values")})
        out[name].attrs["ancillary_variables"] += f" {name}_uncertainty"


# supporting functions: the chain and its starting values


def _chain(ds, preset, steps, params):
    """The chain as [(preset, options)], defaults filled and checked."""
    if steps is not None:
        if preset is not None or params:
            raise TypeError("Give either steps, or a preset with its options, "
                            "not both.")
        raw = [(s, {}) if isinstance(s, str) else (s[0], dict(s[1])) for s in steps]
        if not raw:
            raise ValueError("steps is empty.")
    else:
        raw = [(preset if preset is not None else _default_preset(ds), dict(params))]
    chain = []
    for name, options in raw:
        name = str(name).lower()
        if name not in PRESETS:
            raise ValueError(f"Unknown preset {name!r}; known: {', '.join(PRESETS)}")
        old = sorted(set(options) & set(_RENAMED))
        if old:
            raise TypeError("; ".join(f"{k!r} is replaced by {_RENAMED[k]}"
                                      for k in old))
        unknown = set(options) - set(PRESETS[name])
        if unknown:
            raise TypeError(f"{name!r} has no option(s) {sorted(unknown)}; it has: "
                            f"{', '.join(PRESETS[name])}")
        filled = {**PRESETS[name], **options}
        for key in ("save_fit", "fit"):  # (planetary-wave fit files: as text)
            if filled.get(key) is not None:
                filled[key] = os.fspath(filled[key])
        if (name == "savgol" and "window" not in options
                and ds.attrs.get("converted_from") == "trajectory"):
            filled["window"] = SONDE_LENGTH_KM
        if name not in ("zink01", "none", *_pw_fit.METHODS):
            _check_fit(name, filled)
        chain.append((name, filled))
    if len(chain) > 1 and any(name == "none" for name, _ in chain):
        raise ValueError("'none' (no detrending) must be the only step.")
    return chain


def _check_fit(name, o):
    """ValueError/TypeError for fit options that do not go together."""
    if o["filter"] not in ("highpass", "lowpass"):
        raise ValueError(f"{name}: filter is {o['filter']!r}; it must be "
                         "'highpass' or 'lowpass'.")
    order = o["order"]
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 0:
        raise ValueError(f"{name}: order is {order!r}; it must be a whole number >= 0.")
    if o["kernel"] not in ("box", "gaussian"):
        raise ValueError(f"{name}: kernel is {o['kernel']!r}; it must be 'box' or "
                         "'gaussian'.")
    if not float(o["sigma"]) > 0:
        raise ValueError(f"{name}: sigma is {o['sigma']!r}; it must be > 0.")
    kind = _window_kind(o["window"])
    if kind is None:
        raise TypeError(f"{name} needs window: 'all', a sliding length (km along "
                        "level, odd points along other dimensions), a list of "
                        "(low, high) km bands, or a dict by dimension.")
    if kind == "dict" and o["dim"] is not None:
        raise TypeError(f"{name}: give dim or a window dict by dimension, not both.")
    if order > 0 and kind == "dict":
        raise ValueError(f"{name}: a window over several dimensions needs order 0.")
    if o["kernel"] == "gaussian" and not (order == 0 and kind in ("sliding", "dict")):
        raise ValueError(f"{name}: the Gaussian kernel needs order 0 and a sliding "
                         "window.")
    if kind == "bands":
        _bands(o["window"])  # (checks them)
    if o["min_points"] is not None and order == 0 and kind in ("sliding", "dict"):
        raise TypeError(f"{name}: min_points applies to fits of order >= 1 and to "
                        "'all' and band windows, not to order-0 sliding windows "
                        "(skip_nan averages the values present).")


def _window_kind(window):
    """'all', 'sliding', 'bands', 'dict' or None (not a window)."""
    if isinstance(window, str):
        return "all" if window == "all" else None
    if isinstance(window, dict):
        return "dict"
    if isinstance(window, bool) or window is None:
        return None
    if np.ndim(window) == 0:
        return "sliding" if float(window) > 0 else None
    return "bands"


def _bands(window):
    """Bands as ((low, high), ...) floats, ascending and not overlapping."""
    try:
        bands = tuple((float(lo), float(hi)) for lo, hi in window)
    except (TypeError, ValueError):
        raise ValueError(f"window {window!r}: bands must be (low, high) pairs "
                         "in km.") from None
    if not bands or any(not lo < hi for lo, hi in bands):
        raise ValueError(f"window {window!r}: each band needs low < high (km).")
    ordered = sorted(bands)
    if any(ordered[k][1] > ordered[k + 1][0] for k in range(len(ordered) - 1)):
        raise ValueError(f"window {window!r}: bands overlap.")
    return tuple(ordered)


def _default_preset(ds):
    """The default preset for this kind of data (table in detrend)."""
    kind = ds.attrs.get("format")
    if kind == "swath":
        return "polynomial"
    if kind == "grid_4d":
        raise ValueError(
            "grid_4d data have no default detrend: name a preset or steps, e.g. "
            "steps=['savgol', ('smooth', {'filter': 'highpass', 'dim': 'time', "
            "'window': 9})] (vertical Savitzky-Golay, then a 9-step running "
            "mean removed along time), or preset='none' for data already "
            "detrended.")
    return "savgol"


def _default_variable(ds):
    """temperature, or brightness_temperature for 2-D swaths without temperature."""
    if (ds.attrs.get("format") == "swath"
            and str(ds.attrs.get("product", "")).lower() == "2d"):
        return swath_main_variable(ds)
    if str(ds.attrs.get("product", "")).lower() == "hlos_wind":
        raise ValueError("No default variable for the 'hlos_wind' product: name "
                         "one (e.g. var='hlos_wind').")
    return "temperature"


def _planetary_wave_step(ds, name, options, current, background, flag, dims,
                         extra, say):
    """A planetary-wave step ("ern18", "hindley23", "pwgrid"): fits what is left
    so far (analysis._pw_fit). Returns (current, background, record); sets
    states in flag and adds <var>_background_modes to extra."""
    waves, modes, incomplete, info = _pw_fit.run(ds, name, options, current, dims,
                                                 say)
    total = waves.sum(axis=-1)  # (NaN if any mode is: not_computed)
    current, background = current - total, background + total
    if options["outlier_removal"]:
        # MATLAB H23_OutRem (default true): no perturbation or background where
        # the background is below 100 K, or above 400 K below 100 km
        altitude = _heights(ds, dims)
        bad = (background < 100.0) | ((background > 400.0) & (altitude < 100.0))
        states.set_state(flag, bad & np.isfinite(current), "outside_physical_range")
        info["values_removed_as_outliers"] = int(np.count_nonzero(
            bad & np.isfinite(current)))
        current = np.where(bad, np.nan, current)
        background = np.where(bad, np.nan, background)
    states.set_state(flag, incomplete & np.isfinite(current),
                     "incomplete_fit_window")
    extra["temperature_background_modes"] = (
        tuple(dims) + ("mode",), waves.astype(np.float32),
        {"units": "K", "long_name": f"temperature background modes ({name})",
         "modes": "; ".join(modes), "origin": "derived",
         "comment": f"the parts of the {name} planetary-wave background (their "
                    "sum is the step's background)"})
    return current, background, info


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


MAX_ALTITUDE_KM = 1000.0  # above any data analysed here; altitude in m exceeds it


def check_altitude_km(ds):
    """ValueError if ``altitude`` looks like metres (finite maximum above
    ``MAX_ALTITUDE_KM``)."""
    if "altitude" not in ds.variables:
        return
    alt = np.asarray(ds["altitude"].values, dtype=np.float64)
    top = np.max(alt, initial=-np.inf, where=np.isfinite(alt))
    if top > MAX_ALTITUDE_KM:
        raise ValueError(f"altitude reaches {top:g}: it must be in km (this looks "
                         "like metres; divide by 1000). If it really is in km, pass "
                         "check_units=False.")


def _require_gridded(ds, kind):
    """ValueError unless ds has the gridding attribute, naming the gridder
    of its format (or of the format it was converted from)."""
    if "gridding" in ds.attrs:
        return
    source = ds.attrs.get("converted_from")
    if source == "trajectory":
        how = ("grid the radiosondes again with grid_trajectories, which "
               "records its height grid")
    elif source in _GRIDDERS:
        how = (f"grid the {source} Dataset with atmosgw.curate.grid."
               f"{_GRIDDERS[source]} before data.to_profiles")
    else:
        how = f"grid it with atmosgw.curate.grid.{_GRIDDERS[kind]} first"
    raise ValueError(
        f"detrend needs gridded data (a 'gridding' attribute, written by the "
        f"gridders), but this {kind} Dataset is native (or was gridded by a "
        f"version before the gridders): {how}.")


def _spread(steps):
    """Spread of the steps, std / mean (NaN ignored; NaN if fewer than two)."""
    return np.nanstd(steps, ddof=1) / np.nanmean(steps)


# supporting functions: the polynomial-fit family


def _fit_step(ds, current, dims, name, o, skip_nan, say=_noop):
    """The fit of one step on current, by window kind (the calculations are the
    MATLAB-matched savgol, polynomial and smoothing code, and the band fit).
    Returns (fit, info, inside-bands mask or None)."""
    kind = _window_kind(o["window"])
    order = int(o["order"])
    if kind == "dict":
        size = {d: _points(ds, dims, d, w) for d, w in o["window"].items()}
        smooth = {"size": size, "kernel": o["kernel"], "sigma": float(o["sigma"])}
        fit, info = _smooth_step(ds, current, dims, smooth, skip_nan, say)
        return fit, info, None
    dim = o["dim"] or _default_dim(ds)
    _need_dim(dims, dim, name)
    if kind == "all":
        return (*_polynomial_step(ds, current, dims,
                                  {"order": order, "dim": dim, "abscissa": "index",
                                   "min_points": o["min_points"]}, skip_nan, say),
                None)
    if kind == "sliding" and order == 0:
        size = {dim: _points(ds, dims, dim, o["window"])}
        smooth = {"size": size, "kernel": o["kernel"], "sigma": float(o["sigma"])}
        fit, info = _smooth_step(ds, current, dims, smooth, skip_nan, say)
        return fit, info, None
    if dim != "level":
        raise ValueError(f"{name}: sliding fits of order >= 1 and band windows work "
                         f"along 'level' only, not {dim!r}.")
    if kind == "sliding":
        return (*_savgol_step(_heights(ds, dims), current, dims,
                              {"order": order, "length_km": float(o["window"]),
                               "min_points": o["min_points"]}, skip_nan, say), None)
    return _bands_step(_heights(ds, dims), current, dims, order, _bands(o["window"]),
                       skip_nan, o["min_points"], say)


def _butterworth_step(altitude, current, dims, o, skip_nan, say=_noop):
    """The "zink01" band-pass along level, from bottom_km up. Returns
    (input - filtered, info, mask of the levels filtered)."""
    from scipy.signal import butter, sosfiltfilt
    if "level" not in dims:
        raise ValueError("zink01 filters along 'level'; the data have none.")
    rows, shape, axis = _level_last(current, dims)
    alt = _level_last(altitude, dims)[0]
    short, long_ = (float(w) for w in o["wavelengths_km"])
    if not 0 < short < long_:
        raise ValueError("zink01: wavelengths_km must be (short, long), 0 < short "
                         "< long.")
    out = np.full_like(rows, np.nan)
    inside = np.zeros(rows.shape, dtype=bool)
    done = 0
    for r in range(rows.shape[0]):
        ok = np.isfinite(rows[r]) & (alt[r] >= o["bottom_km"] - BAND_TOLERANCE_KM)
        idx = np.flatnonzero(ok)
        if idx.size < int(o["min_levels"]):
            continue
        span = slice(idx[0], idx[-1] + 1)
        z, x = alt[r, span], rows[r, span]
        gaps = ~np.isfinite(x)
        if gaps.any():
            if not skip_nan:
                continue
            x = np.interp(z, z[~gaps], x[~gaps])
        dz = np.diff(z)
        if abs(_spread(dz)) >= REGULAR_GRID_TOLERANCE:
            raise ValueError("zink01 needs a regular height grid.")
        dz = float(np.mean(dz))
        if short <= 2 * dz:
            raise ValueError(f"zink01: the short wavelength {short} km is not above "
                             f"twice the level spacing ({dz:.3f} km).")
        long_here = min(long_, z[-1] - z[0])  # (paper: or the extent, if less)
        sos = butter(int(o["order"]), [1 / long_here, 1 / short], btype="bandpass",
                     fs=1 / dz, output="sos")
        y = sosfiltfilt(sos, x - np.polyval(np.polyfit(z, x, 1), z))
        y[gaps] = np.nan
        out[r, span] = y
        inside[r, span] = True
        done += 1
    say(f"--> zink01: {done} of {rows.shape[0]} profiles filtered")
    pert = _level_back(out, shape, axis)
    info = {"dim": "level", "profiles_filtered": done,
            "zero_phase": True}
    return current - pert, info, _level_back(inside, shape, axis)


def _default_dim(ds):
    """The fit dimension when a preset leaves it None."""
    return "cross_track" if ds.attrs.get("format") == "swath" else "level"


def _points(ds, dims, dim, window):
    """A sliding window in points: odd points as given, or (along level) km made
    odd levels by the Savitzky-Golay frame rule on a regular grid."""
    if dim not in dims:
        raise ValueError(f"window: no dimension {dim!r} in {dims}")
    if dim != "level":
        if int(window) != window or window < 1 or int(window) % 2 == 0:
            raise ValueError(f"window along {dim!r} is {window!r}: it must be an odd "
                             "number of points (km along level only).")
        return int(window)
    steps = np.diff(_level_last(_heights(ds, dims), dims)[0], axis=1)
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        regular = bool(abs(_spread(steps)) < REGULAR_GRID_TOLERANCE)
        spacing = float(np.nanmean(steps))
    if not regular:
        raise ValueError("An order-0 sliding window along level in km needs a "
                         "regular height grid.")
    return int(_frame_levels(float(window), spacing))


def _bands_step(altitude, current, dims, order, bands, skip_nan, min_points,
                say=_noop):
    """One least-squares polynomial (in height) per band and profile; NaN outside
    the bands and in bands the profile does not cover (no value at the band's
    lowest or highest level). Returns (fit, info, inside-bands mask)."""
    alt, shape, axis = _level_last(altitude, dims)
    values = _level_last(current, dims)[0]
    fit = np.full(values.shape, np.nan)
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)  # (all-NaN rows)
        if np.any(np.nanmedian(np.diff(alt, axis=1), axis=1) < 0):
            raise ValueError("Band windows need ascending heights.")
    fitted_levels = np.zeros(values.shape, dtype=bool)  # (the bands fitted)
    fitted, uncovered, gappy = [], [], []
    start = time.perf_counter()
    for lo, hi in bands:
        inside = ((alt >= lo - BAND_TOLERANCE_KM) & (alt <= hi + BAND_TOLERANCE_KM))
        n_fit = n_out = n_gap = 0
        for row in range(values.shape[0]):
            idx = np.flatnonzero(inside[row])
            if idx.size <= order:
                n_out += 1
                continue
            z, v = alt[row, idx], values[row, idx]
            step = np.nanmedian(np.diff(z)) if idx.size > 1 else 0.0
            here = np.isfinite(v) & np.isfinite(z)
            if not (here[0] and here[-1] and z[0] <= lo + step + BAND_TOLERANCE_KM
                    and z[-1] >= hi - step - BAND_TOLERANCE_KM):
                n_out += 1
                continue
            if not here.all():
                needed = (max(order + 2, (idx.size + 1) // 2) if min_points is None
                          else max(int(min_points), order + 1))
                if not skip_nan or here.sum() < needed:
                    n_gap += 1
                    continue
            centre, half = (lo + hi) / 2.0, (hi - lo) / 2.0  # (conditioning)
            design = ((z[here] - centre) / half)[:, None] ** np.arange(order + 1)
            fit[row, idx[here]] = design @ _least_squares(design, v[here])
            fitted_levels[row, idx] = True
            n_fit += 1
        fitted.append(n_fit)
        uncovered.append(n_out)
        gappy.append(n_gap)
        _progress(say, "bands", len(fitted), len(bands), start)
    info = {"bands_km": [list(b) for b in bands], "profiles_fitted": fitted,
            "profiles_not_covered": uncovered, "profiles_with_gaps_not_fitted": gappy}
    return (_level_back(fit, shape, axis), info,
            _level_back(fitted_levels, shape, axis))


# supporting functions: Savitzky-Golay


def _savgol_step(altitude, current, dims, options, skip_nan, say=_noop):
    """The Savitzky-Golay background along level and the options used (frames as
    func_filter_sgolay.m)."""
    order, length = int(options["order"]), float(options["length_km"])
    alt, shape, axis = _level_last(altitude, dims)
    values = _level_last(current, dims)[0]
    n_levels = values.shape[1]
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)  # (all-NaN rows)
        steps = np.diff(alt, axis=1)
        spread = _spread(steps)
        regular = bool(abs(spread) < REGULAR_GRID_TOLERANCE)
        # each profile's own mean step, also on a regular grid, so that a
        # profile's frame does not depend on the others in the call (nor on
        # the subset the uncertainty propagation passes); the same on one grid
        spacing = np.nanmean(steps, axis=1)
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


def _polynomial_step(ds, current, dims, options, skip_nan, say=_noop):
    """The polynomial background along options['dim'] (airs_4dp_detrend)."""
    dim, order = options["dim"], int(options["order"])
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
    # powers of the raw abscissa (pixel number, as MATLAB) lose rank on long rows
    # or high orders (order 6 from about 400 points, order 4 from about 7000) and
    # the fit is then meaningless: beyond MATLAB's use (order 4, about 100
    # pixels) centre and scale to -1..1, which spans the same polynomials
    if np.abs(x).max() ** order > POLYNOMIAL_RAW_LIMIT:
        half_range = (x.max() - x.min()) / 2 or 1.0
        x = (x - (x.max() + x.min()) / 2) / half_range
    design = x[:, None] ** np.arange(order + 1)[None, :]
    background = np.full(rows.shape, np.nan)
    complete = np.all(np.isfinite(rows), axis=1)
    if np.any(complete):
        coefficients = _least_squares(design, rows[complete].T)
        background[complete] = (design @ coefficients).T
    refitted = 0
    needed = (max(order + 2, (n + 1) // 2) if options["min_points"] is None
              else max(int(options["min_points"]), order + 1))
    # rows whose only missing values are at their ends (e.g. swath edge columns
    # outside a narrower granule's data) are fitted over the values present
    # even without skip_nan: those points are outside the data, not gaps
    finite = np.isfinite(rows)
    present = finite.sum(axis=1)
    first = np.argmax(finite, axis=1)
    last = n - 1 - np.argmax(finite[:, ::-1], axis=1)
    ends_only = (~complete & (present >= needed)
                 & (last - first + 1 == present))
    for row in np.flatnonzero(ends_only):
        here = finite[row]
        coefficients = _least_squares(design[here], rows[row, here])
        background[row, here] = design[here] @ coefficients
        refitted += 1
    if skip_nan:
        gappy = np.flatnonzero(~complete & ~ends_only)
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
    """Least-squares coefficients by QR with column pivoting, as MATLAB's backslash."""
    # condition number ~1e8-1e9: SVD (gelsd) differs from MATLAB by 2e-7 K,
    # gelsy by < 2e-12 K
    return scipy.linalg.lstsq(design, values, lapack_driver="gelsy")[0]


# supporting functions: smoothing


def _smooth_step(ds, current, dims, options, skip_nan, say=_noop):
    """Smooth current (within each along-track segment of a swath)."""
    if options["size"] is None:
        raise TypeError("'smooth' needs size: odd points per dimension, e.g. "
                        "{'cross_track': 3, 'along_track': 3}.")
    size = _by_dimension(options["size"], dims, 1, "size")
    sigma = _by_dimension(options["sigma"], dims, 0.65, "sigma")
    if "profile" in dims and size[dims.index("profile")] != 1:
        raise ValueError("Profiles are not neighbours on a grid: smooth along "
                         "'level' only.")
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
    if filtered.size == 0:  # (no profiles)
        return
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
    """Fill interior NaN of values along axis (copy); rules as detrend's fill_nan.

    segment: one label per index along axis (never fill across a change).
    Returns (values, filled mask incl. ends, interior NaN left, end-filled
    mask, end NaN left in rows with a value).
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
