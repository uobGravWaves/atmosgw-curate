"""Shared by the routes of ``analyse_waves`` (analysis/waves.py): preset names,
option sets and their checks, ``wave_flag`` bits, and helpers used by both the
limb (``_waves_limb``) and the swath (``_waves_swath``) code.
"""

import json
import warnings
from importlib.metadata import PackageNotFoundError, distribution

import numpy as np
import xarray as xr

from atmosgw.curate.analysis.detrend import _heights, _level_last, _spread

LIMB_PRESETS = ("limb_1d", "limb_pairs")
SWATH_PRESETS = ("swath_3d", "swath_2dp1", "swath_2d")
PRESETS = LIMB_PRESETS + SWATH_PRESETS + ("grid_3dp1", "grid_4dst", "sonde_bands",
                                         "zink01", "limb_triplets",
                                         "trajectory_wavelet")

# wave_flag bits (the MATLAB FailReason code in brackets); append only
FLAG_BITS = (
    ("link_too_far_or_late", 1),         # [1]
    ("too_few_linked_levels", 2),        # [2]
    ("phase_difference_too_small", 4),   # [3]
    ("input_missing_or_filled", 8),      # [4]
    ("no_peak", 16),                     # [5]
    ("not_analysed", 32),                # [6]
)  # bits 64 below_noise_floor and 128 no_noise_floor: apply_noise_floor adds them;
# 256, 512, 2048: wave_parameters; 1024: sonde_bands
_BIT = dict(FLAG_BITS)
FLAG_DTYPE = np.uint16

CLEAN = {
    "c": 1.0, "pad": 20, "scales": "all", "min_wavelength_km": None,
    "max_wavelength_km": None, "boost": True, "drop_first_scale": False,
    "min_valid_levels": 5, "max_distance_km": 300.0, "max_time_s": 900.0,
    "min_fraction": 0.5, "min_phase_cycles": 0.025, "check_link": True,
    "n_waves": 1, "peak_rule": "consistent", "taper": False,
    "taper_length_km": 5.0, "full_spectrum": False,
}
PEAK_RULES = ("consistent", "findpeaks")

# swath presets (clean set); per-dimension values are in the Dataset's order
# (along_track, cross_track, level) and a scalar applies to all three
CLEAN_SWATH = {
    "c": 0.25, "n_scales": 1000, "min_wavelength_km": None,
    "max_wavelength_km": None, "boost": True, "height_scaling": None,
    "height_reference_km": 42.0, "vertical_sign": "phase",
    "copy_top_level": False, "zero_phase_nan": False, "min_segment_rows": 4,
    "link_weight_min": 0.2, "n_batches": None, "amplitude_at_peak": True,
    "zero_horizontal_wavenumbers": True, "link": "level",
}
# swath_2dp1: the dimension linked by cospectra (the other two are transformed)
LINKS = ("level", "along_track", "cross_track")


# the analysis record


def record_json(record):
    """An analysis record as JSON text: DataArrays and NumPy arrays as lists,
    NumPy scalars as plain numbers."""
    def plain(value):  # (called for what json cannot write itself)
        if isinstance(value, xr.DataArray):
            value = value.values
        if isinstance(value, (np.ndarray, np.generic)):
            return value.tolist()
        raise TypeError(f"an analysis option of type {type(value).__name__} cannot "
                        "be recorded as JSON")

    return json.dumps(record, default=plain)


# options


def _resolve_options(preset, set_name, given):
    """The options of a set, with the caller's overrides; unknown names raise."""
    if set_name not in ("default", "legacy"):
        raise ValueError(f"options is {set_name!r}; it must be 'default' or "
                         "'legacy'.")
    if preset in SWATH_PRESETS:
        opt = dict(CLEAN_SWATH)
        if set_name == "legacy":  # gwanalyse_airs_3d.m: scaling on the 3-D route only
            opt.update(boost=True, vertical_sign="fft", copy_top_level=True,
                       zero_phase_nan=True, amplitude_at_peak=False,
                       zero_horizontal_wavenumbers=False,
                       height_scaling="piecewise" if preset == "swath_3d" else None)
        unknown = sorted(set(given) - set(CLEAN_SWATH))
        if unknown:
            raise ValueError(f"unknown option(s) {', '.join(unknown)}; known: "
                             f"{', '.join(CLEAN_SWATH)}.")
        opt.update(given)
        if int(opt["min_segment_rows"]) < 2:
            raise ValueError("min_segment_rows must be at least 2.")
        if not 0 <= float(opt["link_weight_min"]) < 1:
            raise ValueError("link_weight_min must be in [0, 1).")
        if opt["n_batches"] is not None and int(opt["n_batches"]) < 1:
            raise ValueError("n_batches must be None (automatic) or at least 1.")
        if opt["vertical_sign"] not in ("phase", "fft"):
            raise ValueError(f"vertical_sign is {opt['vertical_sign']!r}; use "
                             "'phase' or 'fft'.")
        _check_link(preset, set_name, opt)
        if preset == "swath_2d" and opt["height_scaling"] not in (None, False):
            raise ValueError("height_scaling is for swath_3d and swath_2dp1: "
                             "the 2-D transform of a level does not depend on "
                             "the other levels.")
        return opt
    opt = dict(CLEAN)
    if set_name == "legacy":
        opt.update(scales="unpadded", boost=True, peak_rule="findpeaks",
                   drop_first_scale=(preset == "limb_pairs"))
    unknown = sorted(set(given) - set(CLEAN))
    if unknown:
        raise ValueError(f"unknown option(s) {', '.join(unknown)}; known: "
                         f"{', '.join(CLEAN)}.")
    opt.update(given)
    n_waves = opt["n_waves"]
    if isinstance(n_waves, bool) or int(n_waves) != n_waves or n_waves < 1:
        raise ValueError(f"n_waves is {n_waves!r}; it must be a whole number, 1 or "
                         "more.")
    opt["n_waves"] = int(n_waves)
    # MATLAB Analysis 1 drops the first scale only with NPeaks above 1
    if set_name == "legacy" and preset == "limb_1d" and "drop_first_scale" not in given:
        opt["drop_first_scale"] = opt["n_waves"] > 1
    if opt["peak_rule"] not in PEAK_RULES:
        raise ValueError(f"peak_rule is {opt['peak_rule']!r}; use "
                         f"{' or '.join(map(repr, PEAK_RULES))}.")
    taper = opt["taper"]
    if not (taper is False or taper is True or (
            np.size(taper) == 2 and np.all(np.isfinite(np.asarray(taper, float)))
            and float(taper[0]) < float(taper[1]))):
        raise ValueError(f"taper is {taper!r}; use False, True or (bottom_km, "
                         "top_km) with bottom below top.")
    if not float(opt["taper_length_km"]) > 0:
        raise ValueError("taper_length_km must be above 0.")
    return opt


def _check_link(preset, set_name, opt):
    """Refuse link values, and options that keep no meaning with them; the key
    is recorded for swath_2dp1 only."""
    link = opt["link"] if preset == "swath_2dp1" else opt.pop("link")
    if link not in LINKS:
        raise ValueError(f"link is {link!r}; use one of {', '.join(LINKS)}.")
    if link == "level":
        return
    if preset != "swath_2dp1":
        raise ValueError("link is a swath_2dp1 option.")
    if set_name == "legacy":
        raise ValueError("matlab_compat=True links levels only (as MATLAB): "
                         "link must be 'level'.")
    if opt["vertical_sign"] != "phase":
        raise ValueError("vertical_sign='fft' is for link='level' only: with "
                         f"link={link!r} every sign is measured.")
    if opt["copy_top_level"]:
        raise ValueError("copy_top_level is for link='level' only: adjacent "
                         "steps give the last step its own value.")


# input

# the coordinates giving the spacing along the swath dimensions
_SPACING_COORDS = {"cross_track": "distance_cross", "along_track": "distance_along"}


def _spacing_spread(ds, dims, dim):
    """(std/mean spread of the steps along dim, coordinate used), or (None, None).
    along_track: the largest spread within one segment.
    """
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


# amplitudes


def _positive(a):
    """True where an amplitude is finite and above 0 (a peak was found)."""
    return np.isfinite(a) & (a > 0)


def _ratio(boosted, voice):
    """amplitude_boosted / amplitude_voice; NaN where the voice amplitude is 0/NaN."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(voice > 0, np.asarray(boosted, dtype=np.float64) / voice,
                        np.nan)


# output

_VOICE_COMMENT = ("not boosted: abs of the voice chosen at this point; a lower bound "
                  "for a compact wave packet; use it to decide whether a wave is "
                  "present")
_BOOSTED_COMMENT = ("Hilbert-boosted (ndst): the voice scaled by one number so that "
                    "its mean equals the mean envelope of the input, then "
                    "sqrt(abs(scaled voice) x envelope of the input at the point); "
                    "partly the envelope of the whole input (noise and other waves "
                    "included), so it depends on the rest of the array; for the "
                    "amplitude of an isolated wave")
_BOOST_COMMENT = ("boosted over unboosted amplitude; NaN where the unboosted one is "
                  "0 or NaN")
_HILBERT_NAME = "S-transform-filtered Hilbert amplitude of the input (ndst HA)"
_HILBERT_COMMENT = ("abs of the Hilbert transform of the input (each transform's "
                    "input, mean removed) after its spectrum is weighted by the "
                    "largest S-transform window over all scales; the envelope of "
                    "all waves (and noise) at the point, not of the chosen voice "
                    "alone")


def _amplitude_attrs(key):
    """amplitude_kind and comment of an amplitude variable."""
    if key.startswith("amplitude_boosted"):
        return {"amplitude_kind": "boosted", "comment": _BOOSTED_COMMENT}
    if key == "amplitude_hilbert":
        return {"amplitude_kind": "hilbert", "comment": _HILBERT_COMMENT}
    if key == "amplitude_covarying":
        return {"amplitude_kind": "voice", "comment": (
            "geometric mean of the unboosted voice amplitudes of the two linked "
            "profiles or levels at the cospectrum peak (never boosted)")}
    return {"amplitude_kind": "voice", "comment": _VOICE_COMMENT}


def _ndst_commit():
    """The commit ndst was installed from (None if not from Git)."""
    try:
        text = distribution("ndst").read_text("direct_url.json")
        return json.loads(text)["vcs_info"]["commit_id"] if text else None
    except (PackageNotFoundError, KeyError, ValueError):
        return None
