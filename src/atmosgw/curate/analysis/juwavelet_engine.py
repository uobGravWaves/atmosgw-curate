"""Optional JuWavelet engine of ``analyse_waves`` (``engine="juwavelet"``), limb only.

Calls J. Ungermann's JuWavelet, a separate package under its own licence that is
imported only when asked for; none of its code is here. Always ``mode="scaled"``
with Morlet parameter 2 pi: abs(coefficient) is the amplitude, scale is the
wavelength, and the phase increases with height, as ndst with c = 1.
"""

import json
from importlib.metadata import distribution

import numpy as np
from scipy.signal import hilbert

PRESETS = ("limb_1d", "limb_pairs")
INSTALL = ("uv pip install numba tqdm \"juwavelet @ git+https://jugit.fz-juelich.de/"
           "j.ungermann/juwavelet@28fa506dd0649845144765253dd4f8df8fa18288\"")
MORLET = 2 * np.pi
# UNVERIFIED science choices: this step between wavelengths (octaves), and the
# default wavelength range in wavelengths()
DJ = 1 / 8
NDST_ONLY = ("c", "scales")  # options with no meaning here


def check(preset, matlab_compat, options):
    """Refuse what the engine does not do; ImportError if JuWavelet is missing."""
    if preset not in PRESETS:
        raise ValueError(f"engine='juwavelet' is for {' and '.join(PRESETS)} only, "
                         f"not {preset}.")
    if matlab_compat:
        raise ValueError("engine='juwavelet' has no matlab_compat=True.")
    wrong = [n for n in NDST_ONLY if n in options]
    if wrong:
        raise ValueError(f"{', '.join(wrong)}: only for engine='ndst'.")
    if not options.get("dj", DJ) > 0:
        raise ValueError("dj must be above 0.")
    _load()


def _load():
    try:
        from juwavelet import transform
    except ImportError as err:
        raise ImportError("engine='juwavelet' needs the optional JuWavelet package: "
                          f"{INSTALL}") from err
    return transform


def wavelengths(dz, n_lev, opt):
    """Wavelengths (km, ascending, step dj octaves) from min_wavelength_km (None:
    2 dz) to at most max_wavelength_km (None: the profile's length)."""
    low, high = opt["min_wavelength_km"], opt["max_wavelength_km"]
    low = 2 * dz if low is None else float(low)
    high = n_lev * dz if high is None else float(high)
    if not 0 < low <= high:
        raise ValueError(f"no wavelengths between {low:g} and {high:g} km.")
    n = int(np.floor(np.log2(high / low) / opt["dj"] + 1e-9)) + 1
    return low * 2.0 ** (np.arange(n) * opt["dj"])


def transform(x, dz, lam, dj, boost):
    """One zero-padded profile x [level] at wavelengths lam, with ndst's names:
    ST [scale x level] and freqs (km^-1) in ascending wavenumber; C, A, F1 [level] of
    the largest voice."""
    x = x - np.mean(x)  # as ndst
    res = _load().decompose1d(x, dz, lam[0], dj, lam.size, mode="scaled",
                              opts={"param": MORLET}, dtype=np.complex64)
    st, freqs = res["decomposition"][::-1], 1 / lam[::-1]
    best = np.argmax(np.abs(st), axis=0)
    c = st[best, np.arange(x.size)]
    a = np.abs(c)
    if boost:  # ndst's Hilbert boosting: scaled to the mean envelope of x, then the
        envelope = np.abs(hilbert(x))  # geometric mean with the envelope
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.sqrt(a * (np.mean(envelope) / np.mean(a)) * envelope)
    return {"ST": st, "freqs": freqs, "C": c, "A": a, "F1": freqs[best]}


def label(result, lam):
    """Record the engine in the output's attributes."""
    record = json.loads(result.attrs["analysis"])
    dist = distribution("juwavelet")
    url = json.loads(dist.read_text("direct_url.json") or "{}")
    record.update(engine="juwavelet", juwavelet_version=dist.version,
                  juwavelet_commit=url.get("vcs_info", {}).get("commit_id"),
                  scales_used=[float(lam[0]), float(lam[-1]), int(lam.size)],
                  scales_used_units="km (wavelength)")
    del record["ndst_version"], record["ndst_commit"]
    result.attrs["analysis"] = json.dumps(record)
    for part in ("real", "imag"):
        if f"spectrum_{part}" in result:
            result[f"spectrum_{part}"].attrs["long_name"] = (
                f"{part}{'inary' if part == 'imag' else ''} part of each profile's "
                "Morlet wavelet transform (JuWavelet, mode scaled)")
    return result
