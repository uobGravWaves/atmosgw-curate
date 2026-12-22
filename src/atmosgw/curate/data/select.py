"""Keep some of a profile Dataset's profiles: ``select_profiles`` (exported by
``atmosgw``), e.g. to cut the padding days loaded for a planetary-wave fit once
``detrend`` has used them.

>>> import atmosgw as gw  # doctest: +SKIP
>>> d = gw.detrend(g, "ern18", fit_days=("2007-01-01", "2007-01-31"))  # doctest: +SKIP
>>> d = gw.select_profiles(d, time_range=("2007-01-01", "2007-01-31"))  # doctest: +SKIP
"""

import numpy as np

from atmosgw.curate.data import states
from atmosgw.curate.matlab_time import datenum_to_datetime, datetime_to_datenum
from atmosgw.curate.obs._common import expand_time_range, to_datenums


def profile_mean_times(time):
    """[profile] datetime64[us]: the mean of each profile's valid times (NaT if
    none), from times [profile] or [profile x level]. This is the time that puts
    a profile on a day, here and in the planetary-wave fits."""
    time = np.asarray(time).astype("datetime64[us]")
    if time.ndim == 1:
        return time
    valid = ~np.isnat(time)
    first = time[np.arange(time.shape[0]), np.argmax(valid, axis=1)]
    offset = np.where(valid, (time - first[:, None]).astype(np.int64), 0)
    mean = offset.sum(axis=1) // np.maximum(valid.sum(axis=1), 1)
    return first + mean.astype("timedelta64[us]")


def select_profiles(ds, time_range=None, profiles=None):
    """The profiles of a "profile" Dataset that pass every selection given, in
    their original order.

    ds : Dataset in the "profile" format (loaded, gridded or detrended).
    time_range : None, or one or two times (ISO strings, datetime64 or
        datetime), read as ``load_limb_sounders`` reads its time_range (one
        date: that whole day; an end at midnight: that whole day too, so
        ("2007-01-01", "2007-01-31") is all of January). A profile is kept if
        its mean time (over its levels with a time) is in the range;
        profiles with no time are dropped.
    profiles : None, 1-based profile positions (as MATLAB indices; order and
        repeats do not matter), or a True/False mask with one value per profile.

    Attributes are kept; ``state_counts`` is recounted for the profiles kept, and
    ``profile_selection`` records the selection.
    """
    if ds.attrs.get("format") != "profile":
        raise ValueError(
            f"select_profiles takes a 'profile' Dataset; this one's format is "
            f"{ds.attrs.get('format')!r}.")
    n = ds.sizes["profile"]
    keep = np.ones(n, dtype=bool)
    record = []

    if profiles is not None:
        chosen = np.atleast_1d(np.asarray(profiles))
        if chosen.dtype == bool:
            if chosen.size != n:
                raise ValueError(f"profiles: a mask needs one value per profile "
                                 f"({n}), not {chosen.size}.")
            keep &= chosen.ravel()
        else:
            if chosen.size and (chosen.dtype.kind not in "iuf"
                                or np.any(chosen != np.round(chosen))):
                raise TypeError("profiles must be 1-based whole numbers or a "
                                "True/False mask.")
            chosen = chosen.astype(np.int64).ravel()
            if np.any((chosen < 1) | (chosen > n)):
                raise IndexError(f"profiles: positions must be 1 to {n} (1-based).")
            mask = np.zeros(n, dtype=bool)
            mask[chosen - 1] = True
            keep &= mask
        record.append("profiles given")

    if time_range is not None:
        (start, end), _ = expand_time_range(to_datenums(time_range), "fuzzy")
        mean_time = datetime_to_datenum(profile_mean_times(ds["time"].values))
        keep &= (mean_time >= start) & (mean_time <= end)  # (no time: NaN, dropped)
        record.append(f"time_range {_iso(start)} to {_iso(end)} (profile mean time)")

    out = ds.isel(profile=np.flatnonzero(keep))
    out.attrs = dict(ds.attrs)
    flags = {name[:-5]: out[name].values for name in out.data_vars
             if name.endswith("_flag") and name[:-5] in out.variables}
    if "state_counts" in ds.attrs:
        out.attrs["state_counts"] = states.counts_text(flags)
    text = "; ".join(record) or "no selection"
    previous = ds.attrs.get("profile_selection")
    out.attrs["profile_selection"] = (
        (f"{previous} | " if previous else "")
        + f"{text}: {int(keep.sum())} of {n} profiles kept")
    return out


def _iso(datenum):
    return str(datenum_to_datetime(datenum, resolution="us"))
