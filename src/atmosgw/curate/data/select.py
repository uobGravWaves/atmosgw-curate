"""Keep some of a profile Dataset's profiles: ``select_profiles`` (exported by
``atmosgw``), e.g. to cut the padding days loaded for a planetary-wave fit once
``detrend`` has used them. Give two gridded Datasets the same gaps:
``match_gaps`` (exported too), for observations and a model sampled as them.

>>> import atmosgw as gw  # doctest: +SKIP
>>> d = gw.detrend(g, "ern18", fit_days=("2007-01-01", "2007-01-31"))  # doctest: +SKIP
>>> d = gw.select_profiles(d, time_range=("2007-01-01", "2007-01-31"))  # doctest: +SKIP
"""

import numpy as np

from atmosgw.curate.data import states
from atmosgw.curate.data.formats import swath_main_variable
from atmosgw.curate.grid._common import read_gridding
from atmosgw.curate.matlab_time import datenum_to_datetime, datetime_to_datenum
from atmosgw.curate.obs._common import expand_time_range, to_datenums


def profile_mean_times(time):
    """[profile] datetime64[us]: the mean of each profile's valid times (NaT if
    none), from times [profile] or [profile x level]. This is the time that puts
    a profile on a day, here and in the planetary-wave fits."""
    time = np.asarray(time).astype("datetime64[us]")
    if time.ndim == 1:
        return time
    if time.shape[1] == 0:  # (no levels, as the loaders return for no data)
        return np.full(time.shape[0], np.datetime64("NaT", "us"))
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


def match_gaps(obs_g, model_g):
    """Two gridded Datasets with the same gaps: a point with no value (NaN) in
    either has none in both. For observations and a model gridded with
    ``like=`` (or two sets of observations on one grid), after gridding and
    before ``detrend``, which fills or zeroes NaN along whole rows. The
    comparison is then like for like; what the gaps do to the analysis is not
    undone.

    obs_g, model_g : Datasets on the same grid (equal ``gridding`` records).
        The variable matched is ``temperature``, or for a swath without it
        ``brightness_temperature``; each Dataset's own is used.

    Returns (obs_g, model_g) as new Datasets; the inputs are not changed. At
    the points removed the flag keeps its "no value" states, loses the others,
    and gets ``missing`` if it had none. ``<var>_uncertainty`` and
    ``temperature_simple`` are set NaN there too. ``state_counts`` is recounted
    and ``gap_matching`` records how many values each Dataset lost.
    """
    pair = (obs_g, model_g)
    records = [read_gridding(ds) for ds in pair]
    if None in records:
        raise ValueError("match_gaps takes gridded Datasets (with a 'gridding' "
                         "attribute): grid both first, the second with like= "
                         "the first.")
    if records[0] != records[1]:
        raise ValueError("match_gaps needs two Datasets on the same grid; their "
                         "'gridding' records differ: grid the second with like= "
                         "the first.")
    names = [swath_main_variable(ds) if ds.attrs.get("format") == "swath"
             else "temperature" for ds in pair]
    for ds, name in zip(pair, names):
        if name not in ds.variables:
            raise ValueError(f"match_gaps matches {name!r}, which one of the "
                             "Datasets does not have.")
    values = [ds[name].values for ds, name in zip(pair, names)]
    if values[0].shape != values[1].shape:
        raise ValueError(f"match_gaps needs two Datasets on the same grid; "
                         f"{names[0]!r} has shape {values[0].shape} in the first "
                         f"and {names[1]!r} {values[1].shape} in the second.")

    gone = np.isnan(values[0]) | np.isnan(values[1])  # no value in either
    lost = [int(np.count_nonzero(gone & ~np.isnan(v))) for v in values]
    no_value_bits = states.FLAG_DTYPE(sum(s.bit for s in states.STATES if s.no_value))
    out = []
    for k, (ds, var) in enumerate(zip(pair, names)):
        new = ds.copy()  # (shallow: variables are replaced below, not changed)
        new.attrs = dict(ds.attrs)
        for name in (var, f"{var}_uncertainty", "temperature_simple"):
            if name not in new.variables or new[name].shape != gone.shape:
                continue
            new[name] = new[name].where(~gone)
            if f"{name}_flag" in new.variables:
                flag = new[f"{name}_flag"].values.copy()
                flag[gone] &= no_value_bits
                states.set_state(flag, gone & ~states.no_value_mask(flag), "missing")
                new[f"{name}_flag"] = new[f"{name}_flag"].copy(data=flag)
        flags = {name[:-5]: new[name].values for name in new.data_vars
                 if name.endswith("_flag") and name[:-5] in new.variables}
        if "state_counts" in ds.attrs:
            new.attrs["state_counts"] = states.counts_text(flags)
        previous = ds.attrs.get("gap_matching")
        new.attrs["gap_matching"] = (
            (f"{previous} | " if previous else "")
            + f"{lost[k]} of {int(np.count_nonzero(~np.isnan(values[k])))} {var} "
            f"values removed to match the other Dataset's gaps (it lost "
            f"{lost[1 - k]}); {int(gone.sum())} of {gone.size} points now empty "
            "in both")
        out.append(new)
    return out[0], out[1]


def _iso(datenum):
    return str(datenum_to_datetime(datenum, resolution="us"))
