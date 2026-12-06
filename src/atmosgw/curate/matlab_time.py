"""MATLAB datenums <-> ``datetime64[us]``, and MATLAB's ``datenum(Y, M, D, H,
MI, S)`` with its carry-over: out-of-range values carry into the next unit
(month 22 of 2009 is October 2010); days, hours, minutes and seconds may be
zero, negative or fractional (day 0 is the last day of the previous month);
months below 1 become 1. Non-integer months and years are rejected
(undocumented in MATLAB). Datenum 1 is 1 January year 0 (proleptic
Gregorian), so 719529 is 1970-01-01. NaN <-> NaT.

Outputs are ``[us]``, not ``[ns]`` (which covers only 1678-2261; MATLAB code
uses sentinels such as ``datenum(9999, 999, 999)``).
"""

import numpy as np

DATENUM_UNIX_EPOCH = 719529  # datenum(1970, 1, 1)

# days before the start of each month, for normal and leap years
_DAYS_BEFORE_MONTH = np.array(
    [
        [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334],
        [0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335],
    ]
)


def datenum(year, month=1, day=1, hour=0, minute=0, second=0):
    """MATLAB serial date number from date parts, with MATLAB's carry-over.

    Scalars or arrays (broadcast together). Returns a float for scalar input,
    else a float64 array.

    >>> datenum(2020, 1, 35) == datenum(2020, 2, 4)
    True
    >>> datenum(2001, 12, 19)
    731204.0
    """
    first_of_month, day, hour, minute, second = _first_of_month(
        year, month, day, hour, minute, second
    )
    result = first_of_month + (day - 1) + hour / 24 + minute / 1440 + second / 86400
    return float(result) if result.ndim == 0 else result


def make_datetime(year, month=1, day=1, hour=0, minute=0, second=0):
    """As datenum() but returns datetime64[us], at full microsecond precision
    (no float datenum in between). NaN inputs give NaT.

    >>> make_datetime(2020, 1, 35)
    np.datetime64('2020-02-04T00:00:00.000000')
    """
    first_of_month, day, hour, minute, second = _first_of_month(
        year, month, day, hour, minute, second
    )
    # seconds since 1970-01-01, kept in seconds (not days) to preserve precision
    seconds = (
        (first_of_month - DATENUM_UNIX_EPOCH + day - 1) * 86400
        + hour * 3600 + minute * 60 + second
    )
    return _seconds_to_datetime(seconds, resolution_us=1)


def datenum_to_datetime(dn, resolution="ms"):
    """MATLAB datenum(s) -> datetime64[us]; NaN -> NaT. resolution: "ms" (default)
    or "us"; a float64 datenum today resolves only about 10 us.
    """
    resolution_us = {"ms": 1000, "us": 1}[resolution]
    dn = np.asarray(dn, dtype=float)
    return _seconds_to_datetime((dn - DATENUM_UNIX_EPOCH) * 86400, resolution_us)


def datetime_to_datenum(t):
    """datetime64 values (or ISO strings, datetimes) -> MATLAB datenums; NaT -> NaN."""
    t = np.asarray(t, dtype="datetime64[us]")
    nat = np.isnat(t)
    days = t.astype("int64") / 86400e6 + DATENUM_UNIX_EPOCH
    out = np.where(nat, np.nan, days)
    return float(out) if out.ndim == 0 else out


# supporting functions


def _first_of_month(year, month, day, hour, minute, second):
    """Apply MATLAB's month rules; return datenum of the 1st plus remaining parts."""
    inputs = (year, month, day, hour, minute, second)
    parts = [np.asarray(x, dtype=float) for x in inputs]
    year, month, day, hour, minute, second = np.broadcast_arrays(*parts)

    if np.any(np.isfinite(month) & (month != np.floor(month))):
        raise ValueError(
            "Non-integer months are not supported (MATLAB's behaviour is undocumented)."
        )
    if np.any(np.isfinite(year) & (year != np.floor(year))):
        raise ValueError("Non-integer years are not supported.")

    # MATLAB rule: months below 1 are set to 1; months above 12 carry into years
    month = np.where(month < 1, 1, month)
    year = year + np.floor((month - 1) / 12)
    month = (month - 1) % 12 + 1

    # datenum of 1 January (formula also valid for year 0 and negative years)
    year_start = (
        365 * year + np.ceil(year / 4) - np.ceil(year / 100) + np.ceil(year / 400) + 1
    )
    leap = ((year % 4 == 0) & (year % 100 != 0)) | (year % 400 == 0)
    month_index = np.nan_to_num(month, nan=1).astype(int) - 1
    first_of_month = year_start + _DAYS_BEFORE_MONTH[leap.astype(int), month_index]
    first_of_month = np.where(np.isfinite(month), first_of_month, np.nan)
    return first_of_month, day, hour, minute, second


def _seconds_to_datetime(seconds, resolution_us):
    """Seconds since 1970 -> datetime64[us], rounded to resolution_us microseconds."""
    microseconds = np.round(np.asarray(seconds) * 1e6 / resolution_us) * resolution_us
    nat = ~np.isfinite(microseconds)
    out = np.where(nat, 0, microseconds).astype(np.int64)
    out = out.astype("datetime64[us]")
    out = np.where(nat, np.datetime64("NaT", "us"), out)
    return out[()] if out.ndim == 0 else out
