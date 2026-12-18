"""BLAS threads for the planetary-wave fits (detrend "hindley23", "ern18",
"pwgrid").

The fits make very many small matrix products and solves (Ern18: about 3e5 per
day). By default OpenBLAS starts a thread per logical core for each of them, and
waking and syncing those threads costs far more than the arithmetic. Measured on
one synthetic LIMS day of Ern18 fits (2026-12-17): Linux, 18 cores / 36 threads,
357 s with the default, 85 s with 4 threads, 92 s with 1; Windows, 32 threads,
more than 300 s with the default or 4, 152 s with 1. So the fits run with
``FIT_THREADS`` BLAS threads (1), restored afterwards. The results do not depend
on it. The environment variable ``ATMOSGW_FIT_THREADS`` overrides it: a whole
number, or "default" for no limit.
"""

import functools
import os
from concurrent.futures import ThreadPoolExecutor

from threadpoolctl import threadpool_limits

FIT_THREADS = 1
ENV = "ATMOSGW_FIT_THREADS"


def threads():
    """The BLAS thread limit for the fits: a whole number, or None (no limit)."""
    text = os.environ.get(ENV, "").strip()
    if not text:
        return FIT_THREADS
    if text.lower() == "default":
        return None
    try:
        n = int(text)
    except ValueError:
        n = 0
    if n < 1:
        raise ValueError(f"{ENV} must be a whole number >= 1 or 'default', not "
                         f"{text!r}.")
    return n


def limited(function):
    """Run function with the BLAS threads of threads()."""

    @functools.wraps(function)
    def run(*args, **kwargs):
        n = threads()
        if n is None:
            return function(*args, **kwargs)
        with threadpool_limits(limits=n, user_api="blas"):
            return function(*args, **kwargs)

    return run


WORKERS_ENV = "ATMOSGW_FIT_WORKERS"


def workers():
    """How many latitudes are fitted at once (Python threads, each with
    threads() BLAS threads): ATMOSGW_FIT_WORKERS, a whole number (default 1)."""
    text = os.environ.get(WORKERS_ENV, "").strip()
    if not text:
        return 1
    try:
        n = int(text)
    except ValueError:
        n = 0
    if n < 1:
        raise ValueError(f"{WORKERS_ENV} must be a whole number >= 1, not {text!r}.")
    return n


def run_parallel(function, items):
    """function(item) for every item, in workers() threads (the results do not
    depend on it: the items must write to separate places)."""
    n = workers()
    if n == 1:
        for item in items:
            function(item)
        return
    with ThreadPoolExecutor(n) as pool:
        for future in [pool.submit(function, item) for item in items]:
            future.result()
