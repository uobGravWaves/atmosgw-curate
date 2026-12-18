"""BLAS thread limit around the planetary-wave fits (analysis/_fit_threads.py)."""

import pytest
from threadpoolctl import threadpool_info

from atmosgw.curate.analysis import _fit_threads


def _blas_threads():
    return [p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"]


def test_setting(monkeypatch):
    monkeypatch.delenv(_fit_threads.ENV, raising=False)
    assert _fit_threads.threads() == 1
    monkeypatch.setenv(_fit_threads.ENV, "4")
    assert _fit_threads.threads() == 4
    monkeypatch.setenv(_fit_threads.ENV, "Default")
    assert _fit_threads.threads() is None
    for bad in ("0", "two", "1.5"):
        monkeypatch.setenv(_fit_threads.ENV, bad)
        with pytest.raises(ValueError, match=_fit_threads.ENV):
            _fit_threads.threads()


def test_limited_and_restored(monkeypatch):
    monkeypatch.delenv(_fit_threads.ENV, raising=False)
    before = _blas_threads()
    if not before:
        pytest.skip("no BLAS thread pool found")
    seen = _fit_threads.limited(_blas_threads)()
    assert seen == [1] * len(before)
    assert _blas_threads() == before
    monkeypatch.setenv(_fit_threads.ENV, "default")
    assert _fit_threads.limited(_blas_threads)() == before


def test_fitters_are_limited():
    from atmosgw.curate.analysis import _pw_ern18, _pw_fit, _pw_hindley23, _pw_pwgrid
    for f in (_pw_fit.run, _pw_ern18.fit_and_evaluate, _pw_pwgrid.fit_and_evaluate,
              _pw_hindley23.fit_waves):
        assert hasattr(f, "__wrapped__"), f.__module__


def test_workers_setting(monkeypatch):
    monkeypatch.delenv(_fit_threads.WORKERS_ENV, raising=False)
    assert _fit_threads.workers() == 1
    monkeypatch.setenv(_fit_threads.WORKERS_ENV, "3")
    assert _fit_threads.workers() == 3
    for bad in ("0", "two", "default"):
        monkeypatch.setenv(_fit_threads.WORKERS_ENV, bad)
        with pytest.raises(ValueError, match=_fit_threads.WORKERS_ENV):
            _fit_threads.workers()


def test_run_parallel_runs_everything(monkeypatch):
    for n in ("1", "3"):
        monkeypatch.setenv(_fit_threads.WORKERS_ENV, n)
        seen = []
        _fit_threads.run_parallel(seen.append, range(10))
        assert sorted(seen) == list(range(10))
