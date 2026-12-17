"""BLAS thread limit around the planetary-wave fits (obs/_fit_threads.py)."""

import pytest
from threadpoolctl import threadpool_info

from atmosgw.curate.obs import _fit_threads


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
    from atmosgw.curate.obs import _limb_ernfit, _limb_gridfit, _limb_pwfit
    for f in (_limb_ernfit.fit_and_evaluate, _limb_gridfit.fit_and_evaluate,
              _limb_pwfit.fit_waves):
        assert hasattr(f, "__wrapped__"), f.__module__
