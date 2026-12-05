"""The main functions, imported lazily from atmosgw (the one public route)."""

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

import atmosgw


@pytest.mark.parametrize("name", sorted(atmosgw._EXPORTS))
def test_short_name_is_the_long_one(name):
    long = getattr(importlib.import_module(atmosgw._EXPORTS[name]), name)
    assert getattr(atmosgw, name) is long
    assert name in atmosgw.__all__ and name in dir(atmosgw)


def test_unknown_name_raises_attribute_error():
    with pytest.raises(AttributeError, match="no attribute 'nonexistent'"):
        atmosgw.nonexistent  # noqa: B018


def test_no_second_route_through_the_subpackages():
    import atmosgw.curate
    import atmosgw.sample
    assert not hasattr(atmosgw.curate, "detrend")
    assert set(atmosgw.sample.__all__) == {"__version__"}


def test_package_import_stays_light():
    """A fresh interpreter importing atmosgw loads none of the heavy
    dependencies until an exported name is used."""
    code = ("import sys; import atmosgw; print(atmosgw.__file__); "
            "print(','.join(m for m in ('xarray', 'scipy', 'ndst', 'numpy') "
            "if m in sys.modules))")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                            text=True, check=True, env=_env())
    imported, heavy = (result.stdout.splitlines() + [""])[:2]
    assert Path(imported).resolve() == Path(atmosgw.__file__).resolve()  # same code
    assert heavy == ""
    # control: using one name does load its dependencies, so the check can fail
    used = subprocess.run(
        [sys.executable, "-c", "import sys, atmosgw as gw; gw.detrend; "
         "print('xarray' in sys.modules)"],
        capture_output=True, text=True, check=True, env=_env())
    assert used.stdout.strip() == "True"


def _env():
    """The child must import the same source tree as this test."""
    env = dict(os.environ)
    root = str(Path(atmosgw.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    return env
