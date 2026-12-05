"""Packaging tests: one flat import for everything (``import atmosgw``)."""

import subprocess
import sys

import atmosgw
import atmosgw.curate
import atmosgw.sample


def test_version_is_set():
    assert atmosgw.__version__ == atmosgw.curate.__version__
    assert atmosgw.curate.__version__ != "0.0.0+unknown"


def test_every_export_resolves_to_the_same_function():
    for name, module in atmosgw._EXPORTS.items():
        assert getattr(atmosgw, name) is getattr(sys.modules[module], name), name


def test_import_atmosgw_stays_light():
    out = subprocess.run(
        [sys.executable, "-c", "import sys, atmosgw; print('xarray' in sys.modules)"],
        capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
