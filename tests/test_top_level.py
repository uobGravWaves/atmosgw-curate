"""The pipeline functions re-exported from atmosgw.curate (lazily)."""

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

import atmosgw.curate as curate

LONG_PATHS = {
    "load_limb_sounders": "atmosgw.curate.obs",
    "load_nadir_sounders": "atmosgw.curate.obs",
    "load_time_height": "atmosgw.curate.obs",
    "load_trajectories": "atmosgw.curate.obs",
    "grid_limb_sounders": "atmosgw.curate.grid",
    "grid_nadir_sounders": "atmosgw.curate.grid",
    "grid_time_height": "atmosgw.curate.grid",
    "grid_trajectories": "atmosgw.curate.grid",
    "to_profiles": "atmosgw.curate.data",
    "to_netcdf": "atmosgw.curate.data",
    "load_netcdf": "atmosgw.curate.data",
    "detrend": "atmosgw.curate.analysis",
    "analyse_waves": "atmosgw.curate.analysis",
    "make_noise_floor": "atmosgw.curate.analysis",
    "apply_noise_floor": "atmosgw.curate.analysis",
    "wave_parameters": "atmosgw.curate.parameters",
}


@pytest.mark.parametrize("name", sorted(LONG_PATHS))
def test_short_name_is_the_long_one(name):
    long = getattr(importlib.import_module(LONG_PATHS[name]), name)
    assert getattr(curate, name) is long
    assert name in curate.__all__ and name in dir(curate)


def test_list_is_complete():
    assert set(curate.__all__) == {"__version__", *LONG_PATHS}


def test_unknown_name_raises_attribute_error():
    with pytest.raises(AttributeError, match="no attribute 'nonexistent'"):
        curate.nonexistent  # noqa: B018


def test_from_import_works():
    from atmosgw.curate import analyse_waves, wave_parameters
    from atmosgw.curate.analysis import analyse_waves as long_analyse
    from atmosgw.curate.parameters import wave_parameters as long_parameters
    assert analyse_waves is long_analyse and wave_parameters is long_parameters


def test_package_import_stays_light():
    """A fresh interpreter importing atmosgw.curate loads none of the heavy
    dependencies until a re-exported name is used."""
    code = ("import sys; import atmosgw.curate; "
            "print(atmosgw.curate.__file__); "
            "print(','.join(m for m in ('xarray', 'scipy', 'ndst', 'numpy') "
            "if m in sys.modules))")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                            text=True, check=True, env=_env())
    imported, heavy = (result.stdout.splitlines() + [""])[:2]
    assert Path(imported).resolve() == Path(curate.__file__).resolve()  # same code
    assert heavy == ""
    # control: using one name does load its dependencies, so the check can fail
    used = subprocess.run(
        [sys.executable, "-c", "import sys, atmosgw.curate as c; c.detrend; "
         "print('xarray' in sys.modules)"],
        capture_output=True, text=True, check=True, env=_env())
    assert used.stdout.strip() == "True"


def _env():
    """The child must import the same source tree as this test: the folder
    holding atmosgw/curate/__init__.py goes first on its path."""
    env = dict(os.environ)
    root = str(Path(curate.__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    return env
