"""Find the data root, dataset folders and test reference folder on this computer,
without hard-coded paths.

Each function returns a ``pathlib.Path`` (``~`` and environment variables
expanded). Setup: README.md; dataset folders: ``datasets.toml``.

>>> saber_pws = dataset_dir("SABER", "pws")  # doctest: +SKIP
"""

import os
import tomllib
from importlib.resources import files
from pathlib import Path

DATA_DIR_ENV = "ATMOSGW_DATA"
CONFIG_ENV = "ATMOSGW_CONFIG"


class DataDirNotSetError(RuntimeError):
    """No data folder has been set for this computer."""


def local_data_dir(path=None, must_exist=True):
    """Return this computer's data root folder.

    From the first set of: ``path``; ``ATMOSGW_DATA``; ``data_dir`` in
    ``~/.config/atmosgw/config.toml`` (or the file named by ``ATMOSGW_CONFIG``).
    None set: ``DataDirNotSetError``. ``must_exist`` (True): error if missing.
    """
    if path is not None:
        folder, source = path, "the path argument"
    elif os.environ.get(DATA_DIR_ENV):
        folder, source = os.environ[DATA_DIR_ENV], f"${DATA_DIR_ENV}"
    else:
        config_file = config_path()
        folder = _data_dir_from_config(config_file)
        source = str(config_file)
        if folder is None:
            raise DataDirNotSetError(
                "No data folder set for this computer. Either set the "
                f"environment variable {DATA_DIR_ENV}, or create {config_file} "
                'containing a line like:  data_dir = "C:/Data"'
            )

    folder = Path(os.path.expandvars(str(folder))).expanduser()
    if must_exist and not folder.is_dir():
        raise FileNotFoundError(f"Data folder {folder} (from {source}) does not exist.")
    return folder


def dataset_dir(name, kind="raw", must_exist=True):
    """Return the folder of dataset ``name`` (exact case), copy ``kind`` ("raw", "pws",
    ...).

    Default from ``datasets.toml``, relative to the data root; overridden or
    added under ``[datasets.<name>]`` in the settings file (absolute, or
    relative to ``data_dir``). Unknown name or kind: ``KeyError``.
    ``must_exist`` (True): error if missing.
    """
    defaults = _read_toml(files("atmosgw.curate") / "datasets.toml")["datasets"]
    config_file = config_path()
    user = _read_settings(config_file).get("datasets", {})

    if name not in defaults and name not in user:
        known = ", ".join(sorted(set(defaults) | set(user)))
        raise KeyError(f"Unknown dataset {name!r}. Known datasets: {known}.")

    entry = {**defaults.get(name, {}), **user.get(name, {})}
    if kind not in entry:
        raise KeyError(
            f"Dataset {name!r} has no {kind!r} folder (it has: "
            f"{', '.join(sorted(entry))}). Add one under [datasets.{name}] "
            f"in {config_file}."
        )
    source = (
        str(config_file) if kind in user.get(name, {}) else "the package defaults"
    )

    folder = Path(os.path.expandvars(str(entry[kind]))).expanduser()
    if not folder.is_absolute():
        folder = local_data_dir(must_exist=must_exist) / folder
    if must_exist and not folder.is_dir():
        raise FileNotFoundError(
            f"Folder {folder} for dataset {name!r} ({kind}, from {source}) "
            "does not exist."
        )
    return folder


def reference_dir(must_exist=True):
    """Return the test reference folder (``reference_dir`` in the settings file;
    relative: under data_dir).

    Unset: ``DataDirNotSetError`` (tests needing it skip).
    """
    config_file = config_path()
    entry = _read_settings(config_file).get("reference_dir")
    if entry is None:
        raise DataDirNotSetError(
            f"No reference folder set. Add a line like  reference_dir = "
            f'"tests/references"  to {config_file} (relative paths are under '
            "data_dir)."
        )
    folder = Path(os.path.expandvars(str(entry))).expanduser()
    if not folder.is_absolute():
        folder = local_data_dir(must_exist=must_exist) / folder
    if must_exist and not folder.is_dir():
        raise FileNotFoundError(
            f"Reference folder {folder} (from {config_file}) does not exist."
        )
    return folder


def config_path():
    """Path of the user's settings file (it may not exist)."""
    if os.environ.get(CONFIG_ENV):
        return Path(os.environ[CONFIG_ENV]).expanduser()
    return Path.home() / ".config" / "atmosgw" / "config.toml"


# supporting functions


def _data_dir_from_config(config_file):
    """``data_dir`` from the settings file, or None if the file or key is absent."""
    return _read_settings(config_file).get("data_dir")


def _read_settings(config_file):
    """Contents of the settings file, or an empty dict if there is none."""
    if not config_file.is_file():
        return {}
    return _read_toml(config_file)


def _read_toml(file):
    """Read a TOML file (a Path or an importlib.resources file)."""
    with file.open("rb") as f:
        return tomllib.load(f)
