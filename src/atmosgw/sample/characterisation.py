"""
Instrument characterisation files: the numbers that make a model look like an
instrument.

Inputs and outputs
------------------
``read_characterisation(path_or_name, folder=None)`` -> dict: the file's
contents (read with ``tomllib``) and checked, plus ``sha256`` (hex SHA-256 of
the file's bytes) and ``path``. A mapping with the same keys may be passed
instead; it is checked and returned as a copy (``sha256`` is then "").

``find_characterisation(name, folder=None)`` -> ``pathlib.Path``. Looked for,
in order: (1) ``name`` as an explicit path to a file; (2) ``folder``, if given;
else the top-level ``characterisations/`` folder of a source checkout (found
relative to this file, if it exists); (3) the copies packaged at
``atmosgw/sample/characterisations/``. In a folder a file is matched by its
name (``name`` or ``name.toml``; an id such as ``HIRDLS-TEMPERATURE-gaussian/2``
also as ``HIRDLS-TEMPERATURE-gaussian-2.toml`` or
``HIRDLS-TEMPERATURE-gaussian.toml``) and then by the ``id`` inside each file.

``widths_at(characterisation, altitude_km)`` -> ``(along, across, vertical)``
FWHM in km, float64 arrays of the shape of ``altitude_km``; a width table (any axis)
is interpolated linearly in altitude with its end values held outside. A
vertical width or kernel given as a file (``{ file = ... }``, ``kernel_file``)
is read by ``nadir``; ``widths_at`` gives NaN for it.

``vertical_kernel(characterisation)`` -> "across_line_of_sight" (the default,
limb sounders) or "along_line_of_sight" (nadir sounders).
``table_path(characterisation, name)`` -> ``pathlib.Path`` of a table file named
in a characterisation: beside its file, else in the folders
``find_characterisation`` searches.

The schema (every key is required unless marked)::

    id = "HIRDLS-TEMPERATURE-gaussian/2"   # ^[A-Za-z0-9_.-]+/\\d+$
    instrument = "HIRDLS"
    product = "temperature"
    kernel = "gaussian"      # or "tabulated" (with kernel_file)
    vertical_kernel = "across_line_of_sight"   # optional (the default) or
                                               # "along_line_of_sight"
    kernel_file = "..."      # "tabulated" only: netCDF weighting functions
    [widths_fwhm_km]
    along = 150.0
    across = 20.0
    vertical = 1.0     # or { altitude_km = [ascending], fwhm_km = [...] }
                       # or { file = "..." } (netCDF table; not for "tabulated")
    [scan]             # along_line_of_sight only: the cross-track scan
    positions = 90; centre_position = 45.5; step_degrees = 1.1
    orbit_height_km = 705.0; ifov_degrees = 1.1
    [line_of_sight]
    rule = "file_variable"   # | "saber_los" | "track_offset" | "across_track"
    variable = "ViewDirectionAtNominalAltitude"   # file_variable
    offset_degrees = 227.0                         # track_offset (else ignored)
    [sources]          # where each value comes from (or UNVERIFIED)
    along = "..."; across = "..."; vertical = "..."; line_of_sight = "..."
    [sampling]         # optional: the default integration for this instrument
    fine_grid = [33, 9, 61]      # odd counts along, across, vertical
    extent_sigma = 4.0           # the blob is cut at +/- this many sigma
    altitude_range_km = [0.0, 100.0]  # along_line_of_sight: the vertical grid
    source = "..."               # where the values come from (e.g. a study)

Science
-------
Widths are full widths at half maximum of the instrument's response (km);
the sampler's Gaussian has sigma = FWHM / (2 sqrt(2 ln 2)). The sampler holds
no instrument numbers: everything comes through this mapping. For
"along_line_of_sight" kernels the horizontal widths are those at nadir and grow
with the slant range (``nadir``).

Origin
------
New code. The values in the files come from ``Model-Sampling``'s track
generators and the sources named in each file.

Validation
----------
``tests/sample/test_characterisation.py`` (small files in ``tests/sample/data``).

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> from atmosgw.sample.characterisation import widths_at
>>> c = {"widths_fwhm_km": {"along": 150.0, "across": 20.0, "vertical": 1.0}}
>>> [float(w) for w in widths_at(c, 40.0)]
[150.0, 20.0, 1.0]

Change log
----------
2026/12/02 [Claude] first version
2026/12/02 [Claude] optional [sampling] table (per-instrument node counts and extent)
2026/12/03 [Claude] renamed after Wright and Hindley (2018) (fine_grid, x/y/z, ...)
2026/12/04 [Claude] nadir sounders: vertical_kernel, [scan], tabulated kernels, tables
"""

import hashlib
import math
import re
import tomllib
from pathlib import Path

import numpy as np

ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/\d+$")
RULES = ("file_variable", "saber_los", "track_offset", "across_track")
SOURCE_KEYS = ("along", "across", "vertical", "line_of_sight")
KERNELS = ("gaussian", "tabulated")
VERTICAL_KERNELS = ("across_line_of_sight", "along_line_of_sight")
SCAN_KEYS = ("positions", "centre_position", "step_degrees", "orbit_height_km",
             "ifov_degrees")


def read_characterisation(path_or_name, folder=None):
    """Read and check a characterisation (see the module docstring)."""
    if isinstance(path_or_name, dict):
        char = {k: (dict(v) if isinstance(v, dict) else v)
                for k, v in path_or_name.items()}
        char.setdefault("sha256", "")
        _check(char, "mapping")
        return char
    path = find_characterisation(path_or_name, folder)
    raw = path.read_bytes()
    try:
        char = tomllib.loads(raw.decode("utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"{path} is not valid TOML: {error}") from error
    _check(char, str(path))
    char["sha256"] = hashlib.sha256(raw).hexdigest()
    char["path"] = str(path)
    return char


def find_characterisation(name, folder=None):
    """Path of a characterisation file (see the module docstring)."""
    name = str(name)
    explicit = Path(name)
    if explicit.is_file():
        return explicit
    if folder is not None:
        folders = [Path(folder)]
    else:
        folders = [f for f in (_source_folder(), _packaged_folder()) if f.is_dir()]
    mismatches = []
    for directory in folders:
        found, mismatch = _look_in(directory, name)
        if found is not None:
            return found
        mismatches.extend(mismatch)
    if mismatches:
        raise ValueError(mismatches[0])
    searched = ", ".join(str(f) for f in folders) or "(no folder exists)"
    raise FileNotFoundError(f"no characterisation {name!r}; looked at it as a "
                            f"path and in: {searched}")


def widths_at(characterisation, altitude_km):
    """FWHM (km) along, across and vertical at the given altitudes (km)."""
    altitude = np.asarray(altitude_km, dtype=np.float64)
    widths = characterisation["widths_fwhm_km"]
    out = []
    for axis in ("along", "across", "vertical"):
        spec = widths.get(axis)
        if isinstance(spec, dict) and "altitude_km" in spec:
            fwhm = np.interp(altitude, np.asarray(spec["altitude_km"], float),
                             np.asarray(spec["fwhm_km"], float))  # ends held
        elif isinstance(spec, dict) or spec is None:  # a file (nadir.py), or none
            fwhm = np.full(altitude.shape, np.nan)
        else:
            fwhm = np.full(altitude.shape, float(spec))
        out.append(fwhm)
    return tuple(out)


def vertical_kernel(characterisation):
    """Where the vertical sensitivity lies: "across_line_of_sight" (default)
    or "along_line_of_sight"."""
    return characterisation.get("vertical_kernel", "across_line_of_sight")


def table_path(characterisation, name):
    """Path of a table file named in a characterisation (see the module
    docstring)."""
    folders = [Path(characterisation["path"]).parent] if characterisation.get(
        "path") else []
    folders += [_source_folder(), _packaged_folder()]
    for folder in folders:
        if (folder / name).is_file():
            return folder / name
    raise FileNotFoundError(f"the table {name!r} of characterisation "
                            f"{characterisation.get('id')!r} is not in "
                            + ", ".join(str(f) for f in folders))


# supporting functions


def _source_folder():
    # src/atmosgw/sample/characterisation.py -> repository root
    return Path(__file__).resolve().parents[3] / "characterisations"


def _packaged_folder():
    return Path(__file__).resolve().parent / "characterisations"


def _look_in(directory, name):
    """``(path, mismatches)``: the file for ``name`` in a folder, or None and
    the messages about files whose name matched but whose ``id`` did not.

    File names are matched ignoring case, on every platform. If ``name`` is a
    full id (``<name>/<n>``), the id inside the file must equal it exactly."""
    stem = name[:-5] if name.lower().endswith(".toml") else name
    full_id = bool(ID_PATTERN.match(stem))
    files = {p.name.lower(): p for p in directory.glob("*.toml")}
    candidates = [stem, stem.replace("/", "-")]
    if "/" in stem:
        candidates.append(stem.split("/")[0])
    mismatches = []
    for candidate in candidates:
        path = files.get(f"{candidate}.toml".lower())
        if path is None:
            continue
        if not full_id:
            return path, mismatches
        found = _id_of(path)
        if found == stem:
            return path, mismatches
        mismatches.append(f"the characterisation file {path} matched the name "
                          f"{name!r} but holds the id {found!r}, not {stem!r}")
    for path in sorted(files.values()):  # by the id inside
        if _id_of(path) == stem:
            return path, mismatches
    return None, mismatches


def _id_of(path):
    try:
        return tomllib.loads(path.read_text(encoding="utf-8")).get("id")
    except (tomllib.TOMLDecodeError, UnicodeDecodeError):
        return None


def _check(char, where):
    """Raise ValueError listing every problem of a characterisation."""
    bad = []
    for key in ("id", "instrument", "product", "kernel"):
        if not isinstance(char.get(key), str) or not char.get(key):
            bad.append(f"missing or empty text value {key!r}")
    if isinstance(char.get("id"), str) and not ID_PATTERN.match(char["id"]):
        bad.append(f"id {char['id']!r} is not '<name>/<version>' "
                   "(letters, digits, _ . - then / and digits)")
    if char.get("kernel") not in KERNELS and isinstance(char.get("kernel"), str):
        bad.append(f"kernel {char['kernel']!r} is not available; use one of "
                   + ", ".join(KERNELS))
    tabulated = char.get("kernel") == "tabulated"
    along_los = vertical_kernel(char) == "along_line_of_sight"
    if vertical_kernel(char) not in VERTICAL_KERNELS:
        bad.append(f"vertical_kernel {char['vertical_kernel']!r} is not one of "
                   + ", ".join(VERTICAL_KERNELS))
    if tabulated and not isinstance(char.get("kernel_file"), str):
        bad.append("kernel 'tabulated' needs 'kernel_file'")
    los = char.get("line_of_sight")
    if (tabulated or (isinstance(los, dict) and los.get("rule") == "across_track")) \
            and not along_los:
        bad.append("kernel 'tabulated' and the 'across_track' line of sight need "
                   "vertical_kernel = 'along_line_of_sight'")
    if along_los:
        scan = char.get("scan")
        if not isinstance(scan, dict) or not all(_is_number(scan.get(k))
                                                 for k in SCAN_KEYS):
            bad.append("vertical_kernel 'along_line_of_sight' needs a table [scan] "
                       "with numbers " + ", ".join(SCAN_KEYS))
    widths = char.get("widths_fwhm_km")
    if not isinstance(widths, dict):
        bad.append("missing table [widths_fwhm_km]")
    else:
        for axis in ("along", "across", "vertical"):
            if axis == "vertical" and tabulated:
                continue  # (the kernel_file's weighting functions)
            spec = widths.get(axis, None)
            if axis == "vertical" and isinstance(spec, dict) and "file" in spec:
                if not isinstance(spec["file"], str):
                    bad.append("widths_fwhm_km.vertical file must be a file name")
                continue
            bad.extend(_check_width(axis, spec, axis in widths))
    los = char.get("line_of_sight")
    if not isinstance(los, dict):
        bad.append("missing table [line_of_sight]")
    else:
        rule = los.get("rule")
        if rule not in RULES:
            bad.append(f"line_of_sight rule {rule!r} is not one of {', '.join(RULES)}")
        if rule == "file_variable" and not isinstance(los.get("variable"), str):
            bad.append("line_of_sight rule 'file_variable' needs 'variable'")
        if rule == "track_offset" and not _is_number(los.get("offset_degrees")):
            bad.append("line_of_sight rule 'track_offset' needs a numeric "
                       "'offset_degrees'")
    sources = char.get("sources")
    if not isinstance(sources, dict):
        bad.append("missing table [sources]")
    else:
        bad.extend(f"[sources] has no {key!r}" for key in SOURCE_KEYS
                   if not isinstance(sources.get(key), str))
    bad.extend(_check_sampling(char.get("sampling")))
    if bad:
        raise ValueError(f"Invalid characterisation ({where}):\n- "
                         + "\n- ".join(bad))


def _check_width(axis, spec, present):
    if not present:
        return [f"[widths_fwhm_km] has no {axis!r}"]
    if isinstance(spec, dict):
        alt, fwhm = spec.get("altitude_km"), spec.get("fwhm_km")
        if (not isinstance(alt, list) or not isinstance(fwhm, list)
                or len(alt) != len(fwhm) or len(alt) < 1
                or not all(_is_number(v) for v in alt + fwhm)):
            return [f"the {axis} width table needs equal-length lists altitude_km "
                    "and fwhm_km of finite numbers"]
        out = []
        if any(b <= a for a, b in zip(alt, alt[1:])):
            out.append(f"{axis} width table: altitude_km must be ascending")
        if any(v <= 0 for v in fwhm):
            out.append(f"{axis} width table: fwhm_km must be positive")
        return out
    if not _is_number(spec) or not spec > 0:
        return [f"widths_fwhm_km.{axis} must be a finite positive number or a table"]
    return []


def _check_sampling(sampling):
    """Problems of the optional [sampling] table (none if it is absent)."""
    if sampling is None:
        return []
    if not isinstance(sampling, dict):
        return ["[sampling] must be a table"]
    out = [f"[sampling] has an unknown key {key!r}" for key in sampling
           if key not in ("fine_grid", "extent_sigma", "altitude_range_km", "source")]
    span = sampling.get("altitude_range_km", [0.0, 1.0])
    if (not isinstance(span, list) or len(span) != 2
            or not all(_is_number(v) for v in span) or not span[0] < span[1]):
        out.append("sampling.altitude_range_km must be two ascending numbers (km)")
    fine_grid = sampling.get("fine_grid")
    if (not isinstance(fine_grid, (list, tuple)) or len(fine_grid) != 3
            or not all(isinstance(n, int) and not isinstance(n, bool) and n > 0
                       and n % 2 == 1 for n in fine_grid)):
        out.append("sampling.fine_grid must be three positive odd integers "
                   "(along, across, vertical)")
    extent = sampling.get("extent_sigma")
    if not _is_number(extent) or not extent > 0:
        out.append("sampling.extent_sigma must be a positive number")
    if not isinstance(sampling.get("source"), str):
        out.append("sampling.source must say where the values come from")
    return out


def _is_number(value):
    """True for a finite int or float (not a bool, NaN or infinity)."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))
