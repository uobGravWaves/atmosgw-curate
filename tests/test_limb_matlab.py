"""Regression tests: load_limb_sounders against the MATLAB get_limbsounders.

Reference: <reference_dir>/get_limbsounders_reference.mat, made 2026-11-29 by
corwin365/MatlabFunctions-Tests@6485601 (test_get_limbsounders.m; 37 cases)
with MATLAB R2024b Update 6, from uobGravWaves/MultiInstrumentFunctions@54469b2
(SABER time fix, Q21) and corwin365/MatlabFunctions@5112703. Only its three
SABER cases differ from the previous reference, kept beside it as
get_limbsounders_reference_52518fc.mat (made 2026-11-25 by
MatlabFunctions-Tests@1c89c4b from MultiInstrumentFunctions@52518fc and
MatlabFunctions@3b84a6b; its 33 earlier cases are bit-identical to
get_limbsounders_reference_9db1b4b.mat, made from
MultiInstrumentFunctions@9db1b4b and MatlabFunctions@d54b177); older ones:
get_limbsounders_reference_9eb6bde.mat (before Q1-Q3) and
get_limbsounders_reference_78eef78.mat (before Q6)). Its SHA-256 is
pinned below; a different file fails the test rather than being used.

Synthetic inputs: <reference_dir>/get_limbsounders_synthetic, written by
tests/matlab/make_limb_synthetic_inputs.m (checked 2026-11-24 to reproduce all
14 synthetic reference cases in MATLAB; rewritten 2026-11-25 with the new
h2p.m, which changed only the sampler file's pressure; the previous files are
kept in get_limbsounders_synthetic_20261124).

What is compared: the private layers, whose outputs have the MATLAB names and
datenum times, field by field: the same fields, shapes and NaN pattern, and
equal values. Cases with original_z (MATLAB OriginalZ): _load_limb_arrays
alone (native levels), its heights at points removed as bad set to NaN as
MATLAB's (since the split they are kept, so that the gridder does not
interpolate across a removed point, Q13). Other cases: _load_limb_arrays
(without lat_range and lon_range), then grid.limb._grid_arrays with the
gridding options (height_scale, height_range, interp_type, extrapolate), then,
in MATLAB's order, the box on the gridded positions and dx (_load).

Tolerances: bit-identical, except:
- heights computed from pressure (MLS, heights kept): 1e-15 relative (log()
  rounding, as pressure below); largest seen 2.0e-16 (2026-11-25 sweep);
- pressure computed from height (Misc and PW files have no pressure): 1e-15
  relative, because exp() and log() round differently in the last bit (see
  tests/test_atmosphere.py); largest seen 4.9e-16; above 86 km, where the
  standard atmosphere's table is interpolated in log(pressure), 1e-14
  relative (ALOMAR_origz_high; largest seen 2.0e-15);
- pressure when interpolating to the height scale: 1e-14 relative, because it
  is interpolated in log(pressure) (Q6 fix) and log() and exp() round
  differently in the last bit; largest seen 2.0e-15 (2026-11-25);
- HIRDLS latitude and longitude: 1e-12 degrees absolute, because the
  geolocation correction uses azimuth and reckon, whose trig functions round
  differently in the last bits (see tests/test_geodesy.py); largest seen
  7.1e-14 degrees (2026-11-24);
- dx where positions differ as above: 1e-12 relative; largest seen 2e-14;
  dx of other instruments (haversine trig): the same; largest seen 1.2e-13
  (2026-11-25 sweep);
- ALOMAR times (POSIX seconds converted through datetime in MATLAB): 1.2e-10
  days absolute, one unit in the last place of a datenum (10 microseconds).
NaN patterns, shapes and the number of profiles must match exactly.

Q12 (boxes need one level inside, both coordinates): the MATLAB rows of a
boxed case are reduced to those (_q12_rows) before the comparison.

Deliberate differences from MATLAB since 0.5.1 (docs/matlab_differences.md; the last
release that reproduces MATLAB is 0.5.1): the MATLAB output of the affected
cases is changed as documented before the comparison (_python_changes):
ACE pressure x 1013.25 (Q9), and tolerances for the float32 file read now;
GNSS pressure / 100 (Q9), positions from
MetaData for profiles with none (Q10; then 1e-12 degrees, as the longitude
goes through unwrap and wrap), times from the occultation id where the file's
is hour-rounded (Q10), and only the rows Python keeps (Q11: one copy per
occultation; a profile given a MetaData position outside a box is left out).
The rows Python leaves out are checked to be exactly those. Syn_lon_origz:
file longitudes below -180 are bad_geolocation, NaN (Q13 with original_z,
2026-11-28; MATLAB wraps them).

Real-data cases use the MATLAB test's dates: 2007-01-01 (and -02) for most;
2007-01-02 for MIPAS, 2007-06-01 for SOFIE and 2007-01-23 for ALOMAR; and,
added after the sweep of tests/matlab/sweep (2026-11-25), 2005-01-15 for
ALOMAR with heights to 120 km and 2026-01-01 for MLS (v05-04 and v06-04 files
on the same day).

MLS cases of the reference above were made with heights from pressure (the
only choice then): they are loaded with mls_height="pressure" here (Q23). The
"gph" and "hydrostatic" heights have their own reference file, see
HEIGHT_REFERENCE below.

Skipped (not passed) if reference_dir is not set or the files are absent.
"""

import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atmosgw.curate.data import states
from atmosgw.curate.grid._common import distance_to_previous
from atmosgw.curate.grid.limb import _grid_arrays, _resolve
from atmosgw.curate.matlab_time import datenum
from atmosgw.curate.obs._common import check_lon_range
from atmosgw.curate.obs.limb import _load_limb_arrays
from atmosgw.curate.paths import DataDirNotSetError, dataset_dir, reference_dir
from atmosgw.curate.profiles import profiles_in_box, select_profiles
from atmosgw.curate.readers import read_mat

REFERENCE_SHA256 = "41312569a699a7e39d93c8b70d2f4b899aab7325e2267f87806d7cdff988ec2b"
PRESSURE_RTOL = 1e-15
POSITION_ATOL = 1e-12  # degrees
DX_RTOL = 1e-12
LOG_PRESSURE_RTOL = 1e-14  # interpolated pressure (log/exp)
HEIGHT_RTOL = 1e-15  # heights computed from pressure (MLS, heights kept)
HIGH_PRESSURE_RTOL = 1e-14  # pressure computed from height above 86 km
TIME_ATOL = 1.2e-10  # days: one unit in the last place of a datenum


def _folder():
    try:
        return reference_dir()
    except (DataDirNotSetError, FileNotFoundError) as error:
        pytest.skip(f"no reference folder: {error}")


@pytest.fixture(scope="module")
def reference():
    file = _folder() / "get_limbsounders_reference.mat"
    if not file.is_file():
        pytest.skip(f"{file} not found")
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    assert digest == REFERENCE_SHA256, f"{file} is not the pinned reference"
    return read_mat(file)["Out"]


@pytest.fixture(scope="module")
def syn_dir():
    folder = _folder() / "get_limbsounders_synthetic"
    if not folder.is_dir():
        pytest.skip(f"{folder} not found")
    return folder


D1, D2 = "2007-01-01", "2007-01-02"


def synthetic_cases(syn):
    """The MATLAB test's synthetic calls, as (name, args, options)."""
    ml = {"misc_path": syn, "misc_identifier": "synlin"}
    mb = {"misc_path": syn, "misc_identifier": "synbad"}
    mp = {"pw_fit": "hindley23", "pw_mode": "saved", "misc_path": syn,
          "misc_identifier": "synpw"}
    mx = {"misc_path": syn, "misc_identifier": "synext"}
    return {
        "Syn_lin": ([D1, "Misc"], ml),
        "Syn_lin_2days_source": ([[D1, D2], "Misc"], {**ml, "file_source": True}),
        "Syn_bad_origz": ([D1, "Misc"], {**mb, "original_z": True}),
        "Syn_lin_origz_hr": ([D1, "Misc"],
                             {**ml, "original_z": True, "height_range": (20, 40)}),
        "Syn_pw_origz": ([D1, "Misc"], {**mp, "original_z": True}),
        "Syn_pw_origz_hr": ([D1, "Misc"],
                            {**mp, "original_z": True, "height_range": (20, 40)}),
        "Syn_pw": ([D2, "Misc"], mp),
        "Syn_3d": ([[D1, D2], "Misc"],
                   {"misc_path": syn, "misc_identifier": "syn3d",
                    "additional_vars": ["Extra3"]}),
        "Syn_ext": ([[D1, D2], "Misc"],
                    {**mx, "additional_vars": ["PerPointT", "PerProf", "PerLev"]}),
        "Syn_ext_ignore": ([D1, "Misc"], {**mx, "additional_vars": ["Meta", "TempMeta"],
                                          "ignore_non_modal": True}),
        "Syn_pw_ignore": ([D2, "Misc"], {**mp, "additional_vars": ["Meta"],
                                         "ignore_non_modal": True}),
        "Syn_flag": ([D1, "Misc"], {**mx, "additional_vars": ["FlagVar"]}),
        "Syn_lon_origz": ([D1, "Misc"], {"misc_path": syn, "misc_identifier": "synlon",
                                         "original_z": True}),
        "Syn_sampler": ([D1, "Sampler"], {"sample_path": Path(syn) / "sampler"}),
    }


SYNTHETIC = list(synthetic_cases(Path(".")))


@pytest.mark.parametrize("case", SYNTHETIC)
def test_synthetic_against_matlab(reference, syn_dir, case):
    args, options = synthetic_cases(syn_dir)[case]
    got = _load(args, options)
    # Sampler files hold pressure, so only the others compute it from height
    tol = {} if case == "Syn_sampler" else {"Pres": ("rtol", PRESSURE_RTOL)}
    want = reference[case]
    if case == "Syn_lon_origz":
        # Q13 with original_z (2026-11-28): the profiles whose file longitudes
        # are below -180 (rows 1 and 3: -190 and -350 in the synlon files;
        # 190 and 350 are 0-360 values, kept) are bad_geolocation, NaN in
        # every field; MATLAB wraps them
        want = {name: (np.where(np.isin(np.arange(np.shape(v)[0]), [1, 3])[:, None],
                                np.nan, v)
                       if np.ndim(v) == 2 and np.asarray(v).dtype.kind == "f" else v)
                for name, v in want.items()}
    assert_same_as_matlab(got, want, _interp_pressure_tol(tol, options))


# real data: (dataset, kind, args, options), as in the MATLAB test

HIRDLS_TOL = {"Lat": ("atol", POSITION_ATOL), "Lon": ("atol", POSITION_ATOL),
              "dx": ("rtol", DX_RTOL)}
REAL = {
    "HIRDLS": ("HIRDLS", "raw", [D1, "HIRDLS"], {"file_source": True}, HIRDLS_TOL),
    "HIRDLS_2days": ("HIRDLS", "raw", [[D1, D2], "HIRDLS"], {"lat_range": (-20, 20)},
                     HIRDLS_TOL),
    "HIRDLS_origz_hr": ("HIRDLS", "raw", [D1, "HIRDLS"],
                        {"original_z": True, "height_range": (20, 60)}, HIRDLS_TOL),
    "HIRDLS_scanup": ("HIRDLS", "raw", [D1, "HIRDLS"],
                      {"additional_vars": ["ScanUpFlag"], "lat_range": (-20, 20)},
                      HIRDLS_TOL),
    "HIRDLS_latlon_dx": ("HIRDLS", "raw", [D1, "HIRDLS"],
                         {"lat_range": (-30, 30), "lon_range": (-90, 90), "dx": True},
                         HIRDLS_TOL),
    # (MATLAB-made files: read as Misc, see test_real_data_against_matlab)
    "HIRDLS_pws": ("HIRDLS", "pws", [[D1, D2], "Misc"],
                   {"pw_fit": "hindley23", "pw_mode": "saved", "lat_range": (-20, 20),
                    "misc_identifier": "HIRDLS_PWs_"},
                   {"Pres": ("rtol", PRESSURE_RTOL)}),
    "HIRDLS_extras": ("HIRDLS", "raw", [D1, "HIRDLS"],
                      {"additional_vars": ["TemperaturePrecision",
                                           "OrbitAscendingFlag"],
                       "lat_range": (-20, 20)}, HIRDLS_TOL),
    "SABER": ("SABER", "raw", [D1, "SABER"], {"file_source": True}, {}),
    "SABER_origz": ("SABER", "raw", [D1, "SABER"], {"original_z": True}, {}),
    "MLS": ("MLS", "raw", [D1, "MLS"], {"file_source": True}, {}),
    "MLS_extras": ("MLS", "raw", [D1, "MLS"],
                   {"additional_vars": ["L2gpPrecision", "Quality"],
                    "lat_range": (-20, 20)}, {}),
    "ACE": ("ACE", "raw", [D1, "ACE"], {"file_source": True}, {}),
    "GNSS": ("GNSS", "raw", [D1, "GNSS"], {"file_source": True}, {}),
    "GNSS_origz": ("GNSS", "raw", [D1, "GNSS"],
                   {"original_z": True, "lat_range": (-30, 30)}, {}),
    "MIPAS": ("MIPAS", "raw", [D2, "MIPAS"], {"file_source": True}, {}),
    "MIPAS_extras": ("MIPAS", "raw", [D2, "MIPAS"],
                     {"additional_vars": ["TEM_SD", "sza"]}, {}),
    "SOFIE": ("SOFIE", "raw", ["2007-06-01", "SOFIE"], {"file_source": True}, {}),
    # ALOMAR files hold no pressure, so it is computed from height
    "ALOMAR": ("ALOMAR", "raw", ["2007-01-23", "ALOMAR"], {"file_source": True},
               {"Pres": ("rtol", PRESSURE_RTOL)}),
    "ALOMAR_unc": ("ALOMAR", "raw", ["2007-01-23", "ALOMAR"],
                   {"additional_vars": ["T1_lidar_unc"]},
                   {"Pres": ("rtol", PRESSURE_RTOL)}),
    # added after the 2026-11-25 sweep (tests/matlab/sweep)
    "MLS_origz": ("MLS", "raw", [D1, "MLS"],
                  {"original_z": True, "lat_range": (-20, 20)},
                  {"Alt": ("rtol", HEIGHT_RTOL)}),
    "ALOMAR_origz_high": ("ALOMAR", "raw", ["2005-01-15", "ALOMAR"],
                          {"original_z": True},
                          {"Pres": ("rtol", HIGH_PRESSURE_RTOL),
                           "Time": ("atol", TIME_ATOL)}),
    "SABER_dx": ("SABER", "raw", [D1, "SABER"], {"dx": True, "lat_range": (-20, 20)},
                 {"dx": ("rtol", DX_RTOL)}),
    "MLS_2026_dup": ("MLS", "raw", ["2026-01-01", "MLS"],
                     {"file_source": True, "lat_range": (-20, 20)}, {}),
}


def test_every_reference_case_is_tested(reference):
    # AIRS and IASI are read by load_nadir_sounders, not here; the MATLAB
    # reference has no cases for them
    assert sorted(reference) == sorted(SYNTHETIC + list(REAL))


@pytest.mark.parametrize("case", list(REAL))
# (MLS_2026_dup: the warning about two files for the day is expected, and is
# tested in test_limb_known.py)
@pytest.mark.filterwarnings("ignore:.*more than one matching MLS file")
def test_real_data_against_matlab(reference, case):
    dataset, kind, args, options, tol = REAL[case]
    if not dataset_dir(dataset, kind, must_exist=False).is_dir():
        pytest.skip(f"no {dataset} {kind} data")
    if kind == "pws":
        options = {**options, "misc_path": dataset_dir(dataset, kind)}
    want = reference[case]
    tol = _interp_pressure_tol(tol, options)
    if dataset in ("ACE", "GNSS"):
        got, want, tol = _python_changes(dataset, args, options, want, tol)
    else:
        if dataset in ("MLS", "SOFIE"):  # (Q15, Q17: MATLAB applies no screening)
            options = {**options, "instrument_qc": False}
        if dataset == "MLS":
            # (the reference was made with heights from pressure, the only
            # choice then; the default is "gph" since Q23)
            options = {**options, "mls_height": "pressure"}
        got = _load(args, options)
        want = _q12_rows(want, options)
    assert_same_as_matlab(got, want, tol)


# MLS heights from the ML2GPH product and from the temperature (Q23): their own
# MATLAB reference, made 2026-12-01 by the MLSHeight cases of
# MatlabFunctions-Tests test_get_limbsounders.m (MATLAB R2024b Update 6), 11
# cases (the 7 first made earlier that day are bit-identical in it; the 4
# MLS_gap_* cases, on doctored copies of the 2007-01-03 files, were added);
# skipped if the file is not in the reference folder.
HEIGHT_REFERENCE = "get_limbsounders_reference_mls_height.mat"
HEIGHT_REFERENCE_SHA256 = (
    "c859deb24b24b0ce7aaf0b94e0c66869aa9ab50939bfdbbe410fd194bc9718e4")
# Tolerances (largest seen 2026-12-01 in parentheses): heights from the
# product are bit-identical (the conversion is a few operations in the same
# order in both languages); hydrostatic heights (and the product's fallback
# rows) sum 54 logarithm terms, and sin, sqrt, log round differently in the
# last bits: Alt rtol 1e-11 (1.7e-12, relative to heights near 0.1 km);
# temperature interpolated to heights that differ by those bits: 1e-14
# (4.9e-16); pressure interpolated in log(pressure), 1e-14 (3.9e-15).
HEIGHT_ALT_RTOL = 1e-11
HEIGHT_TEMP_RTOL = 1e-14
HEIGHT_CASES = {  # name: (arguments, options, a file copy needed)
    "MLS_gph": (["2007-01-01", "MLS"], {"mls_height": "gph", "file_source": True,
                                        "lat_range": (-20, 20)}),
    "MLS_gph_origz": (["2007-01-01", "MLS"], {"mls_height": "gph", "original_z": True,
                                              "file_source": True,
                                              "lat_range": (-20, 20)}),
    "MLS_hydro": (["2007-01-01", "MLS"], {"mls_height": "hydrostatic",
                                          "lat_range": (-20, 20)}),
    "MLS_hydro_origz": (["2007-01-01", "MLS"], {"mls_height": "hydrostatic",
                                                "original_z": True,
                                                "lat_range": (-20, 20)}),
    # 2004 day 217: ten rows of the ML2GPH file are all fill (hydrostatic heights)
    "MLS_gph_fillrows": (["2004-08-04", "MLS"], {"original_z": True,
                                                 "height_range": (10, 80),
                                                 "date_warning": False}),
    "MLS_gph_2009": ([["2009-06-15", "2009-06-16"], "MLS"], {"lat_range": (-20, 20)}),
    # a day with no ML2GPH file: its temperature file alone in a folder
    "MLS_gph_nofile": (["2007-01-03", "MLS"], {"original_z": True,
                                               "lat_range": (-20, 20)}),
    # 2007-01-03 files copied with values blanked inside six profiles (GAP_*)
    "MLS_gap_gph_origz": (["2007-01-03", "MLS"], {"mls_height": "gph",
                                                  "original_z": True,
                                                  "file_source": True,
                                                  "lat_range": (-20, 20)}),
    "MLS_gap_gph": (["2007-01-03", "MLS"], {"mls_height": "gph", "file_source": True,
                                            "lat_range": (-20, 20)}),
    "MLS_gap_hydro_origz": (["2007-01-03", "MLS"], {"mls_height": "hydrostatic",
                                                    "original_z": True,
                                                    "lat_range": (-20, 20)}),
    "MLS_gap_hydro": (["2007-01-03", "MLS"], {"mls_height": "hydrostatic",
                                              "lat_range": (-20, 20)}),
}

# The blanked values of the MLS_gap_* cases, as in the MATLAB test
# (GapProf, GapTemp, GapGPH: there 1-based file rows and levels, here 0-based).
# Level 12 (13 in MATLAB) is 100 hPa; higher levels are above it.
#   row 1790: temperature at 29;  1791: GPH at 24;  1792: both at 34;
#   1793: both at 27-30, 0 and 54;  1795: temperature at 7, GPH at 4;
#   1796: GPH at all levels but 19, temperature at 14 and 44
GAP_ROWS = [1790, 1791, 1792, 1793, 1795, 1796]
GAP_TEMP = [[29], [], [34], [27, 28, 29, 30, 0, 54], [7], [14, 44]]
GAP_GPH = [[], [24], [34], [27, 28, 29, 30, 0, 54], [4],
           [level for level in range(55) if level != 19]]


def _make_gap_files(folder, target):
    """Copy the 2007-01-03 temperature and ML2GPH files from the MLS folder
    into target, with the GAP_* values set to the datasets' own fill value.
    Returns False if a file is missing."""
    import shutil

    import h5py

    for token, swath, levels in (("Temperature", "Temperature", GAP_TEMP),
                                 ("GPH", "GPH", GAP_GPH)):
        found = sorted(folder.rglob(f"*L2GP-{token}*_2007d003.he5"))
        if not found:
            return False
        copy = Path(shutil.copy(found[0], target / found[0].name))
        copy.chmod(0o644)
        with h5py.File(copy, "r+") as f:
            data = f[f"/HDFEOS/SWATHS/{swath}/Data Fields/L2gpValue"]
            fill = data.attrs["_FillValue"][0]
            for row, level in zip(GAP_ROWS, levels):
                for one in level:
                    data[row, one] = fill
    return True


@pytest.fixture(scope="module")
def height_reference():
    file = _folder() / HEIGHT_REFERENCE
    if not file.is_file():
        pytest.skip(f"{file} not found")
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    assert digest == HEIGHT_REFERENCE_SHA256, f"{file} is not the pinned reference"
    return read_mat(file)["Out"]


def test_every_height_reference_case_is_tested(height_reference):
    assert sorted(height_reference) == sorted(HEIGHT_CASES)


@pytest.mark.parametrize("case", list(HEIGHT_CASES))
@pytest.mark.filterwarnings("ignore:.*mls_height")
@pytest.mark.filterwarnings("ignore:.*profiles have heights")
def test_mls_height_against_matlab(height_reference, case, tmp_path):
    import shutil

    folder = dataset_dir("MLS", "raw", must_exist=False)
    if not folder.is_dir():
        pytest.skip("no MLS raw data")
    args, options = HEIGHT_CASES[case]
    # (MATLAB applies no MLS screening: instrument_qc False)
    options = {**options, "instrument_qc": False}
    if case == "MLS_gph_nofile":
        found = sorted(folder.rglob("*L2GP-Temperature*_2007d003.he5"))
        if not found or not sorted(folder.rglob("*L2GP-GPH*_2007d003.he5")):
            pytest.skip("no MLS files for 2007-01-03")
        shutil.copy(found[0], tmp_path / found[0].name)
        options["file_path"] = tmp_path
    elif case.startswith("MLS_gap_"):
        if not _make_gap_files(folder, tmp_path):
            pytest.skip("no MLS files for 2007-01-03")
        options["file_path"] = tmp_path
    elif not sorted(folder.rglob("*L2GP-GPH*")):
        pytest.skip("no ML2GPH files")
    got = _load(args, options)
    want = _q12_rows(height_reference[case], options)
    tol = {"Alt": ("rtol", HEIGHT_ALT_RTOL), "Temp": ("rtol", HEIGHT_TEMP_RTOL)}
    assert_same_as_matlab(got, want, _interp_pressure_tol(tol, options))


def _q12_rows(want, options):
    """The MATLAB rows a box keeps under Q12: at least one level whose
    latitude and longitude are both finite and inside the box (MATLAB kept
    profiles whose extremes overlapped it, possibly at different levels)."""
    if "lat_range" not in options and "lon_range" not in options:
        return want
    la0, la1 = sorted(options.get("lat_range", (-90, 90)))
    lo0, lo1 = options.get("lon_range", (-180, 180))
    lat, lon = np.asarray(want["Lat"], float), np.asarray(want["Lon"], float)
    with np.errstate(invalid="ignore"):
        inside = ((lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon <= lo1))
    keep = np.flatnonzero(inside.any(axis=1))
    out = {k: (np.asarray(v)[keep] if k != "OriginalFiles" else v)
           for k, v in want.items()}
    if "dx" in out:  # (distance from the previous profile kept, where that changed)
        moved = np.flatnonzero(np.diff(keep) > 1) + 1
        p1, l1 = np.deg2rad(out["Lat"][moved - 1]), np.deg2rad(out["Lon"][moved - 1])
        p2, l2 = np.deg2rad(out["Lat"][moved]), np.deg2rad(out["Lon"][moved])
        h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(
            (l2 - l1) / 2) ** 2
        h = np.clip(h, 0, 1)
        out["dx"] = np.array(out["dx"], dtype=float)
        out["dx"][moved] = 6371.0 * 2 * np.arctan2(np.sqrt(h), np.sqrt(1 - h))
    return out


def _python_changes(dataset, args, options, want, tol):
    """(got, want, tol) for ACE and GNSS: the MATLAB output with the
    deliberate differences applied (see the module docstring)."""
    want = {k: (np.array(v, dtype=float) if k not in ("OriginalFiles",) else v)
            for k, v in want.items()}
    if dataset == "ACE":
        # (the reference was made from MAT day files of the same data, in double
        # precision, times to the second; now the provider's float32 file)
        got = _load(args, options)
        want["Pres"] = want["Pres"] * 1013.25
        for name in ("SourceProf", "OriginalFiles"):
            got.pop(name)
            want.pop(name)
        return got, want, {"Lat": ("atol", 2e-5), "Lon": ("atol", 2e-5),
                           "Temp": ("atol", 1e-4), "Pres": ("rtol", 1e-6),
                           "Time": ("atol", 1.01 / 86400)}

    # GNSS: which file row each profile is (Python: from its SourceProf)
    got = _load(args, {**options, "file_source": True})
    got_rows = np.asarray(got["SourceProf"])[:, 0].astype(int) - 1
    if not options.get("file_source"):
        for name in ("SourceProf", "SourceFile", "OriginalFiles"):
            got.pop(name)
    day = args[0]
    year, doy = day[:4], (np.datetime64(day) - np.datetime64(day[:4] + "-01-01")
                          ).astype(int) + 1
    content = read_mat(dataset_dir("GNSS") / year / f"merged_ro_{year}_{doy:03d}.mat")
    meta = content["MetaData"]
    lat_file = np.asarray(content["Lat"], dtype=float)
    lon_file = np.asarray(content["Lon"], dtype=float)
    no_position = ~(np.isfinite(lat_file) & np.isfinite(lon_file)).any(axis=1)
    if "SourceProf" in want:
        want_rows = want["SourceProf"][:, 0].astype(int) - 1
    else:  # MATLAB's rows: the box test on the file's positions (NaN kept)
        want_rows = np.flatnonzero(_matlab_box(lat_file, lon_file, options))

    # rows left out by Python: repeated occultations, or (with a box) profiles
    # whose MetaData position is outside it
    occid = meta["occid"].astype(str).to_numpy()
    kept = set(got_rows.tolist())
    assert kept <= set(want_rows.tolist())
    for row in sorted(set(want_rows.tolist()) - kept):
        repeated = any(r in kept for r in np.flatnonzero(occid == occid[row]))
        outside = no_position[row] and not _matlab_box(
            np.array([[meta["latitude"][row]]], dtype=float),
            np.array([[meta["longitude"][row]]], dtype=float), options)[0]
        assert repeated or outside, f"file row {row} left out without reason"
    index = np.searchsorted(want_rows, got_rows)
    want = {k: (v[index] if k != "OriginalFiles" else v) for k, v in want.items()}

    want["Pres"] = want["Pres"] / 100
    # times: the occultation id's where the file's is hour-rounded
    file_time = np.asarray(meta["time"], dtype=float)
    stamps = [o[-12:] for o in occid]
    id_time = np.array([datenum(int(s[:4]), int(s[4:6]), int(s[6:8]), int(s[8:10]),
                                int(s[10:12])) for s in stamps])
    minutes = np.abs(file_time - id_time) * 1440
    on_hour = np.abs(file_time * 24 - np.round(file_time * 24)) < 1e-7
    off = (minutes > 10) | (on_hour & (minutes > 1))
    present = np.isfinite(want["Time"])  # (points the interpolation reaches)
    for i, row in enumerate(got_rows):
        if off[row]:
            want["Time"][i] = np.where(present[i], id_time[row], np.nan)
        if no_position[row]:
            want["Lat"][i] = np.where(present[i], meta["latitude"][row], np.nan)
            want["Lon"][i] = np.where(present[i], meta["longitude"][row], np.nan)
    return got, want, {**tol, "Lat": ("atol", POSITION_ATOL),
                       "Lon": ("atol", POSITION_ATOL),
                       "Pres": tol.get("Pres", ("rtol", PRESSURE_RTOL)),
                       "Time": ("atol", TIME_ATOL)}


def _matlab_box(lat, lon, options):
    """MATLAB's profile box test: a profile is kept unless its latitude or
    longitude extremes lie wholly outside the ranges (NaN-only profiles kept)."""
    la0, la1 = options.get("lat_range", (-90, 90))
    lo0, lo1 = options.get("lon_range", (-180, 180))
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        outside = ((np.nanmin(lon, axis=1) > max(lo0, lo1))
                   | (np.nanmax(lon, axis=1) < min(lo0, lo1))
                   | (np.nanmin(lat, axis=1) > max(la0, la1))
                   | (np.nanmax(lat, axis=1) < min(la0, la1)))
    return ~outside


def _interp_pressure_tol(tol, options):
    """tol, with the log-pressure tolerance for Pres when heights are
    interpolated, and POSITION_ATOL for Lon: file longitudes in 0-360 (e.g.
    SABER) are wrapped by the loader before the gridder unwraps them again,
    so the last bits can differ (docs/validation.md; largest seen
    1.4e-13 degrees, SABER, 2026-12-04)."""
    if options.get("original_z"):
        return tol
    return {"Lon": ("atol", POSITION_ATOL), **tol, "Pres": ("rtol", LOG_PRESSURE_RTOL)}


def assert_same_as_matlab(got, want, tol=None):
    """Field-by-field comparison with a MATLAB output struct (as a dict).
    tol: {field: ("rtol" or "atol", value)}; other fields must be bit-identical."""
    tol = tol or {}
    # (TempErr, the providers' precision as temperature_uncertainty, is not in MATLAB)
    assert sorted(set(got) - {"TempErr"}) == sorted(want), "different fields"
    for name in want:
        if name == "OriginalFiles":
            want_files = [str(np.asarray(f).squeeze())
                          for f in np.asarray(want[name], dtype=object).ravel()]
            assert list(got[name]) == want_files, name
            continue
        g = np.asarray(got[name])
        w = np.asarray(want[name])
        assert g.shape == w.shape, f"{name}: shape {g.shape} vs MATLAB {w.shape}"
        np.testing.assert_array_equal(np.isnan(g), np.isnan(w), err_msg=name)
        if name in tol:
            kind, value = tol[name]
            rtol, atol = (value, 0) if kind == "rtol" else (0, value)
            np.testing.assert_allclose(g, w, rtol=rtol, atol=atol, err_msg=name)
        else:
            np.testing.assert_array_equal(g, w, err_msg=name)


GRID_OPTIONS = ("height_scale", "height_range", "interp_type", "extrapolate", "dx")


def _load(args, options):
    """The Python arrays to compare with MATLAB's output for options (the
    MATLAB test's options, in Python names; see the module docstring)."""
    options = dict(options)
    if options.pop("original_z", False):
        # MATLAB's OriginalZ clips the native levels to HeightRange, default [0 inf]
        options.setdefault("height_range", (0, np.inf))
        got, settings = _load_limb_arrays(*args, **_defaults(options))
        removed = np.logical_or.reduce(
            [mask for state, mask in settings["state_masks"].items()
             if states.state(state).group == "removed as bad"])
        got["Alt"] = np.where(removed, np.nan, got["Alt"])
        return got
    grid = {k: options.pop(k) for k in GRID_OPTIONS if k in options}
    box = {k: options.pop(k) for k in ("lat_range", "lon_range") if k in options}
    native, settings = _load_limb_arrays(*args, **_defaults(options))
    got, _ = _grid_arrays(native, settings["state_masks"],
                          _resolve({**grid, "dx": False}), settings["keep_outliers"])
    if box:
        lat_shape = np.shape(got["Lat"])  # (as the loader: not on the grid, kept)
        skip = [n for n, v in got.items() if isinstance(v, list)
                or (not isinstance(v, pd.DataFrame) and np.shape(v)[:2] != lat_shape)]
        keep = profiles_in_box(got["Lat"], got["Lon"], box.get("lat_range", (-90, 90)),
                               check_lon_range(box.get("lon_range", (-180, 180))))
        got = select_profiles(got, np.flatnonzero(keep), skip)
    if grid.get("dx"):
        got["dx"] = distance_to_previous(got["Lat"], got["Lon"], 0)
    return got


def _defaults(options):
    """Fill in the public function's defaults (the private layer needs them all)."""
    import inspect

    from atmosgw.curate.obs.limb import load_limb_sounders

    params = inspect.signature(load_limb_sounders).parameters
    full = {k: p.default for k, p in params.items()
            if p.default is not inspect.Parameter.empty}
    full.update(options)
    return full
