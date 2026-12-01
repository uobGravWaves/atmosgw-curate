"""
Load limb-sounder and other profile data in a common format.

Load temperature profiles from several instruments (ACE-FTS, GNSS radio
occultation, HIRDLS, MIPAS, MLS, SABER, SOFIE, the ALOMAR lidar; new code:
LIMS and ROMEX), Aeolus HLOS wind profiles (new code), from
planetary-wave-filtered versions of them, from the output of the Wright and
Hindley (2018) sampler (https://github.com/corwin365/Model-Sampling), or
from any files in the same MATLAB format ("Misc"), and return them on one
[profile x level] grid, by default interpolated to a common height scale,
with outliers removed.

Port of the MATLAB ``get_limbsounders`` (uobGravWaves/
MultiInstrumentFunctions, commit 78eef78), the group's own code. AIRS and
IASI, which the MATLAB function can also load, are loaded by
``load_nadir_sounders`` instead.

Inputs and outputs
------------------
``load_limb_sounders(time_range, instrument, **options)`` -> ``xarray.Dataset``

``time_range``: one time (that day) or two (start and end), as
``numpy.datetime64``, ISO strings or ``datetime`` objects. (Numbers are
refused: convert MATLAB datenums with
``atmosgw.curate.matlab_time.datenum_to_datetime``.) Strings must be real
dates: MATLAB-style carry-over such as "2022-01-34" is refused, with the date
it would mean in MATLAB (use ``matlab_time.make_datetime(2022, 1, 34)`` for
that).

``instrument``: ``"ACE"``, ``"GNSS"``, ``"HIRDLS"``, ``"MIPAS"``, ``"MLS"``,
``"SABER"``, ``"SOFIE"``, ``"ALOMAR"``, ``"LIMS"``, ``"ROMEX"``, ``"Aeolus"``,
``"Sampler"`` or ``"Misc"`` (any case). LIMS, ROMEX and Aeolus are new code
(no MATLAB equivalent): see their readers (``obs/_limb_lims.py``,
``obs/_limb_romex.py``, ``obs/_limb_aeolus.py``) for the files and the
choices made. Aeolus gives ``hlos_wind`` (and ``hlos_wind_uncertainty``,
``line_of_sight_azimuth``) instead of ``temperature``, product
"hlos_wind".
ALOMAR, a lidar at a fixed site, is also loaded by ``load_time_height`` as a
[time x level] series; here it gives a UserWarning saying so.

Options (type, default):

- ``original_z`` (bool, False): keep the original levels instead of
  interpolating to ``height_scale``.
- ``keep_outliers`` (bool, False): do not remove outliers (see Science).
- ``height_scale`` (array, km, None gives 18:0.5:60): heights to interpolate
  to.
- ``height_range`` ((min, max), km, (0, inf)): clips ``height_scale``, or the
  data if ``original_z``.
- ``lat_range`` ((min, max), (-90, 90)) and ``lon_range`` ((west, east),
  (-180, 180)): keep profiles with at least one level whose position is in
  both ranges (``profiles.in_box``); a ``lon_range`` whose first value is
  greater than its second crosses the dateline, e.g. (170, -170). Profiles
  with no position are not kept (Q12). ``lon_range`` may be in any
  convention, with any number of turns (e.g. (350, 370) is (-10, 10), (170,
  190) is (170, -170)); the box runs east from its first value, and one 360
  degrees or wider, e.g. (0, 360), is the whole globe.
- ``time_handling`` (str, "fuzzy"): "strict", "generous" or "fuzzy"; see below.
- ``verbose`` (bool, False): print progress.
- ``additional_vars`` (list of str, ()): extra variables to load, by their
  names in the files.
- ``date_warning`` (bool, True): warn if the instrument has no data for the
  dates asked for, if files looked for were not found or hold no data, and
  if the files read hold no profiles in the requested times (nothing else
  missing); False silences all of these (the attributes still record them).
- ``hindley_pws`` (bool, False): load the planetary-wave-filtered data instead
  of the raw data.
- ``ignore_non_modal`` (bool, False): pass through ``additional_vars`` that
  are not per point, profile or level, unprocessed.
- ``file_source`` (bool, False): also return ``source_profile``,
  ``source_file`` and ``original_files``.
- ``dx`` (bool, False): also return the distance from the previous profile at
  each level.
- ``misc_path`` (str or Path, None): folder of the files (Misc only).
- ``misc_identifier`` (str, ""): text in the file names before the date (Misc
  only).
- ``file_path`` (str or Path, None): read the instrument's files from this
  folder instead.
- ``interp_type`` (str, "linear"): interpolation method (see
  ``matlab_compat.interp1``). "pchip", "spline" and "makima" give values
  only where "linear" does (Q18; MATLAB's ``interp1`` extrapolates them by
  default): not beyond a profile's own values, nor across a level without a
  value; with ``extrapolate``, beyond the profile's heights where linear
  extrapolation from its two end values has one.
- ``extrapolate`` (bool, False): extrapolate beyond each profile's heights
  when interpolating (any method).
- ``sample_path`` (str or Path, None): folder of the sampler output (Sampler
  only): ``sampled_<datenum>.mat``, else netCDF output named
  ``*yyyydddd.nc`` (e.g. SWANS).
- ``sampled_from`` (str, None): names the model the data were sampled from
  (attribute ``sampled_from``; ``data`` "sampled"; ``origin`` "derived").
  Sampler output is always labelled so (``sampled_from`` "a model (not
  named)" if not given).
- ``aeolus_channel`` (str, "rayleigh"): Aeolus only: "rayleigh"
  (Rayleigh-clear observations) or "mie" (Mie-cloudy; the observation-type
  meanings are inferred from the files, UNVERIFIED).
- ``saber_files`` (str, "monthly"): SABER only: "monthly" (the monthly
  Temp_O3_H2O files) or "orbit" (the per-orbit Level 2A files, data folder
  kind "orbit"; new code, see ``obs/_limb_saber_orbit.py``). With the same
  events, the two give the same profiles, times and values; the orbit files
  also hold the levels at 155-158 km that the monthly files drop (without
  temperature), and variables the monthly files lack, available through
  ``additional_vars`` by their names in the files (per-event ones, e.g.
  ``mode``, repeated over levels). Variables with ``_top`` in the name, on a
  separate altitude grid (about 150-280 km), are refused. Not with
  ``hindley_pws``.
- ``saber_los`` (bool, False): SABER only (either ``saber_files``; not with
  ``hindley_pws``): adds ``line_of_sight_azimuth``, derived from the
  tangent-point track (new code, see ``obs/_saber_los.py``): degrees clockwise
  from north, 0-360, of the horizontal direction from the tangent point
  towards the satellite (as Aeolus's), one value per profile at the level
  nearest 35 km, repeated over its levels; NaN where fewer than 8 profiles
  lie within +-900 s along the track. It is found on all profiles read,
  including up to an hour beyond ``time_range`` (so profiles near its ends
  have full windows), before any selection or interpolation. A file read
  only for that padding (a neighbouring month, or day for the orbit files)
  and giving no profile in the range still appears in ``original_files`` /
  ``files_read`` and in the version checks. Accuracy
  against spacecraft positions: 0.18 degrees rms, 0.43 max (docs/validation.md).
  Also adds ``yaw_mode`` (int8, per profile, repeated over levels) from the
  same fit: 1 north-viewing (SABER looks left of the tangent track's
  direction of travel), -1 south-viewing (right), 0 undetermined.
- ``instrument_qc`` (bool, True): apply the provider's own screening where
  implemented: MLS, its data quality documents' temperature rules (v5.0x and
  v6.x; ``obs._limb_mls.screen``); SOFIE, the heights endorsed for
  scientific use (15-88 km, V1.3 data description); ROMEX, profiles the
  files mark ``is_bad``; Aeolus, observations with ``valid`` 0; values
  failing these are ``instrument_flag``, removed unless ``keep_outliers``.
  LIMS has no screening (its temperatures are not screened by the
  provider either). HIRDLS: values with
  negative precision, "most of the information comes from the a priori"
  (V7 data quality document, section I.2), are kept and marked
  ``a_priori_dominated`` (Q17); the same for MLS values with precision <= 0
  that pass the other MLS rules (where another rule fails too, that rule
  wins: removed; Q15). MLS: where a quality field is missing from
  a file, the other rules are applied and every value of that file is
  marked ``qc_incomplete`` (kept).
- ``mls_height`` (str, None): MLS only (None is "gph", or "pressure" with
  ``hindley_pws``): where the altitudes of the 55 levels come from. "gph": the
  geopotential height of the same day's ML2GPH file (product ``L2GP-GPH``,
  swath ``GPH``, the same version as the temperature file, the newest cycle),
  converted to geometric height above the geoid with a latitude-dependent
  gravity and radius (docs/theory/relations.md R4), so each profile has its
  own heights; a day with no usable ML2GPH file, and profiles whose GPH is
  all fill, get "hydrostatic" heights, with one warning and the record in
  ``altitude_source``. "hydrostatic": the thickness integrated from the
  temperature profile from 100 hPa, anchored there to the mean 100 hPa height
  of the ML2GPH product by month and latitude (a table in
  ``obs/_limb_mls_height.py``, linear in time between mid-months), converted
  the same way, through levels whose temperature fails the screening too;
  right vertical spacing, absolute heights uncertain by about 0.2 km (rms
  133 m). Every level with a product or temperature value has a height, so
  ``original_z`` keeps all 55 levels. "pressure":
  the heights of the standard-atmosphere pressure levels, the same for every
  profile (the only choice before this option). The default changes MLS
  heights by up to several km, and so MLS values on the height scale
  (docs/quirks.md Q23). With ``hindley_pws=True`` only "pressure" is possible
  (the planetary-wave files were made with it): the default becomes
  "pressure", and "gph" or "hydrostatic" is an error. With "gph" or
  "hydrostatic", a temperature that is present but has no height at all is
  ``instrument_flag`` (``instrument_qc``), or NaN (the point has no height,
  not a measured value) without it; a missing temperature stays ``missing``
  and is not bridged over on the height grid; the heights do not change which
  temperatures are kept. ``altitude_source`` (1 ML2GPH product, 2
  hydrostatic, 3 product at a point failing the MLS screening rules, 4
  hydrostatic through a temperature failing them) is added, per point like
  the other variables (NaN where the point has no value), and the attributes
  ``height_source``, ``gph_files_read`` and ``gph_files_not_found`` (days that
  fell back) record the choice.
- ``keep_duplicate_occultations`` (bool, False): GNSS: return every copy of
  an occultation present more than once in the files (from several
  processing centres) instead of one (see ``obs._limb_ace_gnss``).

``time_handling`` (both ends are included):

- ``"fuzzy"``: one time means its whole day; two times are used as given,
  except that an end at exactly midnight includes that whole day (so
  2010-01-01 to 2010-01-02 gives both days);
- ``"generous"``: whole days, from the start of the first day to the end of
  the day the end falls in;
- ``"strict"``: exactly the times given; one time selects only profiles at
  exactly that instant (with a warning if there are none).

"The end of a day" is 1e-8 day (about 1 ms) before the next midnight, as in
MATLAB.

Profiles are selected by their mean time, so profiles are never split.

**Output**: an ``xarray.Dataset`` with dimensions ``profile`` and ``level``
(and ``mode`` for ``temperature_pw``):

- ``latitude``: degrees north;
- ``longitude``: degrees east, in [-180, 180];
- ``time``: ``datetime64[us]``, to the nearest millisecond;
- ``altitude``: km (the height scale, unless ``original_z``);
- ``pressure``: hPa (estimated from height for some instruments; ACE and GNSS
  files give it in atm and Pa, and it is converted: Q9 in ``docs/quirks.md``);
- ``temperature``: K (not for PW data);
- ``temperature_residual``, ``temperature_pw`` (with ``mode``): K (PW data);
- ``source_profile``: 1-based profile number in its file (``file_source``);
- ``source_file``: 1-based index into ``original_files`` (``file_source``);
- ``original_files`` (dimension ``file``): file names (``file_source``),
  with ``original_file_version``, the version each states;
- ``dx``: km from the previous profile at the same level (``dx``);
- ``altitude_source`` (MLS with ``mls_height`` "gph" or "hydrostatic"): 1 where
  the point's height is the ML2GPH product's, 2 where integrated from
  temperature, 3 the product's at a point failing the MLS screening rules
  (a priori dominated, or outside 261-0.00046 hPa), 4 integrated through a
  temperature failing them; NaN where the point has no value.

All but ``original_files`` have dimensions (profile, level).

``additional_vars`` keep their names in the files. A 3-D one has a third
dimension ``<name>_dim2``. A MATLAB table (e.g. GNSS ``MetaData``) becomes
one variable per column, ``<name>_<column>``, along ``profile``. Variables
passed through by ``ignore_non_modal`` have their own dimensions
(``<name>_dim0`` ...), or none if they hold a single value. Missing values
are NaN (NaT for times). With no profiles, ``profile`` has length 0.

The output is in the common "profile" format, version 3
(``docs/design/data_formats.md``; check with ``data.validate(ds, "profile")``);
the values are as before the format was applied. Each data variable
(``temperature``, ``pressure``, ``temperature_residual``, ``temperature_pw``,
``hlos_wind``) has a state flag ``<name>_flag`` of the same dimensions
(``data.states``) and an ``origin`` attribute. States set: ``bad_geolocation``
(latitude or longitude out of range), ``outside_physical_range`` (temperature <
100 K, or > 400 K below 100 km), ``outside_requested_range`` (outside
``height_range``, with ``original_z``; interpolated data are only on the height
scale), ``instrument_flag`` (with ``instrument_qc``: MLS values failing its
data quality documents' rules, SOFIE heights outside 15-88 km, ROMEX ``is_bad``
profiles, Aeolus ``valid`` 0; Q15, Q17) and, kept with their values,
``a_priori_dominated`` (with ``instrument_qc``: HIRDLS values with negative
precision, MLS values with precision <= 0 that pass its other rules; Q15, Q17)
and ``qc_incomplete`` (MLS files missing a quality field).
File longitudes outside -180 to 360 are ``bad_geolocation`` before they are
wrapped, with ``original_z`` too (Q13). When interpolating, a height that
uses a file point with one of these states gets the state too (Q13). As in
MATLAB, a point removed for one variable is removed (and flagged) in all of
them. With ``keep_outliers`` the values are kept and the states still set.
Every other NaN is ``missing`` if it lies between the profile's first and
last value of that variable (a gap in what was measured, e.g. a fill
value), and ``no_observation`` otherwise (above or
below the profile, or padding between profiles of different lengths). With
``extrapolate``, points outside a profile's own heights are ``extrapolated``
(where they have a value).

``origin``: "retrieved", except "derived" for planetary-wave data, for
Sampler data and data loaded with ``sampled_from`` (from a model) and for
pressure estimated from height (always for Aeolus), and
"mixed" when only some of the pressures in the output are estimated (files
without pressure); values computed this way also have the ``derived`` state.
With no profiles, pressure counts as "retrieved". Data variables keep their
type (float64 from most readers; the profile format allows float32 or
float64).

Attributes of the Dataset, recording the load: ``format`` ("profile"),
``format_version`` (3), ``product`` ("temperature"; "hlos_wind" for Aeolus),
``characterisation``
(``<instrument>-<PRODUCT>-placeholder/0``, e.g.
``SABER-TEMPERATURE-placeholder/0``, ``Aeolus-HLOS_WIND-placeholder/0``,
until the characterisation packages exist), ``availability`` (optional
variables of the format not in the Dataset, and why: the three winds
``not_measured``, ALOMAR's ``not_in_files``; temperature ``not_measured``
for Aeolus and ``not_in_files`` for PW data), ``state_counts``
(points in each state, per variable), ``instrument``, ``data`` ("raw",
"preprocessed" (GNSS), "planetary-wave-filtered" or "sampled"),
``preprocessing`` (how the files were altered before loading, or ""),
``sampled_from`` (sampled data), ``aeolus_channel`` (Aeolus),
``saber_files`` (SABER), ``heights`` ("interpolated" or
"original"), ``time_range`` (as expanded by ``time_handling``), ``source``,
``atmosgw_curate_version``, ``options`` (the call's arguments as a JSON
string; infinities as "inf"), ``files_read`` (file names, comma-separated),
``source_versions`` (each data version the files state, with how many files
state it: SABER ``Data_Product_Version``, MLS and HIRDLS ``PGEVersion`` and
DOI, SOFIE ``DP_Version``, MIPAS L2 processing version, ACE and ALOMAR from
the file name, GNSS each centre's retrieval version, PW files their code
version; a warning if the files state different versions, except GNSS),
``files_not_found`` (dates, SABER months, ALOMAR years or Aeolus months
(yyyy-mm) that had no file; a warning is given, unless ``date_warning`` is
False), ``files_without_data`` (files read that hold no temperature, or
Aeolus wind, at all; warned; not recorded for SABER, ALOMAR or PW files)
and ``multiple_matches`` (each day for which more than one file matched,
with the one used; a warning is also given). All are text, so they survive
``to_netcdf``.

Attributes of the variables: ``units`` and ``standard_name`` or
``long_name``; ``source_variable``, the variable's name in the files; and
``comment`` where the values are more than read from the file (e.g.
"estimated from height with atmosphere.height_to_pressure ..." for pressure
from files without one, the HIRDLS geolocation correction, SOFIE's time
units, MLS and SOFIE screening; for ROMEX and Aeolus the screening rule
after "instrument_flag:"). With interpolation, ``altitude`` is the height
scale, and its comment names the file heights the data were interpolated
from.

Files: of several matching a day, the newest version in the names (MLS,
Q8; HIRDLS, SABER, SOFIE, MIPAS, Q19), else the first in search order, as
MATLAB (``docs/data_supply.md``).

MATLAB -> Python names: ``Lat`` latitude, ``Lon`` longitude, ``Time`` time,
``Temp`` temperature, ``Pres`` pressure, ``Alt`` altitude, ``Temp_Residual``
temperature_residual, ``Temp_PW`` temperature_pw, ``SourceProf``
source_profile, ``SourceFile`` source_file, ``OriginalFiles`` original_files,
``dx`` dx. Options: ``OriginalZ`` original_z, ``KeepOutliers`` keep_outliers,
``HeightScale`` height_scale, ``HeightRange`` height_range, ``LatRange``
lat_range, ``LonRange`` lon_range, ``TimeHandling`` 1/2/3 time_handling
"strict"/"generous"/"fuzzy", ``Verbose`` verbose (default now False),
``AdditionalVars`` additional_vars, ``DateWarning`` date_warning,
``GetHindleyPWs`` hindley_pws, ``IgnoreNonModal`` ignore_non_modal,
``FileSource`` file_source, ``dx`` dx, ``MiscInfo{1}``/``{2}`` misc_path/
misc_identifier, ``FilePath`` file_path, ``InterpType`` interp_type,
``ExtrapData`` extrapolate, ``SamplePath`` sample_path, ``MLSHeight``
mls_height ("gph", "hydrostatic" or "pressure"; ``AltSource`` altitude_source).

Data folders come from ``atmosgw.curate.paths.dataset_dir`` (see
``datasets.toml``).

Science
-------
- Interpolation to the height scale: each profile separately, in height,
  linear by default (``matlab_compat.interp1``); only levels with finite,
  distinct heights are used, and profiles with fewer than three are NaN.
  ``additional_vars`` whose values are all whole numbers (flags, counts) use
  nearest-neighbour instead. Longitudes are unwrapped along each profile
  before interpolating and wrapped back afterwards, so profiles crossing the
  dateline interpolate correctly; so are azimuths (Aeolus ``LOSAz``) in a
  profile crossing north, wrapped back to 0-360. Pressure is interpolated
  in log(pressure) [R3] (exact for an isothermal layer in geopotential
  height; in geometric height within about 5e-6 relative for 1 km levels), except with
  ``nearest``, ``next`` or ``previous``; pressures <= 0 become NaN. (Linear
  interpolation, as before 2026-11-25, overestimated it between levels: Q6
  in ``docs/quirks.md``.)
- Outliers (unless ``keep_outliers``) are set to NaN at that point in every
  variable: latitude outside [-90, 90] or longitude outside [-180, 180];
  height outside ``height_scale`` (when interpolating); temperature below
  100 K, or above 400 K below 100 km. When interpolating, the file's own
  points are checked first (Q13): a point failing a check is NaN in every
  variable but height, so every height interpolated from it is NaN too,
  with its state (``outside_physical_range`` or ``bad_geolocation``), rather
  than a plausible blend of good and bad values; then the interpolated
  values are checked again.
- Pressure, where a file has none, is estimated from height with
  ``atmosphere.height_to_pressure`` (U.S. Standard Atmosphere 1976 [R1]).

Origin
------
Port of ``get_limbsounders.m`` and its modules (uobGravWaves/
MultiInstrumentFunctions, commit 78eef78; C. Wright, with changes by Claude
on 2026-11-22), the group's own code. The fixes made since in both languages
(Q1-Q8 in ``docs/quirks.md``) are in the MATLAB commits of the reference used
for Validation.

Validation
----------
``tests/test_limb_matlab.py``: the private layer ``_load_limb_arrays``
(MATLAB names, datenum times), not the public Dataset, against every case of
the MATLAB reference outputs (``get_limbsounders_reference.mat``, 37 cases,
synthetic and real data, every instrument; made 2026-11-25 with MATLAB R2024b
Update 6 from MultiInstrumentFunctions@52518fc and MatlabFunctions@3b84a6b;
pinned by SHA-256 in the test). Bit-identical except in the last bits of
HIRDLS positions (geolocation trig), ``dx`` (haversine trig), times
converted from POSIX seconds (ALOMAR), and pressure or heights computed
through log and exp; each tolerance, and the largest difference seen, is in
the test's docstring. A by-hand sweep of 1,420 real-data calls at 0.3.4
(``tests/matlab/sweep/README.md``) compares the same layer.
``tests/test_limb_known.py``: the known-answer checks of the MATLAB test, on
synthetic files and real data. Full record: ``docs/validation.md`` in the
repository.

Status
------
Matched the MATLAB reference outputs up to 0.5.1; the later deliberate
changes are listed in ``docs/quirks.md`` (Q9-Q19), and how the MATLAB
comparison allows for them in Validation. First released in 0.1.0.
AI-ported (Claude) from the MATLAB. LIMS, ROMEX, Aeolus and the netCDF
sampler output are new code, checked as in ``docs/validation.md``. Checked
on 2026-11-25 by comparing its outputs with the MATLAB function's (SABER,
HIRDLS); the code has not been reviewed line by line.

Usage
-----
>>> from atmosgw.curate.obs import load_limb_sounders  # doctest: +SKIP
>>> ds = load_limb_sounders("2007-01-01", "SABER")  # doctest: +SKIP
>>> ds.temperature.isel(level=0)  # doctest: +SKIP

Change log
----------
2026/11/24 [Claude] initial version: core, ACE/GNSS/Misc, PW and Sampler readers
2026/11/24 [Claude] added HIRDLS, SABER, MLS, MIPAS, SOFIE and ALOMAR readers
2026/11/25 [Claude] verbose: a progress line for each variable interpolated
2026/11/25 [Claude] source indices not interpolated unless file_source (faster)
2026/11/25 [Claude] status: checked; released in 0.1.0
2026/11/25 [Claude] shared helpers moved to obs/_common.py (outputs unchanged)
2026/11/25 [Claude] output in the profile format: state flags, origins, attributes
2026/11/25 [Claude] states: estimated pressure marked per point; extrapolated
2026/11/25 [Claude] states: missing (gaps inside a profile) vs no_observation
2026/11/25 [Claude] preprocessing attribute (GNSS files pre-interpolated); shared
  warning and attributes
2026/11/25 [Claude] pressure interpolated in log(pressure), not linearly (Q6)
2026/11/25 [Claude] height <-> pressure: U.S. Standard Atmosphere 1976 (Q1-Q3)
2026/11/25 [Claude] MLS: newest version if several match a day (Q8); warn on duplicates
2026/11/25 [Claude] attributes: version, options, files read/not found, variable sources
2026/11/25 [Claude] clearer error for dates that do not exist (e.g. "2022-01-34")
2026/11/25 [Claude] less memory (about -35% peak): fewer copies; outputs unchanged
2026/11/26 [Claude] ALOMAR: warning pointing to load_time_height (outputs unchanged)
2026/11/26 [Claude] docstring: Validation updated to the current MATLAB reference
2026/11/26 [Claude] instrument_qc: MLS data quality document screening (Q15)
2026/11/26 [Claude] boxes on valid positions, dateline boxes (Q12); extras may not
  replace output names; file points screened before interpolating (Q13)
2026/11/26 [Claude] source_versions attribute, original_file_version, mixed-version
  warning
2026/11/26 [Claude] ACE/GNSS pressure to hPa; GNSS fills, times, positions, one copy
  per occultation (Q9-Q11; keep_duplicate_occultations)
2026/11/26 [Claude] lon_range in any longitude convention (any number of turns)
2026/11/26 [Claude] pchip/spline/makima: no extrapolation or bridging of gaps (Q18);
  warning when no data lie in the requested times
2026/11/27 [Claude] LIMS, ROMEX, Aeolus (HLOS winds, profile format v2); sampled_from
2026/11/27 [Claude] profile format v3 (winds listed); newest file version (Q19)
2026/11/28 [Claude] review: azimuths interpolated on the circle; MLS qc_incomplete;
  original_z marks raw longitudes outside -180..360 bad (Q13)
2026/11/29 [Claude] SABER: saber_files="orbit" (per-orbit Level 2A files)
2026/11/29 [Claude] SABER: saber_los=True (line_of_sight_azimuth from the tangent track)
2026/12/01 [Claude] MLS: mls_height "gph" (default), "hydrostatic", "pressure" (Q23)

"""

import math
import os
import warnings

import numpy as np
import pandas as pd
import xarray as xr

from atmosgw.curate.data import states
from atmosgw.curate.data.formats import FORMATS, WIND_NAMES
from atmosgw.curate.geodesy import haversine
from atmosgw.curate.matlab_compat import unwrap_rows, wrap_to_pi
from atmosgw.curate.matlab_time import datenum, datenum_to_datetime
from atmosgw.curate.obs import (
    _limb_ace_gnss,
    _limb_aeolus,
    _limb_alomar,
    _limb_hirdls,
    _limb_lims,
    _limb_mipas,
    _limb_mls,
    _limb_mls_height,
    _limb_pwdata,
    _limb_romex,
    _limb_saber,
    _limb_saber_orbit,
    _limb_sampler,
    _limb_sofie,
    _saber_los,
)
from atmosgw.curate.obs._common import (
    COORD_ATTRS,
    check_additional_vars,
    check_flags,
    check_lon_range,
    check_time_handling,
    day_label,
    expand_time_range,
    file_versions,
    find_instrument,
    load_attrs,
    outside_physical_range,
    record,
    record_attrs,
    to_datenums,
    warn_if_no_data,
    warn_if_nothing_in_range,
    warn_missing_files,
    warn_mixed_versions,
    warn_multiple_matches,
)
from atmosgw.curate.obs._limb_tools import ESTIMATED_PRES
from atmosgw.curate.paths import dataset_dir
from atmosgw.curate.profiles import (
    clip_to_height_range,
    interpolate_profiles,
    interpolation_plan,
    mask_points,
    profiles_in_box,
    select_profiles,
)

SABER_FILES = ("monthly", "orbit")  # the choices of saber_files
_FAR = datenum(9999, 999, 999)  # "still running" in the MATLAB table
_PIECEWISE = ("linear", "nearest", "next", "previous")  # (the others: pchip ...)
_ANGLES = ("LOSAz",)  # azimuths in degrees, interpolated on the circle
# reader masks of qualified states (values kept): reader name -> state
_READER_QUALIFIED = {"APrioriDominated": "a_priori_dominated",
                     "QcIncomplete": "qc_incomplete"}

# instruments, with the dates and heights they have data for, and their reader
# (None: not ported; every instrument has a reader now). Heights are for
# information only, as in MATLAB.
INSTRUMENTS = {
    "ACE": {"time_range": (datenum(2004, 1, 35), _FAR), "height_range": (18, 125),
            "reader": _limb_ace_gnss},
    "Aeolus": {"time_range": (datenum(2018, 9, 1), datenum(2023, 5, 2)),
               "height_range": (0, 30), "reader": _limb_aeolus,
               # (winds, not temperature: the main variables and the product)
               "variables": ("HLOS", "HLOSErr", "LOSAz"), "product": "hlos_wind"},
    "ALOMAR": {"time_range": (datenum(2003, 1, 1), _FAR), "height_range": (0, 80),
               "reader": _limb_alomar},
    "GNSS": {"time_range": (datenum(2000, 1, 1), _FAR), "height_range": (0, 40),
             "reader": _limb_ace_gnss,
             # (confirmed 2026-11-25: the files are not the provider's raw data)
             "preprocessing": "files pre-interpolated to a fixed height grid by C. "
                              "Wright, to reduce their size; positions are missing "
                              "at some levels"},
    "HIRDLS": {"time_range": (datenum(2005, 1, 29), datenum(2008, 1, 77)),
               "height_range": (0, 80), "reader": _limb_hirdls},
    "LIMS": {"time_range": (datenum(1978, 10, 25), datenum(1979, 5, 28)),
             "height_range": (0, 80), "reader": _limb_lims},
    "MIPAS": {"time_range": (datenum(2002, 7, 2), datenum(2012, 4, 8)),
              "height_range": (0, 80), "reader": _limb_mipas},
    "MLS": {"time_range": (datenum(2004, 1, 275), _FAR), "height_range": (0, 100),
            "reader": _limb_mls},
    "ROMEX": {"time_range": (datenum(2022, 9, 1), datenum(2022, 11, 30)),
              "height_range": (10, 60), "reader": _limb_romex},
    "SABER": {"time_range": (datenum(2002, 1, 1), _FAR), "height_range": (0, 120),
              "reader": _limb_saber},
    "SOFIE": {"time_range": (datenum(2007, 1, 135), _FAR), "height_range": (10, 110),
              "reader": _limb_sofie},
    "Sampler": {"time_range": (-_FAR, _FAR), "height_range": (-9999, 9999),
                "reader": _limb_sampler},
    "Misc": {"time_range": (-_FAR, _FAR), "height_range": (-9999, 9999),
             "reader": _limb_ace_gnss},
}

# MATLAB variable names (used inside) -> output names
OUTPUT_NAMES = {
    "Lat": "latitude", "Lon": "longitude", "Time": "time", "Temp": "temperature",
    "Pres": "pressure", "Alt": "altitude", "Temp_Residual": "temperature_residual",
    "Temp_PW": "temperature_pw", "SourceProf": "source_profile",
    "SourceFile": "source_file", "OriginalFiles": "original_files", "dx": "dx",
    "HLOS": "hlos_wind", "HLOSErr": "hlos_wind_uncertainty",
    "LOSAz": "line_of_sight_azimuth", "YawMode": "yaw_mode",
    "AltSource": "altitude_source",
}

# the data variables of the profile format (each gets a state flag)
_DATA_VARIABLES = ("temperature", "pressure", "temperature_residual",
                   "temperature_pw", "hlos_wind")
# product name, for the attributes (proposal: one product, temperature
# profiles, for every limb instrument)
_PRODUCT = "temperature"

_ATTRS = {
    **{k: COORD_ATTRS[k] for k in ("latitude", "longitude", "time")},
    "temperature": {"units": "K", "standard_name": "air_temperature"},
    "temperature_residual": {"units": "K",
                             "long_name": "temperature minus planetary waves"},
    "temperature_pw": {"units": "K", "long_name": "planetary-wave temperature"},
    "hlos_wind": {"units": "m s-1", "long_name": "horizontal line-of-sight wind",
                  "sign_convention": _limb_aeolus.SIGN_CONVENTION},
    "hlos_wind_uncertainty": {
        "units": "m s-1", "long_name": "uncertainty of hlos_wind",
        "comment": "the provider's HLOS error estimate, as distributed (the kind "
                   "of uncertainty is not stated in the files)"},
    "line_of_sight_azimuth": {"units": "degree",
                              "long_name": "azimuth of the line of sight, as in "
                                           "the files"},
    "pressure": {"units": "hPa", "standard_name": "air_pressure"},
    "altitude": COORD_ATTRS["altitude"],
    "altitude_source": {
        "long_name": "where the point's height comes from (MLS mls_height): "
                     "1 ML2GPH product, 2 hydrostatic from temperature, 3 ML2GPH "
                     "product at a point failing the screening rules, 4 hydrostatic "
                     "through a temperature failing them"},
    "source_profile": {"long_name": "profile number in the source file (1-based)"},
    "source_file": {"long_name": "index into original_files (1-based)"},
    "dx": {"units": "km",
           "long_name": "great-circle distance from the previous profile, same level"},
}


def load_limb_sounders(
    time_range,
    instrument,
    *,
    original_z=False,
    keep_outliers=False,
    height_scale=None,
    height_range=(0, np.inf),
    lat_range=(-90, 90),
    lon_range=(-180, 180),
    time_handling="fuzzy",
    verbose=False,
    additional_vars=(),
    date_warning=True,
    hindley_pws=False,
    ignore_non_modal=False,
    file_source=False,
    dx=False,
    misc_path=None,
    misc_identifier="",
    file_path=None,
    interp_type="linear",
    extrapolate=False,
    sample_path=None,
    keep_duplicate_occultations=False,
    instrument_qc=True,
    aeolus_channel="rayleigh",
    saber_files="monthly",
    saber_los=False,
    sampled_from=None,
    mls_height=None,
):
    # (the module docstring, so that help(load_limb_sounders) shows it all)
    options = {k: v for k, v in locals().items() if k not in ("time_range",
                                                              "instrument")}
    call = {"time_range": time_range, "instrument": instrument, **options}
    if isinstance(instrument, str) and instrument.lower() == "alomar":
        warnings.warn(
            "ALOMAR is a lidar at a fixed site: load_time_height(time_range, "
            "'ALOMAR') gives it as a [time x level] series in the time_height "
            "format. load_limb_sounders still loads it as profiles, as MATLAB's "
            "get_limbsounders.",
            UserWarning, stacklevel=2,
        )
    data, settings = _load_limb_arrays(time_range, instrument, **options)
    return _to_dataset(data, settings, call)


def _load_limb_arrays(time_range, instrument, **options):
    """
    The MATLAB get_limbsounders, step for step: returns (data, settings).

    data is a dict of NumPy arrays with the MATLAB names (Lat, Temp, ...) and
    times as datenums, as MATLAB's output struct. Used by load_limb_sounders
    and compared directly with the MATLAB reference outputs by the tests.
    """
    settings, inst_info, reader = _prepare(time_range, instrument, options)
    verbose = settings["verbose"]
    height_scale = settings["height_scale"]

    # loading: instrument-specific, see the reader modules
    if verbose:
        print("--> Loading data")
    if settings["hindley_pws"]:
        var_names = ["Lat", "Lon", "Time", "Temp_Residual", "Temp_PW", "Pres", "Alt",
                     "SourceProf", "SourceFile"]
    else:
        # (the instrument's main variables: temperature, except for Aeolus winds)
        main = INSTRUMENTS[settings["instrument_name"]].get("variables", ("Temp",))
        var_names = ["Lat", "Lon", "Time", *main, "Pres", "Alt", "SourceProf",
                     "SourceFile"]
    # source indices are made only if asked for (MATLAB makes them, interpolates
    # them and drops them at the end; the other results are the same)
    if not settings["file_source"]:
        var_names = [name for name in var_names
                     if name not in ("SourceProf", "SourceFile")]
    var_names = var_names + list(settings["additional_vars"])
    # which pressures the reader estimated from height, point by point (for the
    # output's data states; not in the MATLAB, so taken out of data at the end)
    if "Pres" in var_names and reader in (_limb_ace_gnss, _limb_pwdata, _limb_aeolus):
        var_names = var_names + ["PresEstimated"]
    # the provider's own screening (MLS: its data quality document), point by
    # point, for the instrument_flag state (taken out of data below)
    # (MLS: its data quality document; SOFIE: the endorsed heights; HIRDLS:
    # values dominated by the a priori, kept but marked)
    if settings["instrument_qc"] and reader in (_limb_mls, _limb_sofie, _limb_aeolus,
                                                 _limb_romex):
        var_names = var_names + ["InstrumentBad"]
    if settings["instrument_qc"] and reader in (_limb_hirdls, _limb_mls):
        var_names = var_names + ["APrioriDominated"]
    if settings["instrument_qc"] and reader is _limb_mls:
        var_names = var_names + ["QcIncomplete"]
    # MLS heights from the GPH product or the temperature: where each came from
    if reader is _limb_mls and settings["mls_height"] != "pressure":
        var_names = var_names + ["AltSource"]
    # saber_los: the azimuth needs each profile's neighbours along the track, so
    # profiles up to PAD_DAYS beyond the requested times are read, and the
    # azimuth is found on all of them before any selection (the selections below
    # then carry it with the profiles; the readers read the extra day if needed)
    read_settings = settings
    if settings["saber_los"]:
        low, high = min(settings["time_range"]), max(settings["time_range"])
        read_settings = dict(settings, time_range=(low - _saber_los.PAD_DAYS,
                                                   high + _saber_los.PAD_DAYS))
    data, file_list = reader.load(read_settings, inst_info, var_names)
    los = None  # (azimuth and yaw mode per profile, kept in step with the profiles)
    if settings["saber_los"]:
        _drop_padding_reports(inst_info, settings, reader)
        los = _saber_los.saber_los_profiles(data["Lat"], data["Lon"], data["Alt"],
                                            data["Time"])
    settings["record"] = record(inst_info)
    settings["files_read"] = list(file_list)
    warn_multiple_matches(settings, stacklevel=3)
    _limb_mls_height.warn_fallback(settings, stacklevel=3)
    # (GNSS files always hold several centres' versions; Misc and Sampler none)
    warn_mixed_versions(settings, stacklevel=3, exempt=("GNSS", "Misc", "Sampler"))
    warn_missing_files(settings, stacklevel=3)

    # variables not on the [profiles x levels] grid of Lat are left untouched
    # (only if ignore_non_modal; otherwise the readers have already refused them)
    skip = []
    if settings["ignore_non_modal"]:
        lat_shape = np.shape(data["Lat"])
        skip = [name for name, value in data.items()
                if not isinstance(value, pd.DataFrame)
                and np.shape(value)[:2] != lat_shape]

    # time range, by the mean time of each profile so profiles are not split
    mean_time = _nanmean_rows(data["Time"])
    keep = (mean_time >= settings["time_range"][0]) & (
        mean_time <= settings["time_range"][1])
    if not keep.all():  # (all kept: nothing to do, and no copy of everything)
        data = select_profiles(data, np.flatnonzero(keep), skip)
        if los is not None:
            los = tuple(x[keep] for x in los)
    span = None
    if np.any(np.isfinite(mean_time)):
        span = tuple(str(datenum_to_datetime(t, "ms"))[:19] for t in
                     (np.nanmin(mean_time), np.nanmax(mean_time)))
    warn_if_nothing_in_range(settings, int(keep.sum()), stacklevel=3, span=span)

    if (settings["scalar_time"] and settings["time_handling"] == "strict"
            and np.shape(data["Time"])[0] == 0):
        warnings.warn(
            "A single time_range value with time_handling='strict' selects only "
            "profiles at exactly that instant, and none were found. Use "
            "time_handling 'generous' or 'fuzzy' (default) to get the whole day.",
            stacklevel=3,
        )

    # (the ALOMAR reader always makes source indices: dropped here if not asked for)
    if not settings["file_source"]:
        data.pop("SourceProf", None)
        data.pop("SourceFile", None)

    instrument_bad = data.pop("InstrumentBad", None)
    # qualified states marked by the readers (values kept): {state: mask}
    qualified = {state: np.asarray(data.pop(name), dtype=float) > 0.5
                 for name, state in _READER_QUALIFIED.items() if name in data}
    var_names = [name for name in var_names
                 if name != "InstrumentBad" and name not in _READER_QUALIFIED]
    if instrument_bad is not None:
        instrument_bad = np.asarray(instrument_bad, dtype=float) > 0.5
    contributed = {}
    plan = None
    if not settings["original_z"]:
        # the height-only part of the interpolation, once for every variable
        # (the same arithmetic as computing it per variable: identical results)
        plan = interpolation_plan(data["Alt"], height_scale)
        # screen the file's own points first (Q13): a point failing the checks
        # below is NaN in every variable but height (so it is not bridged
        # over), and the heights it reaches when interpolated get its state
        native = _native_bad(data, instrument_bad)
        # (pchip, spline and makima give values only where linear
        # interpolation does (Q18), so their states are spread linearly; with
        # keep_outliers, the influence of a kept bad point beyond its
        # neighbouring levels is not marked: pchip's reaches 2 intervals,
        # makima's 3, spline's the whole profile)
        method = settings["interp_type"].lower()
        reach = method if method in _PIECEWISE else "linear"
        extrap = True if settings["extrapolate"] else None
        for state, mask in native.items():
            if mask.any():
                spread = interpolate_profiles(data["Alt"], mask.astype(float),
                                              height_scale, reach, extrap, plan)
                contributed[state] = np.nan_to_num(spread) != 0
        # qualified states (values kept): marked wherever such a point
        # contributes, spread as the no-value states are
        for state, mask in qualified.items():
            if mask.any():
                spread = interpolate_profiles(data["Alt"], mask.astype(float),
                                              height_scale, reach, extrap, plan)
                contributed[state] = np.nan_to_num(spread) != 0
        if any(m.any() for m in native.values()) and not settings["keep_outliers"]:
            # (extras keep their values here: they may be interpolated by
            # another method; they are removed with the others below)
            data = mask_points(data, np.logical_or.reduce(list(native.values())),
                               list(skip) + ["Alt"]
                               + list(settings["additional_vars"]), copy=False)

        # unwrap longitudes along each profile (finite values only), so that
        # interpolation is safe across the dateline
        lon = unwrap_rows(np.deg2rad(np.asarray(data["Lon"], dtype=float)))

        if verbose:
            print("----> Interpolating to output z")
        extrap = True if settings["extrapolate"] else None
        # heights outside each profile's own heights: extrapolated (data state)
        extrapolated = None
        if settings["extrapolate"] and np.size(data["Alt"]):
            alt_in = np.asarray(data["Alt"], dtype=float)
            with warnings.catch_warnings():  # (all-NaN profiles: no extrapolation)
                warnings.simplefilter("ignore", RuntimeWarning)
                low, high = np.nanmin(alt_in, axis=1), np.nanmax(alt_in, axis=1)
            extrapolated = ((height_scale[None, :] < low[:, None])
                            | (height_scale[None, :] > high[:, None]))
        # (only for progress messages: the variables interpolated below)
        n_interp = sum(name not in ("Alt", "PresEstimated") and name not in skip
                       and not isinstance(data[name], pd.DataFrame)
                       for name in var_names)
        done = 0
        new = {}
        # azimuths (degrees, 0-360): profiles crossing north unwrapped, so
        # 359 and 1 interpolate to 0, not 180 (Aeolus files held: 99.7-260.3
        # degrees, none cross); wrapped back below
        crossing = {}
        for name in _ANGLES:
            if name in var_names and name not in skip:
                data[name], crossing[name] = _unwrap_crossing_rows(data[name])
        for name in var_names:
            value = lon if name == "Lon" else data[name]
            if name in skip:
                new[name] = value
            elif name == "Alt":
                new["Alt"] = np.tile(height_scale, (np.shape(new["Lat"])[0], 1))
            elif isinstance(value, pd.DataFrame):
                new[name] = value
            else:
                if name != "PresEstimated":
                    done += 1
                if verbose and name != "PresEstimated":
                    print(f"------> {name} ({done} of {n_interp})", flush=True)
                method = settings["interp_type"]
                if ((name in settings["additional_vars"] or name == "AltSource")
                        and _is_whole_numbers(value)):
                    method = "nearest"  # flags and counts keep valid values
                # pressure in log(pressure) [R3], except for methods that only
                # pick existing values; pressures <= 0 have no log: NaN
                log_pres = name == "Pres" and method.lower() not in (
                    "nearest", "next", "previous")
                if log_pres:
                    value = np.asarray(value)  # (keeps float32 as MATLAB)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        value = np.log(np.where(value > 0, value, np.nan))
                new[name] = interpolate_profiles(
                    data["Alt"], value, height_scale, method, extrap, plan
                )
                if method.lower() not in _PIECEWISE:
                    # pchip, spline and makima: values only where linear
                    # interpolation gives one (Q18): not beyond a variable's
                    # own finite values unless extrapolate (MATLAB's interp1
                    # extrapolates them by default), and not across a level
                    # with no value (they drop NaN samples and bridge it)
                    linear = interpolate_profiles(data["Alt"], value, height_scale,
                                                  "linear", extrap, plan)
                    new[name] = np.where(np.isnan(linear), np.nan, new[name])
                if log_pres:
                    new[name] = np.exp(new[name])
            # free each input once done (memory); heights are needed to the end
            if name != "Alt":
                data.pop(name, None)
            if name == "Lon":
                lon = None
            value = None
        data = new
        data["Lon"] = np.rad2deg(wrap_to_pi(data["Lon"]))
        for name, rows in crossing.items():
            if rows.any():
                data[name][rows] = np.mod(data[name][rows], 360.0)
    else:
        # clip to the height range: NaN outside it, then drop empty levels
        # (the points set to NaN are recorded for the data states, on the
        # levels kept, as clip_to_height_range chooses them)
        alt = np.asarray(data["Alt"])
        with np.errstate(invalid="ignore"):
            outside = ((alt < min(settings["height_range"]))
                       | (alt > max(settings["height_range"])))
        levels = np.flatnonzero(np.any(np.isfinite(alt) & ~outside, axis=0))
        outside_requested = outside[:, levels]
        # raw positions out of range, as Q13 (before longitudes are wrapped
        # below, which made -200 160; decided 2026-11-28)
        contributed["bad_geolocation"] = _native_bad(data)["bad_geolocation"][:, levels]
        if instrument_bad is not None:  # (on the levels kept)
            contributed["instrument_flag"] = instrument_bad[:, levels]
        for state, mask in qualified.items():
            contributed[state] = mask[:, levels]
        data = clip_to_height_range(data, data["Alt"], settings["height_range"], skip,
                                    copy=False)  # (in place: memory)

    # longitudes into [-180, 180]
    lon = np.array(data["Lon"], dtype=float)
    lon[lon > 180] = lon[lon > 180] - 360
    lon[lon < -180] = lon[lon < -180] + 360
    data["Lon"] = lon

    if verbose:
        print("--> Postprocessing")

    # why points are bad (data states, recorded with keep_outliers too)
    masks = _find_outliers(data, settings)
    for state, reached in contributed.items():  # (from the file's own points)
        masks[state] = masks[state] | reached if state in masks else reached
    bad = (masks["bad_geolocation"] | masks["outside_requested_range"]
           | masks["outside_physical_range"]
           | masks.get("instrument_flag", np.zeros_like(masks["bad_geolocation"])))
    if settings["original_z"]:  # (already NaN: clipped above)
        masks["outside_requested_range"] = outside_requested
    elif extrapolated is not None:
        masks["extrapolated"] = extrapolated
    if not settings["keep_outliers"]:
        data = mask_points(data, bad, skip, copy=False)  # (in place: memory)
        if verbose:
            print("----> Outliers removed")

    lat_range, lon_range = settings["lat_range"], settings["lon_range"]
    if (min(lat_range) != -90 or max(lat_range) != 90
            or min(lon_range) != -180 or max(lon_range) != 180):
        keep = profiles_in_box(data["Lat"], data["Lon"], lat_range, lon_range)
        data = select_profiles(data, np.flatnonzero(keep), skip)
        masks = select_profiles(masks, np.flatnonzero(keep))
        if los is not None:
            los = tuple(x[keep] for x in los)
        if verbose:
            print("----> Geographically filtered")

    if los is not None:  # (one value per profile: repeated over the levels)
        n_levels = np.shape(data["Lat"])[1]
        data["LOSAz"] = np.repeat(los[0][:, None], n_levels, axis=1)
        data["YawMode"] = np.repeat(los[1][:, None], n_levels, axis=1)

    if settings["file_source"]:
        data["OriginalFiles"] = list(file_list)

    if settings["dx"]:
        lat, lon = np.asarray(data["Lat"]), np.asarray(data["Lon"])
        distance = np.full(lat.shape, np.nan)
        if lat.shape[0] > 1:
            distance[1:] = haversine(lat[:-1], lon[:-1], lat[1:], lon[1:])
        data["dx"] = distance
        if verbose:
            print("----> Pair distances computed")

    settings["state_masks"] = masks  # (for the output's data states)
    estimated = data.pop("PresEstimated", None)
    settings["pres_estimated"] = (None if estimated is None else
                                  np.asarray(estimated, dtype=float) > 0.5)
    return data, settings


# supporting functions


def _prepare(time_range, instrument, options):
    """Check the arguments; return (settings, inst_info, reader)."""
    check_flags(options, ("original_z", "keep_outliers", "verbose", "date_warning",
                          "hindley_pws", "ignore_non_modal", "file_source", "dx",
                          "extrapolate", "keep_duplicate_occultations",
                          "instrument_qc", "saber_los"))
    check_time_handling(options)
    # (extras may not replace the loader's own variables: MATLAB names, output
    # names and flags, or the internal PresEstimated)
    reserved = (set(OUTPUT_NAMES) | set(OUTPUT_NAMES.values())
                | {"PresEstimated", "InstrumentBad", *_READER_QUALIFIED}
                | {f"{n}_uncertainty" for n in _DATA_VARIABLES})
    additional = check_additional_vars(options, reserved)

    # instrument: exact name, any case
    name = find_instrument(instrument, INSTRUMENTS,
                           " (for AIRS and IASI use load_nadir_sounders)")
    info = INSTRUMENTS[name]
    channel = str(options.get("aeolus_channel") or "rayleigh").lower()
    if channel not in _limb_aeolus.CHANNELS:
        raise ValueError(f"aeolus_channel must be one of "
                         f"{', '.join(_limb_aeolus.CHANNELS)}, not {channel!r}.")
    files_kind = str(options.get("saber_files") or "monthly").lower()
    if files_kind not in SABER_FILES:
        raise ValueError(f"saber_files must be one of {', '.join(SABER_FILES)}, "
                         f"not {options.get('saber_files')!r}.")
    if files_kind == "orbit":
        if name != "SABER":
            raise ValueError("saber_files='orbit' is for SABER only, not "
                             f"{name}.")
        if options["hindley_pws"]:
            raise ValueError("saber_files='orbit' cannot be combined with "
                             "hindley_pws=True (the planetary-wave files are "
                             "monthly).")
        _limb_saber_orbit.check_additional_vars(additional)
    if options["saber_los"]:
        if name != "SABER":
            raise ValueError(f"saber_los=True is for SABER only, not {name}.")
        if options["hindley_pws"]:
            raise ValueError("saber_los=True cannot be combined with "
                             "hindley_pws=True (the planetary-wave files are "
                             "monthly and hold no tangent-point track).")
    sampled_from = options.get("sampled_from")
    if sampled_from is not None and not isinstance(sampled_from, str):
        raise TypeError("sampled_from must be text naming the model, or None.")
    mls_height = options.get("mls_height")
    if mls_height is not None:
        if (not isinstance(mls_height, str)
                or mls_height.lower() not in _limb_mls_height.HEIGHT_MODES):
            raise ValueError(f"mls_height must be one of "
                             f"{', '.join(_limb_mls_height.HEIGHT_MODES)} (or None), "
                             f"not {mls_height!r}.")
        mls_height = mls_height.lower()
        if name != "MLS":
            raise ValueError(f"mls_height is for MLS only, not {name}.")
    if options["hindley_pws"]:
        if mls_height in ("gph", "hydrostatic"):
            raise ValueError(f"mls_height={mls_height!r} cannot be combined with "
                             "hindley_pws=True (the planetary-wave files were made "
                             "with heights from pressure: use 'pressure').")
        mls_height = "pressure"
    elif mls_height is None:
        mls_height = "gph"

    # heights
    if options["height_scale"] is None:
        height_scale = np.arange(18, 60.5, 0.5)
        if name == "Aeolus" and not options["original_z"]:
            warnings.warn(
                "Aeolus winds lie mostly below 18 km, the bottom of the default "
                "height_scale (18 to 60 km): pass height_scale (e.g. "
                "np.arange(0, 25.5, 0.5)) or original_z=True to keep them.",
                UserWarning, stacklevel=4)
    else:
        height_scale = np.asarray(options["height_scale"], dtype=float).ravel()
    for label, values in (("height_scale", height_scale),
                          ("height_range", options["height_range"])):
        if not np.all(np.asarray(values, dtype=float) >= 0):
            raise ValueError(f"{label} must be >= 0.")
    height_range = tuple(float(h) for h in options["height_range"])
    full_scale = height_scale
    height_scale = height_scale[(height_scale >= min(height_range))
                                & (height_scale <= max(height_range))]
    if not options["original_z"] and height_scale.size == 0:
        raise ValueError(
            f"height_range {height_range} leaves no heights of the height scale "
            f"({full_scale.min():g} to {full_scale.max():g} km): widen it, or give "
            "height_scale (or original_z=True).")
    lat_range = tuple(float(x) for x in options["lat_range"])
    if not all(-90 <= x <= 90 for x in lat_range):
        raise ValueError("lat_range must be within [-90, 90].")
    lon_range = check_lon_range(options["lon_range"])  # (any convention)

    # times: datenums inside, so the MATLAB time rules apply exactly
    raw = to_datenums(time_range)
    # (LIMS, from 1978-10-25, is the one instrument with data before 1979)
    earliest = info["time_range"][0] if name == "LIMS" else datenum(1979, 1, 1)
    if np.any(raw < earliest):
        raise ValueError("time_range must be in the satellite era (1979 or later; "
                         "LIMS from 1978-10-25).")
    if options["date_warning"]:
        warn_if_no_data(raw, name, info["time_range"], stacklevel=3)
    expanded, scalar = expand_time_range(raw, options["time_handling"])

    settings = dict(options, instrument=name, instrument_name=name,
                    aeolus_channel=channel, saber_files=files_kind,
                    sampled_from=sampled_from, mls_height=mls_height,
                    time_range=expanded, scalar_time=scalar,
                    height_scale=height_scale, height_range=height_range,
                    lat_range=lat_range, lon_range=lon_range,
                    additional_vars=list(additional))

    # where the files are
    inst_info = {"path": "", "identifier": "", "inst": name}
    reader = info["reader"]
    # (with file_path given, the data root is not needed, so is not looked up)
    if name not in ("Misc", "Sampler") and options["file_path"] is None:
        kind = ("pws" if options["hindley_pws"]
                else "orbit" if files_kind == "orbit" else "raw")
        try:
            inst_info["path"] = str(dataset_dir(name, kind, must_exist=False))
        except KeyError as error:
            raise ValueError(f"No {kind} data are defined for {name}.") from error
    if files_kind == "orbit":
        reader = _limb_saber_orbit
    if options["hindley_pws"]:
        settings["instrument"] = "HindleyPWs"
        reader = _limb_pwdata
    if name == "Misc":
        if options["misc_path"] is None:
            raise ValueError("instrument 'Misc' needs misc_path (and usually "
                             "misc_identifier).")
        inst_info["path"] = str(options["misc_path"])
        inst_info["identifier"] = options["misc_identifier"]
    if options["file_path"] is not None:
        inst_info["path"] = str(options["file_path"])
    if reader is None:
        raise NotImplementedError(f"The {name} reader is not ported yet.")
    # a folder that does not exist is a set-up fault, not an absence of data
    if name != "Sampler" and not os.path.isdir(inst_info["path"]):
        given = ("file_path" if options["file_path"] is not None else "misc_path"
                 if name == "Misc" else "the data root and datasets.toml")
        raise FileNotFoundError(f"The {name} data folder {inst_info['path']} does not "
                                f"exist (from {given}; see atmosgw.curate.paths).")
    settings["data_path"] = inst_info["path"]
    return settings, inst_info, reader


def _drop_padding_reports(inst_info, settings, reader):
    """saber_los reads up to an hour beyond the requested times: a file looked
    for only because of that is not reported as not found (the labels the
    readers record: days for the orbit files, months for the monthly ones)."""
    first = math.floor(min(settings["time_range"]))
    last = math.floor(max(settings["time_range"]))
    if reader is _limb_saber_orbit:
        wanted = {day_label(d) for d in range(first, last + 1)}
    else:  # (the monthly reader also looks at the day before)
        wanted = set()
        for day in range(first - 1, last + 1):
            t = datenum_to_datetime(day)
            month = _limb_saber.MONTHS[int(t.astype("datetime64[M]").astype(int)) % 12]
            wanted.add(f"{month}{int(t.astype('datetime64[Y]').astype(int)) + 1970}")
    not_found = record(inst_info)["files_not_found"]
    not_found[:] = [label for label in not_found if label in wanted]


def _nanmean_rows(x):
    """Mean of each row ignoring NaN (NaN for rows with no finite values)."""
    x = np.asarray(x, dtype=float)
    if x.ndim < 2:
        return np.full(x.shape[:1], np.nan)
    finite = ~np.isnan(x)
    count = finite.sum(axis=1)
    total = np.where(finite, x, 0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _unwrap_crossing_rows(value):
    """(value, rows): an angle array [profiles x levels] (degrees) with the
    profiles whose successive finite values jump by more than 180 degrees
    unwrapped (others unchanged, bit for bit), and those profiles (bool)."""
    array = np.asarray(value)
    rows = np.zeros(array.shape[0], dtype=bool)
    for k, row in enumerate(array):
        finite = row[np.isfinite(row)]
        rows[k] = finite.size > 1 and np.any(np.abs(np.diff(finite)) > 180)
    if not rows.any():
        return value, rows  # (the usual case: untouched)
    out = np.array(array, dtype=array.dtype if array.dtype.kind == "f" else float)
    for k in np.flatnonzero(rows):
        finite = np.isfinite(out[k])
        out[k, finite] = np.unwrap(out[k, finite], period=360.0)
    return out, rows


def _is_whole_numbers(value):
    """True if the finite values are all whole numbers (and there are some)."""
    value = np.asarray(value)
    if value.dtype.kind not in "biuf":
        return False
    finite = value[np.isfinite(value)]
    return finite.size > 0 and bool(np.all(finite == np.round(finite)))


def _find_outliers(data, settings):
    """[profiles x levels] masks of points outside physical or requested
    limits, by data state: bad_geolocation, outside_requested_range (heights
    outside the height scale; with original_z all False here) and
    outside_physical_range (temperature; all False without Temp)."""
    lat, lon, alt = (np.asarray(data[k]) for k in ("Lat", "Lon", "Alt"))
    none = np.zeros(lat.shape, dtype=bool)
    with np.errstate(invalid="ignore"):
        masks = {"bad_geolocation": (lat < -90) | (lat > 90) | (lon < -180)
                 | (lon > 180), "outside_requested_range": none,
                 "outside_physical_range": none}
        if not settings["original_z"]:
            scale = settings["height_scale"]
            masks["outside_requested_range"] = (alt < scale.min()) | (alt > scale.max())
        if "Temp" in data:
            masks["outside_physical_range"] = outside_physical_range(data["Temp"], alt)
    return masks


def _native_bad(data, instrument_bad=None):
    """[profiles x levels] masks of the file's own points that fail the
    checks: outside_physical_range (temperature, as _find_outliers) and
    bad_geolocation (latitude beyond +-90, longitude outside -180 to 360, as
    files may use 0-360)."""
    lat, lon = np.asarray(data["Lat"], float), np.asarray(data["Lon"], float)
    with np.errstate(invalid="ignore"):
        geo = (np.abs(lat) > 90) | (lon < -180) | (lon > 360)
    temp = (outside_physical_range(data["Temp"], data["Alt"]) if "Temp" in data
            else np.zeros(lat.shape, dtype=bool))
    out = {"outside_physical_range": np.asarray(temp, dtype=bool),
           "bad_geolocation": geo}
    if instrument_bad is not None:  # (the provider's screening: instrument_flag)
        out["instrument_flag"] = instrument_bad
    return out


def _variable_attrs(name, out, settings):
    """Standard attributes of one output variable, plus where it came from."""
    attrs = dict(_ATTRS.get(out, {}))
    if out == "line_of_sight_azimuth" and settings["instrument_name"] == "SABER":
        return dict(_saber_los.ATTRS)  # (derived by saber_los, not in the files)
    if out == "yaw_mode":
        return dict(_saber_los.YAW_ATTRS)
    attrs.update(record_attrs(name, settings["record"],
                              interpolated=not settings["original_z"]))
    return attrs


def _state_flags(value, lat_shape, masks):
    """
    The state flag of one data variable (shape of value): the states of
    state_masks ([profiles x levels] masks by state name, repeated over any
    further dimension); then, at every other NaN, missing between the
    profile's first and last value along level, and no_observation outside
    (above or below the profile, padding between profiles).
    """
    def over_value(x):  # [profiles x levels] -> shape of value
        return np.broadcast_to(x.reshape(x.shape + (1,) * (value.ndim - 2)),
                               value.shape)

    flag = states.new_flags(lat_shape)
    for name, mask in masks.items():
        if np.shape(mask) != tuple(lat_shape):  # (a bug, not a data problem)
            raise ValueError(f"state mask {name} has shape {np.shape(mask)}, "
                             f"not that of the data {tuple(lat_shape)}")
        if states.state(name).no_value:
            states.set_state(flag, mask, name)
    flag = over_value(flag).copy()
    # qualified states (e.g. extrapolated) only where there is a value
    for name, mask in masks.items():
        if not states.state(name).no_value:
            states.set_state(flag, over_value(mask) & np.isfinite(value), name)
    # other NaN: missing inside the profile's measured coverage (between its
    # first and last value along level), no_observation outside it
    # (points removed as bad count as measured)
    removed = np.zeros(flag.shape, dtype=bool)
    for state in states.STATES:
        if state.group == "removed as bad":
            removed |= states.has_state(flag, state.name)
    unexplained = np.isnan(value) & ~states.no_value_mask(flag)
    states.set_state(flag, unexplained & _inside_coverage(np.isfinite(value) | removed),
                     "missing")
    states.set_state(flag, unexplained & ~states.has_state(flag, "missing"),
                     "no_observation")
    return flag


def _inside_coverage(measured):
    """True strictly between each profile's first and last measured point
    (measured: bool array) along the level axis (axis 1), separately for any
    further dimension."""
    finite = np.asarray(measured, dtype=bool)
    value = finite
    if value.ndim < 2 or value.shape[1] == 0:
        return np.zeros(value.shape, dtype=bool)
    n_lev = value.shape[1]
    level = np.arange(n_lev).reshape((1, n_lev) + (1,) * (value.ndim - 2))
    first = np.argmax(finite, axis=1, keepdims=True)
    last = n_lev - 1 - np.argmax(finite[:, ::-1], axis=1, keepdims=True)
    has = finite.any(axis=1, keepdims=True)
    return has & (level > first) & (level < last)


def _origin(out, value, settings):
    """
    (origin attribute, points to mark derived or None) of a data variable.
    Proposal: limb temperatures and pressures count as retrieved, except
    values computed by the loader or a model (Sampler). Pressure estimated
    from height: "derived" if every value present is, "mixed" if some are
    (those points marked), by the profiles in the output.
    """
    finite = np.isfinite(value)
    if out in ("temperature_residual", "temperature_pw"):
        return "derived", finite  # planetary-wave filtering
    if settings["instrument_name"] == "Sampler" or settings.get("sampled_from"):
        return "derived", finite  # sampled from a model
    if out == "pressure":
        if settings["record"]["notes"].get("Pres") == ESTIMATED_PRES:
            return "derived", finite  # every file (ALOMAR)
        estimated = settings.get("pres_estimated")
        if estimated is not None and np.shape(estimated) == value.shape:
            estimated = estimated & finite
            if estimated.any():
                return ("derived" if estimated.sum() == finite.sum() else "mixed",
                        estimated)
    return "retrieved", None


def _to_dataset(data, settings, call=None):
    """Arrange the MATLAB-named arrays as an xarray.Dataset with output names.
    call: the arguments of the public call, recorded in the attributes."""
    lat_shape = np.shape(data["Lat"])
    variables, coords = {}, {}
    for name, value in data.items():
        out = OUTPUT_NAMES.get(name, name)
        if name == "OriginalFiles":
            coords[out] = ("file", np.array(value, dtype=str))
            coords["original_file_version"] = ("file", np.array(
                file_versions(settings["record"], list(value)), dtype=str),
                {"long_name": "data version stated by each file"})
            continue
        if isinstance(value, pd.DataFrame):
            for column in value.columns:
                variables[f"{out}_{column}"] = ("profile", value[column].to_numpy())
            continue
        value = np.asarray(value)
        if name == "Time":
            value = datenum_to_datetime(value, "ms")
        if name == "Temp_PW" and value.size == 0 and value.ndim == 2:
            value = np.empty(lat_shape + (0,))  # (no profiles: still with mode)
        if value.shape[:2] == lat_shape:
            dims = ["profile", "level"]
            dims += ["mode" if out == "temperature_pw" else f"{out}_dim{d}"
                     for d in range(2, value.ndim)]
        elif value.size == 1:
            value, dims = value.reshape(()), []
        else:
            dims = [f"{out}_dim{d}" for d in range(value.ndim)]
        variables[out] = (dims, value, _variable_attrs(name, out, settings))

    # profile format: a state flag and an origin for each data variable
    flags_by_variable = {}
    for out in _DATA_VARIABLES:
        if out not in variables:
            continue
        dims, value, var_attrs = variables[out]
        flag = _state_flags(value, lat_shape, settings.get("state_masks", {}))
        origin, derived = _origin(out, value, settings)
        if derived is not None:
            states.set_state(flag, derived, "derived")
        ancillary = f"{out}_flag"
        if f"{out}_uncertainty" in variables:  # (NaN wherever the value is)
            u_dims, u_value, u_attrs = variables[f"{out}_uncertainty"]
            u_value = np.where(np.isnan(value), np.nan, u_value)
            variables[f"{out}_uncertainty"] = (u_dims, u_value, u_attrs)
            ancillary += f" {out}_uncertainty"
        var_attrs.update(origin=origin, ancillary_variables=ancillary)
        variables[f"{out}_flag"] = (dims, flag, states.flag_attrs())
        flags_by_variable[out] = flag
    tracked = [n for n, s in FORMATS["profile"]["variables"].items()
               if s.get("tracked")]
    availability = {n: "not_requested" for n in tracked
                    if n not in variables and n not in coords}
    # the measured quantities (format version 3): winds are measured by no
    # limb instrument here (Aeolus gives only their line-of-sight component)
    # except the ALOMAR lidar, whose files hold none (as load_time_height);
    # temperature not by Aeolus; the PW files hold no temperature itself
    for name in ("temperature",) + WIND_NAMES:
        if name in availability:
            in_files = ((name == "temperature" and settings["hindley_pws"])
                        or (name in WIND_NAMES
                            and settings["instrument_name"] == "ALOMAR"))
            availability[name] = "not_in_files" if in_files else "not_measured"
    availability.update({f"{out}_uncertainty": "not_provided"
                         for out in _DATA_VARIABLES if out in variables
                         and f"{out}_uncertainty" not in variables})
    instrument = settings["instrument_name"]
    product = INSTRUMENTS[instrument].get("product", _PRODUCT)
    sampled = instrument == "Sampler" or bool(settings.get("sampled_from"))
    # (the PW files are a separate product: the raw files' text does not apply)
    preprocessing = ("" if settings["hindley_pws"]
                     else INSTRUMENTS[instrument].get("preprocessing", ""))
    common = load_attrs(settings, call, "atmosgw.curate.obs.load_limb_sounders")
    attrs = {
        "format": "profile", "format_version": FORMATS["profile"]["version"],
        "instrument": instrument, "product": product,
        "characterisation": f"{instrument}-{product.upper()}-placeholder/0",
        "data": ("planetary-wave-filtered" if settings["hindley_pws"]
                 else "sampled" if sampled
                 else "preprocessed" if preprocessing else "raw"),
        "preprocessing": preprocessing,
        "heights": "original" if settings["original_z"] else "interpolated",
        "time_range": common.pop("time_range"),
        "availability": states.format_availability(availability),
        **common,
        "state_counts": states.counts_text(flags_by_variable),
    }
    if sampled:
        attrs["sampled_from"] = settings.get("sampled_from") or "a model (not named)"
    if instrument == "Aeolus":
        attrs["aeolus_channel"] = settings["aeolus_channel"]
    if instrument == "SABER":
        attrs["saber_files"] = settings["saber_files"]
    if instrument == "MLS" and not settings["hindley_pws"]:
        attrs.update(_limb_mls_height.height_attrs(settings["record"],
                                                    settings["mls_height"]))
    return xr.Dataset(variables, coords=coords, attrs=attrs)


load_limb_sounders.__doc__ = __doc__

__all__ = ["load_limb_sounders", "INSTRUMENTS"]
