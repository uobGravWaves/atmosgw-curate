# AtmosGW Curate

Python tools that load observations of atmospheric gravity waves, from
satellites, ground-based instruments, radiosondes and aircraft, into common
documented formats. Each value records why it is missing or how it was
obtained, and each Dataset records how it was loaded. Much of the loading
code is ported from the group's MATLAB code and checked against it; the
rest is new code, checked against other data (`docs/validation.md`). A
detrender (`analysis.detrend`) applies the group's current methods to any
loader's output. The model sampler, `atmosgw.sample`, samples model fields as
the instruments see them; it is in this repository too
([docs/sample/README.md](docs/sample/README.md)).

Status: pre-alpha (0.x). The data formats are proposals: profile version
3, swath version 2, time_height and trajectory version 1.

## Quick start

Requires Python 3.11 or later; use 3.11 to 3.13 for now. The `mat-io`
dependency has no ready-made builds for 3.14 yet, so there it has to be
compiled, which fails on Windows without a C compiler. With `uv`, the
repository's `.python-version` file selects 3.12.

```bash
git clone https://github.com/uobGravWaves/atmosgw-curate.git
cd atmosgw-curate
uv sync --extra dev                  # exact versions from uv.lock
export ATMOSGW_DATA=/path/to/Data    # the data root: see "Where the data are"
uv run python
```

Without `uv`: `pip install -e ".[dev]"` in a virtual environment. To use
the package from another project, install it from GitHub `main` or a
commit (it is not on PyPI, and there are no current releases to recommend;
Corwin's decision, 2026-12-05):

```bash
pip install "atmosgw-curate @ git+https://github.com/uobGravWaves/atmosgw-curate@main"
```

On Windows
(PowerShell), set the data root with `$env:ATMOSGW_DATA = "D:\Data"`, or
put it in `C:\Users\<you>\.config\atmosgw\config.toml`. A data folder
that does not exist is an error; days or files that are missing are listed
in `ds.attrs["files_not_found"]`, with a warning.

```python
from atmosgw import load_limb_sounders, grid_limb_sounders

ds = load_limb_sounders("2007-01-01", "SABER")   # one day, on the instrument's own levels
ds.temperature                                   # (profile, level), K
ds.temperature_flag                              # 0: no recorded state applies; else why not
ds.attrs["files_read"]                           # the record of the load

ds_g = grid_limb_sounders(ds)                    # 18-60 km every 0.5 km, as the group's MATLAB
ds_g.attrs["gridding"]                           # the settings used, as JSON
```

Loaders return the data as measured; gridders (`grid_limb_sounders`,
`grid_nadir_sounders`, `grid_time_height`, `grid_trajectories`) put them on
regular grids, and `detrend` needs gridded data. `docs/usage.md` goes on
from here.

## What it does today

| Function | Instruments | Returns | Origin |
|---|---|---|---|
| `load_limb_sounders` | ACE, GNSS, HIRDLS, MIPAS, MLS, SABER, SOFIE, the ALOMAR lidar, [Wright and Hindley sampler](https://github.com/corwin365/Model-Sampling) output, your own files in the same format; planetary-wave-filtered versions | profiles, (profile, level) | port of MATLAB [`get_limbsounders`][get_limbsounders] |
| | LIMS, ROMEX radio occultation, Aeolus HLOS winds; sampler output in netCDF (e.g. SWANS) | profiles | new code |
| `load_nadir_sounders` | AIRS 3-D retrievals, AIRS 2-D brightness temperatures, IASI 3-D retrievals; model output in the AIRS layout (e.g. SWANS) | swaths, (along_track, cross_track, level) | port of MATLAB [`prep_airs_3d`][prep_airs_3d], without its detrending and smoothing |
| | CrIS 2-D brightness temperatures (SNPP, NOAA-20) | swaths | new code |
| `load_time_height` | the ALOMAR lidar | a (time, level) series at the site | new code |
| `load_trajectories` | DWD high-resolution radiosondes (`DWDsondes`), IAGOS and FAAM aircraft | flights, (flight, sample) | new code |
| `grid_limb_sounders` | `load_limb_sounders` output | the same profiles interpolated to one height scale | the interpolation of MATLAB `get_limbsounders`, as a separate step |
| `grid_nadir_sounders` | `load_nadir_sounders` output | gaps filled along track, a regular distance grid, a regular vertical grid | the regridding of MATLAB [`prep_airs_3d`][prep_airs_3d] (CrIS, gap fill: new code) |
| `grid_time_height`, `grid_trajectories` | `load_time_height`, `load_trajectories` output | regular time axis; each flight on a regular axis (first versions, preliminary) | new code |
| `to_profiles` | gridded swaths, time-height series and radiosonde ascents | profiles | new code |
| `detrend` | any gridder's output (radiosondes after `to_profiles`) | the input with `<var>_perturbation` and `<var>_background` added | port of MATLAB `func_filter_sgolay`, `func_filter_hindley23` and `prep_airs_3d`'s polynomial; `skip_nan`, chains, the tropopause kink mask and `fill_nan` are new code |
| `analyse_waves` | detrended limb profiles, nadir swaths | dominant wave per level or point: amplitude, vertical wavenumber; adjacent-profile pairs also horizontal wavenumber; swaths (3-D, 2D+1, 2-D): amplitude, three wavenumbers (new and preliminary) | port of MATLAB `gwanalyse_limb` (S-transform and Alexander et al. 2008 pairs) and `gwanalyse_airs_3d` / `nph_2dst_plus1`, using the [`ndst`](https://github.com/uobGravWaves/ndst) package |
| `wave_parameters` | `analyse_waves` records | wavelengths, east/north wavenumbers, direction, potential energy, momentum flux (new and preliminary) | port of the MF and Ep of MATLAB `gwanalyse_limb` and `wave_properties`, and the rotation of `gwanalyse_airs_3d` |
| `to_netcdf`, `load_netcdf` | any of the formats | a checked netCDF file and back | new code |
| `sample_model` (with `open_era5` and other model readers) | a model field and observations from the loaders (HIRDLS, SABER, MLS, GNSS, AIRS 3-D and 2-D) | the model as each instrument would see it, in the observations' format | port of MATLAB [Model-Sampling](https://github.com/corwin365/Model-Sampling); [docs/sample/README.md](docs/sample/README.md) |

Each returns an `xarray.Dataset` in a format defined in
`docs/design/data_formats.md`. The supporting modules (MATLAB-compatible
dates and `interp1`, the U.S. Standard Atmosphere 1976, great-circle
geometry, file readers) are described in their own docstrings:
`help(atmosgw.curate.<module>)`.

## What has been checked

In brief; [`docs/validation.md`](docs/validation.md) has the record (frozen at
0.12.0; the tests are the current record).

- The loaders match MATLAB `get_limbsounders` and `prep_airs_3d` (bit-identical
  or last-bit) in the reference cases run by `pytest` and in about 2,300
  real-data calls (0.3.4, 0.4.1). The code has not been reviewed line by line.
- `detrend`, `wave_parameters` (`options="legacy"`) and `analyse_waves`
  (`options="legacy"`) match the MATLAB outputs for HIRDLS and SABER
  (2007-01-01) and two AIRS granules, to float32 rounding or close; on AIRS
  about 0.9-1.0 of points pick the same wave as MATLAB.
- Newer readers (LIMS, ROMEX, Aeolus, CrIS, trajectories), data states and
  `load_time_height` have no MATLAB counterpart: known-answer tests,
  archive censuses and comparisons with ERA5 or other instruments.
- Deliberate differences from MATLAB (Q1-Q24, with sizes) are in
  [`docs/quirks.md`](docs/quirks.md). For a MATLAB-era result, install commit
  `66630f6` (0.5.1).

## Known limitations

Collected here; the details are in the documents named. UNVERIFIED marks
what could not be checked against a source.

- Deliberate differences from MATLAB: Q1-Q24 in
  [`docs/quirks.md`](docs/quirks.md) (Q9-Q20 in Python only). For a
  MATLAB-era result use commit `66630f6` (0.5.1).
- IASI: values of exactly 100 K are removed (`outside_physical_range`).
  100 K is the lower temperature limit of the JURASSIC forward model used by
  the retrieval (`TMIN` in `jurassic.h`); that values there are failed
  retrievals is inferred, not documented by the producer (UNVERIFIED; only
  L. Hoffmann can confirm). The loader's IASI start date (2007-05-29, the
  first day in the group's archive) is also UNVERIFIED.
- ALOMAR lidar: the files come without documentation (`docs/data_supply.md`).
  UNVERIFIED: what kind of uncertainty `temperature_uncertainty` is; whether
  a time stamp marks the start or the centre of an integration (up to an
  hour apart); whether heights are above sea level or above the lidar
  (378 m, so up to 0.38 km); why about 29 % of rows repeat a time stamp
  (probably the twin lidar's two beams; kept as separate rows).
  `grid_time_height` averages the two streams, so its mean steps where the
  second begins.
- FAAM: temperature is the de-iced sensor's (`TAT_DI_R`). FAAM documentation
  (offline since the facility closed in 2026) gives no preference we could
  find (UNVERIFIED); flagged samples, including in-cloud ones, are removed.
- GNSS: JPL profiles have no per-level positions and hour-rounded times; the
  profile position and the occultation id's time are used (Q10).
- MLS: `mls_height="gph"` uses the geopotential-to-geometric conversion up
  to 100 km, beyond the heights its source checks ([C-R4], UNVERIFIED there).
  HIRDLS and MLS times ignore leap seconds (a few seconds).
- AIRS 3-D daily files store times as float32 (8-32 s off) and temperatures
  rounded to whole kelvin.
- DWD radiosonde field meanings are inferred from the files (no field
  description is published).
- The provenance of several input products is not yet documented (ACE,
  GNSS, ALOMAR, planetary-wave files, AIRS 3-D, ROMEX, CrIS, and where the
  FAAM copies were downloaded): `docs/data_supply.md`.
- The data formats are proposals; `analyse_waves`, `wave_parameters`, the
  noise floor, `grid_time_height` and `grid_trajectories` are new and
  preliminary.

## Where to find the detail

| Document | What it holds |
|---|---|
| `docs/usage.md` | how to load and grid data, read what comes back and detrend it |
| loader and gridder docstrings (`help(load_limb_sounders)`, `help(grid_limb_sounders)` ...) | every option, output variable and attribute |
| `docs/design/gridding.md` | why loaders return native data and gridders grid it |
| `docs/data_supply.md` | the input files each loader reads, and their provenance |
| `docs/design/data_formats.md` | the profile, swath, time_height and trajectory formats; data states |
| `docs/validation.md` | every check against MATLAB and real data, and what was not covered |
| `docs/quirks.md` | MATLAB behaviour found wrong and fixed (Q1-Q24), with sizes |
| `docs/theory/relations.md` | physical relations [C-R1]-[C-R8], their sources and checks |
| `CHANGELOG.md` | changes up to 2026-12-05 (frozen; Git log after) |
| `CONTRIBUTING.md` | layout, style, porting and tests |
| `docs/sample/README.md` | the model sampler (`sample_model`) |

## Where the data are

The loaders read the products below, found by file name anywhere below the
dataset's folder (`datasets.toml`; ALOMAR files in the folder itself,
Sampler files in `sample_path`): a flat folder of files works as well as
year folders. Another version of a product may work but has not been
checked.
The version each file states is recorded in `ds.attrs["source_versions"]`.
`docs/data_supply.md` gives, for each product, the file names, the variables
read (with units and fill values) and where the files come from.

| Instrument | Files (as checked) | File names (usual folders) |
|---|---|---|
| ACE-FTS | v5.2 daily MAT-files | `yyyy/ace_v52_yyyydddd.mat` |
| GNSS RO | merged daily MAT-files (several centres; JPL, UCAR, ROM SAF) | `yyyy/merged_ro_yyyy_ddd.mat` |
| HIRDLS | NASA L2 v7 (HDF-EOS5) | any path containing `_yyyydddd` |
| MLS | NASA L2GP Temperature v5/v6 (HDF-EOS5), and L2GP-GPH (ML2GPH) for the heights | any path containing `_yyyydddd`, product `L2GP-Temperature` or `L2GP-GPH` in the name |
| MIPAS | Oxford retrieval v1.40 (netCDF, CEDA) | any path containing `_yyyymmdd_nom` |
| SABER | GATS custom Level 2A monthly Temp_O3_H2O files (v2.07, v2.08) | any path containing `<Month><yyyy>` |
| SOFIE | GATS Level 2 v1.3 (netCDF) | any path containing `Level2_yyyyddd` |
| ALOMAR lidar | yearly HDF5, V2026-07-27 | `yyyy_V2026-07-27_file4juli.h5` |
| AIRS 3-D | L. Hoffmann's retrieval: daily files, else granule files | `yyyy/airs_yyyydddd.nc`, `yyyy/ddd/airs_yyyy_ddd_ggg.nc` |
| AIRS 2-D | L. Hoffmann's brightness-temperature granule files, else his published daily files | `yyyy/ddd/airs_yyyy_ddd_ggg.nc`, `yyyy/pert_airs_l1_yyyy_ddd.nc` |
| IASI 3-D | L. Hoffmann's retrieval, orbit files | `yyyy/ddd/iasi_yyyymmddhhmmss.nc` |
| CrIS 2-D | L. Hoffmann's daily brightness-temperature perturbation files (SNPP, NOAA-20) | `pert_cris_<snpp\|j1>_yyyy_ddd.nc` |
| LIMS | V6 revised Level 2 ASCII | `LIMS_2_yyyymmdd_V6.ASCII` |
| ROMEX | GNSS RO per-mission netCDF, v1a | `romex_<mission>rmx..._100m_v1a....nc` |
| Aeolus | L2B HLOS winds, monthly flat netCDF (VirES) | `Aeolus_L2B_monthly_yyyy_mm.nc` |
| DWD radiosondes | high-resolution ("Sekundenwerte aero") text files | `produkt_sec_aero_yyyymmdd_yyyymmdd_<station>.txt` |
| IAGOS | L2 time series, one netCDF per flight (in a zip, or unzipped) | `IAGOS_timeseries_<yyyymmddHHMMSS><nn>....nc[4]` |
| FAAM | core data, one netCDF per flight (v005) | `core_faam_yyyymmdd_v005_r<rev>_<flight>.nc` |
| SWANS (model) | sampler netCDF output; AIRS granule layout | `<INST>-dyamond_<model>-yyyydddd.nc`; as AIRS 3-D |

Where several files match a day, most loaders take the newest version in
the file names (`docs/data_supply.md`, "Where the loaders look").

Loaders find instrument data under a data root folder, set once per machine
by either:

- the environment variable `ATMOSGW_DATA`, or
- a settings file `~/.config/atmosgw/config.toml` containing, for example,
  `data_dir = "C:/Data"`.

Each dataset's folder under that root is listed in
`src/atmosgw/curate/datasets.toml`. If yours are elsewhere, override just
those entries in your settings file, for example:

```toml
data_dir = "D:/Data"

[datasets.SABER]
raw = "E:/big_disk/saber"     # absolute: used as it is
pws = "SABER_v2/pws"          # relative: under data_dir
```

The full lookup rules are in `help(atmosgw.curate.paths)`.

## Related

The N-D Stockwell transform is the separate package
[`ndst`](https://github.com/uobGravWaves/ndst). The model sampler,
`atmosgw.sample`, is in this repository (merged from `atmosgw-sample` on
2026-12-05, history kept): [docs/sample/README.md](docs/sample/README.md).

## Licence, citation and contact

BSD-3-Clause; copyright Corwin Wright and the University of Bath (`LICENSE`).
To cite the package, use `CITATION.cff` (GitHub's "Cite this repository"
button). There is no DOI yet. Where a result depends on a physical
relation, also cite its source (`docs/theory/relations.md`).

Questions and bug reports: GitHub issues, or Corwin Wright, University of
Bath. With a report, please paste the output's `ds.attrs` (the call's
options, the package version, the files read and their data versions):
with them, most problems can be reproduced.

MATLAB is a registered trademark of The MathWorks, Inc. This package is
independent of MathWorks; its MATLAB-compatible functions are written from
public documentation.

[get_limbsounders]: https://github.com/uobGravWaves/MultiInstrumentFunctions/blob/main/MultiInstrumentLoaders/get_limbsounders.m
[prep_airs_3d]: https://github.com/corwin365/MatlabFunctions/blob/master/DatasetSpecific/AIRS/prep_airs_3d.m
