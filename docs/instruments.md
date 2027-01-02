# Instruments: input files, caveats and sampler characterisations

Output formats: [`formats.md`](formats.md). Differences from MATLAB:
[`matlab_differences.md`](matlab_differences.md).

## Analyses by instrument

`analyse_waves` presets that apply to each kind of data, and the `detrend`
they need. Code: [usage.md, Examples](usage.md#examples); what each preset
gives: [usage.md, Waves and parameters](usage.md#waves-and-parameters).

| Data | Presets | Detrend first |
|---|---|---|
| Limb sounders (HIRDLS, SABER, MLS, MIPAS, ACE, SOFIE, LIMS) | `limb_1d`, `limb_pairs`, `limb_triplets` (anchor, with GNSS-RO) | `"savgol"` (default), or a planetary-wave step (`"ern18"`, `"hindley23"`, `"pwgrid"`) |
| GNSS-RO, ROMEX | `limb_1d`, `limb_pairs`, `limb_triplets` (cluster; anchor with a limb sounder) | as limb sounders |
| Aeolus (winds), ALOMAR lidar (`to_profiles`) | `limb_1d` (Aeolus: `var="hlos_wind"`; no Ep without a temperature background) | `"savgol"` |
| Nadir 3-D swaths (AIRS, IASI) | `swath_3d`, `swath_2dp1`, `swath_2d`; `limb_1d` via `to_profiles` | `"polynomial"` across track (default) |
| Nadir 2-D brightness temperature (AIRS, CrIS) | `swath_2d` (preliminary; each channel alone) | `"polynomial"` |
| 4-D grids (`grid_4d`: models, gridded observations) | `grid_3dp1`, `grid_4dst` (preliminary) | no default: give `steps` |
| Radiosondes (`grid_trajectories`) | `sonde_bands`; `zink01`; `limb_1d` | `"wang05"` or `"allen95"`; `"zink01"`; `"savgol"` (5 km) |
| Balloons (Loon) | `trajectory_wavelet` | none: as loaded |
| Aircraft (FAAM, IAGOS) | `trajectory_wavelet` (no published comparison yet; IAGOS no flux) | none: as loaded |

`limb_pairs` runs on every limb sounder, but at its default limits (300 km,
900 s) gives no usable pairs for ACE and SOFIE (successive profiles about
90 minutes apart) or MIPAS (about 400 km apart): use `limb_1d` or
`limb_triplets` with GNSS-RO there.

## Where the loaders look

- **Data root**: `ATMOSGW_DATA`, else `data_dir` in `~/.config/atmosgw/config.toml`
  (or the file named by `ATMOSGW_CONFIG`). Details: `help(gw.curate.paths)`.
- **Dataset folders**: relative to the root, in `src/atmosgw/curate/datasets.toml`;
  override any entry in your settings file under `[datasets.<NAME>]`, or pass
  `file_path=` to a loader. Besides `raw`, some datasets have `pws`
  (unused since the loader stopped reading planetary-wave fits), AIRS has `2d` and SABER
  `orbit` (`saber_files="orbit"`); keep these apart from the instrument's own files.
- **Layout**: any. File names are searched for anywhere below the folder (flat,
  year folders or deeper nesting), except ALOMAR (the folder itself). File names must keep the patterns below: the
  date is taken from the name.
- **Several matches**: the newest data version in the file names is used
  (versions compare as integers: 1.40 is newer than 1.5); otherwise the first in
  search order. The choice is warned and listed in `multiple_matches`. Do not
  keep two copies of a product under one folder unless you want this choice
  made for you.
- **Recorded in the output**: `files_read`, `files_not_found`, `multiple_matches`
  and `source_versions` (the version each file states, with counts).

Fill values and `missing_value`/`_FillValue` declared by a file are masked. The
variables read are listed in each loader's docstring.

## Products

Links go to the original public source where there is one; files without a link (merged GNSS, Aeolus monthly files, ALOMAR, ROMEX and sampler files) are processed or shared within the group: ask C. Wright.

`yyyy` year, `ddd` day of year, `mm` month, `dd` day of month. "Checked" is the
version tested; others may work. Instrument: the name string in backticks
(any case). Dates: the code warns outside them but does not refuse; "on" is
open-ended.

### Satellite limb sounders and Aeolus (`load_limb_sounders`)

| Instrument | Dates | Product / version checked | File name pattern |
|---|---|---|---|
| ACE-FTS `"ACE"` ([Bernath et al. 2005](https://doi.org/10.1029/2005GL022386)) | 2004-02-04 on | v5.3 geolocated (GLC) netCDF, one file for the mission ([ACE](https://databace.scisat.ca/level2/), free registration) | `ACEFTS_L2_v5p3_GLC.nc` |
| Aeolus (wind lidar) `"Aeolus"` ([Stoffelen et al. 2005](https://doi.org/10.1175/BAMS-86-1-73)) | 2018-09-01 to 2023-05-02 | ESA L2B HLOS winds via VirES, monthly netCDF | `Aeolus_L2B_monthly_yyyy_mm.nc` |
| HIRDLS `"HIRDLS"` ([Gille et al. 2008](https://doi.org/10.1029/2007JD008824)) | 2005-01-29 to 2008-03-17 | [NASA L2 V7 (HIRDLS2)](https://www.earthdata.nasa.gov/data/catalog/ges-disc-hirdls2-007), HDF-EOS5 | `*_yyyydddd*` (e.g. `HIRDLS-Aura_L2_v07-00-20-c01_2007d001.he5`) |
| LIMS `"LIMS"` ([Gille and Russell 1984](https://doi.org/10.1029/JD089iD04p05125)) | 1978-10-25 to 1979-05-28 | [V6 revised Level 2 (LIMSN7L2)](https://www.earthdata.nasa.gov/data/catalog/ges-disc-limsn7l2-006) ASCII | `LIMS_2_yyyymmdd_V6.ASCII` |
| MIPAS `"MIPAS"` ([Fischer et al. 2008](https://doi.org/10.5194/acp-8-2151-2008)) | 2002-07-02 to 2012-04-08 | Oxford retrieval v1.40, nominal mode ([CEDA](https://catalogue.ceda.ac.uk/uuid/0ce969a5aef0fb1a7b00d7136706b76c/)) | `*_yyyymmdd_nom*` |
| MLS `"MLS"` ([Waters et al. 2006](https://doi.org/10.1109/TGRS.2006.873771)) | 2004-10-01 on | NASA L2GP Temperature v5/v6 ([ML2T](https://www.earthdata.nasa.gov/data/catalog/ges-disc-ml2t-005)), and L2GP-GPH v06 for heights ([ML2GPH](https://www.earthdata.nasa.gov/data/catalog/ges-disc-ml2gph-006)), HDF-EOS5 | `*L2GP-Temperature*_yyyydddd*`, `*L2GP-GPH*_yyyydddd*` |
| SABER `"SABER"` ([Russell et al. 1999](https://doi.org/10.1117/12.366382)) | 2002-01-25 on | GATS Level 2A Temp_O3_H2O monthly v2.0 (02.07, 02.08) ([GATS](https://data.gats-inc.com/saber/custom/Temp_O3_H2O/v2.0/)) | `*<Month><yyyy>*` (any case), e.g. `SABER_Temp_O3_H2O_January2020_v2.0.nc` |
| SABER per-orbit `"SABER", saber_files="orbit"` | as SABER | GATS Level 2A v2.0 orbit files ([NASA CDAWeb](https://cdaweb.gsfc.nasa.gov/sp_phys/data/timed/saber/level2a_netCDF/)) | `SABER_L2A_<yyyyddd>_<orbit>_<version>.nc` |
| SOFIE `"SOFIE"` ([Gordley et al. 2009](https://doi.org/10.1016/j.jastp.2008.07.012)) | 2007-05-15 on | GATS Level 2 v1.3 ([NASA CDAWeb](https://cdaweb.gsfc.nasa.gov/istp_public/data/aim/sofie_l2/)) | `*Level2_yyyyddd*` |

### GNSS radio occultation (`load_limb_sounders`)

| Instrument | Dates | Product / version checked | File name pattern |
|---|---|---|---|
| GNSS RO `"GNSS"` ([Kursinski et al. 1997](https://doi.org/10.1029/97JD01569)) | 2001-05-19 on | daily merge of the AWS open data (UCAR, ROM SAF, JPL) by `scripts/make_gnss_ro.py` | `merged_ro_yyyy_ddd.nc` |
| ROMEX `"ROMEX"` | 2022-09-01 to 2022-11-30 | GNSS RO per mission, v1a, 2022-09-01 to 11-30 | `romex_<mission>rmx*_100m_v1a*.nc` |

### Nadir sounders (swaths) (`load_nadir_sounders`)

| Instrument | Dates | Product / version checked | File name pattern |
|---|---|---|---|
| AIRS 2-D `"AIRS", product="2d"` ([Aumann et al. 2003](https://doi.org/10.1109/TGRS.2002.808356); [Hoffmann et al. 2013](https://doi.org/10.1029/2012JD018658)) | 2002-08-30 on | L. Hoffmann's BT perturbation files ([Jülich](https://datapub.fz-juelich.de/slcs/airs/gravity_waves/)) | `airs_yyyy_ddd_ggg.nc`, else `pert_airs_l1_yyyy_ddd.nc` |
| AIRS 3-D `"AIRS"` ([Aumann et al. 2003](https://doi.org/10.1109/TGRS.2002.808356); retrieval [Hoffmann and Alexander 2009](https://doi.org/10.1029/2008JD011241)) | 2002-08-30 on | L. Hoffmann's retrieval ([Jülich](https://datapub.fz-juelich.de/slcs/airs/gravity_waves/)) | `airs_yyyydddd.nc` (daily), else `airs_yyyy_ddd_ggg.nc` |
| CrIS 2-D `"CrIS"` ([Han et al. 2013](https://doi.org/10.1002/2013JD020344)) | 2012-01-20 on | L. Hoffmann's BT perturbation files (SNPP, NOAA-20) ([Jülich DATA](https://doi.org/10.26165/JUELICH-DATA/JSCAKL)) | `pert_cris_<snpp\|j1>_yyyy_ddd.nc` |
| IASI 3-D `"IASI"` ([Hilton et al. 2012](https://doi.org/10.1175/BAMS-D-11-00027.1)) | 2007-05-29 on | L. Hoffmann's retrieval, orbit dumps ([Jülich DATA](https://doi.org/10.26165/JUELICH-DATA/H2GLJ4)) | `iasi_yyyymmddhhmmss.nc` |

### Radiosondes (`load_trajectories`)

| Instrument | Dates | Product / version checked | File name pattern |
|---|---|---|---|
| All of these `"ALLsondes"` | 1990-01-01 on | every set below that is present, each launch once | as each set |
| Antarctic (BAS) `"BASsondes"` | 2001-01-01 to 2018-01-31 | [CEDA `badc/bas`](https://data.ceda.ac.uk/badc/bas): Halley, and Rothera 2008-2017 | `radiosonde_<station>_<yyyymmddHH>.edt` |
| DWD `"DWDsondes"` | 1990-01-01 on | [DWD CDC high-resolution text files](https://opendata.dwd.de/climate_environment/CDC/observations_germany/radiosondes/high_resolution/historical/) | `produkt_sec_aero_yyyymmdd_yyyymmdd_<station>.txt` |
| Global `"GLOBALsondes"` | 2014-10-01 on | [ECMWF's BUFR archive at NOAA NCEI](https://www.ncei.noaa.gov/data/ecmwf-global-upper-air-bufr/archive/) | `BTE?0001<yyyymmddHH>.*` |
| Met Office `"UKMOsondes"` | 1990-03-01 on | [CEDA `badc/ukmo-rad-hires`](https://data.ceda.ac.uk/badc/ukmo-rad-hires) | `metoffice-*radiosonde_<station>_<yyyymmddHH[MMSS]>` `.edt`, `.spf`, `_autosonde-launch.tsv` |
| Ny-Ålesund `"NYAsondes"` | 1993-01-01 on | homogenized record on [PANGAEA](https://doi.org/10.1594/PANGAEA.845373), 1993-2025 | `*PANGAEA.<number>.tab` |
| SondeHub `"SondeHub"` (not in `"ALLsondes"`) | 2018 on | [SondeHub](https://sondehub.org) archive of receivers' telemetry (CC BY-SA 2.0), downloaded with `fetch_sondehub` | `yyyy/yyyymmdd_<serial>.nc` |
| Rocketsondes `"Rocketsondes"` (not in `"ALLsondes"`) | 1959-1992 (by station) | [SPARC Data Center](https://www.sparc-climate.org/data-centre/data-access/rocketsonde/) netCDF (M. Baldwin, NWRA, 2000), `ftp://sparc-ftp.ceda.ac.uk/sparc/rocket/`, 48 stations | `*.nc`, one per station |
| US `"USsondes"` | 2005-08-01 on | [NOAA NCEI](https://www.ncei.noaa.gov/data/us-radiosonde-bufr/archive/) 1 s "B-BUFR", from August 2005 | `<WBAN station>_<yyyymmddHH>[.gz]` |

### Aircraft (`load_trajectories`)

| Instrument | Dates | Product / version checked | File name pattern |
|---|---|---|---|
| FAAM `"FAAM"` | 2004-03-01 on | core data v005 ([CEDA](https://catalogue.ceda.ac.uk/uuid/affe775e8d8890a4556aec5bc4e0b45c/)) | `core_faam_<yyyymmdd>_v<nnn>_r<rev>_<flight>.nc` |
| IAGOS `"IAGOS"` ([Petzold et al. 2015](https://doi.org/10.3402/tellusb.v67.28452)) | 1994-08-01 on | L2 time series (incl. MOZAIC), zipped or not ([IAGOS](https://www.iagos.org/iagos-data/)) | `IAGOS_timeseries_<yyyymmddHHMMSS><nn>[_L2_<v>].nc[4]` |

### Balloons (`load_trajectories`)

| Instrument | Dates | Product / version checked | File name pattern |
|---|---|---|---|
| Loon `"Loon"` | 2011-08 to 2021-05 | Loon Stratospheric Sensor Data, CSV ([Rhodes and Candido 2021](https://doi.org/10.5281/zenodo.5119968)) | `loon-flights-<yyyy>Q<n>.csv.gz`, `loon-flights-<yyyy>-<yyyy>.csv.gz` |

### Ground-based lidar (`load_time_height` or `load_limb_sounders`)

| Instrument | Dates | Product / version checked | File name pattern |
|---|---|---|---|
| ALOMAR `"ALOMAR"` ([Fiedler and Baumgarten 2024](https://doi.org/10.5194/amt-17-5841-2024)) | 2003-01-02 on | yearly HDF5, V2026-07-27 | `yyyy_V2026-07-27_file4juli.h5` |

### Derived and your own files (`load_limb_sounders`)

| Instrument | Dates | Product / version checked | File name pattern |
|---|---|---|---|
| Misc `"Misc"` | any | your own MAT (`matlab` extra) or netCDF day files (`Lat`, `Lon`, `Alt`, `Time`, `Temp`, optionally `Pres`; [extending.md](extending.md)) | `*<identifier>*yyyydddd*.mat` or `.nc` below `misc_path` |
| Sampler `"Sampler"` | any | model output in an instrument's layout (e.g. SWANS); `Prs` in hPa or log10 of hPa (SWANS; recognised from `Alt` and converted); for `sample_model` output use `to_netcdf` / `load_netcdf` | `*yyyydddd.nc` |

### Models (`sample_model`: `open_era5`, `open_jawara`, `open_jra3q`, `open_merra2`)

The group's daily netCDF files, made from the providers' products (ask C.
Wright). Folders: `ERA5`, `JAWARA/regular`, `JRA-3Q/regular` and `MERRA2`
under the data root, or `path=`. Each variable is (time, level, latitude,
longitude); times are CF (`time`, or ERA5's newer `valid_time`); the day
before and after are read when present. Any other regular latitude-longitude
grid: `gw.from_dataset` ([usage.md](usage.md), "Sampling models").

| Model | File name pattern | Variables, coordinates | Vertical coordinate |
|---|---|---|---|
| ERA5 ([Hersbach et al. 2020](https://doi.org/10.1002/qj.3803)) | `yyyy/era5_yyyydddd.nc` | `t` (or `u`, `v`), `lnsp`; `longitude`, `latitude` | 137 hybrid model levels, pressure from each column's `lnsp` (L137 coefficients in the package); `matlab_compat=True`: one fixed axis (ps 636 hPa), as MATLAB |
| JAWARA ([Koshin et al. 2025](https://doi.org/10.1186/s40645-024-00674-3)) | `yyyy/jawara_t_yyyymmdd.nc` (hourly) | `t`; `lon`, `lat` | pressure levels, `level` in hPa; all-missing levels dropped |
| JRA-3Q ([Kosaka et al. 2024](https://doi.org/10.2151/jmsj.2024-004)) | `yyyy/jra3q_t_yyyymmdd.nc` (6-hourly) | `t`; `lon`, `lat` | 57 pressure levels, `pressure` in Pa; all-missing levels dropped |
| MERRA-2 ([Gelaro et al. 2017](https://doi.org/10.1175/JCLI-D-16-0758.1)) | `yyyy/merra2_t_yyyyddd.nc` | `T`, `PL`; `lon`, `lat` | 72 model levels, pressure from the stored `PL` (Pa) |

JAWARA, JRA-3Q and MERRA-2 pressures whose `units` differ from those stated
are refused. Fields are on pressure: `grid_4d` puts them at pressure
altitudes, and the sampler measures vertical distances in standard-atmosphere
kilometres ([matlab_differences.md](matlab_differences.md), K5).

## Per-instrument notes

**ACE-FTS.** Download "complete netCDF set" under "FTS Geolocation (GLC) Data"
(not for redistribution) into the ACE folder. Temperatures are retrieved at about 18-125 km and a priori outside
(`additional_vars=["temperature_fit"]`: 1 where retrieved).

**GNSS.** Daily files made by `scripts/make_gnss_ro.py` from the AWS open data
(`data` "preprocessed"): every centre's profiles interpolated onto 0-40 km every
0.2 km, one copy per occultation,
pressure in hPa, times from each file's `refTime`, longitude and azimuth
interpolated as unit vectors, `Bend_ang` on impact height. Of several copies
of an occultation, one with per-level positions is preferred, then the finest
native level spacing (`PTRes`). Profiles without a refractivity file take the
reference position at every level (flagged `position_estimated`). See the script's docstring for how to run it.

**MIPAS.** Nominal-mode files only (other modes, about a fifth of days from
2005, are not read). A file's last orbit runs past midnight; those profiles
are put on the next day and the day before the start is read too; exact
repeated profiles are dropped (Q29 in [matlab_differences.md](matlab_differences.md)).

**Aeolus.** A "monthly" file runs past its month, so the previous month's file
is also searched. Profiles are rebuilt from the observations (the files have no
profile identifier). The HLOS sign (attribute `sign_convention`) was found from
ERA5, not ESA documentation. The files have no data from 2022-10-05 to 11-26.

**AIRS 2-D.** Granule files are preferred; a granule without one is taken from
the day's published file, used only if its mean time is within 3 minutes of
the granule's nominal middle. Files: [Hoffmann (2021)](https://doi.org/10.26165/JUELICH-DATA/LQAAJA)
(brightness temperatures: [Hoffmann et al. 2013](https://doi.org/10.1029/2012JD018658), JGR 118, 416); channel-group
wavenumbers are the means from its `kernel_clim.zip` (8mu nominal). The
perturbation is computed on loading (brightness temperature minus a 4th-order
cross-track polynomial per scan row, as the files' `_pt`; a row with a missing
footprint is NaN), so files packed without `_pt` and `_var` read the same; no
variance is returned.

**AIRS 3-D.** Daily files store times as float32 (8-32 s off) and temperatures
rounded to whole kelvin (`data` "preprocessed"). SWANS model output sampled as
AIRS (AIRS 3-D granule layout) loads with `file_path` and `sampled_from`.
Retrieval: [Hoffmann and Alexander (2009)](https://doi.org/10.1029/2008JD011241), JGR 114, D07105; files and retrieval
diagnostics: [Hoffmann (2021)](https://doi.org/10.26165/JUELICH-DATA/LQAAJA).

**ALOMAR lidar.** Files from Robin Wing (personal communication); they carry
no documentation. UNVERIFIED: what kind of
uncertainty `temperature_uncertainty` is (probably 1-sigma photon-count
statistics, [Schöch et al. 2008](https://doi.org/10.5194/angeo-26-1681-2008)); whether a time stamp marks the start or the
centre of an integration (up to an hour apart); whether heights are above sea
level or above the lidar (378 m); why about 29 % of rows repeat a time stamp
(probably the two tilted beams; kept as separate rows, so aligning on `time`
with another Dataset fails). `grid_time_height`
averages the two streams, so its mean steps where the second begins.
Instrument: [Fiedler and Baumgarten (2024)](https://doi.org/10.5194/amt-17-5841-2024), AMT 17, 5841.

**CrIS.** Choose the satellite with `satellite="SNPP"` (default) or `"NOAA-20"`.
The outermost fields of regard (1 and 30) are NaN in every file checked, so the
regridded swath spans 2-29. The native output is in index layout (across: 3 x
FOR + column; along: 3 x scan + row); `grid_nadir_sounders` regrids each
footprint from its own position. Granules are 6-minute slots (as AIRS), so a
file with a gap gives partial or missing granules. Files: [Hoffmann
(2025)](https://doi.org/10.26165/JUELICH-DATA/JSCAKL); wavenumbers are nominal (channels not published).

**All radiosondes** (`ALLsondes`). Reads every sonde set whose folder exists. A
launch within 20 minutes and 10 km of one from another set is taken as the same and
kept once: the US, Met Office, DWD or BAS copy, else the global one, else
Ny-Ålesund's. `source_set` gives the set. `stations` are matched by each set's own
numbers (DWD's are not WMO numbers), so prefer `lat_range` and `lon_range`.
`additional_vars` are not available. With `file_path`, the sets are its sub-folders.

**BAS radiosondes** (`BASsondes`). Folders `<yyyy>/<station>/`. The Met Office `.edt`
format, read by the same code.

**DWD radiosondes.** Unzip as from the DWD CDC, keeping the `Metadaten_*`
files beside each product file. The product file may be left inside its
download zip (`sekundenwerte_aero_*_hist.zip`, same folder): it is then read
from the zip, with the same result, and the unzipped copy can be deleted (the
text is about 17 times the size of the zip). Field meanings are inferred from the files (no
description is published); times are UTC (ERA5 check). Of several copies of a
file, the one in its own year's folder is used, else the largest.

**FAAM.** Of several copies, the highest core version, then revision.
Temperature is the de-iced sensor's (`TAT_DI_R`, a choice: FAAM documentation
gives no preference); flagged samples, including in-cloud ones, are removed.
For `trajectory_wavelet`, quote the wavelengths your legs support, not the
nominal 5-200 km: the longest is about half the leg length. In 27 FAAM
[TEAMx](https://www.teamx-programme.org) flights (July–August 2025; legs up to
147 km) nothing remains at 80 km ([validation.md](validation.md)).

**Global radiosondes** (`GLOBALsondes`). Folders `<yyyy>/<mm>/`. Only reports of 300
levels or more are read, one per ascent. Stations are WMO numbers (ships: call
signs); there are no names. Includes UK, German and US launches: to combine it with
those sets, use `ALLsondes`. Wrong launch positions, reversed drift and winds
in knots are detected in each ascent and corrected (counted in the comments).

**IAGOS.** Point at the folder holding `TimeSeries/iagos_<yyyy>/` or
`iagos.zip`. Copies of a flight: newest L2 version in the name, then latest
`date_modified` in the file, then unzipped before zipped. Where the package
temperature is entirely flagged bad (about 2 % of L2 3.1 flights),
`air_temp_AC` is used. MOZAIC-era files have no GPS altitude (barometric is
used) and no validity flags: their package temperatures more than 10 K from
`air_temp_AC` are flagged, and a flight more than 3 K off in the median, or
with over 5 % flagged, uses `air_temp_AC` (about 3 % of flights in 2008-2012).

**IASI.** Only files whose name has the day's date are used for that day; the
whole tree is walked only when a requested day still has no file. Values of
exactly 100 K (the retrieval forward model's lower limit) are removed as
`outside_physical_range` as failed retrievals (inferred; removing them is
right either way). Files: [Hoffmann (2025)](https://doi.org/10.26165/JUELICH-DATA/H2GLJ4).
The loader's start date, 2007-05-29, is the archive's first day (`iasi_2007_149`).
Gridding: IASI rows are spaced evenly over each segment, so in a
`grid_nadir_sounders` call on several consecutive granules they drift up to
half a scan off the real scans and short waves are damped (12 granules:
amplitude 9-18 % and momentum flux 31-55 % lower than granule by granule):
grid one granule per call. AIRS (native rows) is not affected.

**LIMS.** Files hold complete orbits and run into the next day (two start the
day before), so the neighbouring days' files are read too.

**Loon.** The CSV files are read, not the netCDF copies (these pack
temperature to 1.4 K and pressure to 1.55 hPa steps). A request returns every
balloon aloft in the time range, cut to the samples in it; `start_time` is the
first of them, not the launch. Altitude and pressure are at the payload (GPS,
geometric). Winds are the balloon's GPS velocity over 6 minutes (NaN while a
propeller was on). Temperature is not corrected for solar heating and reads
high in daylight (stated uncertainty 5 K by day, 2 K by night): `is_daytime`
via `additional_vars`. There is no temperature before 2017 (and little in
2017 Q1). Flights include ascent and descent. Each file read takes 10-60 s.

**Met Office radiosondes** (`UKMOsondes`). Folders `<yyyy>/<station>/` (CEDA's own
layout also works, more slowly). 2 s samples; temperature to 0.1 K (0.01 K in the
2017-2020 `.tsv` files), positions to 0.01 degrees. Some 1990s ascents measured
only pressure and wind, so have no temperature and sometimes no height. Station
positions with the wrong sign (e.g. some Mount Pleasant files, 2007-2012) are
corrected, and stations filed under a number are given place names. Aberporth
`.dat` files are not read (246 ascents have no other file).

**MLS.** The temperature file is chosen by product name, so other MLS products may
share the folder. Heights (`mls_height="gph"`, the default) come from the day's
L2GP-GPH file, anywhere below the MLS folder; it must have the same version
(e.g. v06-01) as the temperature file, else the day gets hydrostatic heights,
with a warning. Compared with `mls_height="pressure"` (standard-atmosphere
heights), the default changes temperatures at fixed heights by 1-6 K rms between
20 and 60 km. Its geolocation must match the temperature file row for row: a
mismatch is an error naming the day. The conversion is used up to 100 km,
beyond the heights its sources cover; checked here to within a few metres
([`theory.md`](theory.md), [C-R4]). HIRDLS and MLS times ignore leap seconds (a few seconds).

**Ny-Ålesund radiosondes** (`NYAsondes`). Already interpolated by the producers to
50 m up to 10 km and 100 m above. Whether heights are geometric or geopotential is
not stated (about 15 m apart at 20 km there). A temperature of 0.0 without humidity
or wind is a fill value.

**Rocketsondes** (`Rocketsondes`, PRELIMINARY). Historical meteorological rockets
(mostly the Meteorological Rocket Network), one SPARC netCDF file per station with
all its years. Only rocket levels are read (observation types 30, 35): about 20 km
up to 60-90 km, irregular, typically 0.3-1 km apart (Wallops 1 km). Heights are
GEOMETRIC (about 0.4 km above geopotential at 50 km). The files have no
positions: the README station table is used (whole degrees; Thumba, Gan and San
Nicolas corrected, Ryori, Aberporth and Heiss Island added), with no drift and
the launch time on every level. `temperature` already includes the provider's
aerodynamic-heating correction (`temperature_correction`, e.g. Wagner: about
-1 K at 25 km to -10 to -38 K at 60-70 km); rocket temperatures are whole degrees C
in the files checked (1978-79). Winds come from the polar direction and speed (on
rocket levels the files' `vwind` has the wrong sign). Questionable layers from the
files get `instrument_flag`. Launches were mostly near local noon, about 1-3 a week
at the busy stations. For `grid_trajectories`, choose `dz_km` near the level spacing
(e.g. 0.25-1). See `obs/_traj_rocketsondes.py`.

**Campaign radiosondes** (group use; in `ALLsondes`, after the other sets). `TEAMXsondes`: TEAMx,
Sterzing, 27 Jan-27 Feb 2025, `sondes/TEAMXsondes/**/Sonde_YYYYMMDD-HHMM{a,b}.nc`;
`a` and `b` are two sondes launched together by two groups, each its own flight.
`STRATNAVsondes`: STRAT-NAV, Llanbedr, from 29 Nov 2026, Vaisala MW41 archives
`sondes/STRATNAVsondes/**/*.digicora`; failed or very short soundings are skipped
and copies of one sonde give one flight. Both: 1 s ascents, geopotential heights,
descents dropped. Details in `obs/_traj_teamx_sondes.py`, `obs/_traj_stratnav_sondes.py`.

**SondeHub** (`SondeHub`, PRELIMINARY; not in `ALLsondes`: load it with its own
`load_trajectories` call). Telemetry decoded by amateur receivers, mostly of
operational launches already in the national and global sets. Download first:
`gw.fetch_sondehub(time_range, stations=..., lat_range=..., lon_range=...)` reads
SondeHub's public archive over HTTPS. It reads the whole day's flight list (about
20-30 s a day) and saves each chosen flight, one copy per frame, as
`sondes/SondeHub/yyyy/yyyymmdd_<serial>.nc`; the archive can lag by a day. Loading
never goes online. `stations` are SondeHub launch-site ids (WMO numbers for
operational sites, e.g. 3808 Camborne), not names. What could surprise: SondeHub
calls the sensor data uncalibrated; most sondes (e.g. RS41-SG) send no pressure
(`pressure` NaN); heights are GPS (ellipsoid or sea level, seldom stated) converted
to geopotential; winds are the raw 1 s GPS velocity; the lowest part of an ascent
can be missing where no receiver was near. Data licence CC BY-SA 2.0: attribute
SondeHub, and a published derived dataset must be shared alike. See
`obs/_traj_sondehub.py`.

**ROMEX.** `altitude` is geometric height; the files do not say so (inferred
from hypsometric and ERA5 checks, [`validation.md`](validation.md)). About 0.1 %
of profiles not marked `is_bad` exceed 330 K above 30 km; left as distributed.

**SABER.** Per-orbit files (`saber_files="orbit"`): point at a folder of
`SABER_L2A_<yyyyddd>_<orbit>_<version>.nc` files as downloaded from GATS, any
nesting. Orbits crossing midnight are handled. If two versions of an orbit are
present, the newest is used. Extra variables via `additional_vars`; see the
docstring.

**SOFIE.** `Time_UT` is in hours of the day although the files say "msec".

**US radiosondes** (`USsondes`). Folders `<yyyy>/<mm>/`. Stations are ICAO names, WMO
or WBAN numbers. The weather service's processed data are read: smoothed and
screened, with gaps filled by interpolation flagged and removed
(`keep_outliers=True` keeps them). Sondes of WMO type 154 (from 2021) store winds in
knots although the file says m/s: converted, found from each sonde's drift.
Descents are dropped (after the highest height that passed quality control;
heights that failed it are removed). In about 1 % of ascents the winds stop early.

**Provenance.** Merged GNSS files: made by C. Wright from the profiles at
https://gnss-ro-data.s3.amazonaws.com/.
US radiosondes: the `BBUFR` files. Ny-Ålesund: also the later sets linked from the
PANGAEA record.
Not yet documented: ROMEX (who made them, how to obtain them).

## Sampler characterisations

This TOML system is temporary and will be replaced in a later version.

One TOML file per instrument and product in `characterisations/` defines the
weighting volume for `sample_model`: `widths_fwhm_km` (along and across the
horizontal line of sight, vertical; a value or a table
`{ altitude_km, fwhm_km }`, linear, end values held), `line_of_sight`,
`sources` (one line per value) and optional `[sampling]` defaults. All widths
are FWHM (Gaussian sigma = FWHM / 2.3548). When a value changes, update its
`sources` entry and bump the integer in `id`; `[sampling]` does not bump it.

| Instrument | `id` | Along / across (km) | Vertical (km) | Line of sight | Source |
|---|---|---|---|---|---|
| HIRDLS | `HIRDLS-TEMPERATURE-gaussian/3` | 200 / 20 | table, 1 to 55 km, 2.85 at 80 km | file `ViewDirectionAtNominalAltitude` | [Wright and Hindley (2018, ACP 18, 13703)](https://doi.org/10.5194/acp-18-13703-2018) Sect. 2.4; vertical an averaging-kernel FWHM ([Khosravi et al. 2009](https://doi.org/10.1029/2009JD011937); HIRDLS V7 Data Quality Document, Fig. 5.1.1, above 55 km); MATLAB used 150 km along |
| SABER | `SABER-TEMPERATURE-gaussian/1` | 300 / 50 | 2 | computed (`line_of_sight=True`) | [Wright and Hindley (2018)](https://doi.org/10.5194/acp-18-13703-2018) Sect. 2.5; vertical [Russell et al. (1999)](https://doi.org/10.1117/12.366382) |
| MLS | `MLS-TEMPERATURE-gaussian/3` | 165 to 0.1 hPa (about 66 km), rising to 370 at 0.00022 hPa / 6 below 12 km, 12 above 16 km | table, 3.5-13 | file `LineOfSightAngle` | MLS v5.0x Data Quality Document, Sect. 3.22 and Table 3.22.1 (pressure rows placed at US Standard Atmosphere heights) |
| GNSS RO | `GNSS-TEMPERATURE-gaussian/2` | 270 / 1.5 | 1.5 | file `Azim` | [Wright and Hindley (2018)](https://doi.org/10.5194/acp-18-13703-2018) Sect. 2.3; close to [Kursinski et al. (1997)](https://doi.org/10.1029/97JD01569); MATLAB used 250 / 1.2 / 1.2 |
| MIPAS | `MIPAS-TEMPERATURE-gaussian/1` | 300 / 30 | 3 | track bearing - 180 (backward) | along inside [von Clarmann et al. (2009)](https://doi.org/10.5194/amt-2-47-2009)'s 200-350 km; across and vertical the field of view (ESA instrument description), vertical as [Kiefer et al. (2021)](https://doi.org/10.5194/amt-14-4111-2021); none from Oxford v1.40 itself |
| AIRS 3-D | `AIRS-3D-gaussian/1` | 13.5 / 13.5 at nadir, growing with slant range (22.3 x 40.9 at the edge) | table by latitude, day of year, day/night, 15-63 km | across track, away from the satellite | MATLAB `oif_airs.m`; vertical table from L. Hoffmann (ISSI Team 567), used as FWHM as [Hindley et al. (2019)](https://doi.org/10.5194/acp-19-15377-2019) |
| AIRS 2-D | `AIRS-2D-tabulated/1` | as AIRS 3-D | tabulated weighting functions, 4 regions x 3 channel groups, 10-80 km | as AIRS 3-D | MATLAB `oif_airs_2d.m`; kernels identical to L. Hoffmann's published `kernel_clim.zip` ([doi:10.26165/JUELICH-DATA/LQAAJA](https://doi.org/10.26165/JUELICH-DATA/LQAAJA)) |

Caveats:

- HIRDLS: `ViewDirectionAtNominalAltitude` is the bearing from the satellite to
  the tangent point, clockwise from north (checked on 2007-01-01: within 0.5
  degrees of the satellite-to-tangent bearing; track + 133 degrees, as the L2
  README and [Smith and Gille 2014](https://doi.org/10.5194/amt-7-2775-2014), Sect. 2.1: line of sight 47 degrees on the anti-Sun side, looking backward). The along width (200 km) is from J. Gille, personal
  communication.
- MLS: `LineOfSightAngle` is the forward orbit direction, clockwise from
  north (checked against the track on 2007-01-01: within 0.6 degrees once Earth's
  rotation is removed; not found in MLS documentation).
- GNSS: `Azim` is the files' `orientation` (ray direction, transmitter to
  receiver, east of north). JPL files have none, so JPL profiles are not
  sampled.
- MIPAS: values are not from the Oxford retrieval itself (its averaging
  kernels were not found; the files carry none). Oxford gives 'approx 2km at
  best' vertically for the 2005-on mode; 3 km is used for both modes, though the
  files' retrieved levels are 1.5-2 km apart below 30 km from 2005 and 5-8 km
  apart above about 42 km before 2004. Not represented: the 50-100 km displacement of the
  temperature information towards the satellite ([von Clarmann et al. 2009](https://doi.org/10.5194/amt-2-47-2009)), the
  growth of the along width with height, and per-level tangent positions (the
  files give one position per profile). The line of sight is the track bearing
  minus 180 (no file variable; load without `line_of_sight=True`).
- HIRDLS: the vertical widths above 55 km are read off the two example
  profiles of the V7 Data Quality Document's Fig. 5.1.1 (to about 0.1 km;
  UNVERIFIED for other latitudes and seasons).
- SABER: the vertical width is 2 km at all heights; no source found gives
  its growth in the mesosphere ([Russell et al. 1999](https://doi.org/10.1117/12.366382) and
  [Remsberg et al. 2008](https://doi.org/10.1029/2008JD010013) give about 2 km
  with no height dependence).
- AIRS 3-D: below 20 km the table's widths exceed 20 km, so those levels
  average most of the column (MATLAB samples only 20-60 km).
- AIRS tables (`airs-3d-resolution.nc`, `airs-2d-kernels.nc`) are the group's
  `.mat` files converted unchanged by `characterisations/make_airs_tables.py`.
  Both are published with [doi:10.26165/JUELICH-DATA/LQAAJA](https://doi.org/10.26165/JUELICH-DATA/LQAAJA): the 3-D table is
  column 5 of `retrieval_era5.zip`'s `avk_stats_*_nadir.tab`, the 2-D kernels
  equal `kernel_clim.zip` (zero difference; the 3-D table was checked against
  local copies of the `.tab` files, not the download).
