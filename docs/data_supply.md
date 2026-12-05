# Supplying data

What files the loaders read, how to lay them out, and where each product
comes from. Output formats are in `docs/design/data_formats.md`.

## Where the loaders look

Each dataset has a folder (`datasets.toml`; override it in your settings
file, see the README, or pass `file_path=` to a loader). Some datasets have a
second folder for planetary-wave-filtered files (`pws`, used with
`hindley_pws=True`), AIRS has one for its 2-D product (`2d`) and SABER one
for its per-orbit files (`orbit`, used with `saber_files="orbit"`); keep those
apart from the instrument's own files.

Below a dataset's folder, any layout works: a flat folder of files (e.g.
`~/HIRDLS/*.he5`), year folders, or any other nesting. For each day (or
month, year or granule) a loader looks for the file's name:

- the date-named readers (HIRDLS, MLS, SOFIE and MIPAS, daily; SABER,
  monthly) search the whole folder for a name containing the date, as their
  MATLAB originals do (SABER per-orbit files: the day in the name);
- the others (ACE, GNSS, planetary-wave files, AIRS, IASI) try the usual path
  first (e.g. `yyyy/ace_v52_yyyydddd.mat`, `yyyy/ddd/airs_yyyy_ddd_ggg.nc`),
  then search for that name anywhere below the folder (one folder listing per
  load: under a second for the largest folders checked, AIRS and IASI, about
  50 000 entries each);
- the newer readers (LIMS, ROMEX, Aeolus, DWD sondes, IAGOS, FAAM) search
  the whole folder for their file names; IAGOS also looks inside zip
  archives there;
- ALOMAR files are looked for in the folder itself; Sampler MAT-files in
  `sample_path` itself, its netCDF files anywhere below it.

If more than one file has the name or date looked for, one is chosen, with
a warning, and the choice is listed in the output attribute
`multiple_matches`:

- MLS, HIRDLS, SABER, SOFIE and MIPAS take the newest data version in the
  file names (Q8, Q19 in `docs/quirks.md`; version numbers compare as
  integers, so 1.40 is newer than 1.5);
- the DWD, IAGOS and FAAM readers choose as described under each below;
- otherwise, and between equal versions, the first in search order is used
  (at each level, the contents of sub-folders before the files beside
  them, each in name order).

A file at its usual path is used without looking further, except for IASI,
whose files of a day are gathered from its day folder and anywhere else
below the IASI folder (files in another day's folder are left out). IASI
searches in a chain: the day's usual folder, then everything outside day
folders; the whole folder tree is walked only as a backup, when a day
requested (not one of the padding days either side, which are read because
orbits cross midnight) still has no file, so a file in a sub-folder of a day
folder is found only then. The chain takes about 0.02 s per load and the
whole walk about 0.5 s (2026-11-28, a mid-archive day and the archive's
first day, 2007-05-29, which before this rule also walked the whole tree
because its padding day before has no file); on the 10 days tested both
found the same files. Do not
keep two copies of a product (e.g. two versions) under one folder unless
you want this choice made for you.

File names must keep the patterns below: the date is taken from the name.

## The products

For each product: the file names (dates `yyyy` year, `ddd` day of year,
`mm` month, `dd` day of month), the file type, the variables read, and where
the files come from. "Checked" is the version the readers were tested on;
other versions may work but have not been checked. The version each file
states is recorded in `ds.attrs["source_versions"]`. Fill values are as in the
files checked; every reader also masks the fill value or `missing_value` a
netCDF file declares.

### Limb sounders (`load_limb_sounders`)

**HIRDLS** (Aura)

- Files: one per day, any name containing `_yyyydddd`, HDF-EOS5
  (e.g. `HIRDLS-Aura_L2_v07-00-20-c01_2007d001.he5`).
- Variables: swath `HIRDLS`, `Geolocation Fields/` `Latitude`, `Longitude`,
  `Time` (s since 1993-01-01), `Altitude` (m), `Pressure` (hPa),
  `ScanUpFlag`; `Data Fields/` `Temperature` (K), `TemperaturePrecision`
  (negative: a priori dominated); [profiles x levels]; fill -999. The other
  fields of the product can be read with `additional_vars`
  (`_limb_hirdls.GEOLOCATION_FIELDS`, `DATA_FIELDS`).
- Checked: HIRDLS Level 2 V7 (PGEVersion V1.37.8).
- Provenance: NASA GES DISC, DOI 10.5067/AURA/HIRDLS/DATA201 (stated in the
  files).

**MLS** (Aura)

- Files: one per day, any name containing `_yyyydddd`, HDF-EOS5 Level 2 GP
  temperature (e.g. `MLS-Aura_L2GP-Temperature_v06-01-c01_2007d001.he5`).
- Variables: swath `Temperature`, `L2gpValue` (K), `L2gpPrecision`,
  `Quality`, `Status`, `Convergence`; geolocation `Latitude`, `Longitude`,
  `Time` (s since 1993-01-01), `Pressure` (hPa, one set of levels); the
  `_FillValue` each field declares.
- Checked: v6.01 (and v5 files).
  The screening rules follow each version's data quality document
  (`_limb_mls.screen`).
- Provenance: NASA GES DISC; v6 DOI 10.5067/AURA/MLS/DATA2620 (stated in the
  files; v5 files state their own).
- The temperature file is chosen by its product name (`L2GP-Temperature`),
  so other MLS products may share the folder.
- ML2GPH files (`mls_height="gph"`, the default; Q23): one per day, HDF-EOS5
  Level 2 GP geopotential height, product name `L2GP-GPH` (e.g.
  `MLS-Aura_L2GP-GPH_v06-01-c01_2007d001.he5`; ML2GPH v006 from GES DISC).
  They go anywhere below the MLS raw folder, best beside the temperature
  files (`MLS/raw/yyyy/`). A day's GPH file must have the same version
  (major and minor, e.g. v06-01) as the temperature file used, else it is
  not used (the day gets hydrostatic heights, with a warning); of several
  cycles the newest (c02 over c01). Variables: swath `GPH`, `L2gpValue`
  (geopotential height, m, fill -1e15, zero at the EGM96 geoid, scaled by
  g0), `L2gpPrecision`, `Quality`, `Status`, `Convergence`, and the
  geolocation fields as the temperature file's, which it must match row for
  row (equal profile counts and levels, and, on rows whose GPH geolocation is
  not fill, equal times, latitudes, longitudes, Status, Quality and
  Convergence: a mismatch is an error naming the day). Checked: v06-01 and
  v06-02 (2004 day 215 to 2011 day 74, 2,390 days); rows with fill geolocation
  and all-fill GPH occur on 6 days of 2004-2005 (6-11 rows).

**SABER** (TIMED)

- Files: one per month, any name containing `<Month><yyyy>` (any case),
  netCDF (e.g. `SABER_Temp_O3_H2O_January2020_v2.0.nc`).
- Variables: [events x levels] `ktemp` (K), `pressure` (mbar), `tpaltitude`
  (km), `tplatitude`, `tplongitude`, `time` (ms since midnight of the day the
  orbit started, so 86,400,000 or more just after midnight: Q21);
  per event `date` (yyyyddd, mostly the event's own UTC date, but the start
  day for the first profile(s) after midnight: Q21) and `orbit`;
  `missing_value` -999.
- Checked: Level 2A Temp_O3_H2O files v2.0, Data_Product_Version 02.07 and
  02.08.
- Provenance: GATS Inc. for the SABER team (https://saber.gats-inc.com);
  monthly custom files.
- Per-orbit files (`saber_files="orbit"`, data folder kind `orbit`):
  `SABER_L2A_<yyyyddd>_<orbit, 5 digits>_<version>.nc`, as on the server
  <https://data.gats-inc.com/saber/Version2_0/Level2A/> (usual layout
  `yyyy/ddd/`; any nesting works, the names are searched for). The day in
  the name is the day the orbit started, so the orbit crossing midnight is
  in the previous day's folder; the reader reads both folders for each day
  and keeps the events whose `date` is that day. Each orbit is on the server
  in two versions, `02.0` and `02.07` up to 2019, `02.02` and `02.08` from
  2020 (`Data_Product_Version`; the 2020 `02.08` files state Software_Version
  02.07): if both are in the folder the newest is used and the choice is
  listed in `multiple_matches`. Dimensions `event` (about 88-98 an orbit) x
  `altitude` (400 levels); same variables, values and `time` rule as the
  monthly files, which are copies of these files without the 155-158 km
  levels (no `ktemp` there; 391-396 levels), with the per-event `orbit`
  variable instead of `event` (a counter with gaps). The orbit files add, for
  `additional_vars`, per event `event`, `mode` (0 down, 1 up), `tpDN`,
  `tpAD`, `moonSepAngle`, `tpaltmoonSepAngle`, `solAP`, `solKP`,
  `solf10p7Daily`, `solF10p781dAvg`, `solSpotNo`, `scSolarZen`, `earth_sun`,
  `L1_altoff`, `Iaurora`, and per level `sclatitude`, `sclongitude`,
  `scaltitude`, `elevation`, `CO2`, `O`, `H`, `O2_1delta_ver`, `OH_16_ver`,
  `OH_20_ver`, `NO_ver` and their `_unfilt` versions. The `_top` variables
  (`time_top`, `tpaltitude_top` ... `NO_ver_top`) are on a separate altitude
  grid (about 150-280 km) and are refused. Checked: 2007-01-01 against the
  monthly files (`docs/validation.md`).
  Placeholder: 2006-12-31 orbit 27429 and 2007-01-01 orbits 27430-27444,
  version 02.07, downloaded 2026-11-29 from data.gats-inc.com (one complete
  UTC day and the orbit crossing midnight into it).

**SOFIE** (AIM)

- Files: one per day, any name containing `Level2_yyyyddd`, netCDF
  (e.g. `SOFIE_Level2_2007152_01.3.nc`).
- Variables: [events x altitudes] `Temperature` (K), `Pressure` (mbar);
  `Altitude` (km, one set); per event `Latitude_83km`, `Longitude_83km`,
  `Time_UT` (hours of the day; the files say "msec") and `Date` (yyyyddd, the
  event's own day, which is the next day's for the last event of some files:
  Q22); `missing_value` -1e24.
- Checked: Level 2 V1.3 (DP_Version 01.3).
- Provenance: GATS Inc. for the SOFIE team (https://sofie.gats-inc.com).

**MIPAS** (Envisat)

- Files: one per day, any name containing `_yyyymmdd_nom`, netCDF.
- Variables: [profiles x levels] `TEM` (K), `PRE` (hPa), `hgt` (km); per
  profile `latitude`, `longitude`, `time` (hours since the start of the
  day); `_FillValue` -999.
- Checked: Oxford retrieval v1.40, nominal mode.
- Provenance: University of Oxford MIPAS retrievals, distributed by CEDA
  (catalogue record 0ce969a5aef0fb1a7b00d7136706b76c).

**ACE-FTS** (SCISAT)

- Files: one per day, `ace_v52_yyyydddd.mat`.
- Variables: [profiles x levels] `Lat`, `Lon`, `Time` (MATLAB datenums),
  `Alt` (km), `Temp` (K), `Pres` (atmospheres: converted to hPa); NaN for
  missing.
- Checked: v5.2 retrievals (from the file name).
- Provenance: placeholder, to be updated later: these MAT-files are a
  conversion of the ACE-FTS Level 2 v5.2 data; who made them, from which
  files, and how to obtain or regenerate them is not yet documented.

**GNSS radio occultation**

- Files: one per day, `merged_ro_yyyy_ddd.mat`.
- Variables: [profiles x levels] `Temp` (K), `Pres` (Pa: converted to hPa),
  `Lat`, `Lon` (NaN rows where a retrieval gives no per-level positions),
  `PTRes` (original vertical resolution, units not stated); `MSL_alt` (km,
  one row for all profiles); a table `MetaData` with per-profile `occid`
  (ending `yyyymmddHHMM`), `latitude`, `longitude`, `time` (datenum),
  `AtmSource` (the source file name, giving centre and retrieval version);
  optional `Settings.Version` (merge version). Fill 9.97e36.
- Checked: files merging JPL, UCAR and ROM SAF retrievals, 2001-2025.
- Provenance: placeholder, to be updated later: these files merge several
  processing centres' retrievals; who made them, from which products, and how
  to obtain or regenerate them is not yet documented.

**ALOMAR lidar** (Andoya, Norway)

- Files: one per year, `yyyy_V2026-07-27_file4juli.h5`, HDF5, directly in
  the ALOMAR folder.
- Variables: one group per measurement session, each with `T1_lidar` (K),
  `T1_lidar_unc` (K) [times x heights], `time_lidar` (POSIX s), `z_lidar`
  (km).
- Checked: version V2026-07-27.
- Provenance: placeholder, to be updated later: the files carry no
  documentation, and who made them is not recorded (presumably the
  instrument group, G. Baumgarten's at IAP Kühlungsborn; UNVERIFIED). The
  instrument (the ALOMAR RMR lidar, 378 m above sea level, two lasers and two
  telescopes, usually operated together and tilted up to 30 degrees NW and
  SE) is described by Fiedler and Baumgarten (2024), AMT 17, 5841,
  doi:10.5194/amt-17-5841-2024, and Schöch et al. (2008), Ann. Geophys. 26,
  1681, <https://angeo.copernicus.org/articles/26/1681/2008/angeo-26-1681-2008.pdf>.
- Open questions for the producer (UNVERIFIED; best information from those
  papers):
  - `T1_lidar_unc`: Schöch et al. (2008, App. A2) give 1-sigma statistical
    errors from photon counts, propagated through the hydrostatic
    integration including the start-temperature error, systematic errors
    excluded; not confirmed for these files, which start from ECMWF
    (`T_ecmwf`), not MSIS.
  - `time_lidar`: start, centre or end of the integration is not stated
    (Schöch et al. label profiles by interval); at 1-2 h integrations this
    is worth up to an hour.
  - `z_lidar`: the datum (sea level or the lidar, 0.38 km apart) is stated
    in neither paper. The 0.15 km lattice matches the zenith range
    resolution of 150 m in Schöch et al. (2008).
  - Repeated time stamps (about 29 % of rows): plausibly the two beams,
    which at 30 degrees tilt are each about 29 km from the site at 50 km
    height, in opposite directions; if so they are not duplicates.

**Planetary-wave-filtered files** ("Hindley23" format, `hindley_pws=True`)

- Files: one per day, `<INSTRUMENT>_PWs_yyyydddd.mat` (e.g.
  `SABER_PWs_2007d001.mat`) in the instrument's `pws` folder.
- Variables: [profiles x levels] `Lat`, `Lon`, `Time` (datenums), `Alt`
  (km), `Temp_Residual` (K), optional `Pres` (hPa; else estimated from
  height); `Temp_PW` (K) [profiles x levels x modes]; optional `Note` (code
  version).
- Provenance: placeholder, to be updated later.

**Sampler output** (`Sampler`)

- Files: `sampled_<datenum>.mat` in `sample_path` (e.g.
  `sampled_733043.mat` for 2007-01-01).
- Variables: struct `Sampled_Data` with [levels x profiles] `Alt`, `Lat`,
  `Lon`, `Time`, `T`, `Prs`, `SourceProf`.
- Provenance: made by running the Wright and Hindley (2018) sampler,
  https://github.com/corwin365/Model-Sampling.

Where a day has no `sampled_<datenum>.mat`, the sampler's netCDF output is
read instead: the first file below `sample_path` whose name ends
`yyyydddd.nc`, as in the SWANS DYAMOND runs (e.g.
`SWANS/HIRDLS/dyamond_geos3km/HIRDLS-dyamond_geos3km-2020d020.nc`).

- Variables: [levels x profiles] `Lat`, `Lon`, `Time` (datenums), `Alt`,
  `Prs`, `Temp`, `ObsProf` (`TSimple`, `Observed` and `ObsFile` are not
  read); fill -9999 (`_FillValue`).
- Checked: SWANS HIRDLS, MLS, GNSS and SABER (GEOS 3 km), 2020-01-20.
- Pass `sampled_from` to name the model in the output (if omitted, "a model
  (not named)").

**LIMS** (Nimbus-7)

- Files: one per day, `LIMS_2_yyyymmdd_V6.ASCII` (V6 revised Level 2,
  ASCII). Each file holds complete orbits, so it runs into the next day,
  and two start before their own day (1979-03-27, 1979-05-15); the
  previous and next day's files are therefore read too.
- Variables, per scan:
  - a fixed-width header line (read by column, as its fields can run
    together): the 30 km tangent point `alat`, `alon` (degrees east), `iday`
    (day of the year), the time (GMT; read as `hour`, `minute`, `second`),
    `idn`, `iud`, `iad`;
  - 6 channel lines;
  - 109 level lines of 18 values: `zt_std` (km), `pt_std` (mb), `tt_std`
    (K), radiances, gradients, mixing ratios, `geo_heights` (km); fill 1e24.
    `zt_std` is geometric height and `geo_heights` geopotential
    (hypsometric check, 1978-11-08).
- Checked: the 201 files of 1978-10-25 to 1979-05-28 in the group's archive. Every
  header is in range, the User's Guide example is reproduced, and each of
  the 630,053 scans is returned once over the 214 days they cover. The
  files of 1978-12-01 to 12-06 also have `idn` 0, which the guide does not
  define (1 is day, 2 night). The cloud and removed-scan lists named in the
  README are not held.
- Provenance: LIMS V6 data (GATS, NASA GES DISC); User's Guide and README
  beside the data.

**ROMEX** (GNSS radio occultation)

- Files: `romex_<mission>rmx[...]_100m_v1a[...].nc`, one or more per
  mission, 2022-09-01 to 2022-11-30; netCDF.
- Variables: `t` (s since 1970-01-01; 0: no time), `altitude` (500 levels,
  10-59.9 km), [profile x level] `lat_full`, `lon_full`, `temp` (degrees C),
  `press` (mb), `ref`, `Bend_ang`; per profile `lat`, `lon`, `azim`,
  `is_bad`, `filestamp`. No global attributes.
- `altitude` is geometric height. The files do not say so: it follows from
  the hypsometric and ERA5 checks (`docs/validation.md`).
- Checked: the 15 files in the group's archive, every day 2022-09-01 to 11-30
  (3,126,854 profiles, about 34,000 a day), against the merged GNSS files
  (the same occultations: median differences -0.26 to +0.08 K) and ERA5.
- Left as distributed: about 0.1% of profiles not marked `is_bad` exceed
  330 K above 30 km (up to about 370 K).
- Provenance: placeholder, to be updated later: who processed these files
  and how to obtain them (ROMEX: the IROWG Radio Occultation Modeling
  Experiment).

**Aeolus** (ALADIN Level 2B HLOS winds)

- Files: `Aeolus_L2B_monthly_yyyy_mm.nc`, made from weekly VirES downloads
  by `get_aeolus.py` (beside the data). A "monthly" file runs past its
  month, so each day is also looked for in the previous month's file. The
  files cover 2018-09 to 2023-04, with no data from 2022-10-05 to
  2022-11-26.
- Variables: per observation, for each channel (`ray`, `mie`): `<ch>_time`
  (s since 2000-01-01), `_lat`, `_lon`, `_z_bot`, `_z_top` (m), `_hlos`,
  `_hlos_err` (cm/s; missing: 32767 in `_hlos`, 65535 in `_hlos_err`),
  `_obs_type`, `_valid`, `_az`; global `Sources` (L2B files, baselines,
  processor versions).
- The files have no profile identifier, so profiles are rebuilt from the
  observations (`obs/_limb_aeolus.py`). The sign of HLOS is stated in
  `hlos_wind`'s `sign_convention`; it was found from ERA5, not from ESA's
  documentation.
- Checked: the 15th of every month 2020-02 to 2023-04, and 2018-12-31,
  2019-01-04 to 08, 2020-07-01 and 2022-06-01; three of these days against
  ERA5. The separate `Aeolus/matlab/*_aeolus_hloswind.mat` files (2018-09
  to 2022-01, Rayleigh only) are not read: they do not match these files
  observation by observation.
- Provenance: ESA Aeolus L2B (ALD_U_N_2B) through VirES (aeolus.services).

**Your own files** (`Misc`): any MAT-files in the ACE format above, named
`*<identifier>*yyyydddd*`, below `misc_path`.

### Nadir sounders (`load_nadir_sounders`)

**AIRS 3-D temperature retrievals** (Aqua)

- Files: daily `airs_yyyydddd.nc` (all 240 granules, dimension `time`),
  else granule files `airs_yyyy_ddd_ggg.nc`; usual layout `yyyy/` and
  `yyyy/ddd/`; netCDF.
- Variables: [along x cross] (135 x 90 per granule) `l1_lat`, `l1_lon`,
  `l1_time` (s since 2000-01-01T00:00Z); `ret_temp` (K) [along x cross x
  level]; `ret_z` (km, 27 levels). Fill -999 (padded granules), -9999
  positions, 0/0 positions, zero times; none declared.
- Checked: files of 2002-2025 on one machine; no version is stated in the
  files.
- Provenance: the retrieval of L. Hoffmann and M. J. Alexander (UNVERIFIED:
  reference to be added); placeholder, to be updated later: who made these
  files, from which data, and how to obtain them.

**AIRS 2-D brightness temperatures** (Aqua)

- Files: one per granule, `airs_yyyy_ddd_ggg.nc` (usual layout `yyyy/ddd/`
  or `ddd/`); else, for a granule without its own file, its rows of the
  day's file as published, `pert_airs_l1_yyyy_ddd.nc` (usual layout
  `yyyy/`; 240 granules of 135 rows in order, each used only if its mean
  time is within 3 minutes of the granule's nominal middle); netCDF.
- Variables: [NTRACK x NXTRACK] (135 x 90 a granule; 32,400 x 90 a daily
  file) `time` (s since 2000-01-01T00:00Z), `lat`, `lon`, and for each
  channel group (`4mu`, `8mu`, `15mu_low`, `15mu_high`) `bt_<group>` (K),
  `bt_<group>_pt` (K) and `bt_<group>_var` (K^2) (no perturbation or
  variance for `8mu`). The perturbation is the brightness temperature minus
  a 4th-order polynomial fitted across track to each row (to 1e-4 K in the
  daily files checked).
- Checked: test copies (granule files, 2020-01-20) and the daily files of
  2016-01-01 and 2019-01-01 (not kept in the group's archive; `docs/validation.md`).
- Provenance: L. Hoffmann's AIRS brightness-temperature perturbation files,
  published at
  <https://datapub.fz-juelich.de/slcs/airs/gravity_waves/data/perturbation/>
  (daily files); placeholder, to be updated later: which version, and
  where the granule files came from.

**IASI 3-D temperature retrievals** (MetOp)

- Files: one per orbit dump, `iasi_yyyymmddhhmmss.nc` (start of the first
  scan); usual layout `yyyy/ddd/`; only files whose name has the day's date
  are used for that day; netCDF.
- Variables: [rows x 60] `l1_lat`, `l1_lon`, `l1_time` (s since
  2000-01-01T00:00Z); `ret_temp` (K) [rows x 60 x level]; `ret_z` (km).
  Fills as for AIRS 3-D.
- Checked: files of 2007-2018 on one machine; no version is stated in the
  files.
- Provenance: very likely Hoffmann, L., *IASI Stratospheric Temperature
  Retrieval*, Jülich DATA, V1, 2025, doi:10.26165/JUELICH-DATA/H2GLJ4
  (<https://datapub.fz-juelich.de/slcs/iasi/retrieval/index.html>;
  IASI/MetOp-A, 4.3 and 15 micron bands, 2007-2018, a "preliminary research
  data product", CC BY 4.0; daily .tar downloads of about 0.9 GB). Its
  2007-2018 span matches the files checked; that these files are that
  product is inferred, not recorded (UNVERIFIED). The dataset page documents
  no variables or flags. Values of exactly 100 K: README, "Known
  limitations".

**CrIS 2-D brightness temperatures** (SNPP, NOAA-20; folder `CrIS`)

- Files: one per day and satellite, `pert_cris_<sat>_yyyy_ddd.nc` (`<sat>`
  `snpp` or `j1`, NOAA-20), anywhere below the folder (in the group's archive
  `CRIS/hoffmanns/2016/`, `2019/SNPP/`, `2019/J1/`); netCDF. Chosen with the
  option `satellite` ("SNPP", the default, or "NOAA-20").
- Variables: [NTRACK x NXTRACK x NFOV] (usually 10,800 scans a day, every
  8 s, the first with a mean time of 00:00:12.88; SNPP 2016-01-17 has 8,820,
  with a 4.6-hour gap; 30 fields of regard, FOR; 9 fields of view, FOV)
  `time` (s since 2000-01-01T00:00Z, one per FOR), `lat`, `lon`, and for
  each channel group (`4mu`, `8mu`, `10mu`, `15mu_low`, `15mu_high`)
  `bt_<group>` (K), with `bt_<group>_pt` (K) and `bt_<group>_var` (K^2) for
  `4mu` and both `15mu`. Missing values are NaN, or netCDF's default fill
  9.97e36 (no `_FillValue` attribute; SNPP 2016-01-17, and NOAA-20
  2019-01-13, where every 15 micron and perturbation value is fill), read
  as missing.
- FORs 1 and 30, the outermost, are NaN in every channel in the files
  checked; the regridded swath spans FORs 2-29.
- Geometry: at nadir a FOR's 9 FOVs form a 3 x 3 grid about 16 km apart;
  towards the edges the pattern rotates (about 45-55 degrees in the files)
  and spreads, so `grid_nadir_sounders` regrids from each footprint's own
  position (`swath.regrid_footprints`). The loader's native output is the
  index layout: across, 3 x FOR + column; along, 3 x scan + row.
- Granules: pseudo-granules of 6 minutes (45 scans; 90 x 135 points, as
  AIRS), 240 a day, by time: granule g holds the scans in the g-th 6-minute
  slot of the day, so a file with a gap gives partial or missing granules.
- Checked: 2019-01-01 (both satellites) and 2016-01-01 (SNPP): layout,
  times and NaNs; against each other and against AIRS 2-D and 3-D where the
  swaths coincide (`docs/validation.md`). Scan times and fill values in all
  90 files: SNPP 2016-01-01 to 30, SNPP and NOAA-20
  2019-01-01 to 30.
- Provenance: L. Hoffmann's perturbation files; placeholder, to be updated
  later: which CrIS data and processing version they were made from, and
  how to obtain them.

**SWANS model output sampled as AIRS**: AIRS 3-D granule files
(`SWANS/AIRS/dyamond_*/yyyy/ddd/airs_yyyy_ddd_ggg.nc`) load with
`file_path` and `sampled_from` (checked: GEOS 3 km, 2020-01-20).

### Trajectories (`load_trajectories`)

**DWD high-resolution radiosondes** (`DWDsondes`, folder `sondes`)

- Files: as unzipped from the DWD CDC (`.../radiosondes/high_resolution/
  historical/<yyyy>/`):
  - `produkt_sec_aero_yyyymmdd_yyyymmdd_<station>.txt`, one per station and
    period (usually a year);
  - beside it, `Metadaten_Sekunde_Aero_<station>.txt` (launch and end
    times, sonde type) and `Metadaten_Geographie_<station>.txt` (station
    position and name).
- Variables: one `;`-separated row per sample: reference time, seconds
  since launch, position, geopotential height (gpm), pressure (hPa),
  temperature and dew point (degrees C), humidity (%), wind speed (m/s) and
  the direction it blows from (degrees). -999 is missing, as is a position
  of exactly 0.00.
- No description of the fields is published with the files, so their
  meanings are inferred from the files themselves
  (`obs/_traj_dwd_sondes.py`).
- Checked: 1993-06-15, 2004-01-01, 2020-01-07 and 2024-12-31 (up to 14
  stations); against ERA5 on five days, which shows the times are UTC
  (`docs/validation.md`); all 409 product files are in reference-time
  order.
- Copies: `1995/` holds older, shorter copies of ten stations' 1993 files.
  Of several copies of a file, the one in the folder of its own year is
  used, else the largest (recorded in `multiple_matches`).
- Provenance: DWD Climate Data Center, CC BY (as noted beside the data;
  credit DWD); `how_i_got_this_data.txt` beside the data.

**IAGOS** (in-service aircraft, including MOZAIC; folder `IAGOS`)

- Files: one per flight,
  `IAGOS_timeseries_<yyyymmddHHMMSS><nn>[_L2_<v>].nc[4]` in
  `TimeSeries/iagos_<yyyy>/`, unzipped or in a zip archive (`iagos.zip` in
  the group's archive: 67,289 flight files, 67,260 flights, 1994-2024, 13 GB,
  about 111 GB unzipped).
- Copies of a flight (the same departure time and number) are ranked
  (decided 2026-11-27): the newest L2 version in the file name; then the
  latest `date_modified` (else `date_created`) stated in the file; then
  unzipped before zipped; then search order. An unzipped copy chosen over
  the archive's is silent; any other choice is listed in
  `multiple_matches`. In the group's archive (2026-11-27) 16,578 names carry versions
  3.1.0-3.1.4 and the 50,711 MOZAIC-era `.nc` names carry none (the one
  checked states no date either). The archive holds 29 flights in two
  year folders (27 of January 2023 in `iagos_2022/` and `iagos_2023/`, 2
  of December 2021 in `iagos_2021/` and `iagos_2022/`); one copy is read.
- Variables (every 4 s): `UTC_time` (s since the departure day), `lat`,
  `lon`, `gps_alt_AC`, `baro_alt_AC` (m), `air_press_AC` (Pa),
  `air_temp_AC` and the package's `air_temp_P1` (L2 3.1) or `air_temp_PM`
  (MOZAIC era) (K), `zon_wind_AC`, `mer_wind_AC` (m s-1), and trace gases.
  None but the time is required: one a file lacks is NaN.
- Flags and fills: `<var>_validity_flag` (0 good, 2 limited, 3 erroneous,
  4 not validated, 7 missing) in L2 3.1 files; `<var>_val` (all -9999 in
  the files checked) in older ones. Fill is -9999 (and -9999.9, e.g. in
  `baro_alt_AC`); one 2023 flight has -999900 Pa, treated as missing.
  About 2% of L2 3.1 flights have a package temperature whose every value
  is flagged 3 or 7: their `air_temp_AC` is used.
- Checked: flights of 1998-02-27, 2010-12-04, 2019-03-18 and 2023-11-15
  (versions MOZAIC L2 revision 1.0, L2 3.1.0-3.1.2), against ERA5.
  MOZAIC-era files have no GPS altitude.
- Left as distributed: one 2023-11-15 flight (D-AIKE) has 82 take-off
  samples of exactly 173.16 K marked good.
- Provenance: IAGOS data portal (iagos-data.fr); the archive holds the
  version used by Wright and Banyard (2020, JGR 125,
  doi:10.1029/2020JD033445) and has not been updated since (`readme.txt` beside it).

**FAAM** (research aircraft; folder `FAAM`)

- Files: one per flight, `core_faam_<yyyymmdd>_v<nnn>_r<rev>_<flight>.nc`
  (FAAM core data, netCDF).
- Variables: `Time` (s since the flight day, 1 Hz), and measurements
  (Time, sps<N>) at N per second, each with `<name>_FLAG` (bit masks, 0
  good) and fill -9999: `LAT_GIN`, `LON_GIN`, `ALT_GIN` (m), `PS_RVSM`
  (hPa), `TAT_DI_R`, `TAT_ND_R` (K), `U_C`, `V_C`, `W_C` (m s-1),
  `PALT_RVS` (m) and about 150 more (some at 2, 4, 20 or 64 per second).
- Copies: of several copies of a flight, the one with the highest core
  version (`_v<nnn>_`), then the highest revision (`_r<rev>_`), is read.
- Checked: the 27 flights of 2025-07-09 to 2025-08-01 in the group's archive (v005,
  revision 0, processing software 25.0.0); three days against ERA5.
- Temperature: `TAT_DI_R` (de-iced) rather than `TAT_ND_R`. FAAM
  documentation (offline since the facility closed in 2026) gives no
  preference we could find (UNVERIFIED); the de-iced sensor is chosen, and
  flagged samples, including in-cloud ones (`TAT_DI_R_FLAG` value 4), are
  removed. The CEDA instrument record
  (<https://catalogue.ceda.ac.uk/uuid/03ef7231f980496b80ae41f47dacae44/>)
  and FAAM's processing code state no preference either.
- Provenance: FAAM core data (the files state the UK Government Open
  Licence). FAAM closed on 31 March 2026; its data are archived at CEDA.
  Placeholder, to be updated later: where these copies were downloaded
  from.

### Time-height series (`load_time_height`)

**ALOMAR lidar**: the same files as for `load_limb_sounders`, above.
