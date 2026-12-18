# Extending curate

How to add things to the package. Work in a clone (`uv sync` installs it
editable, so changes take effect at once).

- [Adding an instrument](#adding-an-instrument)
- Adding a model to the sampler: to come.
- Adding a background climatology: to come.

## Adding an instrument

Two routes, for limb-style profiles (one temperature profile per measurement):

| Route | Effort | What you get |
|---|---|---|
| Misc day files | about an hour, no code | Everything the core does: time and region selection, the 100-400 K range check, data states, gridding, detrending, waves. No instrument quality control, no data version, no sampler support out of the box. |
| A reader in the package | about half a day | The above, plus the provider's quality control, uncertainties, file versions, a dataset folder in the configuration, and (with a characterisation) the sampler. |

Nadir swaths, sondes and aircraft, and ground-based series follow the same
pattern as route 2 (see [Other kinds of instrument](#other-kinds-of-instrument));
there is no route 1 for them.

### Route 1: Misc day files

Write one file per day, MAT or netCDF (MAT needs the `matlab` extra,
Python 3.11-3.13; curate is not on PyPI, so install it from GitHub as in the
[README](../README.md#install), with `"atmosgw-curate[matlab] @ git+..."`, or run
`uv sync --extra matlab` in a clone), named
`*<identifier>*<yyyy>d<ddd>*.mat` or `.nc` (e.g. `mine_2007d001.nc`) anywhere
below one folder, then

```python
obs = gw.load_limb_sounders("2007-01-01", "Misc", misc_path="/data/mine",
                            misc_identifier="mine")
```

The file type is chosen by each file's extension. Variables, each
[profile x level] (netCDF dimensions in that order, any names):

| Name | Units | Notes |
|---|---|---|
| `Lat`, `Lon` | degrees | Any longitude convention from -180 to 360. |
| `Alt` | km | May also be one value per level (one row, or 1-D in netCDF). |
| `Time` | | MAT: MATLAB datenums. netCDF: CF units (`"seconds since 2000-01-01 00:00:00"`), or no `units` for datenums. |
| `Temp` | K | |
| `Pres` | hPa | Optional. Without it, pressure is estimated from `Alt` (US Standard Atmosphere) and marked `derived`. |

Missing values are NaN (netCDF `_FillValue` and `missing_value` are honoured).
Any other variable, per point, per profile or per level, loads with
`additional_vars=["name"]`.

What could surprise you:

- Only the files of the days in `time_range` are read, and profiles are then
  selected by their mean time: a profile stored in the wrong day's file is
  missed.
- If a day has both a `.mat` and a `.nc` file, the first found is used, with
  a warning (attribute `multiple_matches`).
- The planetary-wave steps of `detrend` (`"ern18"`, `"hindley23"`,
  `"pwgrid"`) work on gridded Misc data like any other: load the padding days
  and the whole globe. `"ern18"` finds orbit legs for its tides from the
  profiles' times and latitudes, so the files need consecutive profiles less
  than 10 minutes apart (otherwise pass `tides=False`).
- For the sampler you need your own characterisation, passed as a path, and
  a line of sight (see [Sampler support](#sampler-support)): load the
  file's azimuth variable with `additional_vars`, or use the rule
  `track_offset`.

### Route 2: a reader in the package

1. **Reader.** Add `src/atmosgw/curate/obs/_limb_<name>.py` with
   `load(settings, inst_info, var_names) -> (data, file_list)`. Copy
   `_limb_mipas.py` (one netCDF file a day, about 90 lines); `loop_days` in
   `_limb_tools.py` does the day loop, the files-not-found record and the
   stacking.
2. **Registry.** Add an entry to `INSTRUMENTS` in `obs/limb.py` (keys below).
3. **Data folder.** Add `[datasets.<Name>]` with `raw = "<folder under the
   data root>"` to `src/atmosgw/curate/datasets.toml`. Each user can point
   it elsewhere in their own `~/.config/atmosgw/config.toml` (README, "Data
   root"); `file_path=` overrides it for one call.
4. **Docs.** A row in [instruments.md](instruments.md) (dates, product and
   version checked, file name pattern), plus a note there if anything about
   the files could surprise a user.
5. **Test.** A test with a tiny synthetic file, like
   `tests/test_misc_netcdf.py`; if the reader is a port, compare against
   MATLAB output too.

**`INSTRUMENTS` entry.** Required: `time_range` (first and last datenum with
data: a warning outside it), `height_range` (km, information only) and
`reader` (the module). Optional: `variables` (the main variables, if not
`("Temp",)`), `product` (default `"temperature"`), `preprocessing` (text: the
files are not the provider's raw data; sets the `data` attribute to
`"preprocessed"`), `per_profile` (names with one value per profile, repeated
over levels by the gridder) and `default_grid_warning` (text shown if the
default grid misses the data).

**What the reader receives.** `settings["time_range"]`: start and end as
datenums, already expanded by `time_handling`; `settings["additional_vars"]`;
`settings["verbose"]`; `inst_info["path"]`: the data folder. `var_names`:
the names to return (below).

**What it returns.** `data`: a dict holding every name in `var_names`, each a
float array of the shape of `Lat`, [profile x level]; `file_list`: the base
names of the files read.

| Name | Units and conventions |
|---|---|
| `Lat`, `Lon` | degrees; longitudes anywhere in -180 to 360 |
| `Time` | MATLAB datenum (`matlab_time.datetime_to_datenum`) |
| `Temp` | K |
| `Pres` | hPa; estimate from `Alt` with `atmosphere.height_to_pressure` if the files have none |
| `Alt` | km |
| `SourceProf`, `SourceFile` | 1-based profile in its file, and file number (only if asked for) |
| `additional_vars` | put on the grid with `conform_vars(store, settings)` |

Fill values become NaN in the reader. The reader does **not** select times,
clip heights, remove outliers, wrap longitudes or select a region: the core
does those, the same for every instrument.

**Recording where values come from** (all in `obs/_common.py`; they become
variable and Dataset attributes): `note_sources(inst_info, {"Temp": "TEM",
...})` (attribute `source_variable`), `note(inst_info, "Temp", "...")`
(`comment`), `note_version(inst_info, path, "v1.2")` (`source_versions`;
mixed versions warn).

**Optional outputs**, each a [profile x level] array the core takes out of
`data` and turns into states. The core only asks for them from readers listed
by name in `_load_limb_arrays` (`obs/limb.py`), so add your reader to the
matching tuple there:

| Name | Becomes |
|---|---|
| `InstrumentBad` (> 0.5 bad) | `instrument_flag`: removed unless `keep_outliers`; asked for only with `instrument_qc=True` |
| `APrioriDominated`, `QcIncomplete` | `a_priori_dominated`, `qc_incomplete` (values kept) |
| `TempErr` | `temperature_uncertainty`; describe its kind in `_TEMPERATURE_UNCERTAINTY` |
| `PresEstimated` | pressure marked `derived` point by point. If no file ever has pressure, `note(inst_info, "Pres", ESTIMATED_PRES)` marks it all instead. |

New data states go at the end of `STATES` in `data/states.py` with the next
free bit; never renumber existing ones.

**Other per-instrument tables**, only if you want the feature:

- Planetary-wave steps of `detrend` (`"ern18"`, `"hindley23"`, `"pwgrid"`;
  `analysis/_pw_fit.py`): they fit at the grid's levels, so no table is
  needed. `"ern18"` fits tides per ascending and descending orbit leg, so
  occultation instruments need `tides=False`.
- `line_of_sight=True`: the file variable holding the azimuth, in
  `LINE_OF_SIGHT_VARS` in `obs/limb.py`.
- Several data versions in one folder: a version pattern in
  `VERSION_IN_NAME` (`obs/_limb_tools.py`) and `choose_file(...,
  newest_version(...))` picks the newest.

### Sampler support

`sample_model` needs a characterisation: a TOML file giving the instrument's
weighting volume and line of sight. Copy `characterisations/hirdls.toml`; the
schema is in `atmosgw.sample.characterisation`. Pass it to `sample_model` as
a path, or put it in `characterisations/` to use it by name.

- **Widths** (FWHM, km): along and across the line of sight, and vertical
  (one number, or a table by altitude). These set how much of each wave the
  sampled model keeps, so wrong widths change sampled amplitudes directly.
  They come from instrument papers and are the hard part; give each a source
  in `[sources]`, or mark it UNVERIFIED.
- **Line of sight**, one of: `file_variable` (an azimuth in the files, loaded
  with `line_of_sight=True` or `additional_vars`), `track_offset` (the
  ground-track bearing minus a fixed angle, from the profile positions),
  `saber_los` (SABER only), `across_track` (nadir).
- Bump the integer in `id` whenever a value changes.

### Other kinds of instrument

Same steps, different registry and reader signature; copy the closest
existing reader.

| Kind | Registry | Reader |
|---|---|---|
| Nadir swaths | `INSTRUMENTS` in `obs/nadir.py`; swath shape in `GEOMETRY` (`obs/_nadir_common.py`) | `load(settings, inst_info, var_names)`, e.g. `_nadir_airs.py` |
| Sondes, aircraft | `INSTRUMENTS` in `obs/trajectory.py` | `load(settings, inst_info) -> (flights, file_list)`, e.g. `_traj_nya_sondes.py` |
| Ground-based time-height | `INSTRUMENTS` in `obs/time_height.py` | `load(settings, inst_info) -> (rows, file_list)`, e.g. `_th_alomar.py` |
