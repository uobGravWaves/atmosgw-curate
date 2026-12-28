# Scientific implementation of AtmosGW-Curate

Where each scientific calculation is made, in which order, and on which arrays.
For a scientist who knows the gravity-wave analysis and MATLAB, and needs to
find, check or change the Python.

Prepared against commit `5524e3b4b9e7e55d22cb57b92b597e64ab503392` (v0.20.0).
Everything below describes the code at that commit, traced from the source,
not from the other documents. Function names are exact: search for
`def <name>` in the linked file. Line numbers are not given because they move.

This document covers the Curate part (`src/atmosgw/curate/`). The model sampler
(`src/atmosgw/sample/`) is not described. How to use the functions is in
[usage.md](usage.md) and [reference.md](reference.md) and is not repeated.

## Contents

1. [Where does the code start?](#1-where-does-the-code-start)
2. [How to read the Python](#2-how-to-read-the-python)
3. [Overall scientific processing](#3-overall-scientific-processing)
4. [Detailed execution guides](#4-detailed-execution-guides)
   - [4.1 Limb and profile instruments](#41-limb-and-profile-instruments)
   - [4.2 Nadir instruments, 2-D and 3-D](#42-nadir-instruments-2-d-and-3-d)
   - [4.3 Radiosondes](#43-radiosondes)
   - [4.4 Aircraft and balloons](#44-aircraft-and-balloons)
   - [4.5 Ground-based time-height data](#45-ground-based-time-height-data)
   - [4.6 4-D gridded data](#46-4-d-gridded-data)
   - [4.7 Shared data manipulation and conversion](#47-shared-data-manipulation-and-conversion)
   - [4.8 Detrending methods](#48-detrending-methods)
   - [4.9 Wave analysis methods and presets](#49-wave-analysis-methods-and-presets)
   - [4.10 Noise floor](#410-noise-floor)
   - [4.11 Physical parameters](#411-physical-parameters)
5. [Worked traces](#5-worked-traces)
   - [A. SABER: load, grid, detrend, analyse](#a-saber-load-grid-detrend-analyse)
   - [B. AIRS swath with day/night](#b-airs-swath-with-daynight)
   - [C. Stockwell transform from `analyse_waves()`](#c-stockwell-transform-from-analyse_waves)
   - [D. Derived physical parameters](#d-derived-physical-parameters)
6. [Data structures and array orientation](#6-data-structures-and-array-orientation)
7. [Where would I change something?](#7-where-would-i-change-something)
8. [Relationship to the original MATLAB](#8-relationship-to-the-original-matlab)

---

## 1. Where does the code start?

### What `import atmosgw as gw` executes

Python runs [`src/atmosgw/__init__.py`][pkg-init] once, top to bottom. That
file contains only `from ... import ...` lines and a list `__all__`. Each
import line runs the named module file (once) and copies the named function
into the `atmosgw` namespace, so that `gw.load_limb_sounders` and
`atmosgw.curate.obs.limb.load_limb_sounders` are the same function object.
No data are read and no calculation is made at import. Side effects of import:

| What runs | Effect |
|---|---|
| [`curate/__init__.py`][curate-init] | Sets `__version__` from the installed package metadata. Nothing else. |
| Each module's top level | Defines functions and constants (for example the `INSTRUMENTS` tables and `PRESETS`). Imports NumPy, xarray, SciPy, pandas and `ndst` (the N-dimensional Stockwell transform, a separate package). |
| The `atmosgw.sample` imports | Define the sampler's functions (not covered here). |

An `__init__.py` file marks a folder as a package (MATLAB: roughly a `+package`
folder). In this repository every `__init__.py` does one job: it re-exports
public functions from the files beside it, so that users need not know the
file layout. None contains scientific code.

"Re-export" means: the file imports a function from the file where it is
written and so offers it again under its own, shorter address. For example
`load_limb_sounders` is written in `curate/obs/limb.py`;
`curate/obs/__init__.py` imports it, so it is also `atmosgw.curate.obs.load_limb_sounders`;
`atmosgw/__init__.py` imports it again, so it is also `gw.load_limb_sounders`.
All three names are the same function. Nothing is copied or changed. MATLAB
has no equivalent because every function on the path is already visible by
its name alone.

| `__init__.py` | Re-exports |
|---|---|
| [`atmosgw/__init__.py`][pkg-init] | every public name (table below) |
| [`curate/obs/__init__.py`][obs-init] | the loaders |
| [`curate/grid/__init__.py`][grid-init] | the gridders |
| [`curate/data/__init__.py`][data-init] | `to_profiles`, `to_netcdf`, `load_netcdf`, format checks |
| [`curate/analysis/__init__.py`][analysis-init] | `detrend`, `analyse_waves`, noise floor, profile groups |
| [`curate/parameters/__init__.py`][parameters-init] | `wave_parameters`, `buoyancy_frequency` |

### Where execution enters the science

Nothing scientific happens until you call a public function. There is no main
program: your script is the main program, and it calls the public functions in
the order load, grid, detrend, analyse, parameters ([Section 3](#3-overall-scientific-processing)).

### Public scientific entry points

A public function is one that users are meant to call and whose name,
arguments and results the project undertakes to keep stable: here, the names
listed in `__all__` in [`atmosgw/__init__.py`][pkg-init], reached as
`gw.<name>`. Everything else is private: internal working parts that may be
renamed or rewritten without notice. Private names begin with an underscore
(`_load_limb_arrays`, `_limb_saber.py`). Python does not enforce the
distinction; a private function can be called, and calling one is the normal
way to test or debug a single stage.

"Passes control on" means the function checks arguments and calls another
function that does the work. "Calculates" means the arithmetic is in that
function or in private functions (names beginning `_`) of the same file.

A `Dataset` is an xarray Dataset: a set of named arrays with named dimensions
and attributes (MATLAB: close to a struct of arrays plus metadata;
[Section 2](#2-how-to-read-the-python)).

| Public name | Source file | Function that does the work | Purpose | Input | Output |
|---|---|---|---|---|---|
| `load_limb_sounders` | [`obs/limb.py`][limb] | passes on to `_load_limb_arrays` (same file), which selects a reader module (`_limb_saber`, `_limb_hirdls`, ...) and calls its `load`; then `_to_dataset` | read limb-sounder, occultation and lidar-as-profile files; quality control; data states | time range, instrument name | Dataset, format `profile`, dims `(profile, level)`, native levels |
| `load_nadir_sounders` | [`obs/nadir.py`][nadir] | passes on to `_load_nadir_arrays`, which calls the reader's `load` (`_nadir_airs`, `_nadir_airs2d`, `_nadir_iasi`, `_nadir_cris`); then `_to_dataset` | read AIRS, IASI, CrIS swaths; screening; segments; optional day/night | time range or granules, instrument | Dataset, format `swath`, dims `(along_track, cross_track, level)` or 2-D |
| `load_trajectories` | [`obs/trajectory.py`][trajectory] | passes on to the reader's `load` (`_traj_*.py`); `_to_dataset` pads and flags | radiosondes, aircraft, long-duration balloons | time range, instrument | Dataset, format `trajectory`, dims `(flight, sample)` |
| `list_stations` | [`obs/trajectory.py`][trajectory] | passes on to the reader's `list_stations` | radiosonde station list | instrument name | pandas table |
| `fetch_sondehub` | [`obs/_traj_sondehub.py`][traj-sondehub] | calculates nothing scientific; downloads files | SondeHub download | dates, region | files on disk |
| `load_time_height` | [`obs/time_height.py`][time-height] | passes on to `_th_alomar.load`; `_to_dataset` | ALOMAR lidar as time-height sections | time range, `"ALOMAR"` | Dataset, format `time_height`, dims `(time, level)` |
| `grid_limb_sounders` | [`grid/limb.py`][grid-limb] | `_grid_arrays` (same file) calculates, using [`profiles.py`][profiles] | interpolate profiles to common regular heights | `profile` Dataset (native) | `profile` Dataset with `gridding` attribute |
| `grid_nadir_sounders` | [`grid/nadir.py`][grid-nadir] | `_grid_arrays` (same file) calculates, using [`swath.py`][swath] | regular along/cross-track distance grid, regular heights, gap filling | `swath` Dataset (native) | `swath` Dataset with `gridding` attribute |
| `grid_trajectories` | [`grid/trajectories.py`][grid-traj] | calculates | radiosonde ascents to a regular height grid | `trajectory` Dataset (sondes only) | `profile` Dataset, `converted_from="trajectory"` |
| `grid_time_height` | [`grid/time_height.py`][grid-th] | `_grid_arrays` (same file) calculates | time bins and a common height lattice | `time_height` Dataset | `time_height` Dataset with `gridding` |
| `grid_4d` | [`grid/grid_4d.py`][grid-4d] | `_from_fields` or `_from_dataset` | put model fields or a regular Dataset into the 4-D format | fields or Dataset | Dataset, format `grid_4d`, dims `(time, x, y, level)` |
| `to_profiles` | [`data/convert.py`][convert] | `_swath_to_profiles` or `_time_height_to_profiles` calculate (reshape only) | re-express swath or time-height data as profiles | `swath` or `time_height` Dataset | `profile` Dataset |
| `select_profiles`, `match_gaps` | [`data/select.py`][select] | calculate (indexing, masking) | choose profiles; copy one Dataset's gaps to another | `profile` Datasets | `profile` Dataset |
| `to_netcdf`, `load_netcdf` | [`data/netcdf.py`][netcdf] | calculate nothing scientific | save and reload any Dataset | Dataset or path | file or Dataset |
| `detrend` | [`analysis/detrend.py`][detrend] | calculates through `_fit_step`, `_butterworth_step` or `_planetary_wave_step` (which calls [`_pw_fit.run`][pw-fit]) | background removal | gridded Dataset | same Dataset plus `<var>_perturbation`, `<var>_background` |
| `analyse_waves` | [`analysis/waves.py`][waves] | passes on: by preset name to [`_waves_limb.py`][waves-limb], [`_waves_swath.py`][waves-swath], [`sonde_bands.py`][sonde-bands], [`sonde_packets.py`][sonde-packets], [`trajectory_wavelet.py`][traj-wavelet], [`_grid_3dp1.py`][grid-3dp1], [`_grid_4dst.py`][grid-4dst] | wave detection and measurement | detrended Dataset, preset name | wave-record Dataset |
| `make_noise_floor`, `apply_noise_floor` | [`analysis/noise_floor.py`][noise] | calculate | amplitude distribution of unrelated profile pairs; compare waves with it | `profile` Dataset(s); `limb_pairs` records | `noise_floor` Dataset; records with `noise_percentile` |
| `find_profile_groups`, `combine_profiles` | [`analysis/_groups.py`][groups] | calculate | groups of three or more near-coincident profiles; merge Datasets | `profile` Dataset(s) | array `(group, member)` of 1-based profile positions; one combined `profile` Dataset |
| `wave_parameters` | [`parameters/engine.py`][engine] | calculates; passes `trajectory_wavelet` records to [`parameters/trajectory.py`][par-traj] and hodograph records to [`parameters/hodograph.py`][hodograph] | potential energy, wavelengths, momentum flux, direction | wave records, detrended Dataset | records plus the derived variables |
| `buoyancy_frequency` | [`parameters/background.py`][background] | calculates | N from a temperature field | temperature, altitude | N (rad s-1) |

---

## 2. How to read the Python

Only what is needed to follow this repository. All examples are real.

### Imports and re-exports

```python
from atmosgw.curate.obs._common import to_datenums, find_instrument   # obs/limb.py
from atmosgw.curate.obs import _limb_saber                            # a whole module
import numpy as np
```

The first line makes two functions of another file usable by name alone, with no prefix. The
second makes the whole file available, so `_limb_saber.load(...)` calls the
function `load` in `_limb_saber.py`. `np.` always means NumPy. MATLAB has no
equivalent: there, every function on the path is visible. Here a name is
visible only if the file imports it, so the import block at the top of a file
tells you where each called function lives.

### Leading underscores

A name beginning with `_` (function `_load_limb_arrays`, file
`_limb_saber.py`) is private: not part of the public interface, free to
change. It is a convention only; the code runs the same.

### Functions, indentation, return

```python
def swap_along_cross(values):                 # obs/_nadir_common.py
    """Exchange a [cross x along (x level)] array's first two axes ..."""
    return np.swapaxes(values, 0, 1)
```

`def` starts a function (MATLAB `function`). There is no `end`: the body is
the indented block, and it ends where the indentation returns. The string in
triple quotes is the help text. `return a, b` returns two values (MATLAB
`[a, b] = f(...)`), received as `a, b = f(...)`.

### Arguments

```python
def load_nadir_sounders(time_range, instrument, *, product="3d", day_night=False, ...):
```

- `time_range`, `instrument` are positional: given in order.
- Everything after the `*` that stands alone must be given by name: `day_night=True`
  (MATLAB name-value pairs). The value after `=` in the definition is the default.
- `**options` in a definition collects all other named arguments into a
  dict called `options`. A dict (dictionary) is a set of name-value pairs,
  like a MATLAB struct with one value per field: `options["n_waves"]` is
  MATLAB `Options.n_waves`. `analyse_waves(ds, preset, var=None, *, ..., **options)`
  receives preset-specific settings such as `n_waves=2` this way.
- In a call, `**` does the reverse: it passes each pair of a dict as if it
  had been typed `name=value`. In `load_limb_sounders`,
  `_load_limb_arrays(time_range, instrument, **options)` is the same as
  writing `keep_outliers=keep_outliers, height_range=height_range, ...` for
  every option. MATLAB: `args = namedargs2cell(Opts); f(TimeRange, Instrument, args{:})`.
- `*args` does the same for positional arguments; `ndst(*args)` in
  `_transform` ([`_waves_limb.py`][waves-limb]) passes a list built at run time.

### Settings dictionaries

The loaders keep their settings in a dict: `settings["height_range"]` (MATLAB
`Settings.HeightRange`). The loaders collect their own arguments into one:

```python
options = {k: v for k, v in locals().items() if k not in ("time_range", "instrument")}
```

This is a loop written on one line (a "dict comprehension"). Read it from the
middle: `locals()` is the dict of the function's current variables, which at
its first line are exactly its arguments; `.items()` gives its name-value
pairs; `for k, v in ...` takes each pair in turn, `k` the name and `v` the
value; `if k not in (...)` skips the two positional arguments; `{k: v ...}`
puts the remaining pairs into a new dict. Written out:

```python
options = {}
for k, v in locals().items():
    if k not in ("time_range", "instrument"):
        options[k] = v
```

The result is `{"keep_outliers": False, "height_range": None, ...}`, one
entry per named argument. In MATLAB an `arguments` block delivers the
name-value options already collected as one struct; this line builds that
struct by hand. The private functions then read `settings["..."]`. In the analysis
code the dict is called `opt`; `_resolve_options`
([`_waves_common.py`][waves-common]) builds it from the preset's defaults
(`CLEAN` or `CLEAN_SWATH`), the MATLAB-matching overrides if
`matlab_compat=True`, and the options you gave.

### Functions stored in dictionaries and passed as arguments

A function or a module is a value like any other.

```python
INSTRUMENTS = {"SABER": {..., "reader": _limb_saber}, "HIRDLS": {..., "reader": _limb_hirdls}}
reader = INSTRUMENTS[name]["reader"]            # obs/limb.py, _prepare
data, file_list = reader.load(read_settings, inst_info, var_names)
```

This is how the instrument is chosen at run time: the instrument name is
looked up in the `INSTRUMENTS` table of the loader, and the table entry holds
the reader module whose `load` function is then called. MATLAB equivalent: a
`switch Instrument` choosing `module_load_SABER` and so on, or a struct of
function handles. Other tables of this kind: `METHODS` in
[`_pw_fit.py`][pw-fit] (planetary-wave fits) and `SCREENS` in
[`obs/_screen.py`][screen] (outlier screens).

Functions are also passed as arguments. In [`_limb_hirdls.py`][limb-hirdls],
`load` defines two small functions `find_file` and `read_file` and hands them
to `loop_days` ([`_limb_tools.py`][limb-tools]), which calls them once per day.
MATLAB equivalent: function handles `@find_file`.

### NumPy arrays

| Python | MATLAB | Note |
|---|---|---|
| `a[0, 0]` | `a(1, 1)` | indices start at 0 |
| `a[i, :]`, `a[i]` | `a(i+1, :)` | a row |
| `a[2:5]` | `a(3:5)` | the end index is not included |
| `a[-1]` | `a(end)` | |
| `a[mask]` | `a(mask)` | logical indexing |
| `a.shape` | `size(a)` | |
| `np.nanmean(a, axis=0)` | `mean(a, 1, 'omitnan')` | axis numbers start at 0 |
| `a.T`, `np.transpose(a, (1, 0, 2))` | `a.'`, `permute(a, [2 1 3])` | |
| `a * b` | `a .* b` | always element by element |
| `a @ b` | `a * b` | matrix product (rare here) |
| `np.where(c, x, y)` | `y(c) = x(c)` on a copy | returns a new array |

Broadcasting: arrays of different shape combine if their trailing dimensions
match or are 1, as MATLAB implicit expansion. `start[:, None] + time_ms / DAY_MS`
in `event_times` ([`_limb_saber.py`][limb-saber]) adds a per-event column
`[events x 1]` to an `[events x levels]` array; `[:, None]` adds the length-1
dimension.

Memory order: NumPy stores rows contiguously (C order), MATLAB columns. A
netCDF variable read here has its dimensions in the reverse of the order MATLAB
shows. This is why the AIRS reader transposes what it reads
([Section 6](#6-data-structures-and-array-orientation)).

### Copies, in-place changes and new arrays

Unlike MATLAB, assigning or passing an array does not copy it. `b = a` gives
a second name for the same memory, and a function can change its caller's array.

| Pattern | Effect | Example |
|---|---|---|
| `a[mask] = np.nan`, `flag[i] \|= bit` | changes the existing array | `nadir_fill_to_nan` ([`obs/_common.py`][obs-common]); `set_state` ([`data/states.py`][states]) |
| `np.where(...)`, `a - b`, `a.copy()`, `np.array(a)` | new array | `tp = np.where(no_value, 0.0, pert)` in `_prepare` |
| function with `copy=False` | works in the caller's arrays to save memory | `clip_to_height_range`, `mask_points` ([`profiles.py`][profiles]) as called from `_load_limb_arrays` |
| `ds.copy()` then `out["name"] = ...` | new Dataset sharing unchanged arrays | end of `detrend`, `wave_parameters` |

`detrend` and `wave_parameters` build their result on `ds.copy()` and return it; the
Dataset you passed in is not changed.

### xarray

```python
ds["temperature"]                  # one variable, with dims ("profile", "level")
ds["temperature"].values           # its NumPy array
ds["temperature"].transpose("profile", "level").values   # array in a stated order
ds.attrs["format"]                 # an attribute: "profile"
ds.isel(level=slice(0, 10))        # the first 10 levels of every variable
```

Dimensions have names, so the analysis code asks for the order it needs by
name (`transpose`) before taking the NumPy array, and does not assume the
stored order. `ds.attrs` is a dict of metadata; several attributes hold JSON
text recording the options used (`gridding`, `detrending`, `analysis`,
`parameters`).

### Attribute access and method calls

`x.y` reads something belonging to `x`: `ds.attrs`, `a.shape`, `np.pi`.
`x.f(...)` calls a function belonging to `x`: `a.astype(float)`,
`ds.copy()`, `reader.load(...)`. A dot never means element-wise arithmetic.

### Compressed idioms, written out

The source uses several one-line forms that have no MATLAB counterpart. Each
is shown once from the code, with its longhand meaning.

**One-line loop that builds a list** (list comprehension), `_load_limb_arrays`
in [`obs/limb.py`][limb]:

```python
var_names = [name for name in var_names if name not in ("SourceProf", "SourceFile")]
```

```python
kept = []                                        # longhand
for name in var_names:
    if name not in ("SourceProf", "SourceFile"):
        kept.append(name)
var_names = kept
```

MATLAB: `VarNames = VarNames(~ismember(VarNames, {'SourceProf', 'SourceFile'}))`.
The same form in curly brackets with `name: value` builds a dict (the
`options` line above); in round brackets it feeds the items to a function one
at a time.

**Inline if/else**, `analyse_waves` in [`analysis/waves.py`][waves]:

```python
set_name = "legacy" if matlab_compat else "default"
```

```matlab
if matlab_compat, set_name = 'legacy'; else, set_name = 'default'; end
```

The value before `if` is used when the condition is true.

**Default with `or`**, same function:

```python
var = var or "temperature"       # if var is None (not given), use "temperature"
```

**Text with values inserted** (f-string), `_prepare` in
[`_waves_limb.py`][waves-limb]:

```python
name = f"{var}_perturbation"     # MATLAB: name = [var '_perturbation']
```

**Unnamed one-line function** (`lambda`), [`obs/_screen.py`][screen]:

```python
PADDING = {"rolling": lambda s: s.get("window_minutes", 10.0) / 2 + 3.0}
```

MATLAB: `Padding.rolling = @(s) getfield_or(s, 'window_minutes', 10) / 2 + 3`,
an anonymous function stored in a struct field (`getfield_or` is not a real
MATLAB function; `s.get(name, default)` returns the dict entry `name`, or the
default if there is none).

**Function defined inside a function**, `_pairs` in
[`_waves_limb.py`][waves-limb]:

```python
def _pairs(data, scales, opt, say=_noop):
    tp, missing = data["tp"], data["missing"]
    ...
    def transform(i):            # can use tp, data, scales, opt of _pairs directly
        spec = _transform(tp[i], data["dz"][i], scales, opt, False, data["core"], data["count"])
        ...
        return spec
```

MATLAB: a nested function, which likewise sees the variables of the function
that contains it. It exists only while `_pairs` runs.

**Several assignments in one line** (unpacking), same function and `detrend`:

```python
tp, missing = data["tp"], data["missing"]        # tp = data["tp"]; missing = data["missing"]
for k, (name, options) in enumerate(chain, start=1):
```

The second line loops over `chain`, a list of `(name, options)` pairs:
`k` counts 1, 2, 3, ... and each pair is split into its two parts. MATLAB:
`for k = 1:numel(Chain), name = Chain{k}{1}; options = Chain{k}{2}; ... end`.

---

## 3. Overall scientific processing

Five routes enter through four loaders, converge on `detrend` (except
aircraft and balloons) and on `analyse_waves`, then `wave_parameters`.

```mermaid
flowchart TD
  subgraph Read["File discovery, reading, instrument QC (obs/)"]
    L[load_limb_sounders]
    N[load_nadir_sounders]
    T[load_trajectories]
    H[load_time_height]
  end
  subgraph Grid["Gridding and interpolation (grid/)"]
    GL[grid_limb_sounders]
    GN[grid_nadir_sounders]
    GT[grid_trajectories<br/>radiosondes only]
    GH[grid_time_height]
    G4[grid_4d<br/>model fields or regular data]
  end
  L --> GL
  N --> GN
  T -->|radiosondes| GT
  H --> GH
  GH -->|to_profiles| D
  GL --> D[detrend<br/>background removal]
  GN --> D
  GT --> D
  G4 --> D
  T -->|aircraft, balloons: not gridded, not detrended| W
  D --> W[analyse_waves<br/>wave detection]
  W --> P[wave_parameters<br/>derived parameters]
  W -.->|limb_pairs only, optional| NF[make_noise_floor / apply_noise_floor]
  NF -.-> P
  P --> S[to_netcdf]
```

Stages within one loader call (limb shown; the nadir loader has the same
stages plus screening and segment numbering):

```mermaid
flowchart LR
  A[check arguments<br/>_prepare] --> B[choose reader<br/>INSTRUMENTS table]
  B --> C[find and read files<br/>reader.load]
  C --> D[instrument-specific steps<br/>inside the reader]
  D --> E[common steps<br/>time, height, geolocation,<br/>physical range, box]
  E --> F[common representation<br/>_to_dataset: names, time type,<br/>state flags, attributes]
```

Stages by kind:

| Kind of stage | Where | Optional? |
|---|---|---|
| File discovery | `find_files`, `list_tree` ([`readers.py`][readers]); `find_in`, `locate`, `choose_file` ([`obs/_common.py`][obs-common]); folder from [`paths.py`][paths] | no |
| Reading | `read_netcdf`, `read_hdf5`, `read_mat` ([`readers.py`][readers]), called by each reader | no |
| Instrument-specific processing | the reader module (`obs/_limb_*.py`, `obs/_nadir_*.py`, `obs/_traj_*.py`, `obs/_th_alomar.py`) | per instrument |
| Quality control and screening | reader (instrument flags, if `instrument_qc=True`); loader (bad geolocation, physical range; nadir: outlier screen) | `instrument_qc`, `screen`, `keep_outliers` |
| Common representation | `_to_dataset` in each loader; formats defined in [`data/formats.py`][formats] | no |
| Gridding and interpolation | `grid/` | required before `detrend` |
| Background removal | [`analysis/detrend.py`][detrend] | required before `analyse_waves`, except `trajectory_wavelet` |
| Wave detection | `analysis/` | |
| Noise floor | [`analysis/noise_floor.py`][noise] | optional, `limb_pairs` records only |
| Derived parameters | `parameters/` | |
| Output and storage | [`data/netcdf.py`][netcdf] | optional at any stage |

Wave analysis presets, by input format:

```mermaid
flowchart TD
  W[analyse_waves ds, preset] --> Q{preset}
  Q -->|limb_1d, limb_pairs| WL[_waves_limb.py<br/>1-D S-transform per profile]
  Q -->|limb_triplets| WG[_waves_limb._analyse_triplets<br/>+ _groups.analyse_groups]
  Q -->|swath_3d, swath_2dp1, swath_2d| WS[_waves_swath.py<br/>2-D or 3-D S-transform per segment]
  Q -->|sonde_bands| SB[sonde_bands.py<br/>band variances, hodograph]
  Q -->|zink01| SP[sonde_packets.py<br/>wavelet packets]
  Q -->|trajectory_wavelet| TW[trajectory_wavelet.py<br/>wavelet cospectra]
  Q -->|grid_3dp1| G3[_grid_3dp1.py]
  Q -->|grid_4dst| G4[_grid_4dst.py]
```

---

## 4. Detailed execution guides

Each guide has a call example, MATLAB-style pseudocode (not runnable; names in
it are either real function names or mapped below it) and an execution table
in call order. "Returns to" says where execution resumes.

### 4.1 Limb and profile instruments

Instruments in the `INSTRUMENTS` table of [`obs/limb.py`][limb]: ACE, Aeolus,
ALOMAR, GNSS, HIRDLS, LIMS, MIPAS, MLS, ROMEX, SABER, SOFIE, Sampler, Misc.

```python
import atmosgw as gw
ds = gw.load_limb_sounders(["2007-01-01", "2007-01-02"], "HIRDLS")
g  = gw.grid_limb_sounders(ds)                 # 18 to 60 km in 0.5 km steps
d  = gw.detrend(g)                             # "savgol", 18 km
w  = gw.analyse_waves(d, "limb_pairs")
p  = gw.wave_parameters(w, d)
```

Pseudocode of the loader:

```matlab
% MATLAB-style pseudocode of load_limb_sounders
Settings = check_arguments(...);                 % _prepare
Reader   = INSTRUMENTS.(Instrument).reader;      % a module: _limb_hirdls, ...
[Data, Files] = Reader.load(Settings, InstInfo, VarNames);   % [profiles x levels], datenum times
Data = Data(mean(Data.Time, 2) in TimeRange, :); % select_profiles
Masks.outside_requested_range = Data.Alt outside HeightRange;
Data = keep only levels with a point in HeightRange;         % clip_to_height_range
Masks.bad_geolocation = abs(Lat) > 90 | Lon < -180 | Lon > 360;
Data.Lon = wrap to -180..180;                    % wrap_file_longitudes
Masks.outside_physical_range = Temp < 100 | (Temp > 400 & Alt < 100);
if ~KeepOutliers, Data.(all but Alt)(any removing mask) = NaN; end   % mask_points
Data = Data(profiles with a level inside the lat/lon box);   % profiles_in_box
ds = dataset(Data, Masks);                       % _to_dataset
```

`check_arguments` and `dataset` are not real names; the real ones are in the
comments.

Execution table, `load_limb_sounders`:

| # | File | Function | What it does | What it changes | When |
|---|---|---|---|---|---|
| 1 | [`obs/limb.py`][limb] | `load_limb_sounders` | Collects its arguments into a dict. Warns for ALOMAR. Calls 2, then 12. Calculates nothing. | | always |
| 2 | [`obs/limb.py`][limb] | `_load_limb_arrays` | Runs steps 3 to 11 in order. | | always |
| 3 | [`obs/limb.py`][limb] | `_prepare` | Using functions of [`obs/_common.py`][obs-common]: checks options (`check_flags`, `check_time_handling`, `check_additional_vars`); finds the instrument without regard to case (`find_instrument`); converts the time range to MATLAB datenums (`to_datenums`); widens it by the `time_handling` rule (`expand_time_range`); finds the data folder ([`paths.py`][paths]). Selects the reader: SABER with `saber_files="orbit"` uses `_limb_saber_orbit` instead of `_limb_saber`. | builds `settings`, `inst_info` | always |
| 4 | [`obs/limb.py`][limb] | `_load_limb_arrays` | Builds `var_names`, the list of arrays the reader must return: `Lat`, `Lon`, `Time`, the main variable (`Temp`, or the instrument's own, e.g. Aeolus wind), `Pres`, `Alt`; with options and for certain readers also `SourceProf`, `SourceFile`, `PresEstimated`, `InstrumentBad`, `APrioriDominated`, `TempErr`, `QcIncomplete`, `PositionFromRef`, `AltSource`. | | always; QC arrays only if `instrument_qc=True` and only for the readers named in the code |
| 5 | reader, e.g. [`obs/_limb_hirdls.py`][limb-hirdls] | `load` | Finds and reads the files day by day and applies the instrument-specific steps. Most readers pass `find_file` and `read_file` to `loop_days` ([`_limb_tools.py`][limb-tools]), which loops over days and stacks them with `concat_profiles` ([`profiles.py`][profiles]). | returns dict of `[profiles x levels]` float64 arrays, times as datenums, and the list of files | always |
| 6 | [`obs/_saber_los.py`][saber-los] | `saber_los_profiles` | Line-of-sight azimuth and yaw mode per profile. | adds `LOSAz`, `YawMode` later (step 11) | SABER with `line_of_sight=True` |
| 7 | [`profiles.py`][profiles] | `select_profiles` | Keeps profiles whose mean time (`_nanmean_rows` in `limb.py`, over levels) is inside the time range. | fewer rows | if any profile is outside |
| 8 | [`profiles.py`][profiles] | `clip_to_height_range` | Removes levels (columns) that have no point inside `height_range`. The masks `outside_requested_range`, `bad_geolocation` (from `_bad_geolocation` in `limb.py`), `instrument_flag` and the reader's qualifying masks are cut to the same levels first. | fewer columns; in place | always |
| 9 | [`obs/_common.py`][obs-common] | `wrap_file_longitudes`, `outside_physical_range` | Latitude and longitude NaN at bad geolocation; longitude to -180..180; mask of temperatures below 100 K, or above 400 K below 100 km. | `Lat`, `Lon`; new mask | always; physical range only if `Temp` exists |
| 10 | [`profiles.py`][profiles] | `mask_points` | Sets every variable except `Alt` to NaN where any mask whose state means "no value" is set. | values to NaN, in place | unless `keep_outliers=True` |
| 11 | [`profiles.py`][profiles] | `profiles_in_box`, `select_profiles` | Keeps profiles with at least one level inside the latitude-longitude box. | fewer rows (data and masks) | only if a box was given |
| 12 | [`obs/limb.py`][limb] | `_to_dataset` | Renames arrays with `OUTPUT_NAMES` (`Temp` to `temperature`, ...); converts datenums to `datetime64[ms]` (`datenum_to_datetime`, [`matlab_time.py`][matlab-time]); builds the `<var>_flag` bit arrays from the masks (`state_flags`, [`profiles.py`][profiles]); writes attributes. | returns the Dataset | always |

Control returns from 12 to `load_limb_sounders`, which returns the Dataset to
your script.

Instrument-specific steps inside the readers (step 5):

| Reader | Instrument-specific calculation |
|---|---|
| [`_limb_saber.py`][limb-saber] | Monthly files. Day of each event from its orbit's start day (`start_days`, `event_days`); time = start day + ms since midnight (`event_times`); altitudes above 1000 km set to NaN ([Trace A](#a-saber-load-grid-detrend-analyse)). |
| [`_limb_saber_orbit.py`][limb-saber-orbit] | The same from per-orbit files (`saber_files="orbit"`). |
| [`_limb_hirdls.py`][limb-hirdls] | `_get_hirdls` reads HDF-EOS5; -999 to NaN; altitude m to km; time from seconds since 1993-01-01; each level's position moved along the track azimuth (`azimuth`, `reckon`, [`geodesy.py`][geodesy]); `APrioriDominated` where the file's temperature precision is negative. |
| [`_limb_mls.py`][limb-mls], [`_limb_mls_height.py`][limb-mls-height] | Quality screening to `InstrumentBad`, `APrioriDominated`, `QcIncomplete`; altitude from geopotential height by default (`mls_height`). |
| [`_limb_ace_gnss.py`][limb-ace-gnss] | ACE and GNSS day files; `PresEstimated`; GNSS `PositionFromRef`. |
| [`_limb_mipas.py`][limb-mipas], [`_limb_sofie.py`][limb-sofie], [`_limb_lims.py`][limb-lims], [`_limb_romex.py`][limb-romex], [`_limb_aeolus.py`][limb-aeolus], [`_limb_alomar.py`][limb-alomar] | One instrument each; read the module docstring for its rules. |
| [`_limb_sampler.py`][limb-sampler] | Reads model-as-instrument output of the sampler (`sampled_from`). |
| [`_limb_ace_gnss.py`][limb-ace-gnss] (Misc) | Your own day files (`misc_path`, `misc_identifier`). |

Execution table, `grid_limb_sounders` ([`grid/limb.py`][grid-limb]):

| # | Function | What it does | When |
|---|---|---|---|
| 1 | `grid_limb_sounders` | `check_native` refuses data already gridded; `gridding_settings` merges options with those of `like=`; calls 2 to 5. | always |
| 2 | `_resolve` | Defaults: `height_scale = np.arange(18, 60.5, 0.5)` km, `interp_type="linear"`, `extrapolate=False`. Clips the scale to `height_range`. | always |
| 3 | `_from_dataset` | Dataset back to MATLAB-named arrays; time to datenums; masks of the states that must spread to interpolated points. | always |
| 4 | `_grid_arrays` | `interpolation_plan` ([`profiles.py`][profiles]) finds, per profile, the bracketing native levels of each target height. Longitudes are unwrapped per profile in radians (`unwrap_rows`, [`matlab_compat.py`][matlab-compat]) before interpolation. `_interpolate` treats each variable: linear in height by default; pressure linear in log(pressure); uncertainties by `interpolate_uncertainty`; whole-number extras by nearest level; `pchip`, `spline`, `makima` give values only where linear does. `Alt` becomes the height scale repeated for each profile. `_grid_outliers`, `_bridged_heights` set the states `filled` and `extrapolated`. `distance_to_previous` ([`grid/_common.py`][grid-common]) gives `dx` if asked. | always |
| 5 | `_to_dataset` | As the loader's, plus the `gridding` attribute (JSON) that `detrend` requires. | always |

The interpolation itself is `interpolate_profiles` in [`profiles.py`][profiles],
which calls `interp1` in [`matlab_compat.py`][matlab-compat] one profile at a
time, using only levels with a finite height; a profile with fewer than three
such levels gives NaN.

Detrending: [4.8](#48-detrending-methods). Wave analysis:
[4.9](#49-wave-analysis-methods-and-presets) (`limb_1d`, `limb_pairs`,
`limb_triplets`). Parameters: [4.11](#411-physical-parameters).

### 4.2 Nadir instruments, 2-D and 3-D

`INSTRUMENTS` in [`obs/nadir.py`][nadir]: AIRS (products `"3d"` and `"2d"`),
IASI (`"3d"`), CrIS (`"2d"`). A 3-D product is retrieved temperature on
`(along_track, cross_track, level)`. A 2-D product is brightness temperature
on `(along_track, cross_track)` or with a `channel` dimension.

```python
ds = gw.load_nadir_sounders(["2007-01-01T00:00", "2007-01-01T00:12"], "AIRS", day_night=True)
g  = gw.grid_nadir_sounders(ds)
d  = gw.detrend(g)                             # "polynomial": 4th order across track
w  = gw.analyse_waves(d, "swath_3d")           # or "swath_2dp1"
p  = gw.wave_parameters(w, d)
```

```matlab
% MATLAB-style pseudocode of load_nadir_sounders (arrays [cross x along x level])
Reader = INSTRUMENTS.(Instrument).reader.(Product);      % _nadir_airs, _nadir_airs2d, ...
Data   = Reader.load(Settings, InstInfo, VarNames);
Flags(isnan(Temp))                 = missing;
Flags(bad Lat/Lon/Time, all levels) = bad_geolocation;
Flags(screen(Temp))                = statistical_outlier;   % IASI by default
Flags(Temp outside physical range) = outside_physical_range;
if ~KeepOutliers, Temp(Flags mean no value) = NaN; end
Data = trim rows read only as padding for the screen;
Flags(scans of implausible width)  = bad_geolocation;
Segment = cumsum(row time gap > limit | placeable changes);
Data = Data(:, :, levels in HeightRange);                  % 3-D only
Data = Data(:, rows with a point in the lat/lon box, :);
if DayNight, Data.DayNight = day_retrieval(Time, Lat, Lon); end
ds = dataset(permute(Data, [2 1 3]));                      % (along, cross, level)
```

Execution table, `load_nadir_sounders`:

| # | File | Function | What it does | When |
|---|---|---|---|---|
| 1 | [`obs/nadir.py`][nadir] | `load_nadir_sounders` | Collects arguments; calls 2 then 9. | always |
| 2 | [`obs/nadir.py`][nadir] | `_load_nadir_arrays` | Runs 3 to 8. | always |
| 3 | [`obs/nadir.py`][nadir] | `_prepare` | Checks options, instrument, product; time range or `granules`. | always |
| 4 | [`obs/_screen.py`][screen] | `resolve` | Chooses the outlier screen: the `screen` option, else the instrument's default (AIRS and CrIS `"none"`, IASI `"rolling"`). If the screen needs neighbouring data, the time range or granule list is widened (`_with_neighbours` in `nadir.py`). | always |
| 5 | reader | `load` | AIRS 3-D: [`_nadir_airs.py`][nadir-airs] ([Trace B](#b-airs-swath-with-daynight)). AIRS 2-D: [`_nadir_airs2d.py`][nadir-airs2d]. IASI: [`_nadir_iasi.py`][nadir-iasi]. CrIS: [`_nadir_cris.py`][nadir-cris]. Returns arrays `[cross x along (x level)]`, times as datenums. | always |
| 6 | [`obs/nadir.py`][nadir], [`obs/_common.py`][obs-common], [`obs/_screen.py`][screen] | inline code; `wrap_file_longitudes`; `rolling_screen` or `pooled_screen`; `outside_physical_range` | Builds the flag array in the order of the pseudocode. A bad position or time flags every level of that footprint. | always; screen only if not `"none"` |
| 7 | [`obs/nadir.py`][nadir], [`obs/_nadir_common.py`][nadir-common] | `_requested_rows`; `plausible_width`; `placeable` | Removes padding rows; flags scans whose width is outside 0.5 to 1.5 of nominal (`WIDTH_FACTORS`, `GEOMETRY`); numbers segments: a new segment starts where the median time step between rows exceeds the instrument's limit or `placeable` changes. | always |
| 8 | [`obs/nadir.py`][nadir], [`profiles.py`][profiles], [`solar.py`][solar] | inline; `in_box`; `day_retrieval` | Level selection by `height_range` (3-D; default `TRUSTED_HEIGHT_KM` in [`_nadir_common.py`][nadir-common]); rows inside the box, with segments renumbered; day/night. | box only if given; `day_retrieval` only if `day_night=True` |
| 9 | [`obs/nadir.py`][nadir] | `_to_dataset` | Swaps the first two axes of every array (`swap_along_cross`, [`_nadir_common.py`][nadir-common]) to `(along_track, cross_track, ...)`; time to `datetime64[us]`; main variable `temperature` (3-D) or `brightness_temperature` (2-D), float32; flags; per-row `granule`, `granule_day`, `segment`. | always |

Execution table, `grid_nadir_sounders` ([`grid/nadir.py`][grid-nadir]):

| # | Function | What it does | When |
|---|---|---|---|
| 1 | `_from_dataset` | Dataset to `[cross x along (x level)]` arrays. | always |
| 2 | `_resolve` | Grid settings from the options and the instrument's `GEOMETRY` entry. | always |
| 3 | `_fill`, `_fill_along_track` | Fills gaps along track before regridding. | per `fill_gaps` (instrument default: AIRS `"none"`, IASI `"linear"`) |
| 4 | `_regrid` | Scan-line instruments (AIRS, IASI): each scan is interpolated to a regular cross-track distance axis and rows to a regular along-track axis, with `regrid`, `swath_distances`, `regular_axis` in [`swath.py`][swath]. Irregular scans are split off (`_split_irregular_scans`) and the pieces rejoined (`_part`, `_join`). | `GEOMETRY[...]["regrid"] == "scan_lines"` |
| 4' | `_regrid_footprints` | CrIS: footprints are triangulated and interpolated (`regrid_footprints`, [`swath.py`][swath]). | `"footprints"` |
| 5 | `_interpolate_with_states` | 3-D only: vertical interpolation to regular heights (`interpolate_levels`, `interpolate_level_flags` in [`swath.py`][swath]); default 3 km steps from the lowest native level. | 3-D |
| 6 | `day_retrieval` ([`solar.py`][solar]) | Recomputed at the gridded positions and times. | if the input has `day_retrieval` |
| 7 | `_distances`, `_to_dataset` | `distance_along`, `distance_cross` coordinates (km); `gridding` attribute. | always |

2-D and 3-D differ as follows.

| Stage | 3-D (`temperature`) | 2-D (`brightness_temperature`) |
|---|---|---|
| Reader | `_nadir_airs`, `_nadir_iasi` | `_nadir_airs2d` (also returns the producer's own perturbation and variance), `_nadir_cris` |
| Level selection, vertical interpolation | yes | none: no `level` dimension |
| `detrend` default variable | `temperature` | `swath_main_variable(ds)` ([`data/formats.py`][formats]); an existing `<var>_perturbation` is replaced only with `overwrite=True` |
| Presets | `swath_3d`, `swath_2dp1`, `swath_2d` (each level separately) | `swath_2d` only: `_two_d_as_levels` presents the field (or each channel) as levels, `_levels_back` restores the shape |
| `wave_parameters` | energy and flux | horizontal wavevector only; no energy or flux (no vertical wavenumber) |

### 4.3 Radiosondes

```python
ds = gw.load_trajectories("2020-01-20", "UKMOsondes")
g  = gw.grid_trajectories(ds)                  # ascent, 0.05 km steps; profile format
d  = gw.detrend(g, "wang05")                   # 2nd-order polynomial in 2-8.9 and 18-24.9 km
w  = gw.analyse_waves(d, "sonde_bands")
p  = gw.wave_parameters(w, d)
```

| # | File | Function | What it does | When |
|---|---|---|---|---|
| 1 | [`obs/trajectory.py`][trajectory] | `load_trajectories`, `_prepare` | Checks options; selects the reader module from `INSTRUMENTS` (`_traj_ukmo_sondes`, `_traj_dwd_sondes`, `_traj_us_sondes`, `_traj_global_sondes`, `_traj_nya_sondes`, `_traj_teamx_sondes`, `_traj_stratnav_sondes`, `_traj_sondehub`, `_traj_rocketsondes`, `_traj_all_sondes`; BASsondes uses `_traj_ukmo_sondes`). | always |
| 2 | reader | `load(settings, inst_info)` | Returns a list with one dict per flight (arrays along the flight, datenum times) and the file list. | always |
| 3 | [`obs/trajectory.py`][trajectory] | `_in_region` | Keeps flights inside the box; for sondes only the first valid position is tested. | if a box was given |
| 4 | [`obs/trajectory.py`][trajectory] | `_to_dataset` | Pads flights with NaN to one `(flight, sample)` array; physical-range mask (`outside_physical_range`); `state_flags`; times to `datetime64`. | always |
| 5 | [`grid/trajectories.py`][grid-traj] | `grid_trajectories` | Refuses non-sondes. `increasing` ([`grid/_common.py`][grid-common]) keeps samples higher than every earlier one (the ascent). `_height_grid` makes the regular heights (`dz_km=0.05`). `_interpolation_plan` finds the two samples around each height. Values are interpolated linearly in height; pressure in log(pressure); longitude unwrapped first; time by `_interpolate_time`. Points bridging a gap in height get state `filled`. | always |
| 6 | [`analysis/detrend.py`][detrend] | `detrend` | For sondes (`converted_from == "trajectory"`) the default `savgol` window is 5 km (`SONDE_LENGTH_KM`), not 18 km. Band presets `wang05`, `allen95` and the band-pass `zink01` are meant for sondes ([4.8](#48-detrending-methods)). | |
| 7a | [`analysis/sonde_bands.py`][sonde-bands] | `analyse_sonde_bands` | Per profile and band: `temperature_variance = mean((T'/T_background)^2)`; `_mean_wavenumber`; if both wind perturbations exist, `_hodograph` (Stokes and rotary quantities). Needs 8 levels (`MIN_LEVELS`). | preset `sonde_bands` |
| 7b | [`analysis/sonde_packets.py`][sonde-packets] | `analyse_sonde_packets` | Wavelet transform (`_transform`, calling `ndst`) of u', v' and T'/T on the longest run of levels with all three; `_packets` finds wave packets above `power_threshold`. Needs 40 levels and wind perturbations. | preset `zink01` |
| 7c | [`analysis/_waves_limb.py`][waves-limb] | as [4.9](#49-wave-analysis-methods-and-presets) | Gridded sondes are profiles, so `limb_1d` also applies. | preset `limb_1d` |
| 8 | [`parameters/engine.py`][engine] | `wave_parameters` | Variance form of potential energy; hodograph quantities from [`parameters/hodograph.py`][hodograph] ([4.11](#411-physical-parameters)). | |

Each analysis function ends in its own `_assemble`, which builds the wave-record Dataset.

### 4.4 Aircraft and balloons

```python
ds = gw.load_trajectories(["2014-01-01", "2014-01-10"], "Loon")
w  = gw.analyse_waves(ds, "trajectory_wavelet")    # no gridding, no detrend
p  = gw.wave_parameters(w)
```

Aircraft and balloon data are not gridded and not passed to `detrend`:
`grid_trajectories` and `detrend` both raise an error naming this preset.

| # | File | Function | What it does | When |
|---|---|---|---|---|
| 1 | [`obs/trajectory.py`][trajectory] | `load_trajectories` | As 4.3; readers `_traj_iagos`, `_traj_faam`, `_traj_loon`. | always |
| 2 | [`analysis/waves.py`][waves] | `analyse_waves` | Passes control to 3. Refuses `matlab_compat=True` and the JuWavelet engine. | preset `trajectory_wavelet` |
| 3 | [`analysis/trajectory_wavelet.py`][traj-wavelet] | `analyse_trajectory_wavelet` | Chooses the platform: `"balloon"` if the instrument is in `BALLOON_INSTRUMENTS` (Loon), else `"aircraft"`; option `platform` overrides. Merges options with `BALLOON` or `AIRCRAFT` defaults. | always |
| 4a | same | `_balloons` | Per flight: segments (`_runs`, `_cut_jumps`), `_despike`, regular 2-minute time grid (`_regrid_time`), linear detrend per segment (`_detrend`), vertical velocity from the altitude difference, wavelet transform (`_transform`, calling `ndst`), noise threshold (`_noise_per_scale`). | balloon |
| 4b | same | `_aircraft` | Straight, level legs (`_legs`), regular 1 km distance grid, short gaps bridged (`_fill_short_gaps`), linear detrend, wavelet transform; coefficients inside the cone of influence set to NaN. | aircraft |
| 5 | same | `_assemble` | Wave records on `(flight, sample)` with the cospectra per scale. | always |
| 6 | [`parameters/trajectory.py`][par-traj] | `trajectory_parameters` | Called by `wave_parameters` when the records' `preset` attribute is `trajectory_wavelet`. Momentum flux from the cospectra, kinetic energy, temperature variance. `colocated_profiles` (same file) supplies background temperature from nearby profiles. | |

### 4.5 Ground-based time-height data

```python
ds = gw.load_time_height("2007-06-04", "ALOMAR")
g  = gw.grid_time_height(ds)                   # time bins, common height lattice
pr = gw.to_profiles(g)                         # one profile per time
d  = gw.detrend(pr)
w  = gw.analyse_waves(d, "limb_1d")
```

| # | File | Function | What it does |
|---|---|---|---|
| 1 | [`obs/time_height.py`][time-height] | `load_time_height`, `_prepare` | ALOMAR is the only instrument. Calls 2, then `_to_dataset`. |
| 2 | [`obs/_th_alomar.py`][th-alomar] | `load` | Reads each session; `_lattice_index` places each session's heights on a 0.15 km lattice (`LEVEL_STEP`); `_on_one_grid` puts all sessions on one height axis. |
| 3 | [`grid/time_height.py`][grid-th] | `grid_time_height`, `_grid_arrays` | `_bins` assigns each time to a bin of `time_step`; `average_groups` ([`grid/_common.py`][grid-common]) averages the rows of each bin; `_heights` interpolates to the height scale; `flags_on_grid` carries the states. Lattice levels the data lack are `no_observation`. |
| 4 | [`data/convert.py`][convert] | `to_profiles`, `_time_height_to_profiles` | Relabels `(time, level)` as `(profile, level)`; the site latitude and longitude at every point, each time repeated over its levels; pressure estimated from altitude if absent (`_pressure`, using `height_to_pressure` in [`atmosphere.py`][atmosphere]). |
| 5 | | `detrend`, `analyse_waves`, `wave_parameters` | As limb profiles (4.8, 4.9, 4.11). `detrend` also accepts the `time_height` Dataset directly and then filters along `level`. |

The same lidar is also available as limb-format profiles through
`load_limb_sounders(..., "ALOMAR")` (reader [`_limb_alomar.py`][limb-alomar]);
that route issues a warning pointing here.

### 4.6 4-D gridded data

```python
g = gw.grid_4d(field, centre=(lat0, lon0), x_km=x, y_km=y, altitude_km=z)
d = gw.detrend(g, steps=["savgol"])            # grid_4d has no default preset
w = gw.analyse_waves(d, "grid_3dp1")           # or "grid_4dst"
p = gw.wave_parameters(w, d)
```

| # | File | Function | What it does | When |
|---|---|---|---|---|
| 1 | [`grid/grid_4d.py`][grid-4d] | `grid_4d` | Passes on to `_from_fields` (a model field of the sampler, interpolated to a local km grid around `centre`) or `_from_dataset` (data already regular). `_check_regular` verifies even spacing. Output dims `(time, x, y, level)`. | by type of `source` |
| 2 | [`analysis/detrend.py`][detrend] | `detrend` | `_default_preset` raises for `grid_4d`: a preset or `steps` must be named. | |
| 3a | [`analysis/_grid_3dp1.py`][grid-3dp1] | `analyse_grid_3dp1` | 3-D S-transform of every time step at common scales; cospectra of adjacent steps, Gaussian-averaged in time; frequency from the phase change. `link` may name another dimension. | preset `grid_3dp1` |
| 3b | [`analysis/_grid_4dst.py`][grid-4dst] | `analyse_grid_4dst` | One 4-D S-transform of the whole field; strongest voice per point (`_strongest`); `_refine` replaces Fourier-bin wavenumbers and frequency with local phase gradients. | preset `grid_4dst` |
| 4 | [`parameters/engine.py`][engine] | `wave_parameters` | `_rotate_grid` turns `(wavenumber_x, wavenumber_y)` to east and north; `_add_frequency` adds frequency quantities for `grid_3dp1`. | |

Both presets are marked preliminary in their module docstrings.

### 4.7 Shared data manipulation and conversion

| Task | File | Functions | What is calculated |
|---|---|---|---|
| Time conversion | [`matlab_time.py`][matlab-time] | `datenum`, `datetime_to_datenum`, `datenum_to_datetime` | MATLAB datenum (days from year 0; 719529 = 1970-01-01) to and from `datetime64`. |
| Time range rules | [`obs/_common.py`][obs-common] | `to_datenums`, `expand_time_range` | `"fuzzy"`, `"generous"`, `"strict"` handling of one or two times. |
| Interpolation as MATLAB | [`matlab_compat.py`][matlab-compat] | `interp1`, `unwrap`, `unwrap_rows`, `wrap_to_pi` | MATLAB-matching behaviour for NaN, ordering and ends. |
| Distances and bearings | [`geodesy.py`][geodesy] | `haversine`, `azimuth`, `reckon`, `km2deg` | Sphere of radius 6371 km. |
| Height and pressure | [`atmosphere.py`][atmosphere] | `height_to_pressure`, `pressure_to_height` | US Standard Atmosphere 1976. |
| Solar geometry | [`solar.py`][solar] | `solar_zenith_angle`, `day_retrieval` | [Trace B](#b-airs-swath-with-daynight). |
| Profile operations | [`profiles.py`][profiles] | `concat_profiles`, `select_profiles`, `interpolation_plan`, `interpolate_profiles`, `clip_to_height_range`, `mask_points`, `profiles_in_box`, `state_flags` | Stacking, selection, vertical interpolation, masking, flags. |
| Swath operations | [`swath.py`][swath] | `arc_distance`, `swath_distances`, `regular_axis`, `regrid`, `regrid_footprints`, `interpolate_levels` | Along and cross-track distances; regridding. |
| Data states | [`data/states.py`][states] | `STATES`, `new_flags`, `set_state`, `has_state`, `no_value_mask` | Bit flags per point ([Section 6](#6-data-structures-and-array-orientation)). |
| Format conversion | [`data/convert.py`][convert] | `to_profiles`, `_swath_to_profiles`, `_time_height_to_profiles` | Reshape only: swath point `(along a, cross c)` becomes profile `p = a * n_cross + c` (0-based). |
| Selection | [`data/select.py`][select] | `select_profiles`, `match_gaps`, `profile_mean_times` | Subsets; copying one Dataset's missing points to another. |
| Format check | [`data/formats.py`][formats] | `FORMATS`, `validate`, `problems` | Checks a Dataset against its format definition. |
| Storage | [`data/netcdf.py`][netcdf] | `to_netcdf`, `load_netcdf`, `split_complex`, `join_complex` | Complex spectra are stored as two real arrays. |
| MATLAB structs | [`data/from_matlab.py`][from-matlab] | `profile_from_matlab` | A struct changed in MATLAB back to a profile Dataset. |
| Smoothing | [`analysis/smooth.py`][smooth] | `smooth_array` | Boxcar or Gaussian running mean, optionally ignoring NaN. |

### 4.8 Detrending methods

```python
d = gw.detrend(g)                                         # default preset for the format
d = gw.detrend(g, "savgol", window=10)                    # one preset, one option changed
d = gw.detrend(g, steps=["hindley23", "savgol"])          # a chain of steps
```

All in [`analysis/detrend.py`][detrend]. `detrend` adds
`<var>_perturbation` and `<var>_background` (float32) with flag variables, and
a `detrending` attribute (JSON) recording every step.

```matlab
% MATLAB-style pseudocode of detrend
Chain   = chain_of_steps(Preset, Steps, Params);      % _chain
Current = double(ds.(Var));  Background = zeros(size(Current));
for each Step in Chain
    Fit = fit_of_step(Current);                       % _fit_step, _butterworth_step or _planetary_wave_step
    if highpass,  Current = Current - Fit;  Background = Background + Fit;
    else          Current = Fit;                      % lowpass: smooth what is left
    end
end
ds.([Var '_perturbation']) = Current;  ds.([Var '_background']) = Background;
```

Execution table:

| # | Function | What it does | When |
|---|---|---|---|
| 1 | `detrend` | Refuses trajectory data. `_require_gridded` demands the `gridding` attribute. `check_altitude_km` checks units. | always |
| 2 | `_chain` | Builds the list of `(preset name, options)`. No preset given: `_default_preset` gives `"polynomial"` for swaths, an error for `grid_4d`, else `"savgol"`. Options from the `PRESETS` table, overridden by yours. | always |
| 3 | `_default_variable`, `_input_flag` | Variable to detrend (`temperature`, or the 2-D swath's main variable); starting flags. `current` is a float64 copy. | always |
| 4a | `_planetary_wave_step` | Calls `run` in [`_pw_fit.py`][pw-fit], which selects the method module from `METHODS` and fits per day. Temperature only; one such step per chain. | step `ern18`, `hindley23`, `pwgrid` |
| 4b | `_butterworth_step` | Band-pass along level (SciPy `butter`, `sosfiltfilt`), from `bottom_km` up. | step `zink01` |
| 4c | `_fit_step` | Chooses by the kind of `window` (`_window_kind`): see the next table. | all other steps except `none` |
| 4d | inline | Perturbation = input, background NaN. | step `none` |
| 5 | `_mask_tropopause_kink` | NaN around each profile's tropopause kink (`find_tropopause_kink`). Off by default; `_warn_low_unmasked` warns instead when data reach below 15 km. | `mask_tropopause_kink=True` or `tropopause_kink_km` given |
| 6 | `_fill_outputs`, `_fill_gaps` | Fills NaN in the outputs (zero or linear), marking state `filled`. Done last, so the fits never see filled values. | `fill_nan` given |
| 7 | `_propagate_uncertainty` | Calls `propagate` in [`_detrend_uncertainty.py`][detrend-unc]. | input has `<var>_uncertainty` |
| 8 | `_output_flag`, `_add_uncertainties` | Output flags; writes the variables into `ds.copy()`. | always |

Branches of `_fit_step`:

| `window` | `order` | Function | Calculation |
|---|---|---|---|
| a dict of points per dimension | any | `_smooth_step` | Running mean via `smooth_array`, within each swath segment. |
| a number (sliding), | 0 | `_smooth_step` | Running mean along one dimension. |
| a number (sliding), along `level` | 1 or more | `_savgol_step` | Savitzky-Golay. Frame in levels from `_frame_levels` (window km / level spacing, rounded to odd as MATLAB). `_savgol_rows` on complete rows, `_savgol_gappy` with NaN. |
| `"all"` | any | `_polynomial_step` | One least-squares polynomial per row along `dim` (default `cross_track` for swaths, from `_default_dim`), abscissa = pixel number 1..n, solved by `_least_squares`. |
| pairs of heights (bands) | any | `_bands_step` | One polynomial in height per band and profile; NaN outside the bands. |

Presets (`PRESETS` in [`detrend.py`][detrend]):

| Preset | Filter | Settings | Default for |
|---|---|---|---|
| `savgol` | highpass | order 2, along level, window 18 km (5 km for sondes) | profiles, time-height |
| `polynomial` | highpass | order 4, window `"all"` | swaths (across track) |
| `smooth`, `boxcar` | lowpass | order 0, boxcar | |
| `gaussian` | lowpass | order 0, Gaussian (`GAUSSIAN_SIGMA = 0.65`) | |
| `wang05` | highpass | order 2 in bands 2-8.9 and 18-24.9 km | |
| `allen95` | highpass | order 2 in bands 2-9 and 17-24 km | |
| `zink01` | band-pass | Butterworth order 5, wavelengths 0.45 to 11 km, from 12 km | |
| `ern18` | planetary waves | [`_pw_ern18.py`][pw-ern18]: zonal waves in longitude and time, tides per orbit leg, long vertical oscillation | |
| `hindley23` | planetary waves | [`_pw_hindley23.py`][pw-hindley23]: zonal mean and waves 1-9 against longitude, Gaussian weights in latitude, height, time | |
| `pwgrid` | planetary waves | [`_pw_pwgrid.py`][pw-pwgrid]: longitude-bin means, zonal mean and waves fitted to them | |
| `none` | | perturbation = input | |

The planetary-wave steps need whole days and all longitudes in the Dataset;
incomplete windows are fitted with what is present and get state
`incomplete_fit_window`.

### 4.9 Wave analysis methods and presets

```python
w = gw.analyse_waves(d, "limb_pairs")
w = gw.analyse_waves(d, "limb_1d", n_waves=2, matlab_compat=True)
w = gw.analyse_waves(d, "swath_2dp1", c=0.25)
```

`analyse_waves` ([`analysis/waves.py`][waves]) contains no calculation. It
checks the preset name against `PRESETS` and passes control on:

| Preset | Passed to | Input format | Method |
|---|---|---|---|
| `limb_1d` | `_prepare`, `_taper`, `_choose_voices`, `_single`, `_assemble` in [`_waves_limb.py`][waves-limb] | profile | 1-D S-transform of each profile; strongest voice at each level |
| `limb_pairs` | as above with `_pairs` in place of `_single` | profile, common heights | cospectrum of adjacent profiles; horizontal wavenumber from the phase difference and separation |
| `limb_triplets` | `_analyse_triplets` ([`_waves_limb.py`][waves-limb]), which calls `analyse_groups` ([`_groups.py`][groups]) | profile, with groups | horizontal wavevector fitted to phase differences among three or more profiles (`_solve`, `_triplet`) |
| `swath_3d` | `_analyse_swath`, `_swath_segment`, `_swath_3d` in [`_waves_swath.py`][waves-swath] | swath, 3-D | 3-D S-transform per segment |
| `swath_2dp1` | `_swath_2dp1` (or `_swath_2dp1_steps` if `link` is not `"level"`) | swath, 3-D | 2-D S-transform per level; cospectra of the levels below and above give the vertical wavenumber |
| `swath_2d` | `_swath_2d` | swath, 2-D or 3-D | 2-D S-transform per level; no vertical information |
| `sonde_bands` | `analyse_sonde_bands` | gridded sondes, band-detrended | [4.3](#43-radiosondes) |
| `zink01` | `analyse_sonde_packets` | gridded sondes | [4.3](#43-radiosondes) |
| `trajectory_wavelet` | `analyse_trajectory_wavelet` | trajectory | [4.4](#44-aircraft-and-balloons) |
| `grid_3dp1`, `grid_4dst` | `analyse_grid_3dp1`, `analyse_grid_4dst` | grid_4d | [4.6](#46-4-d-gridded-data) |

Options for the limb and swath presets come from `_resolve_options`
([`_waves_common.py`][waves-common]): the default set (`CLEAN` for limb,
`CLEAN_SWATH` for swath) or, with `matlab_compat=True`, the same with the
MATLAB-matching overrides; then your `**options`. Principal defaults:

| Option | Limb default | MATLAB-matching | Meaning |
|---|---|---|---|
| `c` | 1.0 | same | S-transform scaling parameter |
| `pad` | 20 | same | zero levels added at each end |
| `scales` | `"all"`: 1 to `(n_lev + 2 pad) // 2` | `"unpadded"`: 1 to `floor(n_lev / 2)` | voices, in cycles over the padded profile |
| `boost` | True | same | also compute the Hilbert-boosted amplitude |
| `min_valid_levels` | 5 | same | fewer non-zero levels: profile not analysed |
| `n_waves` | 1 | same | waves kept per point |
| `peak_rule` | `"consistent"` | `"findpeaks"` | how further peaks are chosen when `n_waves > 1` |
| `drop_first_scale` | False | True for `limb_pairs` | ignore the longest voice |
| `max_distance_km`, `max_time_s`, `min_fraction` | 300, 900, 0.5 | same | pair-link screening (flags only) |
| `min_phase_cycles` | 0.025 | same | smaller phase differences are flagged |

| Option | Swath default | MATLAB-matching | Meaning |
|---|---|---|---|
| `c` | 0.25 | same | per dimension if a list is given |
| `n_scales` | 1000 | same | number of Fourier components transformed |
| `height_scaling` | None | `"piecewise"` for `swath_3d` | weight amplitudes with height before the transform, undo after |
| `vertical_sign` | `"phase"` | `"fft"` | source of the sign of the vertical wavenumber (`swath_2dp1`) |
| `amplitude_at_peak` | True | False | `swath_2dp1`: amplitude at the chosen wavevector, not the level's strongest voice |
| `zero_horizontal_wavenumbers` | True | False | allow components with a zero along or cross-track wavenumber |
| `min_segment_rows` | 4 | same | shorter segments are not analysed |
| `link` | `"level"` | same | dimension linked by cospectra in `swath_2dp1` |

Limb presets, execution table ([Trace C](#c-stockwell-transform-from-analyse_waves) follows it with arrays):

| # | Function | What it does | Changes |
|---|---|---|---|
| 1 | `_prepare` | Takes `<var>_perturbation` as float64 `[profile x level]`; checks regular ascending levels (spread below 1 %); for pairs, that all profiles share heights. `tp` = perturbation with NaN replaced by 0. `missing` = NaN or state `filled`. `dz` per profile. | builds `data` dict |
| 2 | `_taper` | Optional zeroing and ramp at the ends. | `data["tp"]`, `data["core"]`, `data["count"]` |
| 3 | `_choose_voices` | The scales, the same for every profile. | `scales` |
| 4 | `_single` or `_pairs` | Loop over profiles or pairs: `_transform` (the call to `ndst`), peak choice, measurement, flags. | output arrays |
| 5 | `_assemble` | Wave-record Dataset; `analysis` attribute (JSON). | Dataset |

Swath presets, execution table:

| # | Function | What it does |
|---|---|---|
| 1 | `_analyse_swath` | Default variable; `_two_d_as_levels` for 2-D fields; loops over along-track segments; marks short or failed segments `not_analysed`; sets wavenumbers and phase to NaN where `no_peak` or `not_analysed` (amplitudes are kept). |
| 2 | `_prepare_swath` | `tp` `(along, cross, level)` with NaN as 0; spacing `[dx_along, dx_cross, dz]` from the distance coordinates; regularity checks; `runs` = row ranges of the segments. |
| 3 | `_height_weights` | Weights per level if `height_scaling` is set. |
| 4 | `_swath_segment` | Transposes the segment to `[cross x along x level]` (`DS_TO_M = (1, 0, 2)`) and calls the preset's function; transposes results back. |
| 5 | `_guided` | Chooses the scales: the `n_scales` strongest Fourier components (`guided_fourier_scales` of `ndst`). |
| 6 | `_transforms`, `_batched_ndst`, `_boost` | The transform: `ndst(x, scales, spacing, c, "noboost")`, with the scales split into batches run at the same time and the largest voice kept; then the Hilbert boost. |
| 7 | `_swath_3d`, `_swath_2dp1`, `_swath_2d`, `_amplitudes` | Wavenumbers from `F1` (cross), `F2` (along), `F3` (level); phase from `C`; amplitudes from `A`, divided by the height weights. |
| 8 | `_assemble_swath` | Wave-record Dataset on `(along_track, cross_track, level)`. |

In `_swath_2dp1` the vertical wavenumber of level i is
`phase_difference / (2 pi * 2 dz)`, from the cospectra of levels i-1 and i+1
averaged over neighbouring levels with Gaussian weights (weights at or below
`link_weight_min` dropped). The lowest and highest levels use the nearest
complete pair (`_linked`).

The optional engine `engine="juwavelet"` ([`juwavelet_engine.py`][juwavelet])
replaces `ndst` in `_transform` for `limb_1d` and `limb_pairs` only.

### 4.10 Noise floor

```python
floor = gw.make_noise_floor(d)                 # d: detrended, gridded profiles
w     = gw.analyse_waves(d, "limb_pairs")
w     = gw.apply_noise_floor(w, floor)
```

All in [`analysis/noise_floor.py`][noise]. The module describes the method as
new and preliminary, after Wright and Gille (2013). It applies to `limb_pairs`
records only.

```matlab
% MATLAB-style pseudocode of make_noise_floor
Spec = analyse_waves(Profiles, 'limb_pairs', full_spectrum=true);   % spectra per profile
for each window (latitude, longitude, day)                          % _windows
    Pairs = random pairs of profiles in the window at least
            min_separation_hours apart;                             % _draw_pairs, _draw_disjoint_pairs
    Amp   = covarying amplitude of each unrelated pair's cospectrum peak;   % _pools, _pair_peaks
    Floor(window, altitude, wavenumber, :) = percentiles(Amp);      % _percentiles
end
```

| # | Function | What it does | When |
|---|---|---|---|
| 1 | `make_noise_floor` | Calls `analyse_waves(source, "limb_pairs", var, full_spectrum=True)` to obtain every profile's spectrum. | always |
| 2 | `_windows` | Assigns profiles to windows by `layout` (`"sliding"` default). | always |
| 3 | `_draw_pairs` or `_draw_disjoint_pairs` | Draws profile pairs separated in time by at least `min_separation_hours` (24), so that the two profiles of a pair do not see the same wave. | `_draw_disjoint_pairs` if `layout="paper"`, else `_draw_pairs` |
| 4 | `_pools` | Cospectrum of each drawn pair, peak chosen by the same `_pair_peaks` as the analysis, amplitude pooled by altitude and wavenumber. | always |
| 5 | `_percentiles`, `_bootstrap` | Percentiles of each pool (`PERCENTILES`); spread from resampling. | `_bootstrap` only if `bootstrap` is not 0 |
| 6 | `apply_noise_floor` | `_Lookup.table` finds each wave's window; `_percentile_of` gives `noise_percentile`; `_at_percentile` gives `noise_floor` at `floor_percentile` (99). Sets `wave_flag` bit 64 (`below_noise_floor`) or 128 (`no_noise_floor`). Values are removed only if `mask` is given. | |

### 4.11 Physical parameters

```python
p = gw.wave_parameters(w, d)                   # d supplies the background temperature
N = gw.buoyancy_frequency(d["temperature_background"], d["altitude"])
```

`wave_parameters` in [`parameters/engine.py`][engine]. Equations and sources:
[theory.md](theory.md).

```matlab
% MATLAB-style pseudocode of wave_parameters (limb_pairs records)
A   = records.amplitude_covarying;                 % _amplitude_name
T   = background temperature at the pair;          % _Sampler: mean of the two profiles
P   = background pressure (geometric mean), else height_to_pressure(altitude);
rho = 100 * P ./ (R * T);                          % background.air_density
N   = sqrt(mean of N^2 over 5 km);                 % _background_n
Ep  = 0.5 * (g ./ N).^2 .* (A ./ T).^2;
Lz  = 1 ./ abs(records.wavenumber_level);
Lh  = 1 ./ abs(records.wavenumber_link);
MF  = rho .* Ep .* (1 ./ Lh) ./ (1 ./ Lz) * 1e3;   % mPa
```

| # | Function | What it does | When |
|---|---|---|---|
| 1 | `wave_parameters` | Records with `preset == "trajectory_wavelet"` go to `trajectory_parameters` and return. | |
| 2 | `_amplitude_name` | With `amplitude="voice"`: `amplitude_covarying` if the records have a `pair` or `group` dimension, else `amplitude_voice`. Records with only `temperature_variance` (sonde bands) use the variance. | |
| 3 | inline | `geometry`: `"pairs"`, `"groups"`, `"bands"` (band or packet) or `"points"`, from the dimensions. | |
| 4 | `_Sampler` | Reads background variables at the records' points. Pairs: mean of the two profiles (geometric mean for pressure). | not for 2-D swath records |
| 5 | `height_to_pressure`; `air_density` ([`background.py`][background]) | Pressure if the background has none; density `rho = 100 p / (R_d T)`, `R_d = 287.05` (286.9 with `matlab_compat=True`). | unless given as arguments |
| 6 | `_background_n` | N from the background temperature: `buoyancy_frequency_squared`, averaged over `buoyancy_window_km` (5 km) by `smooth_levels`; N below 0.005 rad s-1 becomes NaN with flag bit 4096. With `matlab_compat=True` or a number given, N is fixed (0.02). | default |
| 7 | inline | `potential_energy = 0.5 (g/N)^2 (A/T)^2`; variance form `0.5 (g/N)^2 var` for sonde bands. `vertical_wavelength = 1/abs(wavenumber_level)`. | amplitude or variance present |
| 8 | inline | Pairs: `horizontal_wavelength = 1/abs(wavenumber_link)`; `momentum_flux = rho Ep kh / abs(m) * 1e3` (mPa). | records have `wavenumber_link` |
| 9 | `_rotate` or `_rotate_grid` | Swaths: along and cross-track wavenumbers to east and north using the bearing of the grid at each point (`_centred_bearing`; `_forward_bearing` with `matlab_compat=True`). Triplets already hold east and north. | swath, grid, triplet records |
| 10 | inline | Sign flip so that `m <= 0` (upward propagation assumed); `momentum_flux_zonal`, `momentum_flux_meridional = rho/2 (g/N)^2 (A/T)^2 (k, l)/abs(m) * 1e3`; `momentum_flux` = their magnitude; `direction = mod(atan2(k_east, k_north), 360)`. | as 9, with a vertical wavenumber |
| 11 | `hodograph_parameters` ([`hodograph.py`][hodograph]) | Intrinsic frequency, direction, horizontal wavelength from wind hodographs; flag bits 256, 512. | records have `axial_ratio` |
| 12 | inline | New variables put in the records' dimension order; `parameters` attribute (JSON). | always |

No correction for the observational filter or for attenuation is applied; the
`parameters` attribute records this as `"corrections": "none ..."`.

---

## 5. Worked traces

Each trace can be followed in a debugger: set a breakpoint at the named
function and step. Indentation shows who calls whom; "returns to" shows where
execution resumes. Array shapes use `P` profiles, `L` levels.

### A. SABER: load, grid, detrend, analyse

```python
ds = gw.load_limb_sounders("2007-01-01", "SABER")
g  = gw.grid_limb_sounders(ds)
d  = gw.detrend(g)
w  = gw.analyse_waves(d, "limb_pairs")
```

**Load.**

1. `load_limb_sounders` ([`obs/limb.py`][limb]) receives `"2007-01-01"` and
   `"SABER"`. It builds `options` and calls
   `_load_limb_arrays(time_range, instrument, **options)`.
2. `_load_limb_arrays` calls `_prepare` (same file).
   - `to_datenums` ([`obs/_common.py`][obs-common]) gives `733043.0`.
   - `expand_time_range(733043.0, "fuzzy")` returns
     `[733043.0, 733044.0 - 1e-8]`: one whole-day value means that whole day.
   - `find_instrument` matches `"SABER"`; `reader = _limb_saber`
     (`saber_files="monthly"` is the default).
   - Returns `settings`, `inst_info`, `reader` to `_load_limb_arrays`.
3. `_load_limb_arrays` builds
   `var_names = ["Lat", "Lon", "Time", "Temp", "Pres", "Alt"]` (no extras apply
   to SABER by default) and calls
   `_limb_saber.load(read_settings, inst_info, var_names)`.
4. `load` ([`obs/_limb_saber.py`][limb-saber]) loops over days
   `733042` and `733043` (the day before is read as well, because an orbit
   that starts before midnight holds profiles of the next day). For each day:
   - `find_in(inst_info, "December2006")` then `"January2007"`: files whose
     name contains the month and year. `choose_file` with `newest_version`
     picks one if several versions exist.
   - First use of a monthly file: `read_netcdf(chosen, ["date", "orbit", "time"])`
     ([`readers.py`][readers]) reads those variables for every event.
     `start_days` finds the day each event's orbit started; `event_days`
     gives each event's own day as `floor(start + median time / DAY_MS)`.
   - `events` = the rows of the file whose event day is this day.
   - `_day_store(path, info, events, var_names)` reads only those rows
     (`read_netcdf(..., rows=events)`) of `tplatitude`, `tplongitude`,
     `pressure`, `tpaltitude`, `ktemp` (table `FILE_NAMES`). Each is
     `[events x levels]` float64, fill values already NaN. It sets
     `Alt > 1000` to NaN and computes
     `Time = start[:, None] + time_ms / DAY_MS` in `event_times`
     (datenums, `[events x levels]`; negative times NaN). Returns `store`.
   - `concat_profiles` then `conform_vars` ([`_limb_tools.py`][limb-tools])
     stack the day's pieces and put any `additional_vars` on the same grid.
   - After the loop, `concat_profiles(days, var_names, consume=True)` stacks
     the days. Returns `(data, file_list)` to `_load_limb_arrays`.

   At this point `data["Temp"]` is `[P0 x L0]`: every event of both days on
   the file's native levels.
5. Back in `_load_limb_arrays`:
   - Time selection. `mean_time = _nanmean_rows(data["Time"])`, one value
     per profile. Profiles with `mean_time` outside the expanded range are
     dropped by `select_profiles` ([`profiles.py`][profiles]). Arrays become
     `[P x L0]`, `P <= P0`.
   - Height. `height_range` defaults to the instrument's entry in
     `INSTRUMENTS` (SABER: 0 to 120 km). `outside` marks points outside it.
     `levels` = columns with at least one finite, inside point.
     `clip_to_height_range` keeps those columns in every array: `[P x L]`.
   - Geolocation. `_bad_geolocation` marks `abs(Lat) > 90`, `Lon < -180` or
     `Lon > 360`. There, `Lat` and `Lon` become NaN. `wrap_file_longitudes`
     puts longitude in -180 to 180.
   - Physical range. `outside_physical_range(Temp, Alt)` marks
     `Temp < 100` or (`Temp > 400` and `Alt < 100`).
   - `mask_points` sets `Temp`, `Pres`, `Lat`, `Lon`, `Time` (all but `Alt`)
     to NaN where a "no value" mask is set (skipped with `keep_outliers=True`).
   - No latitude-longitude box was given, so `profiles_in_box` is not called.
   - The masks are stored in `settings["state_masks"]`. Returns
     `(data, settings)` to `load_limb_sounders`.
6. `load_limb_sounders` calls `_to_dataset(data, settings, call)`. `Temp`
   becomes `ds["temperature"]` on `(profile, level)`; `Time` becomes
   `ds["time"]` (`datetime64`); the masks become `ds["temperature_flag"]`
   and `ds["pressure_flag"]` (uint16 bit flags). The Dataset is returned to
   your script.

**Grid.** `grid_limb_sounders(ds)` ([`grid/limb.py`][grid-limb]):
`_from_dataset` turns the Dataset back into `Lat`, `Lon`, `Time` (datenums),
`Temp`, `Pres`, `Alt`; `_grid_arrays` interpolates every profile to
`height_scale` = 18, 18.5, ..., 60 km (85 levels). `Temp` goes from `[P x L]`
on irregular native heights to `[P x 85]`. `Alt` becomes the height scale
repeated `P` times. `_to_dataset` returns the Dataset with the `gridding`
attribute.

**Detrend.** `detrend(g)` ([`analysis/detrend.py`][detrend]): `_chain` gives
one step, `("savgol", {order 2, dim "level", window 18.0, ...})`.
`_fit_step` sees a sliding window of order 2 along `level` and calls
`_savgol_step`. `_frame_levels(18.0, 0.5)` gives a frame of 37 levels
(18 / 0.5 = 36, made odd). The fit is the background. In `detrend`,
`current = current - fit` and `background = background + fit`. Outputs:
`temperature_perturbation` and `temperature_background`, `[P x 85]`, float32.

**Analyse.** `analyse_waves(d, "limb_pairs")`: continued in
[Trace C](#c-stockwell-transform-from-analyse_waves). Output dims
`(pair, level)`, `P - 1` pairs.

### B. AIRS swath with day/night

```python
ds = gw.load_nadir_sounders(["2007-01-01T00:00", "2007-01-01T00:12"], "AIRS", day_night=True)
```

1. `load_nadir_sounders` ([`obs/nadir.py`][nadir]) builds `options`
   (including `day_night=True`) and calls `_load_nadir_arrays`.
2. `_load_nadir_arrays` calls `_prepare`: checks, datenums, product `"3d"`,
   so `inst_info["reader"]` resolves to the module `_nadir_airs`
   (the AIRS entry of `INSTRUMENTS` holds `{"3d": _nadir_airs, "2d": _nadir_airs2d}`).
   `_screen.resolve` gives screen `"none"` for AIRS, so no padding is read.
3. `_load_nadir_arrays` calls `_nadir_airs.load(load_settings, inst_info, var_names)`
   ([`obs/_nadir_airs.py`][nadir-airs]).
   - `candidate_granules(settings)` lists `(day, granule)` pairs whose nominal
     mid-time is within 15 minutes of the range. Granule `g` (1 to 240) of a
     day has nominal mid-time `day + FIRST_START + (g - 0.5) * GRANULE_DAYS`
     (first start 00:05:28, 6 minutes each).
   - `find_file` looks for the daily file `<root>/2007/airs_2007d001.nc`,
     then the granule file `<root>/2007/001/airs_2007_001_<ggg>.nc`, then
     anywhere below the root (`locate`).
   - `read_netcdf(path, ["l1_time", "l1_lat", "l1_lon", "ret_temp"], rows=...)`
     reads the wanted granules. As read, one granule is `l1_lat` `[135 x 90]`
     (along x cross) and `ret_temp` `[135 x 90 x 27]`. `ret_z` gives the 27
     heights; if it is all zero or NaN, the constant `AIRS_LEVELS` is used.
   - Per granule: `nadir_fill_to_nan` sets fill values to NaN in place.
     `time = J2000 + l1_time.T / 86400` converts seconds since 2000-01-01 to
     datenums and transposes to `[90 x 135]` (cross x along). The granule is
     kept if its mean time is inside the time range. `Lat`, `Lon` are
     transposed (`.T`); `Temp = np.transpose(ret_temp, (1, 0, 2))` is
     `[90 x 135 x 27]`.
   - Granules are sorted by mean time and joined along axis 1 (along track).
     Returns `data` with `Lat`, `Lon`, `Time` `[90 x A]`, `Temp`
     `[90 x A x 27]`, `Alt` `[27]`, and per-row `Granule`, `Day`,
     `SourceFile`, `SourceRow` `[A]`, where `A` = 135 x number of granules.
4. Back in `_load_nadir_arrays`, in order: longitudes wrapped
   (`wrap_file_longitudes`); flags built (`missing`, `bad_geolocation`,
   `outside_physical_range`); `Temp` set to NaN where a flag means "no
   value"; scan widths checked (`plausible_width`); `Segment` numbered;
   levels cut to `height_range` (default `TRUSTED_HEIGHT_KM`; `Temp` becomes
   `[90 x A x L]`); no box, so no rows removed.
5. Day/night. Because `settings["day_night"]` is true, `_load_nadir_arrays`
   executes

   ```python
   data["DayNight"] = day_retrieval(data["Time"], data["Lat"], data["Lon"], datenum=True)
   ```

   `day_retrieval` ([`solar.py`][solar]) receives three `[90 x A]` arrays
   (datenums, degrees north, degrees east) and immediately calls
   `solar_zenith_angle(time, lat, lon, datenum)`.
6. `solar_zenith_angle` (same file), element by element on `[90 x A]`:
   - `d = time - 730486.5`: days since 2000-01-01 12:00 UT.
   - Mean anomaly `g = 357.529 + 0.98560028 d`; mean longitude
     `q = 280.459 + 0.98564736 d` (degrees).
   - Ecliptic longitude `q + 1.915 sin g + 0.020 sin 2g`; obliquity
     `23.439 - 0.00000036 d`.
   - Declination `asin(sin(obl) sin(ecl))`; right ascension
     `atan2(cos(obl) sin(ecl), cos(ecl))`.
   - Greenwich sidereal time `18.697374558 + 24.06570982441908 d` hours;
     local sidereal time `+ lon / 15`; hour angle `h = lst / 12 * pi - ra`.
   - `cos_sza = sin(lat) sin(dec) + cos(lat) cos(dec) cos(h)`.
   - Returns `acos(cos_sza)` in degrees, `[90 x A]`, to `day_retrieval`.
7. `day_retrieval` builds `out` full of NaN, sets `out = 1.0` where
   `sza < 96.0` and `0.0` where `sza >= 96.0` (NaN remains where position or
   time is NaN), and returns `out` `[90 x A]` to `_load_nadir_arrays`, which
   stores it as `data["DayNight"]`, then returns `(data, settings)` to
   `load_nadir_sounders`.
8. `load_nadir_sounders` calls `_to_dataset`. Its helper `t`
   (`swap_along_cross`) exchanges the first two axes of every array. The
   line

   ```python
   v["day_retrieval"] = (ac, t(data["DayNight"]).astype(np.float32))
   ```

   writes `ds["day_retrieval"]` on `(along_track, cross_track)`, `[A x 90]`,
   float32. `ds["temperature"]` is `[A x 90 x L]`. The Dataset is returned to
   your script.

The threshold 96 degrees is the default of the `threshold` argument of
`day_retrieval`; the loader does not pass another value.
`grid_nadir_sounders` does not interpolate `day_retrieval`: it calls
`day_retrieval` again with the gridded positions and times.

### C. Stockwell transform from `analyse_waves()`

```python
w = gw.analyse_waves(d, "limb_pairs")          # d from Trace A: P profiles x 85 levels, dz = 0.5 km
```

1. `analyse_waves` ([`analysis/waves.py`][waves]): `"limb_pairs"` is in
   `PRESETS`; none of the special presets match; `set_name = "default"`.
2. Preset selection. `opt = _resolve_options("limb_pairs", "default", {})`
   ([`_waves_common.py`][waves-common]) returns the `CLEAN` settings:
   `c = 1.0`, `pad = 20`, `scales = "all"`, `n_waves = 1`, ... The preset is
   not a swath preset, so execution continues in `analyse_waves` with
   `pairs = True`.
3. Preparation. `data = _prepare(d, "temperature", True)`
   ([`_waves_limb.py`][waves-limb]):
   - `pert` = `temperature_perturbation` as float64 `[P x 85]`.
   - Level spacing must be regular within 1 % and all profiles on the same
     heights, else `ValueError`.
   - `tp = np.where(no_value, 0.0, pert)`: NaN replaced by 0 (new array).
   - `missing` = NaN, or state `filled` in `temperature_perturbation_flag`.
   - `dz` `[P]` = mean height step of each profile (0.5).
   - Returns the dict `data` with `tp`, `missing`, `dz`, `altitude`,
     `latitude`, `longitude`, `time`.
   `_taper(data, opt, "default")` does nothing to the values by default
   (`taper=False`) and sets `data["core"]`, `data["count"]`.
4. Voices. `scales = _choose_voices(opt, 85)`: `n_pad = 85 + 2 * 20 = 125`;
   `"all"` gives `1, 2, ..., 62` (`125 // 2`). A scale is the number of
   cycles over the padded profile, so scale `s` has vertical wavelength
   `125 * 0.5 / s` km.
5. `analyse_waves` calls `_pairs(data, scales, opt, say)`.
   - Geometry of every pair, `[P-1 x 85]`: `separation = haversine(...)`
     ([`geodesy.py`][geodesy]) between profile `p` and `p + 1` at each level
     (km); `time_difference` (s).
   - Loop over pairs. For each profile once, the nested function
     `transform(i)` calls `_transform(tp[i], dz[i], scales, opt, False, ...)`.
6. The numerical transform, `_transform`:
   - Returns `None` (profile not analysed) if `dz` is not finite or fewer
     than `min_valid_levels` (5) values are non-zero.
   - `np.pad(tp, 20)`: 20 zeros at each end, length 125.
   - `st = ndst(padded, scales, [dz], [c], "noboost")`. `ndst` is the external
     package; it computes the S-transform voices and returns a dict.
   - `cut` removes the padding. Returns
     `ST` complex `[62 x 85]` (scale x level), `freqs` `[62]` (km-1), and
     the strongest voice at each level: `C` (complex), `A` (amplitude), `F1`
     (wavenumber), `HA` (Hilbert amplitude), each `[85]`.
   - Execution resumes in `_pairs`.
7. Combination. `cospectrum = spec_a["ST"] * np.conj(spec_b["ST"])`,
   `[62 x 85]`, for profiles `a = p`, `b = p + 1`.
8. Peak selection. `size, index = _pair_peaks(cospectrum, opt)`:
   `size = abs(cospectrum)`; with `n_waves = 1`, `_choose_peaks` returns
   `argmax` over scales at each level (the first on ties). `index` is
   `[1 x 85]`. With `n_waves > 1`, `_findpeaks` finds local maxima as MATLAB
   `findpeaks`, sorted by size.
9. Measurement at the chosen scale of each level (`s_a`, `s_b` = the two
   profiles' complex voices there):
   - `amplitude_voice = abs(s_a)`, `amplitude_voice_b = abs(s_b)`.
   - `amplitude_covarying = sqrt(abs(s_a * conj(s_b)))`.
   - `wavenumber_level = freqs[peak]` (km-1).
   - `phase_difference = angle(conj(s_a) * s_b)`: phase of b minus phase of a.
   - `wavenumber_link = phase_difference / (2 pi) / separation` (km-1).
   - Flags: `no_peak`, `phase_difference_too_small` (below 0.025 cycles),
     `link_too_far_or_late` (over 300 km or 900 s, or unknown geometry),
     `too_few_linked_levels`. Values are kept where flagged.
   - Pair position: `_midpoint`; time: midpoint; altitude: mean.
   - Returns the dict `out_vars` to `analyse_waves`.
10. Output construction. `_assemble(d, "temperature", "limb_pairs", "default",
    opt, scales, data, out_vars, ("pair", "level"))` builds the Dataset:
    each array on `(pair, level)`, `wave_flag` with `flag_masks` and
    `flag_meanings`, attributes `format = "wave_record"`, `preset`, and
    `analysis` (JSON of the options, versions of `ndst` and this package).
    Returned to `analyse_waves`, which returns it to your script.

For `limb_1d`, step 5 calls `_single` instead: per profile, `_transform` with
boosting, `_unboosted` recovers the same voice before boosting, and
`amplitude_voice`, `amplitude_boosted`, `wavenumber_level`, `phase` come from
`A`, `F1` and `angle(C)`.

### D. Derived physical parameters

```python
p = gw.wave_parameters(w, d)                   # w from Trace C, d from Trace A
```

1. `wave_parameters` ([`parameters/engine.py`][engine]) receives `records = w`
   and `background = d`. The preset is not `trajectory_wavelet`; `legacy = False`.
2. `_amplitude_name(records, "voice")` returns `"amplitude_covarying"`
   because the records have a `pair` dimension. `wave` = that array,
   `[P-1 x 85]`. `point_dims = ("pair", "level")`; `geometry = "pairs"`.
3. `n_mode = "background"` (default when `matlab_compat=False`).
4. `sample = _Sampler(records, background, "pairs", point_dims, False)`.
   `_check_same_profiles` checks that `d` holds the profiles `w` was made from.
5. `temp = sample("temperature_background", geometric=False)`: mean of the
   two profiles of each pair, `[P-1 x 85]`, K.
6. `pres = sample("pressure", geometric=True)`: geometric mean, hPa. If `d`
   had no pressure, `height_to_pressure(altitude)` ([`atmosphere.py`][atmosphere]).
7. `rho = air_density(pres, temp)` ([`background.py`][background]):
   `100 p / (287.05 T)`, kg m-3.
8. `n_freq, unstable, n_how = _background_n(...)`: N from the vertical
   gradient of `temperature_background` (`buoyancy_frequency_squared`), N²
   averaged over 5 km (`smooth_levels`), sampled at the pairs. N below
   0.005 rad s-1 is NaN and flagged.
9. `out = records.copy()`; `background_temperature`, `background_pressure`,
   `background_density`, `buoyancy_frequency` are written to it.
10. `ep = 0.5 * (grav / n_freq) ** 2 * (wave / temp) ** 2`, stored as
    `potential_energy` (J kg-1).
11. `vertical_wavelength = 1 / abs(wavenumber_level)` (km).
12. The records have `wavenumber_link`, so
    `horizontal_wavelength = 1 / abs(wavenumber_link)` (km) and
    `momentum_flux = rho * ep * kh / abs(m) * 1e3` (mPa), with `kh`, `m` in
    km-1.
13. The records have no along-track, grid or fitted wavenumbers, so the
    rotation and directional-flux block is skipped. No `axial_ratio`, so no
    hodograph block.
14. The `parameters` attribute is written and `out` is returned to your script.

Every array stays `[P-1 x 85]`; nothing is reshaped. All outputs are float32
(`_f32`).

---

## 6. Data structures and array orientation

### Two representations

| | Private arrays (inside loaders and gridders) | Dataset (what you receive) |
|---|---|---|
| Container | dict of NumPy arrays | xarray Dataset |
| Names | MATLAB names: `Lat`, `Lon`, `Time`, `Temp`, `Pres`, `Alt` | `latitude`, `longitude`, `time`, `temperature`, `pressure`, `altitude` (table `OUTPUT_NAMES` in [`profiles.py`][profiles]) |
| Time | MATLAB datenum, float64 days | `datetime64` |
| Bad data | boolean masks per state | bit flags `<var>_flag` |
| Conversion | `_to_dataset` in each loader and gridder | `_from_dataset` in each gridder |

### Formats

Defined as data in `FORMATS` ([`data/formats.py`][formats]); the format is the
attribute `ds.attrs["format"]`.

| Format | Dimensions, in order | Principal variables and units | Made by |
|---|---|---|---|
| `profile` | `(profile, level)` | `latitude`, `longitude` (degrees), `time`, `altitude` (km), `temperature` (K), `pressure` (hPa), all on both dimensions | `load_limb_sounders`, `grid_limb_sounders`, `grid_trajectories`, `to_profiles` |
| `swath` | `(along_track, cross_track, level)`; 2-D: `(along_track, cross_track)` or with `channel` | `latitude`, `longitude`, `time` on `(along_track, cross_track)`; `altitude` on `level`; `temperature` or `brightness_temperature` (K); gridded: `distance_along`, `distance_cross` (km) | `load_nadir_sounders`, `grid_nadir_sounders` |
| `time_height` | `(time, level)` | `temperature` (K), `altitude` (km), scalar site `latitude`, `longitude` | `load_time_height`, `grid_time_height` |
| `trajectory` | `(flight, sample)` | `time`, `latitude`, `longitude`, `altitude`, `temperature`, `pressure`, winds; NaN-padded after each flight's last sample | `load_trajectories` |
| `grid_4d` | `(time, x, y, level)` | field on a regular km grid | `grid_4d` |
| `wave_record` | `(profile, level)`, `(pair, level)`, `(group, level)`; with `n_waves > 1` a last dimension `wave` | amplitudes (input units), wavenumbers (km-1, 1/wavelength, not 2 pi/wavelength), phases (rad), `wave_flag` | limb presets |
| `wave_record_swath` | `(along_track, cross_track, level)` | as above plus `wavenumber_along_track`, `wavenumber_cross_track` | swath presets |
| `noise_floor` | `(null, day, latitude, longitude, [keys], altitude, wavenumber, percentile)` | `noise_amplitude` | `make_noise_floor` |

All wavenumbers are cycles per km. Wavelength = 1 / wavenumber.

### Orientation, with concrete sizes

Limb, one day of an instrument with `P` profiles gridded to 85 levels:

| Array | Shape | Python element | MATLAB equivalent |
|---|---|---|---|
| `ds["temperature"].values` | `[P x 85]` | `T[i, j]`: profile `i`, level `j` (from 0) | `Temp(i+1, j+1)` |
| S-transform of one profile, `ST` | `[62 x 85]` scale x level | `ST[s, j]` | `ST(s+1, j+1)` |
| stored spectra (`full_spectrum=True`) | `[P x 85 x 62]` profile x level x scale | | |

AIRS, one granule (135 scans, 90 footprints, 27 levels):

| Stage | Array | Shape | Order |
|---|---|---|---|
| netCDF file as read by `read_netcdf` | `ret_temp` | `[135 x 90 x 27]` | along, cross, level |
| inside `_nadir_airs.load` and `_load_nadir_arrays` | `data["Temp"]` | `[90 x 135 x 27]` | cross, along, level (the MATLAB order) |
| Dataset from `_to_dataset` | `ds["temperature"]` | `[135 x 90 x 27]` | along_track, cross_track, level |
| inside `grid_nadir_sounders` (`_from_dataset`) | `Temp` | `[90 x 135 x L]` | cross, along, level |
| inside `_swath_segment` | `x` | `[cross x along x level]` | transposed with `DS_TO_M = (1, 0, 2)` so that `ndst` returns `F1` = cross-track, `F2` = along-track, `F3` = vertical wavenumber |
| wave records | each variable | `[along x cross x level]` | transposed back |

So a Dataset element `ds["temperature"].values[a, c, l]` is MATLAB
`Temp(c+1, a+1, l+1)` in the cross-along-level arrays of the group's MATLAB
code.

### How the physical dimension is determined

| Place | Explicit or assumed |
|---|---|
| Datasets | Explicit: dimensions are named. Analysis code calls `.transpose("profile", "level")` (or the swath equivalent) before taking `.values`. |
| Private limb arrays | Assumed `[profile x level]`. `conform_vars` ([`_limb_tools.py`][limb-tools]) orients additional variables by comparing their shape with `Lat`; when a file has as many profiles as levels it cannot tell and warns. |
| Private nadir arrays | Assumed `[cross x along (x level)]`; `swap_along_cross` is the only conversion. Per-row variables are recognised by name (`_along_track_names` in [`obs/nadir.py`][nadir]). |
| `detrend` | Explicit: each step works along the dimension named in its options (`dim`), found with `dims.index(dim)`. `_level_last` moves `level` to the last axis and flattens the others to rows; `_level_back` restores the shape. |
| `ndst` | By position: spacing and `c` are given as lists in the order of the array's axes. |

### Reshapes, flattening, sorting

| Operation | Where | Detail |
|---|---|---|
| Transpose file to MATLAB order | `_nadir_airs.load` | `.T` for 2-D, `np.transpose(v, (1, 0, 2))` for 3-D |
| Swap to Dataset order | `swap_along_cross` | `np.swapaxes(values, 0, 1)` |
| Stack days or granules | `concat_profiles` (axis 0, NaN-padded to the longest level count); `np.concatenate(..., axis=1)` for swaths | |
| Sort | `_nadir_airs.load` sorts granules by mean time; `load_time_height` sorts times | the limb loader does not sort profiles: readers stack days in order |
| Flatten to rows | `_level_last` and `_polynomial_step` in [`detrend.py`][detrend] | `np.moveaxis(current, axis, -1).reshape(-1, n)`: every other dimension becomes one "row" index |
| Swath to profiles | `_swath_to_profiles` | row-major reshape: `p = along * n_cross + cross` (0-based) |
| Broadcasting | `event_times` (`start[:, None]`), geolocation flags over levels in `_load_nadir_arrays`, height weights in `_swath_segment` | |
| Pad | `np.pad(tp, pad)` in `_transform`; removed again by `cut` | |

### Missing data, flags and masks

- A missing value is NaN in every float array. Missing times are `NaT`.
- Each data variable `<var>` has `<var>_flag` (uint16), one bit per state, from
  `STATES` in [`data/states.py`][states]:

| Bit | State | Bit | State |
|---|---|---|---|
| 1 | `no_observation` | 256 | `filled` |
| 2 | `missing` | 512 | `extrapolated` |
| 4 | `outside_requested_range` | 1024 | `a_priori_dominated` |
| 8 | `bad_geolocation` | 2048 | `qc_incomplete` |
| 16 | `outside_physical_range` | 4096 | `not_computed` |
| 32 | `statistical_outlier` | 8192 | `position_estimated` |
| 64 | `instrument_flag` | 16384 | `incomplete_fit_window` |
| 128 | `derived` | | |

  States marked `no_value` in that table are those at which the value is NaN
  (unless `keep_outliers=True`); the others qualify a value that exists.
  `has_state(flag, "filled")` tests a bit; `set_state` sets one in place.
- Wave records have `wave_flag` (uint16) instead. Bits (`FLAG_BITS` in
  [`_waves_common.py`][waves-common], extended by later stages):

| Bit | Meaning | Set by |
|---|---|---|
| 1 | `link_too_far_or_late` | `analyse_waves` |
| 2 | `too_few_linked_levels` | `analyse_waves` |
| 4 | `phase_difference_too_small` | `analyse_waves` |
| 8 | `input_missing_or_filled` | `analyse_waves` |
| 16 | `no_peak` | `analyse_waves` |
| 32 | `not_analysed` | `analyse_waves` |
| 64, 128 | `below_noise_floor`, `no_noise_floor` | `apply_noise_floor` |
| 256, 512 | `high_frequency`, no intrinsic frequency | `hodograph_parameters` |
| 1024 | winds given but not analysed | `analyse_sonde_bands` |
| 2048 | intrinsic frequency below 0 after the sign convention (`grid_3dp1` records) | `wave_parameters` |
| 4096 | `unstable_background` | `wave_parameters` |
| 8192 | a sonde band contains the tropopause | `wave_parameters` |
| 16384, 32768 | inconsistent group, ill-conditioned fit | `limb_triplets` |

  A flagged wave keeps its values; nothing is removed unless you ask
  (`apply_noise_floor(..., mask=...)`).
- In the wave analysis, input NaN is replaced by 0 before the transform
  (`_prepare`, `_prepare_swath`) and the point is flagged
  `input_missing_or_filled`.

### Time representations

| Where | Type |
|---|---|
| User input | ISO string, `datetime64`, Python `datetime` or datenum; converted by `to_datenums` |
| Inside loaders and gridders | MATLAB datenum (float64 days; `datenum` in [`matlab_time.py`][matlab-time]) |
| Datasets | `datetime64`, per point: `(profile, level)`, `(along_track, cross_track)`, `(flight, sample)`; one per row for `time_height` |
| SABER files | `date` (yyyyddd) plus ms since midnight of the orbit's start day |
| AIRS files | seconds since 2000-01-01 00:00 UT |
| HIRDLS files | seconds since 1993-01-01 |
| Solar geometry | days since 2000-01-01 12:00 UT |

---

## 7. Where would I change something?

"Tests" lists the existing test files that exercise the behaviour; run them
after a change. Tests that compare with MATLAB reference files need those
files (`reference_dir`, see [CONTRIBUTING.md](../CONTRIBUTING.md)).

| To change | Primary location | Also touch | Tests |
|---|---|---|---|
| Add a limb sounder | New file `obs/_limb_<name>.py` with `load(settings, inst_info, var_names)`; new entry in `INSTRUMENTS` in [`obs/limb.py`][limb]. Procedure: [extending.md](extending.md). | Optional reader outputs (`InstrumentBad`, `TempErr`, ...) are requested only from readers named in `_load_limb_arrays`. Data folder: [`paths.py`][paths]. | [`test_limb_known.py`][t-limb-known], [`test_new_loaders.py`][t-new-loaders], [`test_states_conformance.py`][t-states] |
| Instrument QC threshold | The reader: e.g. [`_limb_mls.py`][limb-mls] (MLS screening), [`_limb_hirdls.py`][limb-hirdls] (negative precision), [`_limb_sofie.py`][limb-sofie]. Common limits: `outside_physical_range` and `_bad_geolocation` ([`obs/_common.py`][obs-common], [`obs/limb.py`][limb]); nadir scan width `WIDTH_FACTORS` ([`_nadir_common.py`][nadir-common]); nadir screens [`_screen.py`][screen]. | State names in [`data/states.py`][states] | [`test_limb_selection.py`][t-limb-selection], [`test_mls_height.py`][t-mls-height], [`test_limb_matlab.py`][t-limb-matlab], [`test_nadir_known.py`][t-nadir-known], [`test_nadir_iasi.py`][t-nadir-iasi] |
| AIRS day/night criterion | `day_retrieval` (argument `threshold`, default 96) and `solar_zenith_angle` in [`solar.py`][solar] | Callers pass no threshold: `_load_nadir_arrays` ([`obs/nadir.py`][nadir]) and `_grid_arrays` ([`grid/nadir.py`][grid-nadir]). The `long_name` text written in `_to_dataset` states 96 degrees. | [`test_solar.py`][t-solar], [`test_nadir_matlab.py`][t-nadir-matlab], [`test_nadir_known.py`][t-nadir-known] |
| Vertical interpolation | Limb: `_interpolate` in [`grid/limb.py`][grid-limb]; `interpolation_plan`, `interpolate_profiles` in [`profiles.py`][profiles]; `interp1` in [`matlab_compat.py`][matlab-compat]. Nadir: `interpolate_levels` in [`swath.py`][swath]. Sondes: `grid_trajectories`. | Default height scale: `_resolve` in each gridder | [`test_grid_limb.py`][t-grid-limb], [`test_profiles.py`][t-profiles], [`test_matlab_compat.py`][t-matlab-compat], [`test_grid_nadir.py`][t-grid-nadir], [`test_grid_trajectories.py`][t-grid-traj] |
| Profile pairing or grouping | Pairs are adjacent profiles in stored order: `_pairs` in [`_waves_limb.py`][waves-limb] (link limits in `CLEAN`, [`_waves_common.py`][waves-common]). Groups: `find_profile_groups`, `_cluster`, `_anchor`, `_screen` in [`_groups.py`][groups]. | Noise-floor pairs: `_draw_pairs` in [`noise_floor.py`][noise]. `wave_parameters` samples the background for the same pairs (`_Sampler` in [`engine.py`][engine]). | [`test_waves.py`][t-waves], [`test_waves_matlab.py`][t-waves-matlab], [`test_triplets.py`][t-triplets] |
| Background-removal method | `PRESETS` and the step functions in [`detrend.py`][detrend]; planetary waves in `_pw_*.py` with the `METHODS` table in [`_pw_fit.py`][pw-fit] | Uncertainty propagation mirrors each step: `_operator` in [`_detrend_uncertainty.py`][detrend-unc]. Defaults per format: `_default_preset`. | [`test_detrend.py`][t-detrend], [`test_detrend_family.py`][t-detrend-family], [`test_detrend_matlab.py`][t-detrend-matlab], [`test_pw_detrend.py`][t-pw-detrend], [`test_planetary_waves.py`][t-pw], [`test_uncertainty.py`][t-uncertainty] |
| S-transform voices | Limb: `_choose_voices` and option `scales` ([`_waves_limb.py`][waves-limb]); `c`, `pad` in `CLEAN`. Swath: `_guided` ([`_waves_swath.py`][waves-swath]) and `n_scales`, `c` in `CLEAN_SWATH` ([`_waves_common.py`][waves-common]). The transform itself is in the `ndst` package, not this repository. | Noise floor reuses the same options | [`test_waves.py`][t-waves], [`test_waves_matlab.py`][t-waves-matlab] |
| Peak selection | `_choose_peaks`, `_findpeaks`, `_pair_peaks` ([`_waves_limb.py`][waves-limb]); options `n_waves`, `peak_rule`, `drop_first_scale`. Swath: strongest voice inside `ndst`; `_swath_2dp1` ([`_waves_swath.py`][waves-swath]) for the cospectrum peak. | `_pair_peaks` is shared with the noise floor | [`test_waves.py`][t-waves], [`test_noise_floor.py`][t-noise] |
| Noise-floor algorithm | [`noise_floor.py`][noise]: `_windows`, `_draw_pairs`, `_pools`, `_percentiles`; application in `apply_noise_floor` | Flag bits 64, 128 | [`test_noise_floor.py`][t-noise] |
| Momentum-flux calculation | `wave_parameters` in [`engine.py`][engine] (pairs: the `wavenumber_link` block; swaths and triplets: the block after `_rotate`); density `air_density` ([`background.py`][background]), N `_background_n` | Trajectories: [`parameters/trajectory.py`][par-traj]. Equations: [theory.md](theory.md). | [`test_parameters.py`][t-parameters], [`test_parameters_matlab.py`][t-parameters-matlab], [`test_parameter_inputs.py`][t-parameter-inputs], [`test_buoyancy.py`][t-buoyancy] |
| New derived parameter | Add to `wave_parameters` ([`engine.py`][engine]), writing with `_f32(value, units, comment)` | Add its name to `_OUTPUTS` (same file) so that a second run starts clean. [`reference.md`](reference.md) is checked by [`test_reference_doc.py`][t-reference-doc]. | [`test_parameters.py`][t-parameters] |
| New analysis preset | Name in `PRESETS` ([`_waves_common.py`][waves-common]); branch in `analyse_waves` ([`waves.py`][waves]); the method in its own file under `analysis/` | Option sets in `_resolve_options` if it uses them; `wave_parameters` computes from whichever variables the records hold; storage of complex outputs in [`data/netcdf.py`][netcdf] | [`test_waves.py`][t-waves], [`test_top_level.py`][t-top-level] |

---

## 8. Relationship to the original MATLAB

Only what the source, its comments, the tests or the MATLAB-related documents
state. "Checked" means a test in this repository compares the Python output
with stored MATLAB output. Known differences: [matlab_differences.md](matlab_differences.md).
The `matlab/` folder of this repository holds helpers for calling Curate from
MATLAB ([matlab.md](matlab.md)), not the original routines.

### Ports checked against MATLAB output

| MATLAB routine | Python | Checked by |
|---|---|---|
| `get_limbsounders` | `_load_limb_arrays` ([`obs/limb.py`][limb]), with steps in [`profiles.py`][profiles] and the interpolation in `grid_limb_sounders` | [`test_limb_matlab.py`][t-limb-matlab] |
| `module_load_SABER.m`, `module_load_HIRDLS.m` (with `get_HIRDLS`), `module_load_MLS.m` (with `get_MLS`), `module_load_MIPAS.m`, `module_load_SOFIE.m`, `module_load_ACE_GNSS.m`, `module_load_ALOMAR.m` | the reader of the same instrument, `obs/_limb_*.py` | through [`test_limb_matlab.py`][t-limb-matlab] (cases per instrument are listed in that file) |
| `module_conform_vars.m` | `conform_vars` ([`_limb_tools.py`][limb-tools]) | as above |
| `cat_struct`, `reduce_struct` | `concat_profiles`, `select_profiles` ([`profiles.py`][profiles]) | [`test_profiles.py`][t-profiles], as above |
| `prep_airs_3d.m` including `get_airs_granule`, `regularise_airs` | `load_nadir_sounders` + `grid_nadir_sounders`: `_nadir_airs.load`, `regrid` ([`swath.py`][swath]) | [`test_nadir_matlab.py`][t-nadir-matlab], [`test_swath.py`][t-swath] |
| `airs_4dp_detrend` (in `prep_airs_3d.m`) | `_polynomial_step` ([`detrend.py`][detrend]) | [`test_detrend_matlab.py`][t-detrend-matlab] |
| `which_airs_retrieval.m` | `day_retrieval`, `solar_zenith_angle` ([`solar.py`][solar]) | [`test_solar.py`][t-solar] |
| `func_filter_sgolay.m` | `_savgol_step`, `_frame_levels`, `_savgol_rows` ([`detrend.py`][detrend]). MATLAB's `sgolayfilt` itself was written from its documented behaviour. | [`test_detrend_matlab.py`][t-detrend-matlab] |
| `func_filter_hindley23.m` | named as ported in the [`detrend.py`][detrend] docstring | [`test_detrend_matlab.py`][t-detrend-matlab] |
| `smoothn` | `smooth_array` ([`smooth.py`][smooth]), written from its documentation | [`test_detrend_matlab.py`][t-detrend-matlab] |
| `gwanalyse_limb.m` | `limb_1d`, `limb_pairs` with `matlab_compat=True` ([`_waves_limb.py`][waves-limb]); energy and flux lines in `wave_parameters` | [`test_waves_matlab.py`][t-waves-matlab], [`test_parameters_matlab.py`][t-parameters-matlab] |
| `gwanalyse_airs_3d.m`, `nph_2dst_plus1.m` | `swath_3d`, `swath_2dp1` with `matlab_compat=True` ([`_waves_swath.py`][waves-swath]); `nph_finddomfreqs` is replaced by `guided_fourier_scales` of `ndst` | [`test_waves_matlab.py`][t-waves-matlab], [`test_parameters_matlab.py`][t-parameters-matlab] |
| `wave_properties.m` | wavevector rotation and flux in `wave_parameters` ([`engine.py`][engine]) | [`test_parameters_matlab.py`][t-parameters-matlab] |
| `h2p`, `p2h` | `height_to_pressure`, `pressure_to_height` ([`atmosphere.py`][atmosphere]) | [`test_atmosphere.py`][t-atmosphere] |
| `nph_haversine.m` | `haversine` ([`geodesy.py`][geodesy]) | [`test_geodesy.py`][t-geodesy] |
| `interp1`, `unwrap`, `wrapToPi`, `datenum` | [`matlab_compat.py`][matlab-compat], [`matlab_time.py`][matlab-time] | [`test_matlab_compat.py`][t-matlab-compat], [`test_matlab_time.py`][t-matlab-time] |

`nph_ndst.m` corresponds to the separate `ndst` package, not to code here.

### One MATLAB routine, several Python functions

| MATLAB | Python stages |
|---|---|
| `get_limbsounders` (load, quality control, interpolation to a height scale in one call) | `load_limb_sounders` (native levels) then `grid_limb_sounders` (interpolation) |
| `prep_airs_3d` (read, regrid, vertical interpolation, detrend) | `load_nadir_sounders`, `grid_nadir_sounders`, `detrend` |
| `gwanalyse_limb` (filter, S-transform, pairing, energy and flux) | `detrend`, `analyse_waves`, `wave_parameters` |
| `gwanalyse_airs_3d` (S-transform, wave properties) | `analyse_waves`, `wave_parameters` |

### Partial equivalents

| Python | Relation to MATLAB, as stated in the source |
|---|---|
| `detrend(..., "hindley23")` ([`_pw_hindley23.py`][pw-hindley23]) | Method of `pw_hindley_v2.m`, with differences listed in the module docstring (fit heights, ill-conditioned fits NaN, coefficient positions). |
| `detrend(..., "pwgrid")` ([`_pw_pwgrid.py`][pw-pwgrid]) | Method of the `PWgrid` filter (`func_filter_pwgrid.m`, `pwfilter.m`), deliberately corrected; not a port. |
| `air_density` ([`background.py`][background]) | `cjw_airdensity.m` with `R_d = 286.9` only under `matlab_compat=True`. |
| Aeolus reader ([`_limb_aeolus.py`][limb-aeolus]) | Cites `aeolus_uv2hlos.m`. |
| Default (`matlab_compat=False`) analysis options | Differ from MATLAB in the options marked in the tables of [4.9](#49-wave-analysis-methods-and-presets). |
| `grid_4dst` with `matlab_compat=True` | Plain `ndst` guided mode, as `nph_ndst`. |

### New in Python (the source states no MATLAB version)

`load_trajectories` readers and `grid_trajectories`; `load_time_height` and
`grid_time_height`; `grid_4d`; data states and flags; `detrend` chaining,
`skip_nan`, tropopause-kink mask, `fill_nan`, uncertainty propagation, and the
presets `wang05`, `allen95`, `zink01`, `ern18`; the presets `limb_triplets`,
`swath_2d` on brightness temperature, `sonde_bands`, `zink01`,
`trajectory_wavelet`, `grid_3dp1`, `grid_4dst`; the noise floor; hodograph and
trajectory parameters; N from the background temperature; the JuWavelet engine.

[pkg-init]: ../src/atmosgw/__init__.py
[curate-init]: ../src/atmosgw/curate/__init__.py
[obs-init]: ../src/atmosgw/curate/obs/__init__.py
[grid-init]: ../src/atmosgw/curate/grid/__init__.py
[data-init]: ../src/atmosgw/curate/data/__init__.py
[analysis-init]: ../src/atmosgw/curate/analysis/__init__.py
[parameters-init]: ../src/atmosgw/curate/parameters/__init__.py
[limb]: ../src/atmosgw/curate/obs/limb.py
[nadir]: ../src/atmosgw/curate/obs/nadir.py
[trajectory]: ../src/atmosgw/curate/obs/trajectory.py
[time-height]: ../src/atmosgw/curate/obs/time_height.py
[obs-common]: ../src/atmosgw/curate/obs/_common.py
[limb-tools]: ../src/atmosgw/curate/obs/_limb_tools.py
[limb-saber]: ../src/atmosgw/curate/obs/_limb_saber.py
[limb-saber-orbit]: ../src/atmosgw/curate/obs/_limb_saber_orbit.py
[limb-hirdls]: ../src/atmosgw/curate/obs/_limb_hirdls.py
[limb-mls]: ../src/atmosgw/curate/obs/_limb_mls.py
[limb-mls-height]: ../src/atmosgw/curate/obs/_limb_mls_height.py
[limb-ace-gnss]: ../src/atmosgw/curate/obs/_limb_ace_gnss.py
[limb-mipas]: ../src/atmosgw/curate/obs/_limb_mipas.py
[limb-sofie]: ../src/atmosgw/curate/obs/_limb_sofie.py
[limb-lims]: ../src/atmosgw/curate/obs/_limb_lims.py
[limb-romex]: ../src/atmosgw/curate/obs/_limb_romex.py
[limb-aeolus]: ../src/atmosgw/curate/obs/_limb_aeolus.py
[limb-alomar]: ../src/atmosgw/curate/obs/_limb_alomar.py
[limb-sampler]: ../src/atmosgw/curate/obs/_limb_sampler.py
[saber-los]: ../src/atmosgw/curate/obs/_saber_los.py
[nadir-airs]: ../src/atmosgw/curate/obs/_nadir_airs.py
[nadir-airs2d]: ../src/atmosgw/curate/obs/_nadir_airs2d.py
[nadir-iasi]: ../src/atmosgw/curate/obs/_nadir_iasi.py
[nadir-cris]: ../src/atmosgw/curate/obs/_nadir_cris.py
[nadir-common]: ../src/atmosgw/curate/obs/_nadir_common.py
[screen]: ../src/atmosgw/curate/obs/_screen.py
[th-alomar]: ../src/atmosgw/curate/obs/_th_alomar.py
[traj-sondehub]: ../src/atmosgw/curate/obs/_traj_sondehub.py
[readers]: ../src/atmosgw/curate/readers.py
[profiles]: ../src/atmosgw/curate/profiles.py
[swath]: ../src/atmosgw/curate/swath.py
[solar]: ../src/atmosgw/curate/solar.py
[geodesy]: ../src/atmosgw/curate/geodesy.py
[atmosphere]: ../src/atmosgw/curate/atmosphere.py
[matlab-time]: ../src/atmosgw/curate/matlab_time.py
[matlab-compat]: ../src/atmosgw/curate/matlab_compat.py
[paths]: ../src/atmosgw/curate/paths.py
[grid-limb]: ../src/atmosgw/curate/grid/limb.py
[grid-nadir]: ../src/atmosgw/curate/grid/nadir.py
[grid-traj]: ../src/atmosgw/curate/grid/trajectories.py
[grid-th]: ../src/atmosgw/curate/grid/time_height.py
[grid-4d]: ../src/atmosgw/curate/grid/grid_4d.py
[grid-common]: ../src/atmosgw/curate/grid/_common.py
[detrend]: ../src/atmosgw/curate/analysis/detrend.py
[detrend-unc]: ../src/atmosgw/curate/analysis/_detrend_uncertainty.py
[smooth]: ../src/atmosgw/curate/analysis/smooth.py
[pw-fit]: ../src/atmosgw/curate/analysis/_pw_fit.py
[pw-ern18]: ../src/atmosgw/curate/analysis/_pw_ern18.py
[pw-hindley23]: ../src/atmosgw/curate/analysis/_pw_hindley23.py
[pw-pwgrid]: ../src/atmosgw/curate/analysis/_pw_pwgrid.py
[waves]: ../src/atmosgw/curate/analysis/waves.py
[waves-common]: ../src/atmosgw/curate/analysis/_waves_common.py
[waves-limb]: ../src/atmosgw/curate/analysis/_waves_limb.py
[waves-swath]: ../src/atmosgw/curate/analysis/_waves_swath.py
[groups]: ../src/atmosgw/curate/analysis/_groups.py
[grid-3dp1]: ../src/atmosgw/curate/analysis/_grid_3dp1.py
[grid-4dst]: ../src/atmosgw/curate/analysis/_grid_4dst.py
[noise]: ../src/atmosgw/curate/analysis/noise_floor.py
[sonde-bands]: ../src/atmosgw/curate/analysis/sonde_bands.py
[sonde-packets]: ../src/atmosgw/curate/analysis/sonde_packets.py
[traj-wavelet]: ../src/atmosgw/curate/analysis/trajectory_wavelet.py
[juwavelet]: ../src/atmosgw/curate/analysis/juwavelet_engine.py
[engine]: ../src/atmosgw/curate/parameters/engine.py
[background]: ../src/atmosgw/curate/parameters/background.py
[hodograph]: ../src/atmosgw/curate/parameters/hodograph.py
[par-traj]: ../src/atmosgw/curate/parameters/trajectory.py
[convert]: ../src/atmosgw/curate/data/convert.py
[select]: ../src/atmosgw/curate/data/select.py
[netcdf]: ../src/atmosgw/curate/data/netcdf.py
[formats]: ../src/atmosgw/curate/data/formats.py
[states]: ../src/atmosgw/curate/data/states.py
[from-matlab]: ../src/atmosgw/curate/data/from_matlab.py
[t-limb-known]: ../tests/test_limb_known.py
[t-new-loaders]: ../tests/test_new_loaders.py
[t-states]: ../tests/test_states_conformance.py
[t-limb-selection]: ../tests/test_limb_selection.py
[t-mls-height]: ../tests/test_mls_height.py
[t-limb-matlab]: ../tests/test_limb_matlab.py
[t-nadir-known]: ../tests/test_nadir_known.py
[t-nadir-iasi]: ../tests/test_nadir_iasi.py
[t-nadir-matlab]: ../tests/test_nadir_matlab.py
[t-solar]: ../tests/test_solar.py
[t-grid-limb]: ../tests/test_grid_limb.py
[t-profiles]: ../tests/test_profiles.py
[t-matlab-compat]: ../tests/test_matlab_compat.py
[t-matlab-time]: ../tests/test_matlab_time.py
[t-grid-nadir]: ../tests/test_grid_nadir.py
[t-grid-traj]: ../tests/test_grid_trajectories.py
[t-waves]: ../tests/test_waves.py
[t-waves-matlab]: ../tests/test_waves_matlab.py
[t-triplets]: ../tests/test_triplets.py
[t-detrend]: ../tests/test_detrend.py
[t-detrend-family]: ../tests/test_detrend_family.py
[t-detrend-matlab]: ../tests/test_detrend_matlab.py
[t-pw-detrend]: ../tests/test_pw_detrend.py
[t-pw]: ../tests/test_planetary_waves.py
[t-uncertainty]: ../tests/test_uncertainty.py
[t-noise]: ../tests/test_noise_floor.py
[t-parameters]: ../tests/test_parameters.py
[t-parameters-matlab]: ../tests/test_parameters_matlab.py
[t-parameter-inputs]: ../tests/test_parameter_inputs.py
[t-buoyancy]: ../tests/test_buoyancy.py
[t-reference-doc]: ../tests/test_reference_doc.py
[t-top-level]: ../tests/test_top_level.py
[t-swath]: ../tests/test_swath.py
[t-atmosphere]: ../tests/test_atmosphere.py
[t-geodesy]: ../tests/test_geodesy.py
