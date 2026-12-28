<p align="center">
  <img src="docs/images/atmosgw-curate-banner.png" alt="AtmosGW-Curate" width="49%"><img src="docs/images/atmosgw-sample-banner.png" alt="AtmosGW-Sample" width="49%">
</p>

AtmosGW-Curate and AtmosGW-Sample are Python tools for curating atmospheric
observations and sampling models as the instruments see them. They are
primarily developed for gravity-wave research, but have potentially broader
utility in atmospheric science.

`atmosgw.curate`:

- Loads observations into five common, documented data formats:
  - **Profiles (`profile`)**
    - Satellite limb sounders: instruments including
      HIRDLS, SABER, MLS, MIPAS, LIMS, ACE-FTS and SOFIE.
    - GNSS radio occultation: merged JPL, UCAR and ROM SAF profiles, and ROMEX.
    - Satellite wind lidar: Aeolus.
    - User-supplied profile data.
  - **Trajectories (`trajectory`)**
    - Radiosondes: Met Office, DWD, BAS, US (NOAA NCEI), Ny-Ålesund, the
      global ECMWF archive and SondeHub (preliminary).
    - Aircraft: FAAM and IAGOS (including MOZAIC).
    - Superpressure balloons: Loon.
  - **Time-height series (`time_height`)**
    - Ground-based lidar: ALOMAR. 
  - **Swaths (`swath`)**
    - Three-dimensional temperature retrievals: AIRS and IASI.
    - Two-dimensional brightness temperature observations: AIRS and CrIS.
  - **4-D grids (`grid_4d`, preliminary)**
    - Fields on a regular (time, x, y, height) grid: model output, or
      user-supplied gridded observations. 
- Grids them.
- Detrends them.
- Detects and characterises atmospheric waves within them.

Every loaded or gridded data value carries a flag recording why it is
missing or how it was obtained; wave analysis results carry one bit mask per
record instead. Every Dataset records how it was made.

`atmosgw.sample` samples model fields approximately as the instruments
observe them, based on [Wright and Hindley (2018)](https://doi.org/10.5194/acp-18-13703-2018).
It includes tools for reading ERA5, JAWARA, JRA-3Q and MERRA-2, and can also
use other model fields supplied as xarray Datasets.

Sampling can be performed at the native observational locations or,
where supported, in the regridded frame. The resulting data are returned
in the same formats as the observational data, with appropriate flags
to distinguish the two. Model fields and observations can therefore be
analysed using exactly the same scientific pipeline.

The core of this functionality is ported from the group's MATLAB code
([`get_limbsounders`][get_limbsounders], [`prep_airs_3d`][prep_airs_3d],
[Model-Sampling](https://github.com/corwin365/Model-Sampling)).
Both `atmosgw.curate` and `atmosgw.sample` are distributed together as
AtmosGW-Curate, and all their main functions are accessible through:

```python
import atmosgw as gw
```

**Status:** v0.20.0 is a release candidate for v1.0. Data formats and function
interfaces will stay as they are unless a problem is found, so please report
anything that looks wrong or awkward now. Still preliminary, and may change
after v1.0: 4-D grid analysis (`grid_3dp1`, `grid_4dst`), the noise floor,
`grid_time_height`, SondeHub, Rocketsondes and aircraft `trajectory_wavelet`.
What has been checked: [docs/validation.md](docs/validation.md).

**Examples:** one short example per kind of data and analysis is at the top
of [docs/usage.md](docs/usage.md#examples).

## Workflow

![Workflow: load_*, grid_*, detrend, analyse_waves, wave_parameters, with optional side steps](docs/images/workflow.svg)

**Most users only need the blue core path**: load the data, grid it,
detrend, analyse the waves, and derive wave parameters. Everything in grey
is for particular data or extra steps, and can be ignored until you need it.
Solid grey boxes are optional steps; dashed ones are only for certain types
of data:

- comparing with a model (`sample_model`, then `match_gaps` so that both
  have the same gaps; right);
- converting gridded swaths or time-height series to profiles
  (`to_profiles`, dashed);
- removing instrument noise (`make_noise_floor`, `apply_noise_floor`);
- data types with their own route (dashed): models and other 4-D data
  (`grid_4d`, then `"grid_3dp1"`), and superpressure balloon or aircraft
  trajectories (`"trajectory_wavelet"`);
- several limb instruments together: detrend each, then `combine_profiles`
  and `find_profile_groups` before `analyse_waves` (`"limb_triplets"`).

All functions are `gw.<name>` after `import atmosgw as gw`. Loaded, gridded
and detrended Datasets, and `analyse_waves` / `wave_parameters` output
(complex `trajectory_wavelet` coefficients as real and imaginary parts), can
be saved and reloaded with `gw.to_netcdf` / `gw.load_netcdf`.

From MATLAB (tested on R2024b; R2023b or later should work): `gw_call` in `matlab/` runs any function above
and `gw_struct` turns a Dataset into a struct. Setup, an example and the
surprises: [docs/matlab.md](docs/matlab.md).

For model-observation comparisons, the model is normally sampled where
the instrument measured, then gridded with the observations' own
settings ([example](docs/usage.md#a-model-as-the-instrument-sees-it)).
Then pass both through `match_gaps` before `detrend`, and carry on with
the two Datasets it returns.

## Install

Use Python 3.11 or later. Reading MATLAB `.mat` files (your own Misc
inputs) needs the `matlab` extra, whose `mat-io` dependency has ready-made builds for
Python 3.11–3.13 only.

The package is not currently on PyPI. To install the tagged release
in a new Python environment:

```bash
python -m venv atmosgw-env
source atmosgw-env/bin/activate      # Windows: atmosgw-env\Scripts\activate
pip install "atmosgw-curate @ git+https://github.com/uobGravWaves/atmosgw-curate@v0.20.0"
```

`git` must be installed, as pip fetches both AtmosGW-Curate and
its `ndst` dependency from GitHub.

With conda, make the environment with
`conda create -n atmosgw python=3.12 pip git`
and `conda activate atmosgw`, then run the same `pip install`.

Optional extras use pip's usual syntax,
`"atmosgw-curate[matlab] @ git+..."` (or `[matlab,juwavelet]`).

Alternatively, to work directly from the repository using `uv`:

```bash
git clone https://github.com/uobGravWaves/atmosgw-curate.git
cd atmosgw-curate
uv sync --extra matlab     # exact versions from uv.lock
```

For development and testing, use `uv sync --extra dev`.

## Data root

Set the folder holding the instrument and model data once per machine,
either as the environment variable `ATMOSGW_DATA` or in
`~/.config/atmosgw/config.toml`. Each dataset's folder below it is listed in
`src/atmosgw/curate/datasets.toml`; override single entries in your config:

```toml
data_dir = "D:/Data"

[datasets.SABER]
raw = "E:/big_disk/saber"     # absolute: used as it is
orbit = "SABER_v2/orbit"      # relative: under data_dir
```

Which files each loader reads: [docs/instruments.md](docs/instruments.md).
Lookup rules: `help(gw.curate.paths)`.

## Where to look

| Need | Look in |
|---|---|
| Short examples, one per kind of data and analysis | [docs/usage.md](docs/usage.md#examples) |
| How to run each step, and what may surprise you | [docs/usage.md](docs/usage.md) |
| Every argument, one line each | [docs/reference.md](docs/reference.md) |
| Every option, output variable and attribute in full | Docstrings: `help(gw.load_limb_sounders)`, `help(gw.sample_model)` ... |
| Files each loader reads; model files; instrument caveats; sampler characterisations | [docs/instruments.md](docs/instruments.md) |
| Data formats, variables, units, data states, `like=`, saving | [docs/formats.md](docs/formats.md) |
| Calling AtmosGW-Curate from MATLAB | [docs/matlab.md](docs/matlab.md) |
| Differences from MATLAB, and known limitations | [docs/matlab_differences.md](docs/matlab_differences.md) |
| Which detrend suits which study, with measured trade-offs | [docs/choosing_a_detrend.md](docs/choosing_a_detrend.md) |
| Physical relations, equations and their sources | [docs/theory.md](docs/theory.md) |
| What has been checked, and how | [docs/validation.md](docs/validation.md) |
| Adding an instrument (later: models, climatologies) | [docs/extending.md](docs/extending.md) |
| Where each calculation is made in the source, for auditing or changing it | [docs/scientific_implementation.md](docs/scientific_implementation.md) |
| Code layout, style, tests | [CONTRIBUTING.md](CONTRIBUTING.md) |

## Licence, citation and contact

BSD-3-Clause; copyright Corwin Wright and the University of Bath
([LICENSE](LICENSE)). Cite the package with [CITATION.cff](CITATION.cff)
(no DOI yet), and the source of any physical relation a result depends on
([docs/theory.md](docs/theory.md)); for sampled models also cite
[Wright and Hindley (2018)](https://doi.org/10.5194/acp-18-13703-2018).

With `engine="juwavelet"` also cite JuWavelet:
[Ungermann and Reichert (2025)](https://doi.org/10.5194/gmd-18-8613-2025),
and its code (see [docs/usage.md](docs/usage.md#juwavelet)).

Questions and bug reports: GitHub issues, or Corwin Wright, University of
Bath. Please paste the output's `ds.attrs` (options, version, files read):
with them most problems can be reproduced.

## Acknowledgements

This work was supported by UK Research and Innovation [grant number UKRI6330,
Turing AI Pioneer Interdisciplinary Fellowship]; and the Leverhulme Trust
[grant number RPG-2025-467, Research Project Grant]. It builds on MATLAB code
and methods developed with earlier support from the Royal Society [grant
numbers UF160545, URF\R\221023]; and the Natural Environment Research Council
[grant numbers NE/R001391/1, NE/S00985X/1, NE/V01837X/1, NE/W003201/1,
NE/Z50399X/1].

[get_limbsounders]: https://github.com/uobGravWaves/MultiInstrumentFunctions/blob/main/MultiInstrumentLoaders/get_limbsounders.m
[prep_airs_3d]: https://github.com/corwin365/MatlabFunctions/blob/master/DatasetSpecific/AIRS/prep_airs_3d.m
