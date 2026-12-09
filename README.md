<p align="center">
  <img src="docs/images/atmosgw-curate-logo.png" alt="AtmosGW-Curate" width="600">
</p>

Python tools for atmospheric gravity-wave work. `atmosgw.curate` loads
observations (satellite limb and nadir sounders, ground-based lidar,
radiosondes, aircraft) into common documented formats, grids them, detrends
them and measures the waves in them; every value records why it is missing
or how it was obtained, and every Dataset how it was made. `atmosgw.sample`
samples model fields as the instruments see them (after [Wright and Hindley,
2018](https://doi.org/10.5194/acp-18-13703-2018)), in the observations' own format, so a model is analysed exactly as
the observations are. Much of it is ported from the group's MATLAB code
([`get_limbsounders`][get_limbsounders], [`prep_airs_3d`][prep_airs_3d],
[Model-Sampling](https://github.com/corwin365/Model-Sampling)). Everything
is imported as `import atmosgw as gw`.

Status: pre-alpha (0.x); the data formats, `analyse_waves`,
`wave_parameters` and the noise floor are preliminary.

## Install

```bash
git clone https://github.com/uobGravWaves/atmosgw-curate.git
cd atmosgw-curate
uv sync --extra dev        # exact versions from uv.lock
```

Without `uv` (it is not on PyPI; pip fetches it and `ndst` from GitHub, so
`git` must be installed):

```bash
python -m venv atmosgw-env
source atmosgw-env/bin/activate      # Windows: atmosgw-env\Scripts\activate
pip install "atmosgw-curate @ git+https://github.com/uobGravWaves/atmosgw-curate@v0.16.0"
```

With conda, make the environment with `conda create -n atmosgw python=3.12 pip git`
and `conda activate atmosgw`, then run the same `pip install`. Extras use pip's
usual syntax, `"atmosgw-curate[juwavelet] @ git+..."`. Use Python 3.11-3.13:
the `mat-io` dependency has no ready-made 3.14 builds.

## Data root

Set the folder holding the instrument and model data once per machine,
either as the environment variable `ATMOSGW_DATA` or in
`~/.config/atmosgw/config.toml`. Each dataset's folder below it is listed in
`src/atmosgw/curate/datasets.toml`; override single entries in your config:

```toml
data_dir = "D:/Data"

[datasets.SABER]
raw = "E:/big_disk/saber"     # absolute: used as it is
pws = "SABER_v2/pws"          # relative: under data_dir
```

Which files each loader reads: [docs/instruments.md](docs/instruments.md).
Lookup rules: `help(atmosgw.curate.paths)`.

## Workflow

```mermaid
flowchart TD
    L["load_*<br/>native observations"] --> S["sample_model<br/>(obs, model, 'saber')"]
    L --> GO["grid_*(obs)<br/>= obs_g"]
    S --> GM["grid_*(model,<br/>like=obs_g)"]
    GO --> D["detrend"]
    GM --> D
    D --> W["analyse_waves"]
    W --> P["wave_parameters"]
    GO -. alternative .-> S2["sample_model<br/>(obs_g, ...)"]
    S2 -.-> D
    GO -.-> TP["to_profiles<br/>(swaths, ALOMAR,<br/>sondes)"]
    TP -.-> D
    W -.-> NF["make_noise_floor /<br/>apply_noise_floor"]
```

All functions are `gw.<name>` after `import atmosgw as gw`. Loaded, gridded
and detrended Datasets can be saved and reloaded with `gw.to_netcdf` /
`gw.load_netcdf`; for `wave_parameters` output use xarray's `ds.to_netcdf`.

From MATLAB (R2024b or later): `gw_call` in `matlab/` runs any function above
and `gw_struct` turns a Dataset into a struct. Setup, an example and the
surprises: [docs/matlab.md](docs/matlab.md).

The model is sampled where the instrument measured, then gridded with the
observations' own settings. Worked examples: [docs/usage.md](docs/usage.md).

## Where to look

| Need | Look in |
|---|---|
| How to run each step, and what may surprise you | [docs/usage.md](docs/usage.md) |
| Every argument, one line each | [docs/reference.md](docs/reference.md) |
| Every option, output variable and attribute in full | docstrings: `help(gw.load_limb_sounders)`, `help(gw.sample_model)` ... |
| Files each loader reads; instrument caveats; sampler characterisations | [docs/instruments.md](docs/instruments.md) |
| Data formats, variables, units, data states, `like=`, saving | [docs/formats.md](docs/formats.md) |
| Calling curate from MATLAB | [docs/matlab.md](docs/matlab.md) |
| Differences from MATLAB, and known limitations | [docs/matlab_differences.md](docs/matlab_differences.md) |
| Which detrend suits which study, with measured trade-offs | [docs/choosing_a_detrend.md](docs/choosing_a_detrend.md) |
| Physical relations, equations and their sources | [docs/theory.md](docs/theory.md) |
| What has been checked, and how | [docs/validation.md](docs/validation.md) |
| Adding an instrument (later: models, climatologies) | [docs/extending.md](docs/extending.md) |
| Code layout, style, tests | [CONTRIBUTING.md](CONTRIBUTING.md) |

## Licence, citation and contact

BSD-3-Clause; copyright Corwin Wright and the University of Bath
([LICENSE](LICENSE)). Cite the package with [CITATION.cff](CITATION.cff)
(no DOI yet), and the source of any physical relation a result depends on
([docs/theory.md](docs/theory.md)); for sampled models also [Wright and
Hindley (2018)](https://doi.org/10.5194/acp-18-13703-2018). With
`engine="juwavelet"` also cite JuWavelet: [Ungermann and Reichert
(2025)](https://doi.org/10.5194/gmd-18-8613-2025), and its code (see
[docs/usage.md](docs/usage.md#juwavelet)).

Questions and bug reports: GitHub issues, or Corwin Wright, University of
Bath. Please paste the output's `ds.attrs` (options, version, files read):
with them most problems can be reproduced.

MATLAB is a registered trademark of The MathWorks, Inc.; this package is
independent of MathWorks.

[get_limbsounders]: https://github.com/uobGravWaves/MultiInstrumentFunctions/blob/main/MultiInstrumentLoaders/get_limbsounders.m
[prep_airs_3d]: https://github.com/corwin365/MatlabFunctions/blob/master/DatasetSpecific/AIRS/prep_airs_3d.m
