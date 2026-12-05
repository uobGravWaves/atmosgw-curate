# AtmosGW Sample

Samples model temperature fields as satellite instruments observe them: each
measurement is the model averaged over the instrument's weighting volume (the
"blob", a 3-D Gaussian along or across the line of sight), after Wright and
Hindley (2018). The output is in the observations' own
[`atmosgw-curate`](https://github.com/uobGravWaves/atmosgw-curate) format, so a
model can be analysed exactly as the observations are.

Pre-alpha; interfaces may change. A Python port of the MATLAB
[Model-Sampling](https://github.com/corwin365/Model-Sampling).

## Supported instruments

| Instrument | Characterisation | Observations from | Output | Gridded with |
| --- | --- | --- | --- | --- |
| HIRDLS | `"hirdls"` | `load_limb_sounders` | profiles | `grid_limb_sounders(..., like=)` |
| SABER | `"saber"` | `load_limb_sounders` | profiles | `grid_limb_sounders(..., like=)` |
| MLS | `"mls"` | `load_limb_sounders(..., additional_vars=["LineOfSightAngle"])` | profiles | `grid_limb_sounders(..., like=)` |
| AIRS 3-D (retrieved temperature) | `"airs-3d"` | `load_nadir_sounders` | native swath | `grid_nadir_sounders(..., like=)` |
| AIRS 2-D (channel groups 4mu, 15mu_low, 15mu_high) | `"airs-2d"` | `load_nadir_sounders` | native swath | `grid_nadir_sounders(..., like=)` |
| GNSS radio occultation (merged files) | `"gnss"` | `load_limb_sounders(..., additional_vars=["Azim"])` | profiles | `grid_limb_sounders(..., like=)` |

Limb blobs lie across the line of sight; AIRS blobs slant along it (spherical
Earth), with footprints growing off nadir and per-footprint vertical widths
(3-D) or kernels (2-D). A sampled 2-D AIRS value is named `temperature`: a
kernel average of kinetic temperature, not a radiative-transfer brightness
temperature. GNSS is characterised but not yet checked on real data or against
MATLAB.

## Install

GitHub only (not PyPI); Python 3.11 or newer (3.11 to 3.13 for now, as
`atmosgw-curate`, which is installed with it). There are no current releases:
install from `main` (or a commit):

```bash
pip install "atmosgw-sample @ git+https://github.com/uobGravWaves/atmosgw-sample@main"
```

For development: `git clone` the repository, then `uv sync --extra dev`. The
observation loaders need the data root set as `atmosgw-curate` describes
(`ATMOSGW_DATA` or its config file); the model readers look there too
(`docs/usage.md`, "Reading model files").

## Usage

```python
from atmosgw.curate.analysis import analyse_waves, detrend
from atmosgw.curate.grid import grid_limb_sounders
from atmosgw.curate.obs import load_limb_sounders
from atmosgw.sample import open_era5, sample_model

obs = load_limb_sounders("2020-01-20", "SABER", saber_los=True)  # native levels
obs_g = grid_limb_sounders(obs)                                   # 18-60 km, 0.5 km
model = sample_model(obs, open_era5(obs), "saber")                # at native levels
model_g = grid_limb_sounders(model, like=obs_g)                   # gridded as obs_g
waves = analyse_waves(detrend(model_g), "limb_1d")
```

`"saber"` names the instrument's characterisation file. HIRDLS needs
`load_limb_sounders(..., additional_vars=["ViewDirectionAtNominalAltitude"])`,
MLS `additional_vars=["LineOfSightAngle"]`.
The model is sampled where the instrument measured, then gridded with exactly
the observations' settings; `like=` refuses a model sampled anywhere else.
AIRS works the same way:

```python
from atmosgw.curate.grid import grid_nadir_sounders
from atmosgw.curate.obs import load_nadir_sounders

obs = load_nadir_sounders(None, "AIRS", granules=[("2020-01-20", 100)])  # 3-D
model = sample_model(obs, open_era5(obs), "airs-3d")
model_g = grid_nadir_sounders(model, like=grid_nadir_sounders(obs))
```

For 2-D, load with `product="2d", channels=["4mu", "15mu_low", "15mu_high"]`
(`8mu` has no kernel) and use `"airs-2d"`. The `atmosgw-curate` version needed
is in `pyproject.toml`. Guide: [docs/usage.md](docs/usage.md).

## Differences from the MATLAB sampler

- One call on loaded observations; no track files. The single-point value
  (MATLAB's `TSimple`) is `temperature_simple`.
- Sampled at the instrument's native levels, then gridded like the
  observations (MATLAB's track generator grids the profiles first, 5-60 km
  every 0.5 km).
- About 36 times faster on an ERA5 test day (direct method); weight tables can be
  reused across fields on one grid.
- Points per blob chosen automatically to 0.01 K rms (looser targets with
  `fine_grid_tolerance=`), every point used (no 97 % cut). Against MATLAB on ERA5: 0.02 K rms (HIRDLS), 0.03 K (SABER), 0.2 K (MLS).
- ERA5 with each column's real surface pressure (MATLAB's fixed 636 hPa is wrong
  below about 18 km); JAWARA, JRA-3Q, MERRA-2 or any gridded dataset, read lazily.
- Optional linear time interpolation; plans and weight tables saved to files.
- Instrument values in editable TOML files with sources; HIRDLS 200 km along the
  line of sight (MATLAB 150 km).
- `mode="matlab"` reproduces MATLAB to 0.001 K.

Details: [docs/quirks.md](docs/quirks.md). Checks and numbers:
[docs/validation.md](docs/validation.md). Instrument values and their status
(several UNVERIFIED): [docs/characterisations.md](docs/characterisations.md).
Possible later upgrades: [docs/upgrade_options.md](docs/upgrade_options.md).

## Known limitations

Data that are not sampled, approximations, deliberate differences from the
MATLAB sampler and what is still UNVERIFIED are collected in
[docs/limitations.md](docs/limitations.md). Read it before comparing sampled
models with observations.

## Citation

Please cite Wright, C. J. and Hindley, N. P. (2018), How well do stratospheric
reanalyses reproduce high-resolution satellite temperature measurements?,
Atmos. Chem. Phys., 18, 13703-13731, https://doi.org/10.5194/acp-18-13703-2018,
and this software ([CITATION.cff](CITATION.cff); no DOI yet). Author: Corwin J.
Wright, University of Bath. Licence: BSD 3-Clause ([LICENSE](LICENSE)).
