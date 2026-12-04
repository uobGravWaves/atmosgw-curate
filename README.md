# AtmosGW Sample

Samples model temperature fields as satellite limb sounders (HIRDLS, SABER, MLS)
observe them: each measurement is the model averaged over the instrument's
weighting volume (the "blob", a 3-D Gaussian along the line of sight), after
Wright and Hindley (2018). The output is an
[`atmosgw-curate`](https://github.com/uobGravWaves/atmosgw-curate) "profile"
dataset, so a model can be analysed exactly as the observations are.

Version 0.2.0 (pre-alpha; interfaces may change). A Python port of the MATLAB
[Model-Sampling](https://github.com/corwin365/Model-Sampling) (commit 9e2c32b).

## Install

GitHub only (not PyPI); Python 3.11 or newer:

```bash
pip install "atmosgw-sample @ git+https://github.com/uobGravWaves/atmosgw-sample@v0.2.0"
```

For development: `git clone` the repository, then `uv sync --extra dev`.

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
`load_limb_sounders(..., additional_vars=["ViewDirectionAtNominalAltitude"])`.
The model is sampled where the instrument measured, then gridded with exactly
the observations' settings; `like=` refuses a model sampled anywhere else.
Needs `atmosgw-curate` 0.9.0 or later (the gridders).
AIRS 3-D and 2-D (`"airs-3d"`, `"airs-2d"`, native swaths from
`load_nadir_sounders`, gridded with `grid_nadir_sounders(..., like=)`) are in
progress: direct method only.
Guide: [docs/usage.md](docs/usage.md).

## Differences from the MATLAB sampler

- One call on loaded observations; no track files. The single-point value
  (MATLAB's `TSimple`) is `temperature_simple`.
- Sampled at the instrument's native levels, then gridded like the
  observations (MATLAB's track generator grids the profiles first, 5-60 km
  every 0.5 km).
- About 36 times faster on an ERA5 test day (direct method); weight tables can be
  reused across fields on one grid.
- Points per blob chosen automatically to 0.01 K rms, every point used (no 97 %
  cut). Against MATLAB on ERA5: 0.02 K rms (HIRDLS), 0.03 K (SABER), 0.2 K (MLS).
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

## Citation

Please cite Wright, C. J. and Hindley, N. P. (2018), How well do stratospheric
reanalyses reproduce high-resolution satellite temperature measurements?,
Atmos. Chem. Phys., 18, 13703-13731, https://doi.org/10.5194/acp-18-13703-2018,
and this software ([CITATION.cff](CITATION.cff); no DOI yet). Author: Corwin J.
Wright, University of Bath. Licence: BSD 3-Clause ([LICENSE](LICENSE)).
