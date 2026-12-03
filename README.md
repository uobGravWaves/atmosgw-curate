# AtmosGW Sample

Samples model temperature fields as a satellite limb sounder would observe them.
For each measurement, `atmosgw-sample` (imported as `atmosgw.sample`) averages the
model over the instrument's weighting volume: a 3-D Gaussian aligned with the line
of sight. The output is an [`atmosgw-curate`](https://github.com/uobGravWaves/atmosgw-curate)
"profile" dataset, which goes straight into its `detrend` and `analyse_waves`, so a
model can be analysed exactly as the real observations are.

It is a Python port and redesign of the group's MATLAB sampler
([Model-Sampling](https://github.com/corwin365/Model-Sampling), commit 9e2c32b),
whose method is described by Wright and Hindley (2018, Appendix A). Its names
follow that paper: the observation import function (OIF) is `atmosgw-curate`'s
loader plus `make_plan`, the model import function (MIF) is the model readers,
and the core samples each measurement on a fine grid of points inside the blob
(its weighting volume); `temperature_simple` is the paper's single-point
approximation. See [docs/usage.md](docs/usage.md) for the mapping.
`atmosgw.sample` is a sibling of `atmosgw.curate` in the shared `atmosgw`
namespace.

Status: pre-alpha; version 0.1.0, released 2026-12-03 (limb sounders only).
Interfaces may change.

- Instruments: limb sounders (HIRDLS, SABER, MLS), with their constants in
  hand-editable TOML files in `characterisations/`.
- Models: ERA5 (both archive layouts), JAWARA, JRA-3Q and MERRA-2 readers, any
  regular gridded dataset (`from_dataset`), fixed, hybrid or stored-pressure
  levels, read lazily within a memory budget; analytic wave fields for tests.
- Three routes that give the same answer (direct, factored, weight table), the
  node counts chosen per call from an error target, nearest or linear time, a
  MATLAB-matching mode, and plans and weight tables saved to netCDF.

## Install

Released on GitHub only (not PyPI). Python 3.11 or newer; the repository's
`.python-version` selects 3.12 with `uv`. To install release 0.1.0:

```bash
pip install "atmosgw-sample @ git+https://github.com/uobGravWaves/atmosgw-sample@v0.1.0"
```

To work on the development version:

```bash
git clone https://github.com/uobGravWaves/atmosgw-sample.git
cd atmosgw-sample
uv sync --extra dev        # exact versions from uv.lock
```

Without `uv`: `pip install -e ".[dev]"` in a virtual environment. The dependency
`atmosgw-curate` is installed from Git (see `pyproject.toml`).

## Usage

```python
from atmosgw.curate.analysis import analyse_waves, detrend
from atmosgw.curate.obs import load_limb_sounders
from atmosgw.sample import open_era5, sample_model

obs = load_limb_sounders("2020-01-20", "SABER", saber_los=True)
waves = analyse_waves(detrend(sample_model(obs, open_era5(obs), "saber")), "limb_1d")
```

`open_era5(obs)` opens the ERA5 steps that bracket the observations' times;
`"saber"` names the instrument's characterisation file. HIRDLS needs
`load_limb_sounders(..., additional_vars=["ViewDirectionAtNominalAltitude"])`.

The full guide, with a worked example that runs as it stands, is
[docs/usage.md](docs/usage.md).

## What has been checked

Against exact analytic answers; between the three routes (to rounding); against
the MATLAB sampler (its own reference outputs reproduced to 9e-4 K in the
matching mode); on real model files (ERA5, JAWARA, JRA-3Q, MERRA-2) with HIRDLS,
SABER and MLS geometry; within the memory budget in adverse cases; and the node
counts against error targets on analytic waves, ERA5 and GEOS 3 km. See
[docs/validation.md](docs/validation.md) for the numbers and limits,
[docs/quirks.md](docs/quirks.md) for the differences from MATLAB, and
[docs/characterisations.md](docs/characterisations.md) for the status of each
instrument value (several are UNVERIFIED against primary sources).

## Credit and citation

The method is that of the MATLAB sampler. Please cite:

- Wright, C. J. and Hindley, N. P. (2018): How well do stratospheric reanalyses
  reproduce high-resolution satellite temperature measurements?, Atmos. Chem.
  Phys., 18, 13703-13731, https://doi.org/10.5194/acp-18-13703-2018

Please also cite this software (see [CITATION.cff](CITATION.cff); there is no DOI
yet). Author: Corwin J. Wright, University of Bath.

## Licence

BSD 3-Clause; see [LICENSE](LICENSE).
