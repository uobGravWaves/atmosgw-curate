# AtmosGW Sample

Samples model temperature fields as a satellite limb sounder would observe them.
For each measurement, `atmosgw-sample` (imported as `atmosgw.sample`) averages the
model over the instrument's weighting volume: a 3-D Gaussian aligned with the line
of sight. The output is an [`atmosgw-curate`](https://github.com/uobGravWaves/atmosgw-curate)
"profile" dataset, which goes straight into its `detrend` and `analyse_waves`, so a
model can be analysed exactly as the real observations are.

It is a Python port and redesign of the group's MATLAB sampler
([Model-Sampling](https://github.com/corwin365/Model-Sampling), commit 9e2c32b),
whose method is described by Wright and Hindley (2018). `atmosgw.sample` is a
sibling of `atmosgw.curate` in the shared `atmosgw` namespace.

Status: pre-alpha, version 0.1.0, not yet released. The first stage is in
development: limb sounders (HIRDLS, SABER, MLS) only, with analytic test wave
fields and regular gridded model fields as input. The instrument constants are
hand-editable TOML files in `characterisations/`. Interfaces may change.

## Install

Not yet released, so there is nothing to install from PyPI or a tag. To work on
the development version (Python 3.11 or newer; the repository's `.python-version`
selects 3.12 with `uv`):

```bash
git clone https://github.com/uobGravWaves/atmosgw-sample.git
cd atmosgw-sample
uv sync --extra dev        # exact versions from uv.lock
```

Without `uv`: `pip install -e ".[dev]"` in a virtual environment. The dependency
`atmosgw-curate` is installed from Git (see `pyproject.toml`).

## Usage

A short draft with a worked example is in [docs/usage.md](docs/usage.md); it will
be completed with the first release.

## What has been checked

The first stage is checked against analytic plane waves and on one day of
HIRDLS geometry; it has not yet been compared with the MATLAB sampler or run on
real model files. See [docs/validation.md](docs/validation.md) for the numbers
and limits, and [docs/characterisations.md](docs/characterisations.md) for the
status of each instrument value.

## Credit and citation

The method is that of the MATLAB sampler. Please cite:

- Wright, C. J. and Hindley, N. P. (2018): How well do stratospheric reanalyses
  reproduce high-resolution satellite temperature measurements?, Atmos. Chem.
  Phys., 18, 13703-13731, https://doi.org/10.5194/acp-18-13703-2018

Please also cite this software (see [CITATION.cff](CITATION.cff); there is no DOI
yet). Author: Corwin J. Wright, University of Bath.

## Licence

BSD 3-Clause; see [LICENSE](LICENSE).
