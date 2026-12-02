# Changelog

All notable changes to this package. Versions follow semantic versioning;
the package stays at 0.x until the first stage is complete and checked.

## [Unreleased]
- Repository created.
- [Claude] First stage: limb-sounder sampling with Gaussian weighting volumes.
  Instrument files for HIRDLS, SABER and MLS in `characterisations/`; sampling
  plans; analytic plane-wave fields and regular fixed-level gridded fields; three
  routes that agree to rounding (direct, factored, weight table); output as an
  `atmosgw-curate` profile dataset. Checked so far on analytic waves and one day
  of HIRDLS geometry (see `docs/validation.md`); not yet compared with the
  MATLAB sampler.
