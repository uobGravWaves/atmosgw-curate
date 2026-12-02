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
- [Claude] MATLAB-matching mode (`sample_model(..., mode="matlab")`,
  `atmosgw.sample.matlab`): reproduces the MATLAB sampler node by node for
  comparison with MATLAB reference outputs; agrees with the committed MATLAB
  fixture to 1e-4 K (blobs and kept nodes bit-identical). `make_plan` gains
  `lon_mean="arithmetic"` (MATLAB's longitude mean in the `track_offset` rule).
  Against the larger MATLAB references (synthetic and ERA5, 2007-01-01) the
  mode agrees to 9e-4 K with identical NaN patterns (repeated after the
  arithmetic corrections below, with the same result).
  Only double-class tracks are verified against full sampler output (the
  fixtures' tracks are double); the single-class arithmetic (colon, mixed
  single and double operations, `normpdf`, `reckon`, `cumsum`, the rotation,
  `round`, `log10`) is verified function by function against a second fixture
  (`tests/data/matlab_arithmetic_fixture.mat`), which settled the rules (a
  single with a double is computed in double and rounded once; comparisons are
  exact; `reckon` works in single) and changed `_compat.py` and `matlab.py`
  accordingly. `keep_nodes` limits the total stored values (2e7) instead of the
  number of measurements and no longer stores the whole-blob weights unless
  `keep_full_weights=True`; `vertical_measure="height"` replaces a monkey patch
  in the comparison script (`benchmarks/compare_default_with_matlab.py`);
  `plan_to_track(weight_rule=...)` says whether a width is single-valued or a
  double; files are read with MATLAB's classes.
- [Claude] Changed (behaviour change): the provisional default vertical node
  count is 61, was 13. With 13 nodes the default route differed from a converged
  calculation by 0.19 K rms (up to 3.2 K) for MLS on ERA5; 0.007 K rms for HIRDLS
  and SABER (the reference was (65, 17, 61), so part of the 13-node difference is
  also horizontal). Changing the horizontal counts from (33, 9) to (65, 17) at 61
  vertical nodes changes the result by 4e-3 K: that is horizontal convergence only.
  Against 121 vertical nodes, 61 differ by 0.0007 K rms (HIRDLS), 0.0004 K
  (SABER) and 0.026 K (MLS, up to 0.38 K): MLS is not yet converged in the
  vertical. 61 vertical nodes cost about 4.7
  times more than 13 in the direct route and in the size of the weight table.
