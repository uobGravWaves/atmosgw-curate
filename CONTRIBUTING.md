# Contributing to AtmosGW Sample

Where a rule is the same as in
[AtmosGW Curate](https://github.com/uobGravWaves/atmosgw-curate/blob/main/CONTRIBUTING.md),
this file says "as atmosgw-curate" and that file applies.

## Package layout
- `atmosgw` is a namespace package shared with `atmosgw-curate` and later family
  members. Never add `src/atmosgw/__init__.py`: it would stop the packages
  being installed together, and a test checks for it. All code for this
  package lives under `src/atmosgw/sample/`.
- This package depends on `atmosgw-curate` (data formats, geodesy, standard
  atmosphere, time handling), not the other way round. Do not duplicate
  what it provides.
- Agree new top-level folders with the maintainers first. The layout:

```
src/atmosgw/sample/     the package (new code goes here)
characterisations/      instrument constants, hand-editable TOML files; shipped
                        in the wheel as atmosgw/sample/characterisations
tests/                  tests, and scripts that make MATLAB reference outputs
benchmarks/             timing comparisons of the numerical routes
docs/theory/            relations.md: the physical and numerical relations
docs/validation.md      every check, and what was not covered
docs/usage.md           common tasks
docs/quirks.md          MATLAB behaviour found wrong and changed
```

## Style
- PEP 8 naming throughout, including inside functions (`snake_case`
  variables and functions, `CapWords` classes, `UPPER_CASE` constants).
  `ruff check .` enforces this (rule set `N`).
- Output is an `atmosgw-curate` profile `xarray.Dataset`. Times are
  `datetime64[us]`; convert MATLAB datenums with `atmosgw.curate.matlab_time`.
- Keep dependencies few. Change them with `uv add` / `uv remove` and commit
  `pyproject.toml` and `uv.lock` together.
- Conventions (units, sign, direction): as atmosgw-curate.

## Instrument characterisation files
- The files in `characterisations/` are hand-editable TOML. Every value carries
  its source (a paper, a data-product document or a measurement, with enough
  detail to find it), or is marked UNVERIFIED.
- They are a temporary home: when instrument characterisation packages exist,
  the values move there.
- Change a value only with its source, and record the change in
  `CHANGELOG.md`. A test checks that the packaged files are present in the
  built wheel.

## Porting from MATLAB
As atmosgw-curate: match the MATLAB reference outputs (from the pinned
commit, 9e2c32b of Model-Sampling) before changing behaviour; keep the MATLAB
order of operations and give a MATLAB-to-Python name map in the docstring; list
each science fix, with before/after tests, in `docs/quirks.md`. This package is
a redesign, so where the three numerical routes (direct, factored, weight
table) replace the MATLAB loop, each must agree with the MATLAB reference and
with each other, with the tolerance stated. The usual traps (`np.interp`
clamping, column-major order, conjugating `'`, stable `sort`, float32 `argmax`
ties, 1-based stored indices) are listed in atmosgw-curate's guide.

Code from other sources (MathWorks functions, third-party code, the group's own
code): as atmosgw-curate. Record which applies in the docstring's Origin section.

## Science
- Physical and numerical relations are listed, with sources, in
  `docs/theory/relations.md`, and cited in code by ID, e.g. `[R2]`. A relation
  stays marked UNVERIFIED until it has been checked against the original
  source, by a second person, and by a numerical test.
- Never write a citation, equation number or published value without checking
  it against the source.
- Say which conventions apply (units, sign, direction) in the docstring.

## Documentation
As atmosgw-curate: each fact has one home and is linked from elsewhere.
`README.md` says what the package does and summarises what has been checked;
`docs/validation.md` is the full record of checks; `docs/usage.md` shows common
tasks; module docstrings are the reference for options, outputs and science,
with the same numpydoc sections (Inputs and outputs, Science, Origin,
Validation, Status, Usage, Change log).

## Tests
- `uv sync --extra dev`, then `uv run ruff check .` and `uv run pytest`.
  `pip install -e ".[dev]"` also works, with the newest allowed versions
  instead of the locked ones. CI runs ruff and pytest with the locked
  versions on Python 3.11, 3.12 and 3.13 (Linux and Windows), and with the
  latest versions on 3.11 and 3.13 (Linux). On one Linux job it also builds
  the wheel and checks that the instrument files are in it.
- Tests that compare against MATLAB reference outputs skip if the references
  are absent; a skip is not a pass.
- Known-answer tests (analytic wave fields, limiting cases) need no references:
  prefer them wherever an answer is known.
- State the tolerance in every numerical comparison. Never test floats for
  exact equality unless the test is meant to be bit-for-bit.

## Git
- Work on a branch and open a pull request; don't push to `main`.
- Don't commit data, large reference outputs or environments.
- Semantic versioning (0.x until the first stage is complete and checked). Note
  user-visible changes in `CHANGELOG.md` under "Unreleased".
