# Using curate from MATLAB

Two helpers in `matlab/` call curate through MATLAB's Python interface:
`gw_call` runs any `gw.<name>` function and returns the Python object;
`gw_struct` turns a Dataset into a MATLAB struct. Everything else (options,
outputs, caveats) is as in the Python docs.

Tested on MATLAB R2024b (Linux) only. R2023b and R2024a should also work
with Python 3.11, but are untested; earlier releases cannot (below).

## One-off setup

1. Install curate into a Python environment as in the [README](../README.md#install).
2. In MATLAB, point `pyenv` at that environment's Python, out of process:

   ```matlab
   pyenv(Version="/path/to/venv/bin/python", ExecutionMode="OutOfProcess")              % Linux
   pyenv(Version="C:\path\to\venv\Scripts\python.exe", ExecutionMode="OutOfProcess")   % Windows
   ```

   `pyenv` remembers this between sessions. Run it with no Python loaded
   (fresh MATLAB, or after `terminate(pyenv)`).
3. `addpath` the `matlab/` folder of your curate checkout (or your
   `startup.m`).

Points that can bite:

- **Version.** curate needs Python 3.11 or later. MATLAB supports Python 3.11
  from R2023b and 3.12 from R2024b
  ([MathWorks' table](https://www.mathworks.com/support/requirements/python-compatibility.html));
  R2023a and earlier will not work. Choose a Python your MATLAB release
  supports (and 3.11-3.13 if you need the `matlab` extra).
- **Out of process is required.** In process, MATLAB's own HDF5/netCDF
  libraries clash with h5py and netCDF4.
- **After updating curate**, run `terminate(pyenv)`; otherwise MATLAB keeps
  using the code it already loaded.

## Worked example

```matlab
obs = gw_call('load_limb_sounders', '2020-01-20', 'SABER', 'height_range', [20 60]);
g   = gw_call('grid_limb_sounders', obs);
d   = gw_call('detrend', g, 'savgol', 'var', 'temperature', 'window', 10);
S   = gw_struct(d);

size(S.temperature)     % Python's axis order; S.dims.temperature names them
datestr(S.time(1))      % times are datenums
```

Keep results as Python objects between steps and call `gw_struct` at the end.
Arguments and keyword names are the Python
ones in [reference.md](reference.md): positional arguments first, then
name-value pairs.

## Conversions

| MATLAB in | Python gets |
|---|---|
| char, scalar string | `str` |
| logical | `bool` |
| vector, string array, cell | `list` |
| matrix | numpy array |
| struct | `dict` (e.g. `tropopause_kink_options`) |
| whole number in a name-value pair | `int`, unless the keyword's default is a float |
| other numbers | `float` |

`gw_struct` output: one field per variable and coordinate under curate's
names ([formats.md](formats.md)); numbers as double (flags keep their integer
type); NaN stays NaN; times as datenums with NaT as NaN; text as string
arrays; attributes in `S.attrs` and `S.var_attrs.<name>`. Tables returned by
Python (pandas DataFrames, e.g. `list_stations`) convert with `table(out)`.

## Surprises

- **Axis order is Python's**: a (profile, level) variable is profiles x
  levels, not transposed.
- **Pass `var` by name** for functions with extra options (`detrend`,
  `analyse_waves`, `make_noise_floor`, `open_model`), as in the example. Two
  text arguments before the options can otherwise be read as a name-value
  pair.
- **A misspelt first keyword** gives Python's "takes N positional arguments
  but M were given", not "unexpected keyword". Keyword names are not checked
  in MATLAB.
- **`matlab -batch` hangs on any error if `startup.m` has `dbstop if
  error`**: it stops in the debugger and waits. Run `dbclear all` first in
  batch jobs.
- `matlab/test_gw_matlab.m` is a hand-run smoke test (needs SABER data), not
  part of the test suite.
