# Using curate from MATLAB

Three helpers in `matlab/` call curate through MATLAB's Python interface:
`gw_call` runs any `gw.<name>` function and returns the Python object;
`gw_struct` turns a Dataset into a MATLAB struct; `gw_dataset` turns such a
struct, changed in MATLAB, back into a Dataset (profile data). Everything else (options,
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

## Changing data in MATLAB and carrying on

To do something to profile data that curate has no step for (a kernel, scan-pair
means, added noise, dropped profiles), take it into MATLAB with `gw_struct`,
change it, and give it back with `gw_dataset`; the result goes on to
`grid_limb_sounders`, `detrend` or `analyse_waves` like any other:

```matlab
obs = gw_call('load_limb_sounders', {'2006-12-17', '2007-02-15'}, 'SABER');
g = gw_call('grid_limb_sounders', obs, 'height_scale', 18:72);
S = gw_struct(g);
S.temperature = conv2(S.temperature, [0.25 0.5 0.25], 'same');   % along levels (profiles x levels)
g = gw_dataset(S, 'note', '1-2-1 vertical smoothing');
d = gw_call('detrend', g, 'ern18', 'fit_days', {'2007-01-01', '2007-01-31'});
d = gw_call('select_profiles', d, 'time_range', {'2007-01-01', '2007-01-31'});
```

- Change the variables only; keep `S.dims`, `S.attrs` and `S.var_attrs` as
  `gw_struct` made them. Dropping profiles means the same rows of every
  (profile, ...) variable, flags included.
- A value that becomes NaN where its flag says it has one (NaN spread by
  `conv2`, a pair with one NaN member) gets the state `not_computed` (4096);
  other flags are kept. Its uncertainty, if any, is set NaN there too. A
  value you fill where the flag says NaN keeps that flag.
- `data` "raw" becomes "preprocessed", `preprocessing` records the rebuild and
  the note, `state_counts` is recounted. The `gridding` record is kept: it
  says how the grid was made, not what was done to it after.
- Times go back within about 10 microseconds (a datenum's precision). Types
  follow [formats.md](formats.md): flags uint16, `detrend` outputs single, other
  numbers double. Attributes pass through JSON, so a whole number comes back as
  an integer.
- The result is checked against the profile format; a problem gives an error
  listing every one. Other formats (swaths, time-height, trajectories) are not
  supported.

`gw_call('select_profiles', ds, ...)` keeps profiles by `time_range` (mean time
of the profile; dates as `load_limb_sounders`, so `{'2007-01-01',
'2007-01-31'}` is all of January) and/or `profiles` (1-based indices or a
logical mask), without going through MATLAB. `gw_struct(ds, {'time',
'latitude'})` converts only the variables named, e.g. to look at times without
converting the whole Dataset. `gw_call('to_netcdf', ds, f, 'drop', {...})`
saves without the variables named.

## Conversions

| MATLAB in | Python gets |
|---|---|
| char, scalar string | `str` |
| logical | `bool` |
| vector (logical too), string array, cell | `list` |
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
- **`None`** has no MATLAB form in `gw_call`: pass `py.None`, e.g.
  `'long_vertical_km', py.None`.
- `matlab/test_gw_matlab.m` is a hand-run smoke test (needs SABER data), not
  part of the test suite.
