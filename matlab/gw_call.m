function out = gw_call(fname, varargin)
%GW_CALL  Call an atmosgw function from MATLAB.
%
%   out = gw_call(fname, arg1, arg2, ..., 'name', value, ...)
%
%   Calls gw.<fname> (import atmosgw as gw). Positional arguments come first,
%   then name-value pairs using the Python keyword names in docs/reference.md.
%   Names are passed through unchanged, so a renamed keyword fails in Python
%   with Python's error message.
%
%   The result is returned as the Python object, so Datasets can be passed
%   on to the next step. Convert to a MATLAB struct with gw_struct at the end:
%
%     obs = gw_call('load_limb_sounders', '2020-01-20', 'SABER', 'height_range', [20 60]);
%     g   = gw_call('grid_limb_sounders', obs);
%     S   = gw_struct(g);
%
%   One-off setup (pyenv remembers it between sessions); curate needs
%   Python 3.11 or later, so MATLAB R2024b or later for Python 3.12:
%     pyenv(Version="/path/to/venv/bin/python", ExecutionMode="OutOfProcess")    % Linux
%     pyenv(Version="C:\path\to\venv\Scripts\python.exe", ExecutionMode="OutOfProcess")  % Windows
%   Out of process because MATLAB's own HDF5/netCDF libraries clash with
%   h5py and netCDF4 in one process. After updating curate, run
%   terminate(pyenv) to load the new code.
%
%   Conversions: text -> str, logical -> bool, vectors (logical too) and
%   string arrays -> list, matrices -> numpy array, struct -> dict (e.g. tropopause_kink_options). Numbers
%   go as float, except whole numbers in name-value pairs, which go as int
%   unless the keyword's default is a float (as if typed in Python). Tables
%   returned by Python (pandas DataFrames, e.g. list_stations) convert with
%   table(out).
%
%   Surprises: for functions with extra options (detrend, analyse_waves,
%   make_noise_floor, open_model) pass var by name, e.g.
%   gw_call('detrend', g, 'savgol', 'var', 'temperature', 'window', 10),
%   since two text arguments before the options can be read as a pair. A
%   misspelt FIRST keyword gives "takes N positional arguments but M were
%   given". A startup.m with "dbstop if error" makes matlab -batch hang on
%   any error.

gw = py.importlib.import_module('atmosgw');
f = py.getattr(gw, fname);
params = py.inspect.signature(f).parameters;

% split positional arguments from name-value pairs: the pairs start at the
% first text argument that names a keyword and leaves an even count. Functions
% taking **options (detrend, analyse_waves, ...) accept names not in the
% signature, so there any text after the required arguments can start them
n = numel(varargin);
[required, open_options] = signature_of(params);
split = n + 1;
for i = 1:n
    a = varargin{i};
    if (ischar(a) || (isstring(a) && isscalar(a))) && mod(n - i + 1, 2) == 0 ...
            && (logical(py.operator.contains(params, char(a))) ...
            || (open_options && i > required && isvarname(char(a))))
        split = i;
        break
    end
end

pos = cell(1, split - 1);
for i = 1:split - 1
    pos{i} = to_py(varargin{i}, false);
end

kw = {};
for i = split:2:n
    name = char(varargin{i});
    whole_as_int = true;
    if logical(py.operator.contains(params, name))
        whole_as_int = ~isa(py.operator.getitem(params, name).default, 'double');
    end
    kw(end + 1:end + 2) = {name, to_py(varargin{i + 1}, whole_as_int)}; %#ok<AGROW>
end

if isempty(kw)
    out = f(pos{:});
else
    out = f(pos{:}, pyargs(kw{:}));
end
end


function [required, open_options] = signature_of(params)
% number of arguments without a default, and whether there is a **options
required = 0;
open_options = false;
list = cell(py.list(params.values()));
for i = 1:numel(list)
    kind = char(py.getattr(list{i}.kind, 'name'));
    if strcmp(kind, 'VAR_KEYWORD')
        open_options = true;
    elseif strcmp(kind, 'POSITIONAL_OR_KEYWORD') ...
            && logical(py.operator.is_(list{i}.default, py.getattr(list{i}, 'empty')))
        required = required + 1;
    end
end
end


function v = to_py(v, whole_as_int)
% the conversions MATLAB does not do the way curate wants (a vector would
% arrive as array.array, which curate records as text)
if isstring(v) && isscalar(v)
    v = char(v);
elseif isstring(v)
    v = py.list(cellstr(v(:)'));
elseif isstruct(v) && isscalar(v)
    names = fieldnames(v);
    d = py.dict();
    for i = 1:numel(names)
        d.update(pyargs(names{i}, to_py(v.(names{i}), whole_as_int)));
    end
    v = d;
elseif iscell(v)
    v = py.list(cellfun(@(x) to_py(x, whole_as_int), v(:)', 'UniformOutput', false));
elseif islogical(v) && ~isscalar(v) && isvector(v)
    v = py.list(num2cell(v(:)'));   % (a list of bool, e.g. a profile mask)
elseif isnumeric(v) && ~isempty(v)
    if whole_as_int && isreal(v) && all(isfinite(v(:))) && all(v(:) == round(v(:)))
        v = int64(v);
    end
    if isscalar(v)
        if isinteger(v)
            v = py.int(v);
        end
    elseif isvector(v)
        v = py.list(num2cell(v(:)'));
    else
        np = py.importlib.import_module('numpy');   % py.numpy.* fails on some setups
        v = np.array(v);
    end
end
end
