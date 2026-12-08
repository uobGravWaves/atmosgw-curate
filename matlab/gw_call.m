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
%   Conversions: text -> str, logical -> bool, numbers -> float, except
%   whole numbers given for a keyword whose default is an integer, which go
%   as int. A MATLAB struct goes as a dict (e.g. pw_options). Tables
%   returned by Python (pandas DataFrames, e.g. list_stations) convert with
%   table(out).

gw = py.importlib.import_module('atmosgw');
f = py.getattr(gw, fname);
params = py.inspect.signature(f).parameters;

% split positional arguments from name-value pairs: the pairs start at the
% first text argument that names a keyword and leaves an even count
n = numel(varargin);
split = n + 1;
for i = 1:n
    a = varargin{i};
    if (ischar(a) || (isstring(a) && isscalar(a))) && mod(n - i + 1, 2) == 0 ...
            && logical(py.operator.contains(params, char(a)))
        split = i;
        break
    end
end

pos = cell(1, split - 1);
for i = 1:split - 1
    pos{i} = to_py(varargin{i}, []);
end

kw = {};
for i = split:2:n
    name = char(varargin{i});
    default = py.operator.getitem(params, name).default;
    kw(end + 1:end + 2) = {name, to_py(varargin{i + 1}, default)}; %#ok<AGROW>
end

if isempty(kw)
    out = f(pos{:});
else
    out = f(pos{:}, pyargs(kw{:}));
end
end


function v = to_py(v, default)
% the conversions MATLAB does not do the way curate wants
if isstring(v) && isscalar(v)
    v = char(v);
elseif isstruct(v) && isscalar(v)
    v = py.dict(v);
elseif isnumeric(v) && isscalar(v) && isa(default, 'py.int') ...
        && v == round(v)
    v = py.int(int64(v));
end
end
