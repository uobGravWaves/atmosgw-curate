function S = gw_struct(ds, names)
%GW_STRUCT  An atmosgw (xarray) Dataset as a MATLAB struct.
%
%   S = gw_struct(ds)
%   S = gw_struct(ds, {'time', 'latitude'})   % only these variables
%
%   One field per data variable and coordinate, under curate's own names
%   (docs/formats.md). Axis order is Python's: a (profile, level) variable
%   is profiles x levels, and S.dims.<name> lists the dimension names.
%   Numbers are double (flags keep their integer type), NaN stays NaN,
%   times are MATLAB datenums (NaT -> NaN), text is a string array.
%   Dataset attributes are in S.attrs, each variable's in S.var_attrs.<name>.
%   gw_dataset turns S (changed or not) back into a Dataset.

mt = py.importlib.import_module('atmosgw.curate.matlab_time');
to_json = py.eval('lambda o: o.tolist() if hasattr(o, "tolist") else str(o)', py.dict());

all_names = [keys_of(ds.data_vars), keys_of(ds.coords)];
if nargin < 2
    names = all_names;
else
    names = cellstr(names);
    missing = setdiff(names, all_names, 'stable');
    if ~isempty(missing)
        error('gw_struct:UnknownVariable', 'Not in the Dataset: %s.', strjoin(missing, ', '));
    end
end
S = struct();
S.dims = struct();
S.var_attrs = struct();
for i = 1:numel(names)
    da = py.operator.getitem(ds, names{i});
    field = matlab.lang.makeValidName(names{i});
    S.(field) = values_of(da.values, mt);
    S.dims.(field) = string(cell(py.list(da.dims)));
    S.var_attrs.(field) = attrs_of(da.attrs, to_json);
end
S.attrs = attrs_of(ds.attrs, to_json);
end


function k = keys_of(mapping)
k = cellfun(@char, cell(py.list(mapping.keys())), 'UniformOutput', false);
end


function x = values_of(v, mt)
np = py.importlib.import_module('numpy');   % py.numpy.* fails on some setups
v = np.ascontiguousarray(v);   % MATLAB cannot convert strided (e.g. transposed) arrays
shape = cellfun(@double, cell(v.shape));
kind = char(v.dtype.kind);
switch kind
    case 'f'
        x = double(v);
    case {'i', 'u'}
        x = feval(char(v.dtype.name), v);
    case 'b'
        x = logical(v);
    case 'M'
        x = double(np.asarray(mt.datetime_to_datenum(v)));
    otherwise   % text and other objects
        x = string(cell(py.list(v.ravel().tolist())));
        if numel(shape) >= 2
            x = reshape(x, fliplr(shape));
            x = permute(x, numel(shape):-1:1);
        end
        return
end
if numel(shape) >= 2 && ~isequal(size(x), shape)
    x = reshape(x, shape);   % zero-length axes
elseif numel(shape) == 1
    x = reshape(x, 1, shape);
elseif isempty(shape)
    x = reshape(x, 1, 1);
end
end


function A = attrs_of(attrs, to_json)
if double(py.len(attrs)) == 0
    A = struct();
    return
end
txt = char(py.json.dumps(attrs, pyargs('default', to_json)));
txt = regexprep(txt, '\<(NaN|-?Infinity)\>', 'null');
A = jsondecode(txt);
end
