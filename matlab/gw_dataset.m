function ds = gw_dataset(S, varargin)
%GW_DATASET  A struct from gw_struct, changed in MATLAB, back as a Dataset.
%
%   ds = gw_dataset(S)
%   ds = gw_dataset(S, 'note', 'V6 kernel and scan-pair means')
%
%   The inverse of gw_struct, for "profile" Datasets (limb sounders, GNSS,
%   sondes as profiles; loaded, gridded or detrended). Change the struct in
%   MATLAB (values, or profiles dropped along the first dimension, e.g. with
%   reduce_struct), then pass it on to grid, detrend or analyse_waves:
%
%     S = gw_struct(gw_call('grid_limb_sounders', obs));
%     S.temperature = conv2(S.temperature, Kernel, 'same');
%     g = gw_dataset(S, 'note', 'LIMS V6 kernel');
%     d = gw_call('detrend', g, 'ern18');
%
%   Keep S.dims, S.attrs and S.var_attrs as gw_struct made them (change only
%   the variables). A variable you add needs its S.dims entry.
%
%   Types follow the format: times back from datenums to datetime64 (within
%   about 10 microseconds), flags uint16, detrend outputs single, other
%   numbers double. A value that is now NaN where its flag says it has one
%   (e.g. NaN spread by conv2) gets the state not_computed (4096); other flags
%   are kept; an uncertainty is set NaN wherever its value is NaN. The
%   attribute data "raw" becomes "preprocessed", preprocessing records the
%   rebuild and the note, and state_counts is recounted. The
%   result is checked against the format; a problem gives an error listing
%   every one. Attributes go through JSON, so a whole-number value comes back
%   as an integer.

note = '';
if nargin == 3 && strcmpi(varargin{1}, 'note')
    note = char(varargin{2});
elseif nargin ~= 1
    error('gw_dataset:Arguments', 'Use gw_dataset(S) or gw_dataset(S, ''note'', text).');
end

np = py.importlib.import_module('numpy');   % py.numpy.* fails on some setups

% the variables: every field except the three gw_struct adds
names = setdiff(fieldnames(S), {'dims', 'var_attrs', 'attrs'}, 'stable');
variables = py.dict();
for i = 1:numel(names)
    name = names{i};
    if ~isfield(S.dims, name)
        error('gw_dataset:NoDims', '%s has no S.dims.%s: give its dimension names.', name, name);
    end
    x = S.(name);
    dims = cellstr(S.dims.(name));

    % the Python shape: MATLAB drops trailing length-1 dimensions, and holds
    % 1-D variables as rows
    if numel(dims) == 0
        shape = {};
    elseif numel(dims) == 1
        shape = {int64(numel(x))};
    else
        sz = size(x);
        sz(end + 1:numel(dims)) = 1;
        shape = num2cell(int64(sz(1:numel(dims))));
    end

    % the values, in MATLAB's column-major order (Python reshapes them)
    if isstring(x) || iscellstr(x)
        values = py.list(cellstr(x(:)'));
    elseif isempty(x)
        values = py.list();
    else
        values = np.array(x(:));
    end

    variables.update(pyargs(name, py.dict(pyargs('values', values, ...
        'shape', py.list(shape), 'dims', py.list(dims)))));
end

% attributes as JSON (only the variables' own)
var_attrs = struct();
for i = 1:numel(names)
    if isfield(S.var_attrs, names{i})
        var_attrs.(names{i}) = S.var_attrs.(names{i});
    end
end

m = py.importlib.import_module('atmosgw.curate.data.from_matlab');
ds = m.profile_from_matlab(variables, jsonencode(S.attrs), jsonencode(var_attrs), note);
end
