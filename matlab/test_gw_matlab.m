% Smoke test of gw_call/gw_struct (run by hand; needs the SABER data).
obs = gw_call('load_limb_sounders', '2020-01-20', 'SABER', 'height_range', [20 60]);
S = gw_struct(obs);
disp(size(S.temperature)); disp(S.dims.temperature);
assert(isequal(size(S.temperature), [double(py.operator.getitem(obs.sizes,'profile')), double(py.operator.getitem(obs.sizes,'level'))]))
np = py.importlib.import_module('numpy');
t = double(np.asarray(py.importlib.import_module('atmosgw.curate.matlab_time').datetime_to_datenum(py.operator.getitem(obs,'time').values)));
assert(isequaln(S.time, t))
T = double(py.operator.getitem(obs,'temperature').values);
assert(isequaln(S.temperature, T))
% levels outside height_range have no time (NaN), so take the earliest
fprintf('first time %s\n', datestr(min(S.time(:))));
assert(floor(min(S.time(:))) == datenum(2020,1,20))
g = gw_call('grid_limb_sounders', obs);
G = gw_struct(g);
disp(fieldnames(G)');
disp(G.attrs);
% a transposed (non-contiguous) Dataset converts too
St = gw_struct(obs.transpose());
assert(isequaln(St.temperature, S.temperature.'))
