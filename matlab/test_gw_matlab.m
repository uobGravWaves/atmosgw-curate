% Smoke test of gw_call/gw_struct (run by hand; needs the SABER data).
obs = gw_call('load_limb_sounders', '2020-01-20', 'SABER', 'height_range', [20 60]);
S = gw_struct(obs);
disp(size(S.temperature)); disp(S.dims.temperature);
assert(isequal(size(S.temperature), [double(py.operator.getitem(obs.sizes,'profile')), double(py.operator.getitem(obs.sizes,'level'))]))
t = double(py.numpy.asarray(py.importlib.import_module('atmosgw.curate.matlab_time').datetime_to_datenum(py.operator.getitem(obs,'time').values)));
assert(isequaln(S.time, t))
T = double(py.operator.getitem(obs,'temperature').values);
assert(isequaln(S.temperature, T))
fprintf('first time %s\n', datestr(S.time(1,1)));
g = gw_call('grid_limb_sounders', obs);
G = gw_struct(g);
disp(fieldnames(G)');
disp(G.attrs);
