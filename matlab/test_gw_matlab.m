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
% only some variables
Gt = gw_struct(g, {'time', 'latitude'});
assert(isequaln(Gt.time, G.time) && ~isfield(Gt, 'temperature'))
% back to a Dataset: unchanged, then changed (every other profile, a kernel)
g2 = gw_dataset(G);
G2 = gw_struct(g2);
assert(isequaln(G2.temperature, G.temperature))
assert(max(abs(G2.time(:) - G.time(:))) < 1e-9)   % days: about 0.1 ms
H = G;
Keep = 1:2:size(H.temperature, 1);
for Name = setdiff(fieldnames(H), {'dims', 'var_attrs', 'attrs'})'
    if numel(H.dims.(Name{1})) == 2 && H.dims.(Name{1})(1) == "profile"
        H.(Name{1}) = H.(Name{1})(Keep, :);
    end
end
H.temperature = conv2(H.temperature, ones(1, 3)./3, 'same');
h = gw_dataset(H, 'note', 'smoke test');
Hs = gw_struct(h);
assert(size(Hs.temperature, 1) == numel(Keep))
assert(contains(Hs.attrs.preprocessing, 'smoke test'))
d = gw_call('detrend', h, 'savgol', 'var', 'temperature', 'window', 10);
% profile selection, by time and by a logical mask
day = gw_call('select_profiles', g, 'time_range', '2020-01-20');
assert(isequal(size(gw_struct(day, {'time'}).time, 1), size(G.time, 1)))
Mask = false(1, size(G.temperature, 1)); Mask(1:3) = true;
three = gw_struct(gw_call('select_profiles', g, 'profiles', Mask), {'time'});
assert(isequaln(three.time, G.time(1:3, :)))
% saving without some variables
f = [tempname, '.nc'];
gw_call('to_netcdf', d, f, 'drop', {'temperature_background', 'temperature_background_flag'});
delete(f)
disp('gw_matlab smoke test passed')
