%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% make MATLAB reference outputs for atmosgw.curate.parameters (nadir swaths)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
%Writes OutFile (<OutDir>/wave_properties_airs_reference.mat), compared against by
%tests/test_parameters_matlab.py. AIRS granules 53 and 3 of 2007-01-01 (as in
%gwanalyse_airs_3d_reference.mat) go through gwanalyse_airs_3d (3-D and 2D+1 routes,
%default options, WaveMask false), which rotates F1, F2 to k, l; then wave_properties
%(N 0.02, g 9.81) gives Ep, Mz, Mm in two cases:
%  Fixed    wave_properties defaults: T 250 K, P 3 hPa
%  Profile  T 250 K, P = h2p(height), one value per level
%Saved per granule and route (D3, P1), all [XT x AT x level] as MATLAB: A, F1, F2, F3,
%k, l, m (gwanalyse's, before any flip), and per case Ep, Mz, Mm and wave_properties's
%k, l, m (after its ForceUp flip); per granule l1_lat, l1_lon and the heights.
%
%How to run (set the two variables first; takes a few minutes):
%   MatlabFunctionsDir = '<path to a checkout of corwin365/MatlabFunctions>';
%   OutDir             = '<folder for the output file (the reference folder)>';
%   run('<full path>/make_parameters_airs_reference.m')
%It refuses to overwrite an existing output file.
%
%change log:
%  2026/12/04 [Claude] created
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

if ~exist('MatlabFunctionsDir','var') || ~exist('OutDir','var')
  error('Set MatlabFunctionsDir and OutDir before running (see header)');
end
OutFile = fullfile(OutDir,'wave_properties_airs_reference.mat');
if exist(OutFile,'file'); error('%s already exists: delete it first if you mean to remake it',OutFile); end
addpath(genpath(MatlabFunctionsDir))

D        = datenum(2007,1,1);
Granules = [53 3];
Ref      = struct();

%names of gwanalyse_airs_3d's outputs for each route
Routes = {'D3','A',     'F1',     'F2',     'F3',     'k',     'l',     'm'; ...
          'P1','A_2dp1','F1_2dp1','F2_2dp1','F3_2dp1','k_2dp1','l_2dp1','m_2dp1'};
Names  = {'A','F1','F2','F3','k','l','m'};

for iG = 1:1:numel(Granules)
  G = sprintf('G%d',Granules(iG));
  fprintf('%s: prep_airs_3d\n',G);
  [Airs,~,PrepError] = prep_airs_3d(D,Granules(iG));
  if PrepError ~= 0; error('prep_airs_3d failed for granule %d',Granules(iG)); end

  %both routes in one call
  fprintf('%s: gwanalyse_airs_3d\n',G);
  [ST,~,Err,Info] = gwanalyse_airs_3d(Airs,'WaveMask',false,'TwoDPlusOne',true);
  if Err ~= 0; error('gwanalyse_airs_3d %s: %s',G,Info); end

  %heights analysed (default ZRange) and one pressure per level
  InZ  = Airs.ret_z >= 20 & Airs.ret_z <= 60;
  Z    = Airs.ret_z(InZ);
  Pres = repmat(permute(h2p(Z(:)),[2 3 1]),size(ST.A,1),size(ST.A,2),1);

  for iR = 1:1:size(Routes,1)
    Out = struct();
    for iN = 1:1:numel(Names); Out.(Names{iN}) = double(ST.(Routes{iR,iN+1})); end
    Fixed   = wave_properties(Out.A,Out.k,Out.l,Out.m);
    Profile = wave_properties(Out.A,Out.k,Out.l,Out.m,'P',Pres);
    Out.Fixed   = struct('Ep',Fixed.Ep,  'Mz',Fixed.Mz,  'Mm',Fixed.Mm, ...
                         'k',Fixed.k,    'l',Fixed.l,    'm',Fixed.m);
    Out.Profile = struct('Ep',Profile.Ep,'Mz',Profile.Mz,'Mm',Profile.Mm,'Pres',Pres);
    Ref.Out.(G).(Routes{iR,1}) = Out;
  end
  Ref.In.(G) = struct('ret_z',Z(:),'l1_lat',Airs.l1_lat,'l1_lon',Airs.l1_lon,'Granule',Granules(iG));
  clear Airs ST Out Fixed Profile Pres Z InZ
end

%% record how this was made
[~,Host] = system('hostname');
[~,Hash] = system(['git -C "',fileparts(which('wave_properties')),'" rev-parse --short HEAD']);
Ref.Meta.Created        = datestr(now,'yyyy-mm-dd HH:MM:SS');
Ref.Meta.Matlab         = version;
Ref.Meta.Machine        = strtrim(Host);
Ref.Meta.PersonalCommit = strtrim(Hash);
Ref.Meta.Date           = '2007-01-01';
Ref.Meta.Granules       = Granules;
Ref.Meta.Functions      = {which('gwanalyse_airs_3d'),which('wave_properties'), ...
                           which('cjw_airdensity'),which('h2p'),which('prep_airs_3d')};

save(OutFile,'Ref','-v7');
fprintf('Wrote %s\n',OutFile);
