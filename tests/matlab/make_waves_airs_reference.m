%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% make MATLAB reference outputs for atmosgw.curate.analysis.analyse_waves (nadir swaths)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
%Writes OutFile (<reference_dir>/gwanalyse_airs_3d_reference.mat): what
%gwanalyse_airs_3d does to two AIRS granules (2007-01-01, granules 53 and 3, as in
%prep_airs_3d_reference.mat; no NaN in Tp), compared against by
%tests/test_waves_matlab.py. The prepared inputs are saved with the outputs, so the
%Python test needs no other file.
%
%Per granule, four calls of gwanalyse_airs_3d (WaveMask false: its mask is not part
%of analyse_waves; every other option as named):
%  D3_default   3-D S-transform route, all defaults (NScales 1000, c 0.25, ZRange [20,60],
%               HeightScaling true, spacing from the geolocation)
%  D3_options   same route: NScales 300, c [0.5 0.4 0.5], ZRange [24,54], HeightScaling false,
%               MinWaveLength [30 30 6], MaxWaveLength [1000 1000 40]
%  P1_default   2D+1 route alone (TwoDPlusOne true, NoThreeDST true), defaults, with Spacing
%               given (the value D3_default computed itself)
%  P1_options   2D+1 alone: NScales 300, c [0.5 0.4 0.5], ZRange [24,54],
%               MinWaveLength [30 30 0], MaxWaveLength [1000 1000 1e9]
%and, for levels 30, 42 and 54 km, nph_ndst on the 2-D level (guided, 1000 scales, c 0.25),
%with and without amplitude boosting.
%Saved: A (amplitude, as gwanalyse returns it: height scaling undone), F1, F2, F3, Phase
%(angle of ST.C; 2D+1: Ph), all [XT x AT x level] as MATLAB; the 3-D route's scales
%(gwanalyse does not return them for 2D+1).
%
%How to run (set the two variables first; takes a few minutes):
%   MatlabFunctionsDir = '<path to a checkout of corwin365/MatlabFunctions>';
%   OutDir             = '<folder for the output file (the reference folder)>';
%   run('<full path>/make_waves_airs_reference.m')
%It refuses to overwrite an existing output file.
%
%change log:
%  2026/11/30 [Claude] created
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

if ~exist('MatlabFunctionsDir','var') || ~exist('OutDir','var')
  error('Set MatlabFunctionsDir and OutDir before running (see header)');
end
OutFile = fullfile(OutDir,'gwanalyse_airs_3d_reference.mat');
if exist(OutFile,'file'); error('%s already exists: delete it first if you mean to remake it',OutFile); end
addpath(genpath(MatlabFunctionsDir))

D        = datenum(2007,1,1);
Granules = [53 3];
Levels2D = [30 42 54];   %km, for the plain 2-D case

Cases = {'D3_default', '3d', {}; ...
         'D3_options', '3d', {'NScales',300,'c',[0.5 0.4 0.5],'ZRange',[24 54],'HeightScaling',false, ...
                              'MinWaveLength',[30 30 6],'MaxWaveLength',[1000 1000 40]}; ...
         'P1_default', 'p1', {}; ...
         'P1_options', 'p1', {'NScales',300,'c',[0.5 0.4 0.5],'ZRange',[24 54], ...
                              'MinWaveLength',[30 30 0],'MaxWaveLength',[1000 1000 1e9]}};

Ref = struct();
OptText = struct();

for iG = 1:numel(Granules)
  G = sprintf('G%d',Granules(iG));
  fprintf('%s: prep_airs_3d\n',G);
  [Airs,PrepSpacing,PrepError] = prep_airs_3d(D,Granules(iG));
  if PrepError ~= 0; error('prep_airs_3d failed for granule %d',Granules(iG)); end
  if any(isnan(Airs.Tp(:))); error('granule %d has NaN in Tp: choose another',Granules(iG)); end

  %inputs, as prepared (double, [XT x AT x level]; ret_z in km)
  Ref.In.(G) = struct('Tp',Airs.Tp,'ret_z',Airs.ret_z(:),'l1_lat',Airs.l1_lat,'l1_lon',Airs.l1_lon, ...
                      'l1_time',Airs.l1_time,'PrepSpacing',PrepSpacing,'Granule',Granules(iG),'DateNum',D);

  SpacingD3 = [];
  for iC = 1:size(Cases,1)
    Name = Cases{iC,1}; Route = Cases{iC,2}; Opts = Cases{iC,3};
    fprintf('%s: %s\n',G,Name);
    OptText.(Name) = jsonencode(struct(Opts{:}));
    if strcmp(Route,'3d')
      [ST,~,Err,Info] = gwanalyse_airs_3d(Airs,'WaveMask',false,Opts{:});
      if Err ~= 0; error('gwanalyse_airs_3d %s %s: %s',G,Name,Info); end
      Out = struct('A',single(ST.A),'F1',single(ST.F1),'F2',single(ST.F2),'F3',single(ST.F3), ...
                   'Phase',single(angle(ST.C)),'Scales',ST.scales,'Spacing',ST.point_spacing,'c',ST.c);
      if strcmp(Name,'D3_default')
        SpacingD3 = ST.point_spacing;
        Own = default_spacing(Airs,[20 60]);
        fprintf('  spacing from gwanalyse %s, replicated %s\n',mat2str(SpacingD3,8),mat2str(Own,8));
      end
    else
      if isempty(SpacingD3); error('D3_default must run first (it gives the spacing)'); end
      [ST,~,Err,Info] = gwanalyse_airs_3d(Airs,'WaveMask',false,'TwoDPlusOne',true,'NoThreeDST',true, ...
                                          'Spacing',SpacingD3,Opts{:});
      if Err ~= 0; error('gwanalyse_airs_3d %s %s: %s',G,Name,Info); end
      Out = struct('A',single(ST.A_2dp1),'F1',single(ST.F1_2dp1),'F2',single(ST.F2_2dp1),'F3',ST.F3_2dp1, ...
                   'Ph',ST.Ph_2dp1,'Spacing',SpacingD3, ...
                   'VerticalAveragingFWHM',ST.VerticalAveragingFWHM_2dp1);
    end
    Out.Options = OptText.(Name);
    Out.ZRange  = [20 60];
    for iO = 1:2:numel(Opts); if strcmp(Opts{iO},'ZRange'); Out.ZRange = Opts{iO+1}; end; end
    Ref.Out.(G).(Name) = Out;
    clear ST Out
  end

  %plain 2-D: nph_ndst on single levels, as the 2-D S-transform route would call it
  fprintf('%s: 2-D levels\n',G);
  [~,iZ] = ismember(Levels2D,Airs.ret_z); if any(iZ == 0); error('2-D levels not on the height grid'); end
  Two = struct('Level',Levels2D(:)');
  for iL = 1:numel(iZ)
    S  = nph_ndst(Airs.Tp(:,:,iZ(iL)),1000,SpacingD3(1:2),[0.25 0.25]);
    Sn = nph_ndst(Airs.Tp(:,:,iZ(iL)),1000,SpacingD3(1:2),[0.25 0.25],'noboost');
    Two.A(:,:,iL) = single(S.A);   Two.F1(:,:,iL) = single(S.F1);  Two.F2(:,:,iL) = single(S.F2);
    Two.Phase(:,:,iL) = single(angle(S.C));
    Two.An(:,:,iL) = single(Sn.A); Two.F1n(:,:,iL) = single(Sn.F1); Two.F2n(:,:,iL) = single(Sn.F2);
    Two.Phasen(:,:,iL) = single(angle(Sn.C));
    Two.Scales{iL} = S.scales;
    clear S Sn
  end
  Two.Spacing = SpacingD3(1:2); Two.c = [0.25 0.25]; Two.NScales = 1000;
  Ref.Out.(G).TwoD = Two;
  clear Airs Two
end

%% record how this was made
[~,Host] = system('hostname');
[~,Hash] = system(['git -C "',fileparts(which('gwanalyse_airs_3d')),'" rev-parse --short HEAD']);
Ref.Meta.Created        = datestr(now,'yyyy-mm-dd HH:MM:SS');
Ref.Meta.Matlab         = version;
Ref.Meta.Machine        = strtrim(Host);
Ref.Meta.PersonalCommit = strtrim(Hash);
Ref.Meta.Granules       = Granules;
Ref.Meta.DateNum        = D;
Ref.Meta.Date           = '2007-01-01';
Ref.Meta.Options        = OptText;
Ref.Meta.Functions      = {which('gwanalyse_airs_3d'),which('nph_2dst_plus1'),which('nph_ndst'),which('prep_airs_3d')};
Ref.Meta.Note           = ['Cases: ',strjoin(Cases(:,1)','  '),'. WaveMask false in every call. P1 calls: Spacing given ', ...
                           '(= D3_default spacing). Height scaling (D3_default only) undone in A as gwanalyse does.'];

save(OutFile,'Ref','-v7');
fprintf('Wrote %s\n',OutFile);


function PS = default_spacing(Airs,ZRange)
%point spacing [XT AT Z] (km) as gwanalyse_airs_3d computes it when Spacing is not given
InZ  = Airs.ret_z >= ZRange(1) & Airs.ret_z <= ZRange(2);
Loc1 = [Airs.l1_lat(:,1),Airs.l1_lon(:,1)];
Loc2 = circshift(Loc1,1,1); Loc2(1,:) = NaN;
d = hav(Loc1,Loc2);  PS(1) = mean(d(:),'omitnan');
Loc1 = [Airs.l1_lat(1,:);Airs.l1_lon(1,:)]';
Loc2 = circshift(Loc1,1,1); Loc2(1,:) = NaN;
d = hav(Loc1,Loc2);  PS(2) = mean(d(:),'omitnan');
d = diff(Airs.ret_z(InZ)); PS(3) = mean(d(:),'omitnan');
end

function km = hav(loc1,loc2)
loc1 = deg2rad(loc1); loc2 = deg2rad(loc2);
dlat = loc2(:,1) - loc1(:,1);  dlon = loc2(:,2) - loc1(:,2);
a  = sin(dlat./2).^2 + cos(loc1(:,1)) .* cos(loc2(:,1)) .* sin(dlon./2).^2;
km = 6371 .* 2 .* atan2(sqrt(a),sqrt(1-a));
end
