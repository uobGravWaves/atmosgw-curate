%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% make MATLAB reference outputs for the model sampler
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
%Runs the group's MATLAB model sampler (Model-Sampling: CreateTracks/oif_mergedlimb.m
%makes the track, sampling_core_v3.m samples a model with it) UNCHANGED apart from
%where it reads and writes, and saves everything a port needs to be compared with it
%step by step. See README.md in this folder for what each variable holds.
%
%One run makes one file, chosen by Product:
%  'fixture'   small CI file: coarse synthetic model (global and regional cases),
%              4 profiles per instrument (HIRDLS, SABER, MLS) on 20:5:55 km
%  'synthetic' the same synthetic model family, finer grids, ~300 profiles per
%              instrument on the generator's own 5:0.5:60 km scale
%  'era5'      ERA5 through the MATLAB loader load_era5, same profile selection
%              restricted to the first hours of the day
%All use 2007-01-01 geometry.
%
%Set these variables first (the run records them, with the checkouts' commits):
%   RepoDir      = '<Model-Sampling checkout (read only)>';
%   FunctionsDir = '<MatlabFunctions folder holding Common and Personal (read only)>';
%   DataDir      = '<data root holding HIRDLS, SABER, MLS and ERA5 (read only)>';
%   WorkDir      = '<scratch folder for the copies and the sampler output>';
%   Product      = 'fixture';   % or 'synthetic' or 'era5'
%   OutFile      = '<full path>/<name>.mat';
%optional:
%   NProfiles    = [300,300,300];   % profiles per instrument (synthetic and era5)
%   run('<full path>/make_sampler_reference.m')
%It refuses to overwrite an existing OutFile, and writes only under WorkDir and OutFile.
%MATLAB needs the Mapping and Statistics toolboxes (reckon, normpdf), as the sampler does.
%
%How the pinned code is run without changing it:
% * a scratch copy of the whole Model-Sampling tree is made (without .git)
% * only these copied files differ from the checkout, and every difference is recorded
%   in Meta.Substitutions / Meta.ReplacedFiles: CreateTracks/oif_mergedlimb.m (exact-text
%   substitutions, each checked to match once) and, for the synthetic model, the loader
%   common/models/load_leverhulme_urals.m (model name 'lurals')
% * LocalDataDir is a scratch function placed first on the path; it returns a scratch
%   data root holding links to the read-only data and a real folder for the tracks
% * the core is given 'OutPath' so its result lands in WorkDir
% * the file list is compared byte for byte with the checkout (Meta.Identity)
%
%change log:
%  2026/12/02 [Claude] created
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

Needed = {'RepoDir','FunctionsDir','DataDir','WorkDir','Product','OutFile'};
for iN=1:1:numel(Needed)
  if ~exist(Needed{iN},'var'); error('Set %s before running (see header)',Needed{iN}); end
end
if exist(OutFile,'file'); error('%s already exists: delete it first if you mean to remake it',OutFile); end
if ~ismember(Product,{'fixture','synthetic','era5'}); error('Product must be fixture, synthetic or era5'); end
HereDir = fileparts(mfilename('fullpath'));  %folder holding this script and its helper functions
Day     = datenum(2007,1,1);

%% settings of each product
Cfg = struct();
switch Product
  case 'fixture'
    Cfg.Res          = 'coarse';
    Cfg.HeightScale  = '20:5:55';                     %km, replaces the generator's 5:0.5:60
    Cfg.Sel          = struct('Mode','fixture','Target',4,'TimeWindow',[]);
    Cfg.Cases        = {'global','regional'};
    Cfg.ModelName    = 'lurals';
    Cfg.CoreExtra    = {'FineGrid',[25,8,1/20]};     %coarser fine grid than the limb_regions default, to keep the file small
    Cfg.BlobProfiles = 1;
    Cfg.TieOffsets   = 0.25.*[-1.5,-0.5,0.5,1.5];     %days from the tie time: model steps
  case 'synthetic'
    Cfg.Res          = 'fine';
    Cfg.HeightScale  = '';
    Cfg.Sel          = struct('Mode','every','Target',[300,300,300],'TimeWindow',[]);
    Cfg.Cases        = {'global','regional'};
    Cfg.ModelName    = 'lurals';
    Cfg.CoreExtra    = {};
    Cfg.BlobProfiles = 2;
    Cfg.TieOffsets   = 0.25.*(-3.5:1:4.5);
  case 'era5'
    Cfg.Res          = '';
    Cfg.HeightScale  = '';
    Cfg.Sel          = struct('Mode','every','Target',[300,300,300],'TimeWindow',[Day,Day+0.25]); %00-06 UTC
    Cfg.Cases        = {'era5'};
    Cfg.ModelName    = 'era5';
    Cfg.CoreExtra    = {};
    Cfg.BlobProfiles = 1;
    Cfg.TieOffsets   = [];
end
if exist('NProfiles','var') && ~strcmp(Product,'fixture'); Cfg.Sel.Target = NProfiles; end
Synthetic = ~strcmp(Product,'era5');

%% scratch folders, copy of the sampler, data root
while numel(WorkDir) > 1 && WorkDir(end) == filesep; WorkDir = WorkDir(1:end-1); end
RunDir  = fullfile(WorkDir,['run_',Product]);
CodeDir = fullfile(RunDir,'code');         %copy of the sampler
RootDir = fullfile(RunDir,'data');         %what the scratch LocalDataDir returns
ShimDir = fullfile(RunDir,'shim');
Links   = fullfile(RootDir,{'HIRDLS','SABER','MLS','ERA5'}); %links to the read-only data
if numel(WorkDir) < 2 || ~startsWith(RunDir,[WorkDir,filesep]) || ~contains(RunDir,[filesep,'run_'])
  error('RunDir %s is not inside WorkDir %s',RunDir,WorkDir)
end
if exist(RunDir,'dir')
  %RunDir holds links to the data folders: remove each link itself (rm of a link does not
  %follow it), check that no link is left anywhere below RunDir, and only then remove the folder
  for iL=1:1:numel(Links)
    IsLink = system(['test -L "',Links{iL},'"']);   %0 if it is a link
    if IsLink == 0
      [St,Msg] = system(['rm -f "',Links{iL},'"']);
      if St ~= 0; error('Could not remove the link %s: %s',Links{iL},Msg); end
    end
  end; clear iL IsLink St Msg
  [St,Found] = system(['find "',RunDir,'" -type l']);
  if St ~= 0 || ~isempty(strtrim(Found)); error('Links remain below %s: %s',RunDir,Found); end
  rmdir(RunDir,'s');
  clear St Found
end
mkdir(CodeDir); mkdir(ShimDir); mkdir(fullfile(RootDir,'corwin','sampling_project'));

Items = dir(RepoDir);
for iI=1:1:numel(Items)
  if ismember(Items(iI).name,{'.','..','.git'}); continue; end
  copyfile(fullfile(RepoDir,Items(iI).name),fullfile(CodeDir,Items(iI).name));
end; clear Items iI

for Name={'HIRDLS','SABER','MLS','ERA5'}
  [St,Msg] = system(['ln -s "',fullfile(DataDir,Name{1}),'" "',fullfile(RootDir,Name{1}),'"']);
  if St ~= 0; error('Could not link %s: %s',Name{1},Msg); end
end; clear Name St Msg Links

fid = fopen(fullfile(ShimDir,'LocalDataDir.m'),'w');
fprintf(fid,'function D = LocalDataDir()\n%%scratch replacement: data root for the sampler reference run\nD = ''%s/'';\nend\n',RootDir);
fclose(fid); clear fid

%% path: MatlabFunctions (without .git), this folder, the copy, then the scratch LocalDataDir first
Parts = strsplit(genpath(FunctionsDir),pathsep);
Parts = Parts(~cellfun(@isempty,Parts) & ~contains(Parts,[filesep,'.git']) & ~contains(Parts,[filesep,'Tests']));
addpath(strjoin(Parts,pathsep)); clear Parts
addpath(HereDir)
addpath(genpath(CodeDir))
addpath(ShimDir)
clear functions; rehash

%% what is run, and where from
Names = {'sampling_core_v3','gaussian_blob','unified_reconstructor','instrument_settings','model_settings', ...
         'load_leverhulme_urals','load_era5','LocalDataDir','get_limbsounders','p2h','h2p','rCDF','reckon','normpdf', ...
         'sampler_synthetic_model','sampler_select_profiles'};
Which = struct('Name',Names,'First',[],'All',[]);
for iW=1:1:numel(Names)
  Which(iW).First = which(Names{iW});
  Which(iW).All   = which(Names{iW},'-all');
end; clear iW
for iW=1:1:numel(Names)
  if isempty(Which(iW).First); error('%s is not on the path',Names{iW}); end
end; clear iW Names
if ~startsWith(which('sampling_core_v3'),CodeDir) || ~startsWith(which('gaussian_blob'),CodeDir)
  error('The sampler being run is not the scratch copy')
end
if ~strcmp(which('LocalDataDir'),fullfile(ShimDir,'LocalDataDir.m')); error('LocalDataDir is not the scratch one'); end
if ~strcmp(LocalDataDir(),[RootDir,'/']); error('LocalDataDir does not return the scratch data root'); end

%% generator copy: exact-text substitutions, each must match once
GenFile = fullfile(CodeDir,'CreateTracks','oif_mergedlimb.m');
GenText = read_text(GenFile);
NL      = char(10); if contains(GenText,char([13,10])); NL = char([13,10]); end
Sub = struct('Old',{},'New',{},'Reason',{});
Sub(end+1) = struct('Old','Settings.Dates.Geolocation = datenum(2006,1,1);', ...
                    'New','Settings.Dates.Geolocation = datenum(2007,1,1);', ...
                    'Reason','geolocation date 2007-01-01 (data available)');
Sub(end+1) = struct('Old','Settings.Dates.Sampling    = datenum(2006,1,1);', ...
                    'New','Settings.Dates.Sampling    = datenum(2007,1,1);', ...
                    'Reason','sampling date 2007-01-01');
Sub(end+1) = struct('Old','Settings.Subsets = [60,30,3];', ...
                    'New','Settings.Subsets = [720,360,48];', ...
                    'Reason','one global daily track file (subset values larger than [360,180,24]); written as _r001');
if ~isempty(Cfg.HeightScale)
  Sub(end+1) = struct('Old','Settings.HeightScale = 5:0.5:60;', ...
                      'New',['Settings.HeightScale = ',Cfg.HeightScale,';'], ...
                      'Reason','coarser height scale for the small fixture');
end
Block = {'Data.ViewAngleZ = zeros(size(Data.ViewAngleH));', ...
 '', ...
 '    %[sampler reference] keep a subset of the profiles (viewing angles above were computed from the full day)', ...
 '    SamplerKeep = sampler_select_profiles(Data,getappdata(0,''SamplerSelection''),iInst);', ...
 '    SamplerN    = size(Data.Lat,1);', ...
 '    SamplerF    = fieldnames(Data);', ...
 '    for iSF=1:1:numel(SamplerF)', ...
 '      if strcmp(SamplerF{iSF},''OriginalFiles''); continue; end', ...
 '      SamplerV = Data.(SamplerF{iSF});', ...
 '      if size(SamplerV,1) == SamplerN; Data.(SamplerF{iSF}) = SamplerV(SamplerKeep,:); end', ...
 '    end', ...
 '    clear SamplerKeep SamplerN SamplerF iSF SamplerV'};
Sub(end+1) = struct('Old','Data.ViewAngleZ = zeros(size(Data.ViewAngleH));', ...
                    'New',strjoin(Block,NL), ...
                    'Reason','keep a subset of the profiles, after the line-of-sight angle is computed for the full day and before the data are stored');
clear Block
for iS=1:1:numel(Sub)
  Where = strfind(GenText,Sub(iS).Old);
  if numel(Where) ~= 1; error('Substitution %d matches %d times, not once: %s',iS,numel(Where),Sub(iS).Old); end
  GenText = [GenText(1:Where-1),Sub(iS).New,GenText(Where+numel(Sub(iS).Old):end)];
end; clear iS Where
write_text(GenFile,GenText);

%% run the generator
setappdata(0,'SamplerSelection',Cfg.Sel);
disp(['Running the track generator copy for ',Product])
tic
sampler_run_generator(GenFile);
GenSeconds = toc;
rmappdata(0,'SamplerSelection');

TrackFile = fullfile(RootDir,'corwin','sampling_project','tracks','limb_regions', ...
                     ['track_limb_regions_',num2str(Day),'_r001.mat']);
if ~exist(TrackFile,'file'); error('Generator did not write %s',TrackFile); end
Files = dir(fullfile(fileparts(TrackFile),'*.mat'));
if numel(Files) ~= 1; error('Expected one track file, found %d',numel(Files)); end
Trk = load(TrackFile);       %Track, Recon, Weight, Params, as written by the generator

ObsGrid = Trk;               %as the core prepares it
ObsGrid.Track.Prs = log10(ObsGrid.Track.Prs);
nMeas   = numel(ObsGrid.Track.Lat);
InstIdx = ObsGrid.Track.Inst;
fprintf('Track: %d measurements; profiles per instrument: ',nMeas)
for iI=1:1:numel(Trk.Track.InstNames); fprintf('%s %d  ',Trk.Track.InstNames{iI},numel(unique(Trk.Recon.x(InstIdx==iI)))); end; fprintf('\n')

%% model time steps, and the synthetic loader
%the nearest model step is chosen by min(abs(t-Time)); a measurement time exactly halfway
%between two steps ties, and min takes the first. The tie measurement is chosen here and
%the steps are placed +-0.125 d (exact in binary) from its time
Tie = struct('Index',NaN,'Time',NaN,'Steps',[]);
if ~isempty(Cfg.TieOffsets)
  Good = find(~isnan(ObsGrid.Track.Time + ObsGrid.Track.Lat + ObsGrid.Track.Lon + ObsGrid.Track.ViewAngleH ...
                   + double(ObsGrid.Weight.X)) & Trk.Track.Prs >= 0.6 & Trk.Track.Prs <= 45);
  Tie.Index = Good(round(numel(Good)/2));
  Tie.Time  = ObsGrid.Track.Time(Tie.Index);
  Tie.Steps = Tie.Time + Cfg.TieOffsets(:);
  clear Good
end
LoaderFile = fullfile(CodeDir,'common','models','load_leverhulme_urals.m');

%% the sampler's default settings, as the core's own registry sees them
Start = pwd; cd(CodeDir)       %the core's addpath(genpath('common/')) is relative: run it from the copy
[~,CoreDefaults] = sampling_core_v3(' ',' ',0,'GetSettings',true);
cd(Start); clear Start

%% sample, once per model case
Out = struct();
Out.Track  = Trk.Track;
Out.Weight = Trk.Weight;
Out.Recon  = Trk.Recon;
Out.Params = Trk.Params;
Cases   = Cfg.Cases;
CoreCalls = cell(numel(Cases),1);
Seconds   = zeros(numel(Cases),1);
Interp    = cell(numel(Cases),1);
Summary   = struct();
for iC=1:1:numel(Cases)
  Case = Cases{iC};

  if Synthetic
    LoaderText = [ ...
      'function Model = load_leverhulme_urals(DayNumber)',NL, ...
      '%synthetic model for the sampler reference (replaces the original loader in the scratch copy)',NL, ...
      'Time = [',sprintf('%.17g;',Tie.Steps),']; %model steps, datenum',NL, ...
      'Model = sampler_synthetic_model(''',Case,''',Time,''',Cfg.Res,''');',NL, ...
      'return',NL,'end',NL];
    write_text(LoaderFile,LoaderText);
    clear functions; rehash
    if ~startsWith(which('load_leverhulme_urals'),CodeDir); error('Loader is not the scratch copy'); end
  end

  OutPath = fullfile(RunDir,['sampled_',Case,'.mat']);
  CoreArgs = [{'SubSet',1,'OutPath',OutPath,'TextUpdate',false,'Clobber',true},Cfg.CoreExtra];
  CoreCalls{iC} = args_to_string(Cfg.ModelName,CoreArgs);

  Start = pwd; cd(CodeDir)       %the core's addpath(genpath('common/')) is relative
  tic
  Err = sampling_core_v3('limb_regions',Cfg.ModelName,Day,CoreArgs{:});
  Seconds(iC) = toc;
  cd(Start); clear Start
  if Err ~= 0; error('sampling_core_v3 returned error code %d for case %s',Err,Case); end

  R = load(OutPath);             %Sampled_Data, Settings, RunTime as the core saved them
  Out.(['Sampled_Data_',Case]) = R.Sampled_Data;
  Out.(['Settings_',Case])     = R.Settings;
  Out.(['RunTime_',Case])      = R.RunTime;

  %the model arrays: same registry call, same arguments, as the core makes
  Start = pwd; cd(CodeDir)
  [Model,~,~] = model_settings(Day,Cfg.ModelName,CoreDefaults,ObsGrid);
  cd(Start); clear Start
  Interp{iC}  = sampler_build_interpolants(Model,CoreDefaults.MinPrs,CoreDefaults.MaxPrs);
  Out.(['Model_',Case]) = Model;      %trimmed to the used time steps below for era5
  clear R Model
end; clear iC

%% classify every measurement, check the model arrays against the core's output
Settings1 = Out.(['Settings_',Cases{1}]);
for iC=1:1:numel(Cases)
  Case = Cases{iC};
  SD   = Out.(['Sampled_Data_',Case]);
  Set  = Out.(['Settings_',Case]);
  Mdl  = Out.(['Model_',Case]);

  %inner-core error code per measurement (copied logic: 2 NaN input, 3 above top, 4 below bottom, 0 sampled)
  Code = zeros(nMeas,1);
  Bad  = isnan(ObsGrid.Track.Lon + ObsGrid.Track.Lat + ObsGrid.Track.Prs + ObsGrid.Track.Time ...
             + ObsGrid.Track.ViewAngleH + ObsGrid.Track.ViewAngleZ);
  Code(Bad) = 2;
  Code(Code==0 & ObsGrid.Track.Prs < log10(Set.MinPrs)) = 3;
  Code(Code==0 & ObsGrid.Track.Prs > log10(Set.MaxPrs)) = 4;
  Code(Code==0 & isnan(double(ObsGrid.Weight.X) + double(ObsGrid.Weight.Y) + double(ObsGrid.Weight.Z))) = 2;

  %is the core's output in track order?
  Identity = isequaln(SD.Lat(:),single(ObsGrid.Track.Lat(:)));
  T        = SD.T(:);  TS = SD.TSimple(:);

  %centre-point check: rebuild the interpolants from the saved Model, evaluate at the centres
  [~,Step] = min(abs(ObsGrid.Track.Time - Interp{iC}.Time'),[],2);
  ChkSimple = NaN(nMeas,1,'single');
  Ran = find(Code==0);
  for iR=1:1:numel(Ran)
    k = Ran(iR);
    ChkSimple(k) = Interp{iC}.(['t',num2str(Step(k))])(single(ObsGrid.Track.Lon(k)),single(ObsGrid.Track.Lat(k)),single(ObsGrid.Track.Prs(k)));
  end; clear iR k
  SimpleDiff = double(ChkSimple) - double(TS);
  SimpleDiff(isnan(ChkSimple) & isnan(TS)) = 0;

  %ties: two nearest model steps equally close
  Dt = sort(abs(ObsGrid.Track.Time - Interp{iC}.Time'),2);
  NTies = sum(Dt(:,1) == Dt(:,2) & Code==0);

  S = struct();
  S.NMeasurements   = nMeas;
  S.NMeasPerInst    = arrayfun(@(i) sum(InstIdx==i),1:numel(Trk.Track.InstNames));
  S.NProfPerInst    = arrayfun(@(i) numel(unique(Trk.Recon.x(InstIdx==i))),1:numel(Trk.Track.InstNames));
  S.CodeNames       = {'sampled','NaN input','centre above model top','centre below model bottom'};
  S.InnerError      = Code;                           %0 sampled, 2 NaN input, 3 above top, 4 below bottom
  S.NSampled        = sum(Code==0);
  S.NNaNInput       = sum(Code==2);
  S.NAboveTop       = sum(Code==3);
  S.NBelowBottom    = sum(Code==4);
  S.NNaNOutput      = sum(isnan(T));
  S.NNaNOutputOfSampled = sum(isnan(T(Code==0)));     %blob had no valid model point (off the grid or in the NaN region)
  S.NNaNCentreOfSampled = sum(isnan(TS(Code==0)));    %centre point off the grid or in the NaN region
  S.NNaNCentreButBlobOK = sum(isnan(TS(Code==0)) & ~isnan(T(Code==0)));
  S.NNaNBlobButCentreOK = sum(~isnan(TS(Code==0)) & isnan(T(Code==0)));
  S.StepUsed        = Step;                            %index of nearest model step, whole track
  S.StepsUsedDistinct = unique(Step(Code==0))';
  S.NTies           = NTies;
  S.OutputInTrackOrder = Identity;
  S.CentreCheckMaxAbsDiff = max(abs(SimpleDiff(Code==0)));   %saved Model -> interpolant -> centre value vs core TSimple
  S.CentreCheckNExact     = sum(SimpleDiff(Code==0)==0);
  Summary.(Case) = S;
  clear SD Set Mdl Code Bad Identity T TS Step ChkSimple Ran SimpleDiff Dt NTies S
end; clear iC Case

%% blobs for about 20 measurements: the intermediate quantities, saved as the pinned code builds them
Code1 = Summary.(Cases{1}).InnerError;
Pick  = [];
for iI=1:1:numel(Trk.Track.InstNames)
  Profs = unique(Trk.Recon.x(InstIdx==iI))';
  if Cfg.BlobProfiles == 1; Sel = Profs(max(1,round(numel(Profs)/2)));
  else;                     Sel = Profs(max(1,round(numel(Profs).*[0.25,0.75])));
  end
  for iP=1:1:numel(Sel)
    Mine = find(Trk.Recon.x == Sel(iP) & Code1 == 0);        %sampled measurements of this profile
    [~,o] = sort(ObsGrid.Track.Prs(Mine),'descend');           %lowest height first
    Mine  = Mine(o);
    if isempty(Mine); continue; end
    Pick = [Pick;Mine(1);Mine(ceil(end/2));Mine(end)];        %low, middle, high
  end
end; clear iI Profs Sel iP Mine o
Pick = [Pick;find(Code1==3,1,'first');find(Code1==4,1,'first')]; %and a centre above the top, one below the bottom (if any)
Pick = unique(Pick,'stable');
Blobs = struct('TrackIndex',{});
for iB=1:1:numel(Pick)
  Blob = sampler_blob_dump(Pick(iB),ObsGrid,Settings1);
  Blob.Instrument = Trk.Track.InstNames{InstIdx(Pick(iB))};
  Blob.ProfileIndex = Trk.Recon.x(Pick(iB));
  Blob.LevelIndex   = Trk.Recon.z(Pick(iB));
  %values through each model case: interpolate the kept points exactly as the core does
  for iC=1:1:numel(Cases)
    Case = Cases{iC};
    if Blob.Built
      [~,Step] = min(abs(Blob.Sample.Time - Interp{iC}.Time));
      I = Interp{iC}.(['t',num2str(Step)]);
      FineT = I(single(Blob.Lon(:)),single(Blob.Lat(:)),single(Blob.Prs(:)));     %as the core (IncludeNaNs = true)
      W = Blob.WKept;
      Good = ~isnan(FineT) & ~isnan(W);
      TSampleChk = sum(FineT(Good).*W(Good)) ./ sum(W(Good));
      SDt = Out.(['Sampled_Data_',Case]).T(Blob.TrackIndex);
      Blob.(['Step_',Case])       = Step;
      Blob.(['FineT_',Case])      = FineT;
      Blob.(['NNaNFine_',Case])   = sum(isnan(FineT));
      Blob.(['TSampleChk_',Case]) = TSampleChk;
      Blob.(['TSampleCore_',Case])= SDt;
      Blob.(['TSampleDiff_',Case])= double(single(TSampleChk)) - double(SDt);
    end
  end
  Blobs(iB).TrackIndex = Blob.TrackIndex;
  Names = fieldnames(Blob);
  for iN=1:1:numel(Names); Blobs(iB).(Names{iN}) = Blob.(Names{iN}); end
  clear Blob Names iN
end; clear iB iC Case Step I FineT W Good TSampleChk SDt
fprintf('Blobs: %d measurements\n',numel(Blobs))

%% trim the ERA5 model arrays to the time steps used (the rest are not needed to reproduce the result)
if strcmp(Product,'era5')
  Mdl = Out.Model_era5;
  Used = Summary.era5.StepsUsedDistinct;
  Mdl.TimeFull  = Mdl.Time;
  Mdl.StepIndex = Used(:);                 %indices (1-based) into TimeFull of the steps whose T is saved
  Mdl.Time      = Mdl.Time(Used);
  Mdl.T         = Mdl.T(Used,:,:,:);
  Out.Model_era5 = Mdl;
  clear Mdl Used
end

%% variable order notes and Meta
Out.Summary = Summary;
Out.Blobs   = Blobs;

Meta = struct();
Meta.Product        = Product;
Meta.Created        = datestr(now,'yyyy-mm-dd HH:MM:SS');
Meta.Matlab         = version;
Meta.MatlabRelease  = version('-release');
Meta.Script         = 'tests/sample/matlab/make_sampler_reference.m';
Meta.Date           = 'datenum(2007,1,1)';
Meta.DayNumber      = Day;
Meta.ModelSamplingCommit = git_commit(RepoDir);
Meta.ModelSamplingStatus = git_status(RepoDir);
Meta.MatlabFunctionsCommits = struct('Folder',{},'Commit',{},'Status',{});
Items = dir(FunctionsDir);
for iI=1:1:numel(Items)
  if Items(iI).isdir && exist(fullfile(FunctionsDir,Items(iI).name,'.git'),'dir')
    d = fullfile(FunctionsDir,Items(iI).name);
    Meta.MatlabFunctionsCommits(end+1) = struct('Folder',Items(iI).name,'Commit',git_commit(d),'Status',git_status(d));
  end
end; clear Items iI d
Meta.CoreCalls      = CoreCalls;
Meta.CoreCallNote   = 'Instrument is limb_regions, model name and DayNumber as shown; each call run from the scratch copy of the sampler root';
Meta.Generator      = 'CreateTracks/oif_mergedlimb.m (scratch copy, run unchanged apart from Substitutions); instruments HIRDLS, SABER, MLS; weights 1dgauss/1dgauss_z as in the file';
Meta.GeneratorSeconds = GenSeconds;
Meta.Substitutions  = Sub;
Meta.ProfileSelection = Cfg.Sel;
Meta.Cases          = Cases;
Meta.CoreSeconds    = Seconds;
Meta.FineGrid       = Out.(['Settings_',Cases{1}]).FineGrid;
Meta.BlobScale      = Out.(['Settings_',Cases{1}]).BlobScale;
Meta.MinSignal      = Out.(['Settings_',Cases{1}]).MinSignal;
Meta.FineGridNote   = 'limb_regions default is [10,0.5,1/80] (instrument_settings.m); the fixture overrides it with the FineGrid argument';
Meta.Tie            = Tie;
Meta.TieNote        = 'Tie.Steps are the synthetic model times; the measurement Tie.Index is exactly halfway between two of them (min takes the first, earlier, step). era5: none';
Meta.Which          = Which;
Meta.ModelArrayNote = ['Model_<case> is the output of model_settings(DayNumber,ModelName,Settings,ObsGrid) from the scratch copy, i.e. the same registry call and arguments ', ...
                       'as the core makes before it takes log10 of Prs, sorts, trims and builds the interpolants. Order of Model.T: time x lon x lat x prs. Prs in hPa. ', ...
                       'Evidence that these are the arrays the core used: the loader is deterministic, and Summary.<case>.CentreCheck* compares the core''s TSimple with values from interpolants ', ...
                       'rebuilt from these saved arrays (sampler_build_interpolants.m, a copy of the core''s gridded branch); Blobs(k).TSampleDiff_<case> does the same for the blob value.'];
if strcmp(Product,'era5')
  Meta.ERA5Note = 'Profiles restricted to median times 00-06 UTC on 2007-01-01; Model_era5.T holds only the model steps the profiles use (Model_era5.StepIndex into Model_era5.TimeFull), Time, Lon, Lat, Prs are complete';
end
Meta.OutputNote     = 'Sampled_Data_<case> fields are single (Time double) as the core saves them (SaveSingles), reshaped [level x profile] in track order (Summary.<case>.OutputInTrackOrder)';
Meta.Sanitised      = false;

%% byte-identity of the copy with the checkout
Ident = struct('File',{},'Identical',{});
All = list_files(RepoDir);
for iF=1:1:numel(All)
  Ident(end+1) = struct('File',All{iF},'Identical',same_bytes(fullfile(RepoDir,All{iF}),fullfile(CodeDir,All{iF}))); %#ok<SAGROW>
end; clear iF
Meta.Identity = Ident;
Must = {'sampling_core_v3.m','common/gaussian_blob.m','common/unified_reconstructor.m','common/instrument_settings.m','common/model_settings.m'};
for iM=1:1:numel(Must)
  k = find(strcmp({Ident.File},Must{iM}));
  if numel(k) ~= 1 || ~Ident(k).Identical; error('%s is not byte-identical to the checkout',Must{iM}); end
end; clear iM k Must
Meta.ReplacedFiles = {Ident(~[Ident.Identical]).File};
Expected = {'CreateTracks/oif_mergedlimb.m'};
if Synthetic; Expected = [Expected,{'common/models/load_leverhulme_urals.m'}]; end
if ~isequal(sort(Meta.ReplacedFiles),sort(Expected)); error('Unexpected differences between copy and checkout: %s',strjoin(Meta.ReplacedFiles,', ')); end
Meta.IdentityNote = 'Every file of the checkout (except .git) was compared byte for byte with the scratch copy; ReplacedFiles are the only ones that differ';
if Synthetic; Meta.LoaderReplacement = LoaderText; end
if Synthetic; Meta.LoaderNote = 'common/models/load_leverhulme_urals.m (registered as model lurals, argument DayNumber) was replaced by this text, once per case, in the scratch copy'; end

%% save
Meta.WorkDir = WorkDir;
if strcmp(Product,'fixture')
  %the fixture is committed to a public repository: no local paths
  %the longest first: the core's personal folder name is inside the data root
  From = {fullfile(RootDir,'corwin'),RootDir,RunDir,WorkDir,DataDir,RepoDir,FunctionsDir,HereDir,matlabroot,getenv('HOME')};
  To   = {'<DataRoot>/<CoreFolder>','<DataRoot>','<RunDir>','<WorkDir>','<DataDir>','<RepoDir>','<FunctionsDir>','<TestsMatlabDir>','<MatlabRoot>','<Home>'};
  Keep = ~cellfun(@isempty,From);
  From = From(Keep); To = To(Keep);
  Meta.Sanitised = true;
  Meta.SanitisedNote = 'every string: the data root, run, work, data, repository, MatlabFunctions, tests, MATLAB and home folders replaced by <DataRoot>, <RunDir>, <WorkDir>, <DataDir>, <RepoDir>, <FunctionsDir>, <TestsMatlabDir>, <MatlabRoot>, <Home>; the core''s personal folder name by <CoreFolder>';
  Out.Meta = sampler_sanitise(Meta,From,To);
  Names = fieldnames(Out);
  for iN=1:1:numel(Names)
    if ~strcmp(Names{iN},'Meta'); Out.(Names{iN}) = sampler_sanitise(Out.(Names{iN}),From,To); end
  end; clear iN Names From To Keep
  %nothing local may be left in any string of the file: check every folder above, the core's
  %personal folder name and the user name
  Bad = {RootDir,RunDir,WorkDir,DataDir,RepoDir,FunctionsDir,HereDir,matlabroot,getenv('HOME'),getenv('USER'),'corwin'};
  Bad = Bad(~cellfun(@isempty,Bad));
  if find_text(Out,Bad)
    fprintf('NOTE: local text was left in some strings after the folder replacements; replaced by <removed>\n')
    Out = scrub(Out,Bad);
  end
  if find_text(Out,Bad); error('A local path or name is still in the fixture'); end
  clear Bad
else
  Out.Meta = Meta;
end
save(OutFile,'-struct','Out','-v7');
Info = dir(OutFile);
fprintf('Wrote %s (%.2f MB)\n',OutFile,Info(1).bytes./1e6);

%% summary to screen
for iC=1:1:numel(Cases)
  S = Summary.(Cases{iC});
  fprintf('Case %s: %d measurements, %d sampled, %d NaN input, %d above top, %d below bottom; %d NaN outputs (%d of them sampled: blob off grid/in NaN region); ', ...
          Cases{iC},S.NMeasurements,S.NSampled,S.NNaNInput,S.NAboveTop,S.NBelowBottom,S.NNaNOutput,S.NNaNOutputOfSampled)
  fprintf('centre NaN but blob ok %d, blob NaN but centre ok %d; steps used %s; ties %d; centre check max|diff| %g (%d exact of %d); %.0f s\n', ...
          S.NNaNCentreButBlobOK,S.NNaNBlobButCentreOK,mat2str(S.StepsUsedDistinct),S.NTies,S.CentreCheckMaxAbsDiff,S.CentreCheckNExact,S.NSampled,Seconds(iC))
end
for iB=1:1:numel(Blobs)
  if ~Blobs(iB).Built; continue; end
  for iC=1:1:numel(Cases)
    fprintf('Blob %d (%s, track %d, %s): size %s kept %d, NaN fine %d, TSample diff vs core %g\n',iB,Blobs(iB).Instrument,Blobs(iB).TrackIndex, ...
            Cases{iC},mat2str(Blobs(iB).FineSize),numel(Blobs(iB).Points),Blobs(iB).(['NNaNFine_',Cases{iC}]),Blobs(iB).(['TSampleDiff_',Cases{iC}]))
  end
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% local functions
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function Text = read_text(File)
%bytes as characters (no encoding conversion)
fid  = fopen(File,'r','n','ISO-8859-1');
Text = fread(fid,'*char')';
fclose(fid);
end

function write_text(File,Text)
fid = fopen(File,'w','n','ISO-8859-1');
fwrite(fid,Text,'char');
fclose(fid);
end

function Same = same_bytes(A,B)
fa = fopen(A,'r'); a = fread(fa,'*uint8'); fclose(fa);
fb = fopen(B,'r'); b = fread(fb,'*uint8'); fclose(fb);
Same = isequal(a,b);
end

function List = list_files(Root)
%all files below Root (not .git), relative paths with /
while endsWith(Root,filesep); Root = Root(1:end-1); end
Items = dir(fullfile(Root,'**','*'));
List  = {};
for iI=1:1:numel(Items)
  if Items(iI).isdir; continue; end
  Full = fullfile(Items(iI).folder,Items(iI).name);
  Rel  = Full(numel(Root)+2:end);
  if startsWith(Rel,'.git/') || strcmp(Rel,'.git'); continue; end
  List{end+1} = strrep(Rel,filesep,'/'); %#ok<AGROW>
end
end

function Found = find_text(x,Patterns)
%true if any string inside x (struct, cell, char) contains any of the patterns
Found = false;
if ischar(x)
  for iP=1:1:numel(Patterns)
    if contains(x,Patterns{iP}); Found = true; return; end
  end
elseif iscell(x)
  for iC=1:1:numel(x); if find_text(x{iC},Patterns); Found = true; return; end; end
elseif isstruct(x)
  Names = fieldnames(x);
  for iS=1:1:numel(x)
    for iN=1:1:numel(Names)
      if find_text(x(iS).(Names{iN}),Patterns); Found = true; return; end
    end
  end
end
end

function x = scrub(x,Patterns)
%replace every pattern inside the strings of x (struct, cell, char) by <removed>
if ischar(x)
  for iP=1:1:numel(Patterns); x = strrep(x,Patterns{iP},'<removed>'); end
elseif iscell(x)
  for iC=1:1:numel(x); x{iC} = scrub(x{iC},Patterns); end
elseif isstruct(x)
  Names = fieldnames(x);
  for iS=1:1:numel(x)
    for iN=1:1:numel(Names); x(iS).(Names{iN}) = scrub(x(iS).(Names{iN}),Patterns); end
  end
end
end

function c = git_commit(Dir)
[s,o] = system(['git --git-dir="',Dir,'/.git" --work-tree="',Dir,'" rev-parse --short HEAD']);
if s == 0; c = strtrim(o); else; c = 'unknown'; end
end

function c = git_status(Dir)
[s,o] = system(['git --git-dir="',Dir,'/.git" --work-tree="',Dir,'" status --short']);
if s ~= 0; c = 'unknown'; elseif isempty(strtrim(o)); c = 'clean'; else; c = strtrim(o); end
end

function Str = args_to_string(ModelName,Args)
%the core call as text, name-value arguments written out
Str = ['sampling_core_v3(''limb_regions'',''',ModelName,''',datenum(2007,1,1)'];
for iA=1:2:numel(Args)
  V = Args{iA+1};
  if ischar(V);     VS = ['''',V,'''',''];
  elseif islogical(V); if V; VS = 'true'; else; VS = 'false'; end
  else;             VS = mat2str(V,17);
  end
  Str = [Str,',''',Args{iA},''',',VS]; %#ok<AGROW>
end
Str = [Str,')'];
end
