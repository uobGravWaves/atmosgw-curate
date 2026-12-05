%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% make the MATLAB arithmetic fixture
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
%Records what MATLAB itself does in the small pieces of arithmetic the model sampler
%relies on, with the numerical class of every result, so that the Python port can be
%made to agree with it and tested against it (tests/sample/test_matlab_arithmetic.py):
%  Colon     the colon operator a:d:b in double and single, near-integer counts, and the
%            blob-style -3*s:step:3*s
%  Mixed     single and double operands in + - * / (arrays, scalars, element by element),
%            the generator's single(ones)*W/2.355 and the blob's height edges
%  Compare   a single compared with a double near ties
%  Pow       10.^x and log10(x) for single and double
%  Normpdf   normpdf for the class combinations of the sampler, and sigma <= 0
%  Sums      sum and cumsum of single vectors, sum(a.*b)./sum(b), x./sum(x,'omitnan')
%  Thin      the ranked cut: sort, cumsum, find, for single weights
%  Sort      sort(abs(w),'descend') with ties, NaNs and zeros
%  Geo       reckon, distdim, wrapTo180, atan2d, sind, cosd, quadadd, the rotation R*A,
%            and the sampler's chain from X and Y to latitude and longitude
%  Round     round(x*10000)/10000 and the model-limit expression
%  Atmos     p2h and h2p for single and double
%  Blob      gaussian_blob for single, double and mixed-class inputs
%
%Set these variables first:
%   RepoDir      = '<Model-Sampling checkout (read only)>';
%   FunctionsDir = '<MatlabFunctions folder holding Common and Personal (read only)>';
%   OutFile      = '<full path>/matlab_arithmetic_fixture.mat';
%   run('<full path>/make_arithmetic_fixture.m')
%It refuses to overwrite an existing OutFile and writes nothing else. MATLAB needs the
%Mapping and Statistics toolboxes (reckon, wrapTo180, distdim, normpdf). The file holds
%no paths: every string that could is checked (see the end of the script).
%
%change log:
%  2026/12/02 [Claude] created
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

maxNumCompThreads(2);
Needed = {'RepoDir','FunctionsDir','OutFile'};
for iN=1:1:numel(Needed)
  if ~exist(Needed{iN},'var'); error('Set %s before running (see header)',Needed{iN}); end
end
if exist(OutFile,'file'); error('%s already exists: delete it first if you mean to remake it',OutFile); end

%% path: MatlabFunctions (without .git), then the sampler's common folder
Parts = strsplit(genpath(FunctionsDir),pathsep);
Parts = Parts(~cellfun(@isempty,Parts) & ~contains(Parts,[filesep,'.git']) & ~contains(Parts,[filesep,'Tests']));
addpath(strjoin(Parts,pathsep)); clear Parts
addpath(fullfile(RepoDir,'common'))
rehash

%% run every section; a failure is recorded and does not stop the others
rng(20261202,'twister');
Names    = {'Colon','Mixed','Compare','Pow','Normpdf','Sums','Thin','Sort','Geo','Round','Atmos','Blob'};
Sections = {@section_colon,@section_mixed,@section_compare,@section_pow,@section_normpdf, ...
            @section_sums,@section_thin,@section_sort,@section_geo,@section_round, ...
            @section_atmos,@section_blob};
Out = struct();
for iS=1:1:numel(Names)
  try
    Out.(Names{iS}) = Sections{iS}();
    fprintf('Section %s done\n',Names{iS})
  catch ME
    Out.(Names{iS}) = struct('Error',ME.message);
    fprintf('Section %s FAILED: %s\n',Names{iS},ME.message)
  end
end; clear iS ME

%% meta, with the paths removed
Meta = struct();
Meta.Product       = 'arithmetic fixture';
Meta.Script        = 'tests/sample/matlab/make_arithmetic_fixture.m';
Meta.Created       = datestr(now,'yyyy-mm-dd HH:MM:SS');
Meta.Matlab        = version;
Meta.MatlabRelease = version('-release');
Meta.Arch          = computer('arch');
Meta.Threads       = maxNumCompThreads;
Meta.Seed          = 20261202;
Meta.ModelSamplingCommit = git_commit(RepoDir);
Meta.MatlabFunctionsCommits = struct('Folder',{},'Commit',{},'Status',{});
Items = dir(FunctionsDir);
for iI=1:1:numel(Items)
  if Items(iI).isdir && exist(fullfile(FunctionsDir,Items(iI).name,'.git'),'dir')
    d = fullfile(FunctionsDir,Items(iI).name);
    Meta.MatlabFunctionsCommits(end+1) = struct('Folder',Items(iI).name,'Commit',git_commit(d),'Status',git_status(d));
  end
end; clear Items iI d
Used  = {'normpdf','reckon','distdim','wrapTo180','atan2d','sind','cosd','quadadd','p2h','h2p','gaussian_blob'};
Which = struct('Name',Used,'All',[]);
Strip = {matlabroot,FunctionsDir,RepoDir};
Label = {'<MatlabRoot>','<FunctionsDir>','<RepoDir>'};
for iW=1:1:numel(Used)
  Where = which(Used{iW},'-all');
  for iP=1:1:numel(Where)
    for iF=1:1:numel(Strip); Where{iP} = strrep(Where{iP},Strip{iF},Label{iF}); end
  end
  Which(iW).All = Where;
end; clear iW iP iF Where
Meta.Which = Which;
Meta.Note  = ['Every table holds MATLAB inputs and outputs with their classes (single arrays are saved as single). ', ...
              'Probe columns of the colon tables: first, second, middle (floor(n/2)+1) and last element.'];
Out.Meta = Meta;

%% no local path or name may be in the file
Bad = {matlabroot,RepoDir,FunctionsDir,fileparts(OutFile),getenv('HOME'),getenv('USER')};
Bad = Bad(~cellfun(@isempty,Bad));
Out = scrub(Out,Bad);   %error messages could hold a path
if find_text(Out,Bad); error('A local path or user name is still in the fixture'); end

%% save
Info = whos('Out');
fprintf('Uncompressed size of the variables: %.0f kB\n',Info.bytes./1e3)
save(OutFile,'-struct','Out','-v7');
Info = dir(OutFile);
fprintf('Wrote %s (%.0f kB)\n',OutFile,Info(1).bytes./1e3);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% local functions
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function S = section_colon()
%near-integer counts in three class combinations, and the blob-style colon
S = struct();
Steps  = [0.1,0.3,0.7,1/3,0.05,10];
Counts = [1,2,3,6,10,11,21,40,100];
Starts = [0,-1.5,0.3,17.2,-191.08];
Nudges = [-4,-2,-1,0,1,2,4];         %units of eps(b)
Modes  = {'DD','SS','SD'};           %class of the end points and of the step
for iM=1:1:numel(Modes)
  switch Modes{iM}
    case 'DD'; ClsE = 'double'; ClsS = 'double';
    case 'SS'; ClsE = 'single'; ClsS = 'single';
    case 'SD'; ClsE = 'single'; ClsS = 'double';
  end
  A = zeros(0,1,ClsE); D = zeros(0,1,ClsS); B = zeros(0,1,ClsE);
  for iS=1:1:numel(Steps)
    for iC=1:1:numel(Counts)
      a  = cast(Starts(mod(iS+iC,numel(Starts))+1),ClsE);
      d  = cast(Steps(iS),ClsS);
      b0 = cast(double(a)+Counts(iC).*double(d),ClsE);
      for iN=1:1:numel(Nudges)
        A(end+1,1) = a;
        D(end+1,1) = d;
        B(end+1,1) = b0 + cast(Nudges(iN),ClsE).*eps(b0);
      end
    end
  end
  S.(['Near',Modes{iM}]) = colon_table(A,D,B);
end

%the blob's own expression, -BlobScale*s : step : BlobScale*s, for double and single s
Fwhm   = [1,1.5,2,3.5,4,6,7,12,25,58,80,150,250,330,500]';
BSteps = [10,2,0.5,25,8];
Bs     = 3;
for iM=1:1:2
  if iM == 1; s = Fwhm./2.355; Tag = 'BlobD';
  else;       s = single(ones(size(Fwhm))).*Fwhm./2.355; Tag = 'BlobS';
  end
  Sv = zeros(0,1,class(s)); St = zeros(0,1); A = Sv; B = Sv;
  for iF=1:1:numel(s)
    for iS=1:1:numel(BSteps)
      Sv(end+1,1) = s(iF);
      St(end+1,1) = BSteps(iS);
      A(end+1,1)  = -Bs*s(iF);
      B(end+1,1)  = Bs*s(iF);
    end
  end
  T = colon_table(A,St,B);
  T.S = Sv;
  S.(Tag) = T;
end
end

function T = colon_table(A,D,B)
%the colon for every row; probes and full vectors of a few rows
n   = numel(A);
Cls = class(A(1):D(1):B(1));
T.A = A; T.D = D; T.B = B;
T.N = zeros(n,1);
T.Probe = zeros(n,4,Cls);
T.Class = Cls;
Keep = zeros(0,1); Offs = zeros(0,1); Full = zeros(0,1,Cls);
for iT=1:1:n
  V = A(iT):D(iT):B(iT);
  if ~strcmp(class(V),Cls); error('the colon class changes within a table'); end
  m = numel(V);
  T.N(iT) = m;
  if m > 0; T.Probe(iT,:) = V([1,min(2,m),floor(m/2)+1,m]);
  else;     T.Probe(iT,:) = NaN;
  end
  if m > 0 && m <= 40 && mod(iT,15) == 0
    Keep(end+1,1) = iT;
    Offs(end+1,1) = numel(Full);
    Full = [Full;V(:)];
  end
end
T.FullIndex  = Keep;
T.FullOffset = Offs;
T.Full       = Full;
end

function M = section_mixed()
%single with double in the four operations, as arrays, scalars and element by element
M = struct();
Ops = {'add','sub','mul','div'};
Fun = {@plus,@minus,@times,@rdivide};
X  = single(10.^(4.*rand(50,1)-1.5));
Ys = [0.97,2.355,165,1/3,3,10000,1e-4,0.5,7.77];
Xe = single(10.^(4.*rand(120,1)-1.5));
Ye = 10.^(4.*rand(120,1)-1.5);
XS = single([165,12.5,0.1,70.06369781,300,1.1,2.355,819.5]);
M.X = X; M.Ys = Ys; M.Xe = Xe; M.Ye = Ye; M.XS = XS;
M.Classes = struct();
for iO=1:1:numel(Ops)
  F = Fun{iO};
  AS = zeros(numel(X),numel(Ys),'single'); SA = AS;
  for iY=1:1:numel(Ys)
    AS(:,iY) = F(X,Ys(iY));
    SA(:,iY) = F(Ys(iY),X);
  end
  M.(['AS_',Ops{iO}]) = AS;     %array single, scalar double
  M.(['SA_',Ops{iO}]) = SA;     %scalar double, array single
  M.(['EE_sd_',Ops{iO}]) = F(Xe,Ye);
  M.(['EE_ds_',Ops{iO}]) = F(Ye,Xe);
  SS = zeros(numel(XS),numel(Ys),'single'); SD = SS;
  for iX=1:1:numel(XS)
    for iY=1:1:numel(Ys)
      SS(iX,iY) = F(XS(iX),Ys(iY));
      SD(iX,iY) = F(Ys(iY),XS(iX));
    end
  end
  M.(['SS_sd_',Ops{iO}]) = SS;  %scalar single, scalar double
  M.(['SS_ds_',Ops{iO}]) = SD;  %scalar double, scalar single
  M.Classes.(Ops{iO}) = {class(F(X,Ys(1))),class(F(Ys(1),X)),class(F(Xe,Ye)),class(F(XS(1),Ys(1)))};
end

%the generator's weights: single(ones(size(Lat))).*FWHM/2.355, as array and as scalars
Fw = [1.5;2;3.5;4;12;25;58;80;145;165;250;330];
M.GenFwhm = Fw;
M.Gen     = single(ones(size(Fw))).*Fw./2.355;
M.GenLoop = zeros(size(Fw),'single');
for iF=1:1:numel(Fw); M.GenLoop(iF) = single(ones(1)).*Fw(iF)./2.355; end
M.DivSingle = single(Fw)./2.355;
M.DivSingleLoop = zeros(size(Fw),'single');
for iF=1:1:numel(Fw); M.DivSingleLoop(iF) = single(Fw(iF))./2.355; end

%the blob's vertical edges, (BlobScale*[-1,1].*WeightZ)+z
Wz = single(ones(12,1)).*[0.5;1;1.5;2;3;4;5;6.2;8;10;12;15]./2.355;
Z0 = [12.3;20;25.5;30.1;33.3;40;45.45;50.5;55;60.2;65;70.7];
M.EdgeWz = Wz; M.EdgeZ0 = Z0;
M.Edges  = zeros(numel(Wz),2,'single');
for iE=1:1:numel(Wz); M.Edges(iE,:) = (3*[-1,1].*Wz(iE))+Z0(iE); end
M.EdgesClass = class((3*[-1,1].*Wz(1))+Z0(1));
end

function C = section_compare()
%single against double near ties, as arrays and as scalars
C = struct();
Ops = {'lt','le','gt','ge','eq','ne'};
Fun = {@lt,@le,@gt,@ge,@eq,@ne};
X  = single(10.^(4.*rand(80,1)-2));
Xd = double(X);
E  = double(eps(X));
Y  = [Xd, Xd+E./4, Xd-E./4, Xd+E./2, Xd-E./8, 10.^(4.*rand(80,1)-2)];
C.X = X; C.Y = Y;
for iO=1:1:numel(Ops)
  F = Fun{iO};
  C.(['XY_',Ops{iO}]) = uint8(F(X,Y));
  C.(['YX_',Ops{iO}]) = uint8(F(Y,X));
  R = zeros(20,size(Y,2),'uint8'); Q = R;
  for iX=1:1:20
    for iY=1:1:size(Y,2)
      R(iX,iY) = F(X(iX),Y(iX,iY));
      Q(iX,iY) = F(Y(iX,iY),X(iX));
    end
  end
  C.(['SC_xy_',Ops{iO}]) = R;
  C.(['SC_yx_',Ops{iO}]) = Q;
end
end

function P = section_pow()
%10.^x and log10 for single and double
P = struct();
Xp = [single([-3;-2;-1;0;1;2;3;0.5;-0.5]);single(6.*rand(191,1)-3)];
P.Xs = Xp;
P.PowS = 10.^Xp;
P.PowDofS = 10.^double(Xp);
Xd = [-3;-2;-1;0;1;2;3;0.5;-0.5;6.*rand(191,1)-3];
P.Xd = Xd;
P.PowD = 10.^Xd;
Lx = [single(10.^(-4:4)'); single(10.^(8.*rand(191,1)-4))];
P.Ls = Lx;
P.LogS = log10(Lx);
P.LogDofS = log10(double(Lx));
Ld = [10.^(-4:4)'; 10.^(8.*rand(191,1)-4)];
P.Ld = Ld;
P.LogD = log10(Ld);
end

function N = section_normpdf()
%normpdf for the class combinations of the sampler
N = struct();
SigD = [0.7,3.2,8.5,29.7,70.063694,150.5,0,-1,NaN];
SigS = single(SigD);
Xd = (-200:7.3:200)';
Xs = single(Xd);
Xh = (30:1.1:80)';
Mu = 55.37;
N.SigD = SigD; N.SigS = SigS; N.Xd = Xd; N.Xs = Xs; N.Xh = Xh; N.Mu = Mu;
N.SDS = zeros(numel(Xs),numel(SigS),'single');  %x single, mu 0 double, sigma single
N.DDS = zeros(numel(Xh),numel(SigS),'single');  %x, mu double, sigma single (heights)
N.SSS = zeros(numel(Xs),numel(SigS),'single');  %all single
N.DDD = zeros(numel(Xd),numel(SigD));           %all double
for iS=1:1:numel(SigD)
  N.SDS(:,iS) = normpdf(Xs,0,SigS(iS));
  N.DDS(:,iS) = normpdf(Xh,Mu,SigS(iS));
  N.SSS(:,iS) = normpdf(Xs,single(0),SigS(iS));
  N.DDD(:,iS) = normpdf(Xd,0,SigD(iS));
end
N.Classes = {class(normpdf(Xs,0,SigS(1))),class(normpdf(Xh,Mu,SigS(1))), ...
             class(normpdf(Xs,single(0),SigS(1))),class(normpdf(Xd,0,SigD(1)))};
end

function S = section_sums()
%sum and cumsum of single vectors, and the sampler's combinations of them
S = struct();
V = single(rand(2048,1).*exp(3.*randn(2048,1)));
Counts = [3,4,5,7,8,9,15,16,17,31,32,33,63,64,65,100,127,128,129,255,256,257,500,1000,1023,1024,1025,2048];
S.V = V;
S.Counts = Counts;
S.SumPrefix = zeros(size(Counts),'single');
for iC=1:1:numel(Counts); S.SumPrefix(iC) = sum(V(1:Counts(iC))); end
S.CumV = cumsum(V);

Ca = single(230+20.*randn(1000,1));
Cb = single(rand(1000,1).*exp(2.*randn(1000,1)));
Cb = Cb./sum(Cb);
CaN = Ca;
CaN(round(linspace(7,993,40))) = NaN;
S.Ca = Ca; S.Cb = Cb; S.CaN = CaN;
S.CombCounts = [50,500,1000];
for iC=1:1:numel(S.CombCounts)
  n = S.CombCounts(iC);
  S.SumAB(iC)  = sum(Ca(1:n).*Cb(1:n));
  S.SumB(iC)   = sum(Cb(1:n));
  S.Ratio(iC)  = sum(Ca(1:n).*Cb(1:n))./sum(Cb(1:n));
  Good = ~isnan(CaN(1:n)) & ~isnan(Cb(1:n));
  T = CaN(1:n); W = Cb(1:n);
  S.SumBGood(iC)     = sum(W(Good));
  S.RatioMasked(iC)  = sum(T(Good).*W(Good))./sum(W(Good));
end
S.NormIn  = V(1:800);
S.NormSum = sum(S.NormIn(:),'omitnan');
S.NormOut = S.NormIn./sum(S.NormIn(:),'omitnan');
end

function T = section_thin()
%the ranked cut of sampling_core_v3.m for single weights
Defs = [40,10,2,24,8,2; 30,6,3,15,5,2.5; 60,20,1.5,40,12,1.5];  %sigma x,y,z; step x,y,z
T = struct('W',{},'Cum',{},'Widx',{},'Cidx',{},'MinSignal',{},'CidxAt',{},'Sigma',{},'Step',{});
for iD=1:1:size(Defs,1)
  Sg = single(Defs(iD,1:3));
  St = Defs(iD,4:6);
  Gx = -3*Sg(1):St(1):3*Sg(1);
  Gy = -3*Sg(2):St(2):3*Sg(2);
  Gz = -3*Sg(3):St(3):3*Sg(3);
  [Wx,Wy,Wz] = ndgrid(normpdf(Gx,0,Sg(1)),normpdf(Gy,0,Sg(2)),normpdf(Gz,0,Sg(3)));
  W = Wx.*Wy.*Wz;
  [WSort,Widx] = sort(abs(W(:)),'descend');
  WSort = cumsum(abs(WSort));
  Cidx  = find(WSort >= max(WSort).*0.97,1,'first');
  Ks = [round(0.2*numel(W)),round(0.4*numel(W)),round(0.6*numel(W))];
  MS = zeros(0,1);
  for iK=1:1:numel(Ks)
    Base = double(WSort(Ks(iK)))./double(max(WSort));
    MS = [MS;Base;Base.*(1-2^-52);Base.*(1+2^-52)]; %#ok<AGROW>
  end
  CidxAt = zeros(size(MS));
  for iK=1:1:numel(MS)
    CidxAt(iK) = find(WSort >= max(WSort).*MS(iK),1,'first');
  end
  T(iD).W = W(:);
  T(iD).Cum = WSort;
  T(iD).Widx = uint16(Widx);
  T(iD).Cidx = Cidx;
  T(iD).MinSignal = MS;
  T(iD).CidxAt = CidxAt;
  T(iD).Sigma = Sg;
  T(iD).Step = St;
end
end

function S = section_sort()
%sort(abs(w),'descend') with ties, NaNs and zeros
S = struct();
Base = [0.5,0.5,NaN,0.25,0,-0,0.25,NaN,1,1,-1,0.5,0.125,-0.125,NaN,0.25,2,-2,0.5,1];
Pool = [0.5,0.25,0.125,1,-1,NaN,0,-0.25,3];
V = [Base,Pool(randi(numel(Pool),1,180))]';
S.V = V;
[~,I] = sort(abs(V),'descend');
S.IDouble = uint16(I);
Vs = single(V);
[~,I] = sort(abs(Vs),'descend');
S.ISingle = uint16(I);
%values that are close but not equal in single
U = single(1)+single(eps('single')).*[0,1,0,2,1,0,3,2,1,0]';
S.U = [U;NaN;U];
[~,I] = sort(abs(S.U),'descend');
S.IU = uint16(I);
end

function G = section_geo()
%reckon, distdim, wrapTo180, atan2d, sind, cosd, quadadd, the rotation, and the sampler's chain
G = struct();

%% reckon on arrays of points
Lat0 = zeros(0,1); Lon0 = zeros(0,1); Arc = zeros(0,1); Az = zeros(0,1);
for Lat=[89.9,89.9999,-89.99,90,-90]
  for A=[0,0.1,0.6]
    for B=[-180,-90,0,45,180]
      Lat0(end+1,1) = Lat; Lon0(end+1,1) = 33.3; Arc(end+1,1) = A; Az(end+1,1) = B; %#ok<AGROW>
    end
  end
end
for Lon=[179.9,-179.9,180,-180]
  for B=[90,-90,135]
    for A=[0,0.05,0.5]
      for Lat=[0,55]
        Lat0(end+1,1) = Lat; Lon0(end+1,1) = Lon; Arc(end+1,1) = A; Az(end+1,1) = B; %#ok<AGROW>
      end
    end
  end
end
Lat0 = [Lat0;170.*rand(40,1)-85;30.*ones(10,1)];
Lon0 = [Lon0;360.*rand(40,1)-180;20.*ones(10,1)];
Arc  = [Arc;2.*rand(40,1);0;0;0;0;0;20;90;179;180;45];
Az   = [Az;360.*rand(40,1)-180;0;90;-90;180;-180;10;20;30;40;50];
G.Lat0 = Lat0; G.Lon0 = Lon0; G.Arc = Arc; G.Az = Az;
Cls = {'Double','Single'};
for iC=1:1:2
  Cast = str2func(lower(Cls{iC}));
  R = struct('Lat',[],'Lon',[],'ImagLat',[],'Error','');
  try
    [La,Lo] = reckon(Cast(Lat0),Cast(Lon0),Cast(Arc),Cast(Az));
    R.Lat = real(La); R.Lon = real(Lo); R.ImagLat = imag(La);
    R.ImagLon = imag(Lo); R.ClassLat = class(La); R.ClassLon = class(Lo);
  catch ME
    R.Error = ME.message;
  end
  G.(['Reckon',Cls{iC}]) = R;
end

%% the sampler's chain from X and Y to latitude and longitude, as the sampler writes it
[Xg,Yg] = ndgrid(-200:50:200,-30:15:30);
Starts = [45.3,10.2;-60.7,-170.5;88.7,20.0;10.0,179.8];
Angles = [30,-120,215,90];
Modes  = {'DD','SS','DS'};   %class of (lat, lon, angle), class of X and Y
G.Xg = Xg(:); G.Yg = Yg(:); G.Starts = Starts; G.Angles = Angles;
for iM=1:1:numel(Modes)
  switch Modes{iM}
    case 'DD'; PosCls = 'double'; XyCls = 'double';
    case 'SS'; PosCls = 'single'; XyCls = 'single';
    case 'DS'; PosCls = 'double'; XyCls = 'single';
  end
  Chain = struct('X',{},'Y',{},'Distance',{},'Direction',{},'Lat',{},'Lon',{},'ImagLat',{},'Error',{});
  for iP=1:1:size(Starts,1)
    X = cast(Xg(:),XyCls); Y = cast(Yg(:),XyCls);
    Lat = cast(Starts(iP,1),PosCls); Lon = cast(Starts(iP,2),PosCls);
    Ang = cast(Angles(iP),XyCls);
    A = [X,Y]';
    Rm = [cosd(90-Ang), -sind(90-Ang); sind(90-Ang), cosd(90-Ang)];
    Bm = Rm*A;
    X = Bm(1,:)'; Y = Bm(2,:)';
    Chain(iP).X = X; Chain(iP).Y = Y; Chain(iP).Error = '';
    try
      Distance  = distdim(quadadd(X,Y),'km','deg');
      Direction = atan2d(Y,X);
      Direction = wrapTo180(-Direction + 90);
      [La,Lo] = reckon(Lat,Lon,Distance,Direction);
      Chain(iP).Distance = Distance; Chain(iP).Direction = Direction;
      Chain(iP).Lat = real(La); Chain(iP).Lon = Lo; Chain(iP).ImagLat = imag(La);
    catch ME
      Chain(iP).Error = ME.message;
    end
  end
  G.(['Chain',Modes{iM}]) = Chain;
end

%% distdim, wrapTo180, atan2d, sind, cosd, quadadd
Dx = [0;1e-3;0.5;10;111.19;500;6371;20015;1e5;10.^(4.*rand(100,1)-2)];
Wa = [-1080;-720;-540;-360;-190;-181;-180.0001;-180;-179.99;-90;-0.5;0;0.5;90;179.99;180;180.0001; ...
      181;270;360;540;720;1080;1e4;-1e4;NaN;6000.*rand(60,1)-3000];
Yy = [0,1,-1,5.5,-5.5,1e-3,-0];
[Ay,Ax] = ndgrid(Yy,Yy);
Ay = [Ay(:);10.*randn(50,1)]; Ax = [Ax(:);10.*randn(50,1)];
Tg = [(-720:15:720)';1e5;180.0001;89.9999;0.1;30;45;60;400.*rand(60,1)-200];
Qx = [0;3;0;10.^(4.*rand(97,1)-2)]; Qy = [0;0;4;10.^(4.*rand(97,1)-2)];
for iC=1:1:2
  Cast = str2func(lower(Cls{iC}));
  T = Cls{iC};
  G.(['Dist',T]) = struct('X',Cast(Dx),'Y',distdim(Cast(Dx),'km','deg'));
  G.(['Wrap',T]) = struct('X',Cast(Wa),'Y',wrapTo180(Cast(Wa)));
  G.(['Atan2d',T]) = struct('Y',Cast(Ay),'X',Cast(Ax),'Out',atan2d(Cast(Ay),Cast(Ax)));
  G.(['Sind',T]) = struct('X',Cast(Tg),'Y',sind(Cast(Tg)));
  G.(['Cosd',T]) = struct('X',Cast(Tg),'Y',cosd(Cast(Tg)));
  G.(['Quad',T]) = struct('X',Cast(Qx),'Y',Cast(Qy),'Out',quadadd(Cast(Qx),Cast(Qy)));
end
G.QuadMixed = struct('X',single(Qx),'Y',Qy,'Out',quadadd(single(Qx),Qy));

%% the rotation R*A for single and double
Ah = [-170,-90,-30,0,20,45,90,135,180,200,300,359.5];
Xr = (-300:25:300)'; Yr = (60.*sin(Xr./70));
for iC=1:1:2
  Cast = str2func(lower(Cls{iC}));
  A = [Cast(Xr),Cast(Yr)]';
  Bm = zeros(2,numel(Xr),numel(Ah),class(A));
  for iA=1:1:numel(Ah)
    Ang = Cast(Ah(iA));
    Rm = [cosd(90-Ang), -sind(90-Ang); sind(90-Ang), cosd(90-Ang)];
    Bm(:,:,iA) = Rm*A;
  end
  G.(['Rot',Cls{iC}]) = struct('Angle',Cast(Ah),'X',Cast(Xr),'Y',Cast(Yr),'B',Bm);
end
end

function R = section_round()
%round(x*10000)/10000, and the model-limit expression
R = struct();
Xd = [838.87732;1013.25;0.0012345;838.8;1100;1;0.5;50;8388.6075;0.1;10.^(7.*rand(190,1)-4)];
Xs = single(Xd);
R.Xd = Xd; R.Xs = Xs;
R.OutD = round(Xd.*10000)./10000;
R.OutS = round(Xs.*10000)./10000;
Lp = log10(single(10.^(7.*rand(150,1)-4)));
R.Lp = Lp;
R.Limit = round(10.^Lp.*10000)./10000;
R.LimitLoop = zeros(40,1,'single');
for iL=1:1:40; R.LimitLoop(iL) = round(10.^Lp(iL).*10000)./10000; end
end

function A = section_atmos()
%p2h and h2p for single and double
A = struct();
Pd = 10.^(7.*rand(150,1)-4);
Ps = single(Pd);
A.Pd = Pd; A.Ps = Ps;
A.ZofPd = p2h(Pd);
A.ZofPs = p2h(Ps);
Zd = 150.*rand(100,1)-5;
Zs = single(Zd);
A.Zd = Zd; A.Zs = Zs;
A.PofZd = h2p(Zd);
A.PofZs = h2p(Zs);
Lp = log10(single(10.^(7.*rand(100,1)-4)));
A.Lp = Lp;
A.ZofLp = p2h(10.^Lp);
A.LogPofZs = log10(h2p(Zs));
end

function B = section_blob()
%gaussian_blob for single, double and mixed-class inputs
Settings = struct('BlobScale',3,'FineGrid',[80,30,0.2]);
Fwhm = [250,40,2.2; 150,25,4.5; 400,60,8];
Pres = [2,0.5,0.05];
Modes = {'single','double','mixed'};   %mixed: single weights, double pressure
B = struct('Mode',{},'Case',{},'WeightX',{},'WeightY',{},'WeightZ',{},'Prs',{},'FineX',{}, ...
           'FineY',{},'FinePrs',{},'W',{},'Classes',{},'Error',{});
for iM=1:1:numel(Modes)
  for iC=1:1:size(Fwhm,1)
    if strcmp(Modes{iM},'double'); Wt = Fwhm(iC,:)./2.355;
    else;                          Wt = single(ones(1,3)).*Fwhm(iC,:)./2.355;
    end
    if strcmp(Modes{iM},'single'); Prs = single(log10(Pres(iC)));
    else;                          Prs = log10(Pres(iC));
    end
    Sample = struct('WeightX',Wt(1),'WeightY',Wt(2),'WeightZ',Wt(3),'Prs',Prs);
    iB = numel(B)+1;
    B(iB).Mode = Modes{iM}; B(iB).Case = iC; B(iB).Error = '';
    B(iB).WeightX = Sample.WeightX; B(iB).WeightY = Sample.WeightY;
    B(iB).WeightZ = Sample.WeightZ; B(iB).Prs = Sample.Prs;
    try
      [Fine,W] = gaussian_blob(Sample,[],Settings);
      B(iB).FineX = Fine.X(:,1,1);
      B(iB).FineY = squeeze(Fine.Y(1,:,1))';
      B(iB).FinePrs = squeeze(Fine.Prs(1,1,:));
      B(iB).W = W;
      B(iB).Classes = {class(Fine.X),class(Fine.Y),class(Fine.Prs),class(W)};
    catch ME
      B(iB).Error = ME.message;
    end
  end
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
if s ~= 0; c = 'unknown'; elseif isempty(strtrim(o)); c = 'clean'; else; c = sprintf('%d changed files',numel(strfind(o,newline))); end
end
