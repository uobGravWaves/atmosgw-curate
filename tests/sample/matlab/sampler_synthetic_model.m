function Model = sampler_synthetic_model(Case,Time,Resolution)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%synthetic model fields for the sampler reference (make_sampler_reference.m)
%
%Case:       'global'   global grid, longitude starts away from -180, axes ascending
%            'regional' regional grid, latitude and pressure DESCENDING, outer two
%                       grid cells set to NaN (a NaN border), so that off-grid and
%                       NaN behaviour are both exercised
%            'box'      return the [LonMin,LonMax,LatMin,LatMax] of the regional grid
%Time:       datenum of each model step, column
%Resolution: 'coarse' (small fixture) or 'fine'
%
%Returns the struct the sampler's model loaders return: Lon, Lat, Prs (hPa),
%Time (datenum), T [time x lon x lat x prs] (double), Error = 0. The field is
%a smooth background plus three waves with different orientations in lon, lat
%and log10(p), with phases that move with time, so that a mirrored rotation, a
%transposed axis, a wrong axis order or the wrong time step all change the answer.
%
%change log:
%  2026/12/02 [Claude] created
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

if strcmp(Case,'box'); Model = [-40,40,30,70]; return; end

%axes
switch Case
  case 'global'
    if strcmp(Resolution,'coarse'); Lon = (-175:10:175)';   Lat = (-90:10:90)'; nPrs = 10;
    else;                           Lon = (-177.5:2.5:180)'; Lat = (-90:2.5:90)'; nPrs = 40;
    end
    Prs = logspace(log10(0.5),log10(50),nPrs)';             %ascending
  case 'regional'
    Lon = (-40:2.5:40)'; Lat = (70:-2.5:30)';               %latitude descending
    if strcmp(Resolution,'coarse'); nPrs = 10; else; nPrs = 40; end
    Prs = flip(logspace(log10(0.5),log10(50),nPrs)');       %descending
  otherwise
    error('Unknown case %s',Case)
end

%field, built as [time x lon x lat x prs]
Time = Time(:);
[tt,xx,yy,zz] = ndgrid(Time-Time(1),Lon,Lat,log10(Prs));
Phase = @(a,b,c,d,e) 2.*pi.*(a.*xx + b.*yy)./360 + 2.*pi.*(c.*zz) + 2.*pi.*d.*tt + e;

Bg = 215 + 20.*zz - 25.*sind(yy).^2 + 4.*cosd(yy).*sind(xx);
W1 = 5.*cos(Phase( 3, 2,1./0.6, -1.0,0.0));
W2 = 4.*sin(Phase( 5,-3,-1./0.9, 1.4,0.5));
W3 = 3.*cos(Phase(-2, 7,1./0.45, 0.6,1.0)).*exp(-((yy-45)./30).^2);
T  = Bg + W1 + W2 + W3;

%NaN border on the regional grid
if strcmp(Case,'regional')
  T(:,[1,2,end-1,end],:,:) = NaN;
  T(:,:,[1,2,end-1,end],:) = NaN;
end

Model = struct();
Model.Lon  = Lon;
Model.Lat  = Lat;
Model.Time = Time;
Model.Prs  = Prs;
Model.T    = T;
Model.Error = 0;

end
