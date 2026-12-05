function Blob = sampler_blob_dump(iSample,ObsGrid,Settings)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%intermediate quantities of the sampler for ONE measurement, for step-by-step
%comparison with a port
%
%FOR INSPECTION ONLY. The marked blocks below are COPIED from the pinned
%sampling_core_v3.m (innercore: building Sample, thinning the blob, rotating to
%the viewing direction, converting to latitude and longitude) so that the
%intermediate arrays can be saved; the core does not expose them. The weights
%and fine grid come from the pinned gaussian_blob itself (called, not copied).
%
%ObsGrid: the track file contents with ObsGrid.Track.Prs already log10-ed, as in the core
%Settings: the Settings struct the core saved
%
%Blob.Built is false when the core returns before building a blob (NaN input, or
%centre pressure outside the model range); Blob.InnerError is the core's code
%(2: NaN input, 3: above model top, 4: below model bottom, 0: built).
%
%change log:
%  2026/12/02 [Claude] created
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

Blob = struct();
Blob.TrackIndex = iSample;
Blob.Built      = false;
Blob.InnerError = 1;

%%%%%%%%%%%%%%%%%%%% copied from the core, for inspection only %%%%%%%%%%%%%%%%%%%%
Sample = struct();
Sample.Lon     = ObsGrid.Track.Lon(       iSample);
Sample.Lat     = ObsGrid.Track.Lat(       iSample);
Sample.Prs     = ObsGrid.Track.Prs(       iSample); %remember, we already log10-ed this
Sample.Time    = ObsGrid.Track.Time(      iSample);

Sample.AngleH  = ObsGrid.Track.ViewAngleH(iSample);
Sample.AngleZ  = ObsGrid.Track.ViewAngleZ(iSample);
Sample.WeightX = ObsGrid.Weight.X(iSample);
Sample.WeightY = ObsGrid.Weight.Y(iSample);
Sample.WeightZ = ObsGrid.Weight.Z(iSample);
%%%%%%%%%%%%%%%%%%%% end of copied block %%%%%%%%%%%%%%%%%%%%

Blob.Sample = Sample;
Blob.SampleClasses = structfun(@class,Sample,'UniformOutput',false);

%%%%%%%%%%%%%%%%%%%% copied from the core, for inspection only %%%%%%%%%%%%%%%%%%%%
if isnan(Sample.Lon     + Sample.Lat     + Sample.Prs + Sample.Time ...
       + Sample.AngleH  + Sample.AngleZ                             ...
          ); Blob.InnerError = 2;return;
end
if Sample.Prs < log10(Settings.MinPrs); Blob.InnerError = 3;return; end
if Sample.Prs > log10(Settings.MaxPrs); Blob.InnerError = 4;return; end
if isnan(Sample.WeightX + Sample.WeightY + Sample.WeightZ); Blob.InnerError = 2;return;  end
%%%%%%%%%%%%%%%%%%%% end of copied block %%%%%%%%%%%%%%%%%%%%

%the pinned gaussian_blob, called exactly as the core calls it
[Fine,W] = gaussian_blob(Sample,ObsGrid,Settings);
Blob.FineX   = Fine.X;
Blob.FineY   = Fine.Y;
Blob.FinePrs = Fine.Prs;
Blob.W       = W;
Blob.FineClasses = struct('X',class(Fine.X),'Y',class(Fine.Y),'Prs',class(Fine.Prs),'W',class(W));
Blob.FineSize    = size(W);

%%%%%%%%%%%%%%%%%%%% copied from the core, for inspection only %%%%%%%%%%%%%%%%%%%%
%first, sort the weight points
[WSort,Widx]  = sort(abs(W(:)),'descend');
%find the cumulative sum
WSort = cumsum(abs(WSort));
%find where it crosses our required level
Cidx = find(WSort >= max(WSort).*Settings.MinSignal,1,'first');
%and keep only these points
Points = Widx(1:Cidx);

%pull out these points out of the weight and location arrays
W        = W(Points);
Fine.X   = Fine.X(Points);
Fine.Y   = Fine.Y(Points);
Fine.Prs = Fine.Prs(Points);

%normalise remaining weights to sum to 1
W = W./sum(W(:),'omitnan');
%%%%%%%%%%%%%%%%%%%% end of copied block %%%%%%%%%%%%%%%%%%%%
Blob.Points  = Points;            %linear indices (1-based, column-major) into the full blob
Blob.WKept   = W;                 %normalised weights of the kept points, in kept order

%%%%%%%%%%%%%%%%%%%% copied from the core, for inspection only %%%%%%%%%%%%%%%%%%%%
if Sample.AngleZ ~= 0
  Altitude = p2h(10.^Fine.Prs); %km
  Fine.Y   = Fine.Y + Altitude.*tand(Sample.AngleZ);
  clear Altitude
end

A = [Fine.X,Fine.Y]';

R = [cosd(90-Sample.AngleH), -sind(90-Sample.AngleH); ...
     sind(90-Sample.AngleH),  cosd(90-Sample.AngleH)];
B = R*A;

Fine.X = B(1,:)';
Fine.Y = B(2,:)';

Distance = distdim(quadadd(Fine.X,Fine.Y),'km','deg');
Direction = atan2d(Fine.Y,Fine.X);

Direction = wrapTo180(-Direction + 90);

[Fine.Lat,Fine.Lon] = reckon(Sample.Lat,Sample.Lon,Distance,Direction);

if ~isreal(Fine.Lat); Fine.Lat = real(Fine.Lat); end
%%%%%%%%%%%%%%%%%%%% end of copied block %%%%%%%%%%%%%%%%%%%%
Blob.RotX = Fine.X;               %kept points, after the vertical shear and rotation (km, east / north)
Blob.RotY = Fine.Y;
Blob.Lat  = Fine.Lat;
Blob.Lon  = Fine.Lon;
Blob.Prs  = Fine.Prs;             %log10(hPa), single, kept order
Blob.Built      = true;
Blob.InnerError = 0;

end
