function Interpolants = sampler_build_interpolants(Model,MinPrs,MaxPrs)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%rebuild the gridded interpolants the pinned sampling_core_v3 builds from a
%loader's Model struct, so that the saved Model arrays can be checked against
%the core's own output (centre-point values, blob values) without trusting them.
%
%FOR VERIFICATION ONLY. The body is COPIED from the pinned sampling_core_v3.m
%(gridded branch, "load and prep model data"); nothing here is used by the core.
%
%MinPrs, MaxPrs: the values the core used when it called the loader (defaults 0 and 1100 hPa)
%
%change log:
%  2026/12/02 [Claude] created
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

Settings.MinPrs = MinPrs; Settings.MaxPrs = MaxPrs;

%%%%%%%%%%%%%%%%%%%% copied from the core, for inspection only %%%%%%%%%%%%%%%%%%%%
Model.Prs = log10(Model.Prs);

InPrsRange = find(Model.Prs <= log10(Settings.MaxPrs) & Model.Prs >= log10(Settings.MinPrs));
Model.Prs = Model.Prs(InPrsRange);
Model.T   = Model.T(:,:,:,InPrsRange);
clear InPrsRange

Fields = {'Time','Lon','Lat','Prs'}; %order is important - this is the same as the Model.T array
for iField=1:1:numel(Fields)

  [Model.(Fields{iField}),idx] = sort(Model.(Fields{iField}));

  dims  = 1:1:4;
  dims2 = unique([iField,dims],'stable');
  Model.T = permute(Model.T,dims2);
  Model.T = Model.T(idx,:,:,:);
  Model.T = permute(Model.T,[dims(dims < iField)+1,1,dims(dims > iField)]);

end
clear Fields iField idx dims dims2

if mean(diff(Model.Prs)) < 0
  Model.Prs = flip(Model.Prs,1);
  Model.T   = flip(Model.T,  4);
end

LonStep = mean(diff(Model.Lon(:)));
if abs(Model.Lon(end)-Model.Lon(1)+LonStep-360) < LonStep./2
  Model.T   = cat(2,Model.T(:,end,:,:),Model.T,Model.T(:,1,:,:));
  Model.Lon = [Model.Lon(end)-360;Model.Lon(:);Model.Lon(1)+360];
end
clear LonStep

[x,y,z] = ndgrid(Model.Lon,Model.Lat,Model.Prs);
Interpolants = struct();
for iTime=1:1:numel(Model.Time)
  F = griddedInterpolant(single(x),single(y),single(z),single(squeeze(Model.T(iTime,:,:,:))),'linear','none');
  Interpolants.(['t',num2str(iTime)]) = F;
end
Interpolants.Time = Model.Time;
%%%%%%%%%%%%%%%%%%%% end of copied block %%%%%%%%%%%%%%%%%%%%

end
