function Keep = sampler_select_profiles(Data,Sel,iInst)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%choose which profiles of one instrument the sampler reference keeps
%(called from the scratch copy of the track generator, see make_sampler_reference.m)
%
%Data: the generator's per-instrument struct (profile x level arrays)
%Sel:  Mode        'every'   every Nth valid profile, N = ceil(valid/Target)
%                  'fixture' four profiles chosen by distance from the edge of
%                            the regional synthetic grid (see below)
%      Target      profiles wanted, one value or one per instrument
%      TimeWindow  [] or [start,end) datenum; only profiles whose median time is inside
%iInst: instrument number within the generator's list
%
%Returns Keep, the row indices (ascending) of the profiles to keep.
%
%'fixture' picks, among profiles whose median position is valid, the unused one with
%distance inside the regional box edge (degrees, negative = outside) closest to
%  6   (just inside the NaN border: a wide blob reaches it)
%  2   (inside the NaN border: centre value is NaN)
%  max (deepest inside the box)
% -3   (outside the box: off the grid)
%
%change log:
%  2026/12/02 [Claude] created
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

Lat1  = median(Data.Lat, 2,'omitnan');
Lon1  = median(Data.Lon, 2,'omitnan');
Time1 = median(Data.Time,2,'omitnan');
Valid = ~isnan(Lat1) & ~isnan(Lon1) & ~isnan(Time1);
if ~isempty(Sel.TimeWindow); Valid = Valid & Time1 >= Sel.TimeWindow(1) & Time1 < Sel.TimeWindow(2); end
Valid = find(Valid);

Target = Sel.Target(min(iInst,numel(Sel.Target)));

switch Sel.Mode

  case 'every'
    N    = max(1,ceil(numel(Valid)/Target));
    Keep = Valid(1:N:end);

  case 'fixture'
    Box  = sampler_synthetic_model('box');
    Edge = min([Lon1-Box(1),Box(2)-Lon1,Lat1-Box(3),Box(4)-Lat1],[],2);
    Edge = Edge(Valid);
    Keep = zeros(4,1);
    Used = false(size(Valid));
    for iK=1:1:4
      switch iK
        case 1; Score = abs(Edge-6);
        case 2; Score = abs(Edge-2);
        case 3; Score = -Edge;
        case 4; Score = abs(Edge+3);
      end
      Score(Used) = Inf;
      [~,Best] = min(Score);
      Used(Best) = true;
      Keep(iK) = Valid(Best);
    end
    Keep = sort(Keep);

  otherwise
    error('Unknown selection mode %s',Sel.Mode)
end

end
