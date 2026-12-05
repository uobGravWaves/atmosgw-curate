function x = sampler_sanitise(x,From,To)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%replace text in every string inside x (struct, struct array, cell, char),
%so that a file meant for a public repository holds no local paths.
%
%From, To: cell arrays of the same length, applied in order.
%A doubled slash in a string is first reduced to a single one.
%
%change log:
%  2026/12/02 [Claude] created
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

if isstring(x)
  x = string(sampler_sanitise(cellstr(x),From,To));
elseif ischar(x)
  x = strrep(x,'//','/');
  for iF=1:1:numel(From); x = strrep(x,From{iF},To{iF}); end
elseif iscell(x)
  for iC=1:1:numel(x); x{iC} = sampler_sanitise(x{iC},From,To); end
elseif isstruct(x)
  Names = fieldnames(x);
  for iS=1:1:numel(x)
    for iN=1:1:numel(Names); x(iS).(Names{iN}) = sampler_sanitise(x(iS).(Names{iN}),From,To); end
  end
end

end
