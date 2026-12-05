function sampler_run_generator(ScriptPath)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%run the (scratch copy of the) track generator script
%
%The generator starts with clearvars, which would wipe the caller's variables, so
%it is run from this function, whose workspace is thrown away afterwards. The
%profile selection it needs is passed by setappdata(0,'SamplerSelection',...).
%Runs in the generator's own folder (it uses relative paths) and returns to the
%current folder afterwards.
%
%change log:
%  2026/12/02 [Claude] created
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

setappdata(0,'SamplerGeneratorScript',ScriptPath); %clearvars removes ScriptPath
Start = pwd;
setappdata(0,'SamplerStartDir',Start);
cd(fileparts(ScriptPath))
try
  run(getappdata(0,'SamplerGeneratorScript'))
catch ME
  cd(getappdata(0,'SamplerStartDir'))
  rethrow(ME)
end
cd(getappdata(0,'SamplerStartDir'))

end
