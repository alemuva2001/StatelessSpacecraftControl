function info=plot_ch06_activity_available(final_run,visible)
%PLOT_CH06_ACTIVITY_AVAILABLE Clearly marked partial activity preview.
% All completed entries available at start; never selects by recovery.
if nargin<2,visible='on';end
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
base=load(fullfile(root,'Generated','outputs','neurald_closed_loop','paired_results.mat'),'results');base=base.results;
info=load(fullfile(root,'Generated','outputs','chapter06','representative_episode.mat'),'results');info=info.results;
assert(strcmp(info.final_run,final_run));
manifest=jsondecode(fileread(fullfile(final_run,'manifest.json')));
assert(strcmp(manifest.checkpoint_sha256,'dd714554c3920ffdc71e03190250271f5c0a960bb27057e174cd09b11112214b'));
assert(strcmp(manifest.stats_sha256,'8d060118f6d831f434f7b71df6b8f6b0f7619cf4b788ba8c43598f9bf4e47279'));
files=dir(fullfile(final_run,'episode_*.mat'));activity={};sources={};
for k=1:numel(files)
    file=fullfile(final_run,files(k).name);
    try,d=load(file);catch,continue;end
    if ~isfield(d,'entry'),continue;end
    assert(strcmp(d.entry.phase,'retrained_weights'));
    p=base.pairs(find([base.pairs.seed]==d.entry.seed,1));assert(isequaln(p.parameters,d.p));
    assert(isequal(d.time(:),p.PD.time) && numel(d.time)==1201);
    a=d.neural_activity;assert(isequal(size(a),[1201 12]) && all(isfinite(a),'all'));
    assert(all(a(:,1:8)>=0 & a(:,1:8)<=1,'all'));
    activity{end+1}=[repmat(p.seed,1201,1),d.time(:),a, ...
        1e3*vecnorm(d.applied-d.target,2,2),1e3*vecnorm(d.target,2,2)]; %#ok<AGROW>
    sources{end+1}=file; %#ok<AGROW>
end
assert(~isempty(activity));info.activity=vertcat(activity{:});info.activity_sources=sources;
assert(numel(unique(info.activity(:,1)))==numel(activity));
out=fullfile(root,'Generated','outputs','chapter06','provisional');
figout=fullfile(root,'Generated','Thesis_Draft_Figures');
plot_ch06_neural_activity(info,visible,figout,out,true,false);
save(fullfile(out,'activity_available.mat'),'info','-v7');
fprintf('Grouped activity preview uses %d completed episodes, with no outcome selection.\n',numel(activity));
end
