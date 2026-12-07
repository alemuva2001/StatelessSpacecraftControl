function results=plot_ch06_episode(final_run,seed,visible)
%PLOT_CH06_EPISODE Publish an individual completed scenario during generation.
% The fixed representative seed needs no aggregate population to be complete.
if nargin<2,seed=101033;end
if nargin<3,visible='on';end
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));addpath(fullfile(root,'Simulation'));
b=load(fullfile(root,'Generated','outputs','neurald_closed_loop','paired_results.mat'),'results');b=b.results;
assert(seed==b.pairs(b.representative_index).seed,'Use the preselected representative seed.');
p=b.pairs(find([b.pairs.seed]==seed,1));
manifest=jsondecode(fileread(fullfile(final_run,'manifest.json')));
assert(strcmp(manifest.checkpoint_sha256,'dd714554c3920ffdc71e03190250271f5c0a960bb27057e174cd09b11112214b'));
assert(strcmp(manifest.stats_sha256,'8d060118f6d831f434f7b71df6b8f6b0f7619cf4b788ba8c43598f9bf4e47279'));
files=dir(fullfile(final_run,'episode_*.mat'));selected='';
for k=1:numel(files)
    file=fullfile(final_run,files(k).name);
    try,meta=load(file,'entry');catch,continue;end
    if isfield(meta,'entry') && meta.entry.seed==seed
        assert(strcmp(meta.entry.phase,'retrained_weights'));selected=file;break
    end
end
assert(~isempty(selected),'Representative episode has not completed yet.');
d=load(selected);assert(isequaln(p.parameters,d.p) && isequal(p.PD.time,d.time(:)));
assert(numel(d.time)==1201 && abs(d.time(end)-120)<1e-9);
assert(isequal(size(d.neural_activity),[1201 12]) && all(isfinite(d.neural_activity),'all'));
assert(d.p.Ideal==0 && d.p.NeuralP==0 && d.p.alpha_f==0);
[metrics,angle]=evaluate_control_episode(d.time,d.q,d.reference,d.torque_total,d.applied,p.last_disturbance_end);
final=struct('time',d.time(:),'q',d.q,'angle_deg',angle,'derivative_Nm',d.applied, ...
    'target_D_Nm',d.target,'activity',d.neural_activity,'torque_total_Nm',d.torque_total);
scenario=struct('seed',seed,'parameters',p.parameters,'PD',p.PD,'Initial',p.Hybrid,'Final',final);
results=struct('scenarios',scenario,'representative_index',1,'baseline_run',b.source_run, ...
    'final_run',final_run,'final_file',selected,'final_manifest',manifest,'final_metrics',metrics);
out=fullfile(root,'Generated','outputs','chapter06');if ~isfolder(out),mkdir(out);end
figout=fullfile(root,'Generated','Thesis_Draft_Figures');
plot_ch06_retraining_response(results,visible);
save(fullfile(out,'representative_episode.mat'),'results');
values=[d.time(:),p.PD.angle_deg,p.Hybrid.angle_deg,angle,p.PD.derivative_Nm*1e3, ...
    p.Hybrid.derivative_Nm*1e3,d.applied*1e3];
writetable(array2table(values,'VariableNames',{'time_s','PD_error_deg','Initial_error_deg','Final_error_deg', ...
    'PD_Dx_mNm','PD_Dy_mNm','PD_Dz_mNm','Initial_Dx_mNm','Initial_Dy_mNm','Initial_Dz_mNm', ...
    'Final_Dx_mNm','Final_Dy_mNm','Final_Dz_mNm'}),fullfile(out,'representative_comparison.csv'));
fprintf('Published the response figure for preselected seed %d. No aggregate statistics changed.\n',seed);
end
