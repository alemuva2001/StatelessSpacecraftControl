function validate_ch06_plots(final_run)
%VALIDATE_CH06_PLOTS Layout QA using real completed entries during generation.
% This never publishes the partial sample as the chapter's final comparison.
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));addpath(fullfile(root,'Simulation'));
b=load(fullfile(root,'Generated','outputs','neurald_closed_loop','paired_results.mat'),'results');b=b.results;
files=dir(fullfile(final_run,'episode_*.mat'));scenarios={};activities={};
for k=1:numel(files)
    try,d=load(fullfile(final_run,files(k).name));catch,continue;end
    if ~isfield(d,'entry'),continue;end
    p=b.pairs(find([b.pairs.seed]==d.entry.seed,1));assert(isequaln(p.parameters,d.p));
    [~,angle]=evaluate_control_episode(d.time,d.q,d.reference,d.torque_total,d.applied,p.last_disturbance_end);
    final=struct('time',d.time(:),'q',d.q,'angle_deg',angle,'derivative_Nm',d.applied, ...
        'target_D_Nm',d.target,'activity',d.neural_activity);
    scenarios{end+1}=struct('seed',p.seed,'parameters',p.parameters,'PD',p.PD,'Initial',p.Hybrid,'Final',final); %#ok<AGROW>
    a=d.neural_activity;
    activities{end+1}=[repmat(p.seed,numel(d.time),1),d.time(:),a, ...
        1e3*vecnorm(d.applied-d.target,2,2),1e3*vecnorm(d.target,2,2)]; %#ok<AGROW>
end
assert(~isempty(scenarios),'No completed real entries available for layout QA.');
r=struct('scenarios',[scenarios{:}],'activity',vertcat(activities{:}),'representative_index',1);
figure_folder=fullfile(root,'Generated','Thesis_Draft_Figures','validation_ch06');
data_folder=fullfile(root,'Generated','outputs','chapter06','validation');
plot_ch06_retraining_response(r,'off',figure_folder);
plot_ch06_neural_activity(r,'off',figure_folder,data_folder);
fid=fopen(fullfile(data_folder,'README.txt'),'w');cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'LAYOUT VALIDATION ONLY: %d real completed episodes available at validation time.\n',numel(scenarios));
fprintf(fid,'The temporal example is the first completed file, not the final preselected representative seed.\n');
fprintf(fid,'Do not use these previews or partial binned statistics as final chapter results.\n');
fprintf('Layout validation completed using %d real episodes; final chapter assets remain separate.\n',numel(scenarios));
end
