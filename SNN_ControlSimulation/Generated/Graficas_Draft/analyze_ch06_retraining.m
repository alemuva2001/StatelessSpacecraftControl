function results=analyze_ch06_retraining(final_run,visible)
%ANALYZE_CH06_RETRAINING Compare PD, IAC and final network on 100 saved cases.
% No Simulink execution. An incomplete campaign returns status='waiting';
% it never publishes a partial population as the final 100-case comparison.
if nargin<1,final_run='';end
if nargin<2,visible='on';end
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root,'Simulation'));
baseline=load(fullfile(root,'Generated','outputs','neurald_closed_loop','paired_results.mat'),'results');
baseline=baseline.results; assert(numel(baseline.pairs)==100);
if isempty(final_run),final_run=discover_final_run(root,baseline.source_run);end
files=dir(fullfile(final_run,'episode_*.mat')); episodes={};
for k=1:numel(files)
    try
        d=load(fullfile(final_run,files(k).name));
    catch
        continue % A currently running simulation may be writing this file.
    end
    if isfield(d,'entry') && strcmp(d.entry.phase,'retrained_weights')
        d.source_file=files(k).name; episodes{end+1}=d; %#ok<AGROW>
    end
end
results=struct('status','waiting','final_run',final_run,'completed_episodes',numel(episodes));
if numel(episodes)<100
    fprintf('Final campaign: %d/100 saved complete entries. No final figures or table overwritten.\n',numel(episodes));
    return
end
assert(numel(episodes)==100,'Expected exactly 100 final episodes.');
manifest=jsondecode(fileread(fullfile(final_run,'manifest.json')));
assert(strcmp(manifest.checkpoint_sha256,'dd714554c3920ffdc71e03190250271f5c0a960bb27057e174cd09b11112214b'));
assert(strcmp(manifest.stats_sha256,'8d060118f6d831f434f7b71df6b8f6b0f7619cf4b788ba8c43598f9bf4e47279'));
source=load(fullfile(final_run,'replay_source.mat'));
assert(strcmp(source.source_run,baseline.source_run));
seeds=cellfun(@(d)double(d.entry.seed),episodes);
assert(numel(unique(seeds))==100 && isequal(sort(seeds(:)),sort([baseline.pairs.seed].')));
out=fullfile(root,'Generated','outputs','chapter06'); if ~isfolder(out),mkdir(out);end
names={'PD','Initial','Final'}; rows=struct([]); scenario_cells=cell(1,100); count=0;
activities=cell(1,100);
for n=1:100
    p=baseline.pairs(n); d=episodes{find(seeds==p.seed,1)};
    assert(isequaln(p.parameters,d.p),'Parameters changed for seed %d.',p.seed);
    assert(isequal(p.PD.time,d.time(:)) && d.p.Ideal==0 && d.p.NeuralP==0 && d.p.alpha_f==0);
    assert(isfield(d,'neural_activity') && isequal(size(d.neural_activity),[1201 12]));
    a=double(d.neural_activity);
    assert(all(isfinite(a),'all') && all(a(:,1:8)>=0 & a(:,1:8)<=1,'all'));
    assert(all(a(:,6:8)<=a(:,3:5)+1e-7,'all'),'Mean firing exceeds active-unit fraction.');
    scenario=struct('seed',p.seed,'parameters',p.parameters,'last_end',p.last_disturbance_end, ...
        'PD',p.PD,'Initial',p.Hybrid);
    [~,angle]=evaluate_control_episode(d.time,d.q,d.reference,d.torque_total,d.applied,p.last_disturbance_end);
    scenario.Final=struct('time',d.time(:),'q',d.q,'angle_deg',angle, ...
        'torque_total_Nm',d.torque_total,'derivative_Nm',d.applied,'target_D_Nm',d.target, ...
        'activity',a,'source_file',d.source_file);
    assert(isequal(size(d.target),[1201 3]) && all(isfinite(d.target),'all'));
    for c=1:3
        trace=scenario.(names{c});
        m=evaluate_control_episode(trace.time,trace.q,d.reference,trace.torque_total_Nm, ...
            trace.derivative_Nm,p.last_disturbance_end);
        count=count+1;
        rows(count).Seed=p.seed; rows(count).Controller=string(names{c});
        rows(count).MaximumPointingError_deg=m.peak_deg;
        rows(count).Recovered=m.recovered_05deg; rows(count).RecoveryTime_s=m.recovery_05deg_s;
        rows(count).ResidualPointingError_deg=m.residual_deg;
        rows(count).MaximumTorqueNorm_mNm=1e3*m.Ttotal_peak_norm;
        rows(count).QuadraticControlEffort_Nm2s=m.J_total;
        if c==3,rows(count).ClippedDerivativeSamples=sum(a(:,12)~=0);
        elseif c==2,rows(count).ClippedDerivativeSamples=0; % Already audited in baseline.
        else,rows(count).ClippedDerivativeSamples=0;end
    end
    % Same-trajectory teacher from the actual conventional D branch, using EKF.
    error=vecnorm(d.applied-d.target,2,2)*1e3;
    target=vecnorm(d.target,2,2)*1e3;
    activities{n}=[repmat(p.seed,1201,1),d.time(:),a,error,target];
    scenario_cells{n}=scenario;
end
scenarios=[scenario_cells{:}]; per_episode=struct2table(rows);
summary=summarize(per_episode,names);
% Keep the previously chosen episode, fixed BEFORE examining the final model.
representative_seed=baseline.pairs(baseline.representative_index).seed;
representative=find([scenarios.seed]==representative_seed,1);
activity=vertcat(activities{:});
results=struct('status','complete','final_run',final_run,'baseline_run',baseline.source_run, ...
    'scenarios',scenarios,'representative_index',representative,'per_episode',per_episode, ...
    'summary',summary,'activity',activity,'manifest',manifest);
save(fullfile(out,'retraining_results.mat'),'results','-v7');
writetable(per_episode,fullfile(out,'retraining_per_episode.csv'));
writetable(summary,fullfile(out,'retraining_summary.csv'));
write_ch06_retraining_table(results);
plot_ch06_retraining_response(results,visible);
plot_ch06_recovery_episodes(results,visible);
plot_ch06_firing_torque(results,visible);
fid=fopen(fullfile(out,'retraining_README.txt'),'w'); cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'100 matched scenarios, all three controllers, no outcome preselection. No numerical exclusions.\n');
fprintf(fid,'PD and Initial: %s\nFinal: %s\n',baseline.source_run,final_run);
fprintf(fid,'Final is finetune_ideal/root checkpoint, NOT finetune_151_250. Include its subsequent training stage in the chapter.\n');
fprintf(fid,'Representative seed %d: fixed from Chapter 5 before examining final outcomes.\n',representative_seed);
fprintf(fid,'Recovery <=0.5 deg until horizon with >=2 s observed, from final disturbance END. Residual: mean final 5 s.\n');
fprintf(fid,'Effort: ZOH integral of total applied control torque squared. Sample standard deviation (N-1).\n');
fprintf(fid,'Recovery statistics use each controller own recovered subset; all other metrics use all 100.\n');
fprintf(fid,'Recovery ensemble: all 100 trajectories per controller aligned to final disturbance end, common logarithmic axes, lower display bound 1e-4 deg. Exact zeros and all raw values retained in retraining_recovery_traces.csv.\n');
fprintf(fid,'Shared neural D bound +/-1 mN m. See clipped-sample counts; prediction error uses the applied, bounded D output.\n');
fprintf(fid,'Activity figures use ONLY final-network closed-loop observations and the same-trajectory EKF teacher.\n');
fprintf(fid,'Activity: ON/OFF occupancy, three active-unit fractions, three mean-spike fractions, raw D torque and clipping flag. a_l and f_l are dimensionless, not Hz.\n');
fprintf(fid,'Two-panel firing/torque plot: total spike count per input (four internal steps), linear axis. Firing samples t<1 s omitted from display/scaling; retained in raw data. Full torque trace shown.\n');
disp(summary);
for c=1:3,mask=per_episode.Controller==names{c};fprintf('%s recovered %d/100\n',names{c},sum(per_episode.Recovered(mask)));end
end

function source=discover_final_run(root,baseline_source)
folders=dir(fullfile(root,'Simulation','RL_runs','*')); folders=folders([folders.isdir]);
best=-1;source='';
for k=1:numel(folders)
    folder=fullfile(folders(k).folder,folders(k).name);
    if ~isfile(fullfile(folder,'manifest.json')) || ~isfile(fullfile(folder,'replay_source.mat')),continue;end
    m=jsondecode(fileread(fullfile(folder,'manifest.json')));r=load(fullfile(folder,'replay_source.mat'));
    if strcmp(m.checkpoint_sha256,'dd714554c3920ffdc71e03190250271f5c0a960bb27057e174cd09b11112214b') ...
            && isfield(m.config,'record_activity') && m.config.record_activity && strcmp(r.source_run,baseline_source)
        n=numel(dir(fullfile(folder,'episode_*.mat')));
        if n>=best,best=n;source=folder;end
    end
end
assert(~isempty(source),'No final-network replay with activity recording found.');
end

function summary=summarize(episodes,names)
fields={'MaximumPointingError_deg','RecoveryTime_s','ResidualPointingError_deg', ...
    'MaximumTorqueNorm_mNm','QuadraticControlEffort_Nm2s'};
rows=struct([]);n=0;
for k=1:numel(fields)
    for c=1:3
        x=episodes.(fields{k})(episodes.Controller==names{c});x=x(isfinite(x));n=n+1;
        rows(n).Metric=string(fields{k});rows(n).Controller=string(names{c});rows(n).Count=numel(x);
        if isempty(x),rows(n).Mean=NaN;rows(n).StandardDeviation=NaN;rows(n).Maximum=NaN;
        else,rows(n).Mean=mean(x);rows(n).StandardDeviation=std(x,0);rows(n).Maximum=max(x);end
    end
end
summary=struct2table(rows);
end

