function results = analyze_pd_performance
%ANALYZE_PD_PERFORMANCE Closed-loop statistics from all valid Data_EKF episodes.
% addpath('Generated/Graficas_Draft'); results = analyze_pd_performance;
% Uses the existing evaluate_control_episode definitions, with 0.5 deg recovery.
% No simulations or figures are generated. Operational failures are NOT excluded.
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
previous_path=path;
path_cleanup=onCleanup(@() path(previous_path)); %#ok<NASGU>
addpath(fullfile(root,'Simulation'),'-begin');
files=dir(fullfile(root,'Data_EKF','**','ep_*_states.mat'));
assert(~isempty(files),'No Data_EKF state records found.');
records={}; excluded=cell(0,2);
for n=1:numel(files)
    source=fullfile(files(n).folder,files(n).name);
    d=load(source,'meta','time','time_control','q_sim','angular_error_deg', ...
        'torque_total','torque_applied_p','torque_applied_d');
    p=d.meta.parameters;
    assert(p.Ideal==0 && p.NeuralP==0 && p.NeuralD==0, ...
        'File is not conventional PD with EKF feedback: %s.',source);
    flags={'completed_horizon','numerical_valid','synchronized','reference_valid','label_consistent'};
    bad=flags(~cellfun(@(key)logical(d.meta.(key)),flags));
    if ~isempty(bad)
        excluded(end+1,:)={source,strjoin(bad,', ')}; %#ok<AGROW>
        continue;
    end
    t=double(d.time(:)); tc=double(d.time_control(:));
    assert(numel(t)==numel(tc) && all(abs(t-tc)<1e-9), ...
        'State/control time grids differ in %s.',source);
    assert(max(abs(d.torque_total-d.torque_applied_p-d.torque_applied_d),[],'all')<1e-10, ...
        'Applied torque decomposition failed in %s.',source);
    [m,angle]=evaluate_control_episode(t,double(d.q_sim),p.q_0, ...
        double(d.torque_total),double(d.torque_applied_d),d.meta.last_disturbance_end);
    assert(max(abs(angle-double(d.angular_error_deg(:))))<1e-5, ...
        'Saved and recomputed angle disagree in %s.',source);
    [~,classification]=fileparts(files(n).folder);
    records{end+1}=struct('episode',double(d.meta.episode),'source_file',string(source), ...
        'classification',string(classification),'samples',numel(t), ...
        'flagged_unstable',logical(d.meta.instability_detected), ...
        'last_disturbance_end_s',double(d.meta.last_disturbance_end), ...
        'recovered_05deg',logical(m.recovered_05deg), ...
        'peak_pointing_error_deg',m.peak_deg,'recovery_time_s',m.recovery_05deg_s, ...
        'residual_pointing_error_deg',m.residual_deg, ...
        'maximum_control_torque_norm_mNm',m.Ttotal_peak_norm*1e3, ...
        'quadratic_control_effort_Nm2_s',m.J_total); %#ok<AGROW>
end
assert(~isempty(records),'No complete valid nominal episodes.');
per_episode=sortrows(struct2table([records{:}]),'episode');
assert(numel(unique(per_episode.episode))==height(per_episode),'Duplicate episode IDs.');
fields={'peak_pointing_error_deg','recovery_time_s','residual_pointing_error_deg', ...
    'maximum_control_torque_norm_mNm','quadratic_control_effort_Nm2_s'};
units=["deg";"s";"deg";"mN m";"(N m)^2 s"];
average=zeros(5,1); deviation=average; maximum=average; population=average; worst=average;
for k=1:5
    eligible=true(height(per_episode),1);
    if k==2, eligible=per_episode.recovered_05deg; end
    values=per_episode.(fields{k})(eligible); ids=per_episode.episode(eligible);
    population(k)=numel(values);
    assert(~isempty(values) && all(isfinite(values)),'No finite values for %s.',fields{k});
    average(k)=mean(values); deviation(k)=std(values,0);
    [maximum(k),idx]=max(values); worst(k)=ids(idx);
end
summary=table(string(fields(:)),units,population,average,deviation,maximum,worst, ...
    'VariableNames',{'metric','units','episodes','mean','sample_std','maximum','max_episode'});
N_ep=height(per_episode); N_rec=nnz(per_episode.recovered_05deg);
results=struct('per_episode',per_episode,'summary',summary, ...
    'N_ep',N_ep,'N_rec',N_rec,'recovery_threshold_deg',0.5, ...
    'minimum_recovery_hold_s',2,'residual_window_s',5, ...
    'not_recovered_episodes',per_episode.episode(~per_episode.recovered_05deg), ...
    'excluded_files',{excluded},'matlab_version',version, ...
    'definitions','Recovery from final disturbance END, stay within 0.5 deg to simulation end with >=2 s observed hold; residual mean of final 5 s samples; total applied PD+gyro torque; squared-torque integral by previous-sample hold; sample standard deviation N-1.');
output=fullfile(root,'Generated','outputs','pd_performance');
if ~isfolder(output), mkdir(output); end
save(fullfile(output,'pd_performance.mat'),'results');
writetable(per_episode,fullfile(output,'per_episode_metrics.csv'));
writetable(summary,fullfile(output,'performance_summary.csv'));
writetable(cell2table(excluded,'VariableNames',{'source_file','reason'}), ...
    fullfile(output,'excluded_files.csv'));
write_table(summary,N_ep,fullfile(output,'table_PD_Performance.tex'));
fid=fopen(fullfile(output,'README.md'),'w'); assert(fid>=0);
cleanup=onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'# Conventional PD closed-loop performance\n\n');
fprintf(fid,'Evaluated %d complete valid episodes; recovered within 0.5 deg: %d (%.1f%%). Excluded files: %d.\n\n',N_ep,N_rec,100*N_rec/N_ep,size(excluded,1));
fprintf(fid,'%s\n\n',results.definitions);
fprintf(fid,'All complete valid episodes are included irrespective of operational instability. Episodes not recovered: %s.\n\n',mat2str(results.not_recovered_episodes.'));
fprintf(fid,'The 0.5 deg condition is recomputed; the saved default recovered flag uses 5 deg and is not reused. True attitude versus initial reference, not EKF estimation error. No interpolation or simulation rerun. Control effort uses N m, not mN m, and excludes prescribed disturbances.\n\n');
fprintf(fid,'Metric maxima occur in episodes: %s (table row order).\n\n',mat2str(worst.'));
fprintf(fid,'Reproduce: addpath(''Generated/Graficas_Draft''); results = analyze_pd_performance;\n');
fprintf('N_ep=%d; N_rec=%d; not recovered=%s; excluded=%d.\n', ...
    N_ep,N_rec,mat2str(results.not_recovered_episodes.'),size(excluded,1));
disp(summary);
end

function write_table(s,count,path)
fid=fopen(path,'w'); assert(fid>=0);
cleanup=onCleanup(@() fclose(fid)); %#ok<NASGU>
labels={'Maximum pointing error $[^\circ]$','Recovery time $[\mathrm{s}]$', ...
    'Residual pointing error $[^\circ]$','Maximum control torque norm $[\mathrm{mN\,m}]$', ...
    'Quadratic control effort $[(\mathrm{N\,m})^2\mathrm{s}]$'};
fprintf(fid,'\\begin{table}[H]\n    \\centering\n');
fprintf(fid,'    \\caption{Closed-loop performance statistics of the conventional PD controller across the %d nominal simulation episodes.}\n',count);
fprintf(fid,'    \\label{tab:PD_Performance}\n    \\small\n    \\setlength{\\tabcolsep}{6pt}\n');
fprintf(fid,'    \\begin{tabular}{@{}lccc@{}}\n        \\toprule\n');
fprintf(fid,'        Metric & Mean & Standard Deviation & Maximum \\\\ \n        \\midrule\n');
for k=1:5
    values=[s.mean(k) s.sample_std(k) s.maximum(k)];
    if k==5
        cells=cell(1,3);
        for j=1:3
            parts=split(sprintf('%.4e',values(j)),'e');
            cells{j}=sprintf('$%s\\times10^{%d}$',parts{1},str2double(parts{2}));
        end
    else
        cells=arrayfun(@(v)sprintf('$%.3f$',v),values,'UniformOutput',false);
    end
    fprintf(fid,'        %s & %s & %s & %s \\\\ \n',labels{k},cells{:});
end
fprintf(fid,'        \\bottomrule\n    \\end{tabular}\n\\end{table}\n');
end
