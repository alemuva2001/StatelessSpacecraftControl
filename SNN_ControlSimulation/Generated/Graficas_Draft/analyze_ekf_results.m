function results = analyze_ekf_results(options)
%ANALYZE_EKF_RESULTS Saved-episode metrics and figures generated entirely in MATLAB.
%   addpath('Generated/Graficas_Draft'); results=analyze_ekf_results;
%   results=analyze_ekf_results(struct('Visible','off','StyleProfile','compact'));
%   Includes root/review/unstable episodes. Does not run or modify Simulink.
if nargin<1, options=struct; end
allowed={'DataDir','OutputDir','RepresentativeEpisode','Visible','StyleProfile','IncludeDiagnostics'};
unknown=setdiff(fieldnames(options),allowed);
assert(isempty(unknown),'Unknown analysis option(s): %s',strjoin(unknown,', '));
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
defaults=struct('DataDir',fullfile(root,'Data_EKF'), ...
    'OutputDir',fullfile(root,'Generated','outputs','ekf_analysis_matlab'), ...
    'RepresentativeEpisode',[],'Visible','on', ...
    'StyleProfile','standard','IncludeDiagnostics',true);
for key=fieldnames(defaults)'
    if ~isfield(options,key{1}), options.(key{1})=defaults.(key{1}); end
end
style=thesis_plot_style(options.StyleProfile);
files=dir(fullfile(options.DataDir,'**','ep_*_states.mat'));
assert(~isempty(files),'No state episodes in %s.',options.DataDir);
episodes=cell(numel(files),1);
for n=1:numel(files)
    path=fullfile(files(n).folder,files(n).name);
    d=load(path,'meta','time','time_control','q_sim','q_corr','omega_sim','omega_estimated');
    required={'meta','time','time_control','q_sim','q_corr','omega_sim','omega_estimated'};
    assert(all(isfield(d,required)),'Missing signals in %s.',path);
    t=double(d.time(:)); tc=double(d.time_control(:));
    assert(numel(t)>1 && all(isfinite(t)) && all(diff(t)>0) && ...
        numel(tc)==numel(t) && all(abs(t-tc)<=1e-9), ...
        'Time mismatch in %s. Explicit resampling is required.',path);
    q=double(d.q_sim); qhat=double(d.q_corr);
    w=double(d.omega_sim); what=double(d.omega_estimated);
    assert(isequal(size(q),[numel(t) 4]) && isequal(size(qhat),size(q)) && ...
        isequal(size(w),[numel(t) 3]) && isequal(size(what),size(w)) && ...
        all(isfinite([q qhat w what]),'all'),'Invalid state arrays in %s.',path);
    p=d.meta.parameters;
    assert(p.Ideal==0 && p.NeuralP==0 && p.NeuralD==0, ...
        'Episode %d does not use conventional PD with EKF feedback.',d.meta.episode);
    assert(d.meta.completed_horizon,'Incomplete episode %d.',d.meta.episode);
    qnorm=vecnorm(q,2,2); qhatnorm=vecnorm(qhat,2,2);
    assert(all(qnorm>1e-12) && all(qhatnorm>1e-12),'Zero quaternion norm in %s.',path);
    q=q./qnorm; qhat=qhat./qhatnorm;
    flip=sum(q.*qhat,2)<0;
    qhat(flip,:)=-qhat(flip,:);
    error_components=[qhat-q what-w];
    rmses=sqrt(mean(error_components.^2,1));
    if isfield(d.meta,'estimator_rate_error_rms')
        assert(abs(norm(rmses(5:7))-d.meta.estimator_rate_error_rms)<1e-10, ...
            'Independent rate error audit failed in %s.',path);
    end
    [~,classification]=fileparts(files(n).folder);
    episodes{n}=struct('id',double(d.meta.episode),'path',path,'time',t, ...
        'q',q,'qhat',qhat,'w',w,'what',what,'rmse',rmses,'meta',d.meta, ...
        'classification',classification,'sign_flips',nnz(flip), ...
        'true_norm_deviation',max(abs(qnorm-1)), ...
        'estimated_norm_deviation',max(abs(qhatnorm-1)));
end
ids=cellfun(@(e)e.id,episodes);
[ids,order]=sort(ids); episodes=episodes(order);
assert(numel(unique(ids))==numel(ids),'Duplicate episode IDs in classification folders.');
rmse=cell2mat(cellfun(@(e)e.rmse,episodes,'UniformOutput',false));
combined_q_rmse=vecnorm(rmse(:,1:4),2,2);
if isempty(options.RepresentativeEpisode)
    [~,selected]=min(abs(combined_q_rmse-median(combined_q_rmse)));
    selection_rule='nearest median combined quaternion component RMSE';
else
    selected=find(ids==options.RepresentativeEpisode);
    assert(isscalar(selected),'Requested representative episode was not found.');
    selection_rule='explicit episode selection';
end
count=numel(episodes);
components=["q0";"q1";"q2";"q3";"omega_x";"omega_y";"omega_z"];
units=[repmat("dimensionless",4,1);repmat("rad/s",3,1)];
[max_rmse,worst]=max(rmse,[],1);
summary=table(components,units,repmat(count,7,1),mean(rmse,1)',std(rmse,0,1)', ...
    median(rmse,1)',max_rmse',ids(worst), ...
    'VariableNames',{'component','units','episodes','mean_rmse','sample_std_rmse', ...
    'median_rmse','max_rmse','max_rmse_episode'});
per_episode=table(ids,string(cellfun(@(e)e.path,episodes,'UniformOutput',false)), ...
    string(cellfun(@(e)e.classification,episodes,'UniformOutput',false)), ...
    cellfun(@(e)numel(e.time),episodes), ...
    cellfun(@(e)logical(e.meta.recovered),episodes), ...
    cellfun(@(e)logical(e.meta.instability_detected),episodes), ...
    'VariableNames',{'episode','source_file','classification_directory','samples', ...
    'recovered_below_5deg','flagged_unstable'});
for j=1:7, per_episode.(['rmse_' char(components(j))])=rmse(:,j); end
out=options.OutputDir;
figure_dir=fullfile(root,'Generated','Thesis_Draft_Figures');
if ~isfolder(figure_dir), mkdir(figure_dir); end
writetable(per_episode,fullfile(out,'per_episode_metrics.csv'));
writetable(summary,fullfile(out,'rmse_summary.csv'));
write_latex_table(summary(1:4,:),fullfile(out,'table_quaternion_rmse.tex'),true,count);
write_latex_table(summary(5:7,:),fullfile(out,'table_angular_velocity_rmse.tex'),false,count);
rep=episodes{selected};
figures=gobjects(0);
figures(end+1)=comparison_plot(rep,'quaternion',figure_dir,'EKF',style,options.Visible);
figures(end+1)=comparison_plot(rep,'velocity',figure_dir,'EKF',style,options.Visible);
if options.IncludeDiagnostics
    figures(end+1)=distribution_plot(rmse,per_episode.flagged_unstable,figure_dir,style,options.Visible);
    for n=find(per_episode.flagged_unstable)'
        prefix=sprintf('EKF_Failure_%04d',episodes{n}.id);
        figures(end+1)=comparison_plot(episodes{n},'quaternion',figure_dir,prefix,style,options.Visible);
        figures(end+1)=comparison_plot(episodes{n},'velocity',figure_dir,prefix,style,options.Visible);
    end
end
manifest=struct('matlab_version',version,'figure_directory',figure_dir,'episode_count',count, ...
    'comparison_layout','Rows are components; left: true versus EKF; right: EKF minus true', ...
    'episode_ids',ids,'representative_episode',rep.id,'selection_rule',selection_rule, ...
    'style',style,'options',options,'excluded_files',{{}}, ...
    'processing','Unit-normalized quaternions; estimated sign aligned per sample; exact physical timestamps; no smoothing, interpolation or time shifting.', ...
    'statistics','Complete episodes including t=0; sample standard deviation across per-episode RMSEs (N-1). Maximum is worst episode RMSE, not peak error.', ...
    'unstable_episodes',ids(per_episode.flagged_unstable), ...
    'not_recovered_episodes',ids(~per_episode.recovered_below_5deg), ...
    'representative_parameters',rep.meta.parameters,'source_files',{files});
save(fullfile(out,'ekf_analysis.mat'),'summary','per_episode','manifest');
fid=fopen(fullfile(out,'analysis_manifest.json'),'w');
assert(fid>=0,'Cannot write analysis manifest.');
cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'%s',jsonencode(manifest,'PrettyPrint',true));
clear cleanup;
fid=fopen(fullfile(out,'ANALYSIS.md'),'w');
assert(fid>=0,'Cannot write analysis report.');
cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'# EKF results generated in MATLAB\n\n');
fprintf(fid,'Episodes: %d (no recovery-based exclusions). Representative: %d (%s).\n\n',count,rep.id,selection_rule);
fprintf(fid,'Flagged unstable: %s. Not recovered: %s.\n\n', ...
    mat2str(ids(per_episode.flagged_unstable)'),mat2str(ids(~per_episode.recovered_below_5deg)'));
fprintf(fid,'Figures follow Generated/Graficas_Draft/THESIS_FIGURE_GUIDELINES.md and profile `%s`.\n\n',style.profile);
fprintf(fid,'Tables contain mean, sample standard deviation and maximum of episode RMSEs.\n');
fprintf(fid,'Quaternion metrics are dimensionless; angular velocity metrics use rad/s.\n\n');
fprintf(fid,'Each figure is exported as vector PDF, 600 dpi PNG and editable FIG.\n\n');
fprintf(fid,'Comparison figures have one row per component, true/EKF curves at left and estimation error (estimate minus true) at right. Quaternion errors use the same normalized, sign-aligned representations as the RMSE tables.\n\n');
fprintf(fid,'Known model camera/EKF transformation consistency review remains pending.\n');
fprintf(fid,'These saved records must not be reinterpreted as newly validated trajectories.\n\n');
fprintf(fid,'Reproduce:\n```matlab\naddpath(''Generated/Graficas_Draft'');\nresults = analyze_ekf_results;\n```\n');
clear cleanup;
fprintf('\nAnalyzed %d episodes; representative episode %d.\n',count,rep.id);
disp(summary);
fprintf('Output: %s\n',out);
results=struct('summary',summary,'per_episode',per_episode,'manifest',manifest,'figures',figures);
end

function fig=comparison_plot(e,kind,folder,prefix,style,visible)
is_q=strcmp(kind,'quaternion');
if is_q
    rows=4; actual=e.q; estimated=e.qhat; suffix='QuaternionComparison';
else
    rows=3; actual=e.w; estimated=e.what; suffix='AngularVelocityComparison';
end
[fig,tl,ax]=thesis_figure(rows,2,sprintf('%s - episode %d',suffix,e.id),style,visible);
p=e.meta.parameters;
pt=double(p.p_time(:)); values=double(p.p_val);
active=any(abs(values)>0,1)';
starts=pt(active & ~[false;active(1:end-1)] & pt<=e.time(end));
h=gobjects(4,1);
axis_names='xyz';
for j=1:rows
    left=ax(2*j-1); right=ax(2*j);
    a=plot(left,e.time,actual(:,j),style.lines.true, ...
        'Color',style.colors.true,'LineWidth',style.line_width);
    b=plot(left,e.time,estimated(:,j),style.lines.estimated, ...
        'Color',style.colors.estimated,'LineWidth',style.line_width);
    err=estimated(:,j)-actual(:,j);
    plot(right,e.time,err,'-','Color',style.colors.error,'LineWidth',style.line_width);
    yline(right,0,'--','Color',style.colors.disturbance, ...
        'LineWidth',style.axes_width,'HandleVisibility','off');
    for target=[left right]
        for instant=starts'
            xline(target,instant,style.lines.disturbance,'Color',style.colors.disturbance, ...
                'LineWidth',style.marker_width,'HandleVisibility','off');
        end
        xlim(target,[e.time(1) e.time(end)]);
        xticks(target,0:40:e.time(end));
        if j<rows, target.XTickLabel=[]; end
    end
    if j==1
        h(1)=a; h(2)=b;
        h(3)=plot(left,NaN,NaN,'-','Color',style.colors.error,'LineWidth',style.line_width);
        h(4)=plot(left,NaN,NaN,style.lines.disturbance, ...
            'Color',style.colors.disturbance,'LineWidth',style.marker_width);
    end
    if is_q
        label=sprintf('$q_%d$',j-1);
        error_label=sprintf('$e_{q_%d}$',j-1);
    else
        label=sprintf('$\\omega_%c\\,[\\mathrm{rad/s}]$',axis_names(j));
        error_label=sprintf('$e_{\\omega_%c}\\,[\\mathrm{rad/s}]$',axis_names(j));
    end
    ylabel(left,label,'Interpreter',style.interpreter,'FontSize',style.label_font);
    ylabel(right,error_label,'Interpreter',style.interpreter,'FontSize',style.label_font);
    padded_limits(left,[actual(:,j);estimated(:,j)]);
    padded_limits(right,[err;0]);
end
linkaxes(ax,'x');
 xlabel(ax(end-1),'Time $[\mathrm{s}]$','Interpreter',style.interpreter,'FontSize',style.label_font);
xlabel(ax(end),'Time $[\mathrm{s}]$','Interpreter',style.interpreter,'FontSize',style.label_font);
lg=legend(ax(1),h,{'True','EKF estimate','Error','Disturbance onset'}, ...
    'Interpreter',style.interpreter,'FontSize',style.legend_font,'Box','off', ...
    'Orientation','horizontal','NumColumns',4);
lg.Layout.Tile='north';
thesis_export_figure(fig,tl,fullfile(folder,[prefix '_' suffix]),style);
end

function padded_limits(ax,values)
limits=[min(values) max(values)];
pad=max(diff(limits)*0.08,10*eps(max(1,max(abs(values)))));
ylim(ax,limits+[-pad pad]);
end

function fig=distribution_plot(rmse,unstable,folder,style,visible)
[fig,tl,ax]=thesis_figure(1,2,'EKF RMSE distributions - all episodes',style,visible);
fig.Position(4)=9;
labels={{'$q_0$','$q_1$','$q_2$','$q_3$'}, ...
    {'$\omega_x$','$\omega_y$','$\omega_z$'}};
groups={1:4,5:7};
for panel=1:2
    columns=groups{panel};
    for j=1:numel(columns)
        data=rmse(:,columns(j));
        quartiles=prctile(data,[25 50 75]); spread=quartiles(3)-quartiles(1);
        inside=data>=quartiles(1)-1.5*spread & data<=quartiles(3)+1.5*spread;
        low=min(data(inside)); high=max(data(inside));
        rectangle(ax(panel),'Position',[j-.25 quartiles(1) .5 quartiles(3)-quartiles(1)], ...
            'EdgeColor',style.colors.true,'LineWidth',style.line_width);
        plot(ax(panel),[j-.25 j+.25],[quartiles(2) quartiles(2)], ...
            'Color',style.colors.true,'LineWidth',style.line_width);
        plot(ax(panel),[j j],[low quartiles(1)],'-','Color',style.colors.true);
        plot(ax(panel),[j j],[quartiles(3) high],'-','Color',style.colors.true);
        plot(ax(panel),[j-.12 j+.12],[low low],'-','Color',style.colors.true);
        plot(ax(panel),[j-.12 j+.12],[high high],'-','Color',style.colors.true);
        plot(ax(panel),j*ones(nnz(~inside),1),data(~inside),'.', ...
            'Color',[.5 .5 .5],'MarkerSize',8);
        plot(ax(panel),j*ones(nnz(unstable),1),data(unstable),'x', ...
            'Color',style.colors.failure,'MarkerSize',8,'LineWidth',style.line_width);
    end
    set(ax(panel),'YScale','log','XTick',1:numel(columns),'XTickLabel',labels{panel});
    set(ax(panel),'YTick',10.^(floor(log10(min(rmse(:,columns),[],'all'))): ...
        ceil(log10(max(rmse(:,columns),[],'all')))));
    xlim(ax(panel),[.5 numel(columns)+.5]);
end
ylabel(ax(1),'Episode RMSE $[-]$','FontSize',style.label_font);
ylabel(ax(2),'Episode RMSE $[\mathrm{rad/s}]$','FontSize',style.label_font);
dummy=plot(ax(1),NaN,NaN,'x','Color',style.colors.failure,'LineWidth',style.line_width);
lg=legend(ax(1),dummy,'Flagged unstable','Interpreter',style.interpreter, ...
    'FontSize',style.legend_font,'Box','off','Orientation','horizontal');
lg.Layout.Tile='north';
thesis_export_figure(fig,tl,fullfile(folder,'EKF_RMSE_Distributions'),style);
end

function write_latex_table(stats,path,is_q,count)
fid=fopen(path,'w'); assert(fid>=0,'Cannot write %s.',path);
cleanup=onCleanup(@()fclose(fid));
if is_q
    caption=sprintf('Quaternion-component RMSE statistics across all %d episodes. Values are dimensionless.',count);
    label='tab:EKF_QuaternionRMSE';
else
    caption=sprintf('Angular-velocity-component RMSE statistics across all %d episodes. All values are in $\\mathrm{rad/s}$.',count);
    label='tab:EKF_AngularVelocityRMSE';
end
fprintf(fid,'\\begin{table}[H]\n    \\centering\n    \\caption{%s}\n    \\label{%s}\n    \\small\n',caption,label);
fprintf(fid,'    \\begin{tabular}{@{}lccc@{}}\n        \\toprule\n');
fprintf(fid,'        Component & Mean RMSE & Std. dev. of RMSE & Maximum RMSE \\\\ \n        \\midrule\n');
for j=1:height(stats)
    name=char(stats.component(j));
    if is_q, text=sprintf('$q_%c$',name(end));
    else, text=sprintf('$\\omega_%c$',name(end)); end
    fprintf(fid,'        %s & %s & %s & %s \\\\ \n',text, ...
        latex_number(stats.mean_rmse(j)),latex_number(stats.sample_std_rmse(j)), ...
        latex_number(stats.max_rmse(j)));
end
fprintf(fid,'        \\bottomrule\n    \\end{tabular}\n\\end{table}\n');
end

function text=latex_number(value)
parts=split(sprintf('%.4e',value),'e');
text=sprintf('$%s\\times10^{%d}$',parts{1},str2double(parts{2}));
end
