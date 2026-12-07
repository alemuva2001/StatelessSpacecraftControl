function info=plot_neurald_pointing_error(visible,results)
%PLOT_NEURALD_POINTING_ERROR True error quaternion vector and angular error.
% Uses the same representative pair selected by analyze_neurald_closed_loop.
% No simulation or change to episode selection, metrics or recovery figure.
if nargin<1, visible='on'; end
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
out=fullfile(root,'Generated','outputs','neurald_closed_loop');
if nargin<2
    loaded=load(fullfile(out,'paired_results.mat'),'results'); results=loaded.results;
end
p=results.pairs(results.representative_index);
reference=double(p.parameters.q_0(:)); reference=reference/norm(reference);
names={'PD','Hybrid'}; errors=cell(1,2); flip_counts=zeros(1,2);
for c=1:2
    q=double(p.(names{c}).q); q=q./vecnorm(q,2,2);
    rv=repmat(reference(2:4).',size(q,1),1);
    % Hamilton product inverse(q_true) x q_reference, scalar first.
    qe=[q*reference, q(:,1).*rv-reference(1)*q(:,2:4)-cross(q(:,2:4),rv,2)];
    flips=qe(:,1)<0; qe(flips,:)=-qe(flips,:);
    flip_counts(c)=nnz(flips); errors{c}=qe;
    angle=rad2deg(2*acos(min(1,max(0,qe(:,1)))));
    assert(max(abs(vecnorm(qe,2,2)-1))<1e-12);
    assert(max(abs(angle-p.(names{c}).angle_deg))<1e-5, ...
        'Quaternion error is inconsistent with saved pointing error.');
end
assert(isequal(p.PD.time,p.Hybrid.time)); t=p.PD.time;
s=thesis_plot_style;
[fig,tl,ax]=thesis_figure(4,1,sprintf('PD and Hybrid true attitude errors - seed %d',p.seed),s,visible);
components='xyz'; colors=[s.colors.PD;s.colors.NeuralD]; lines={'-','--'};
component_limit=1.1*max(abs([errors{1}(:,2:4);errors{2}(:,2:4)]),[],'all');
component_limit=max(component_limit,1e-6);
handles=gobjects(1,2);
for j=1:3
    for c=1:2
        h=plot(ax(j),t,errors{c}(:,j+1),lines{c},'Color',colors(c,:),'LineWidth',s.line_width);
        if j==1, handles(c)=h; end
    end
    yline(ax(j),0,'Color',s.colors.disturbance,'LineWidth',s.axes_width,'HandleVisibility','off');
    ylabel(ax(j),sprintf('$q_{e,%c}$',components(j)),'FontSize',s.label_font);
    ylim(ax(j),[-component_limit component_limit]); ax(j).XTickLabel=[];
end
for c=1:2
    plot(ax(4),t,p.(names{c}).angle_deg,lines{c},'Color',colors(c,:),'LineWidth',s.line_width);
end
ylabel(ax(4),'$\theta_e\,[\mathrm{deg}]$','FontSize',s.label_font);
ylim(ax(4),[0 1.1*max([p.PD.angle_deg;p.Hybrid.angle_deg])]);
onsets=unique(p.parameters.excitation_info.start_times(:));
onsets=onsets(onsets>=t(1) & onsets<=t(end));
for j=1:4
    xlim(ax(j),[t(1) t(end)]); ax(j).XTick=0:20:t(end);
    for instant=onsets.'
        xline(ax(j),instant,s.lines.disturbance,'Color',s.colors.disturbance, ...
            'LineWidth',s.marker_width,'HandleVisibility','off');
    end
end
linkaxes(ax,'x'); xlabel(ax(4),'Time $[\mathrm{s}]$','FontSize',s.label_font);
marker=plot(ax(1),NaN,NaN,s.lines.disturbance,'Color',s.colors.disturbance,'LineWidth',s.marker_width);
lg=legend(ax(1),[handles marker],[names {'Disturbance onset'}],'Orientation','horizontal','Box','off', ...
    'Interpreter',s.interpreter,'FontSize',s.legend_font); lg.Layout.Tile='north';
thesis_export_figure(fig,tl,fullfile(root,'Generated','Thesis_Draft_Figures','NeuralD_PointingError'),s);
info=struct('seed',p.seed,'time',t,'PD_error_quaternion',errors{1}, ...
    'Hybrid_error_quaternion',errors{2},'PD_pointing_error_deg',p.PD.angle_deg, ...
    'Hybrid_pointing_error_deg',p.Hybrid.angle_deg,'hemisphere_flips',flip_counts, ...
    'disturbance_onsets_s',onsets, ...
    'definition','inverse(q_true) Hamilton-product q_reference; scalar-first; nonnegative scalar hemisphere for plotting');
save(fullfile(out,'representative_attitude_errors.mat'),'info');
writetable(array2table([t errors{1}(:,2:4) p.PD.angle_deg errors{2}(:,2:4) p.Hybrid.angle_deg], ...
    'VariableNames',{'time_s','PD_qex','PD_qey','PD_qez','PD_angle_deg', ...
    'Hybrid_qex','Hybrid_qey','Hybrid_qez','Hybrid_angle_deg'}), ...
    fullfile(out,'representative_attitude_errors.csv'));
fprintf('Updated four-panel attitude error figure, representative seed %d.\n',p.seed);
end
