function plot_ch06_recovery_episodes(results,visible)
%PLOT_CH06_RECOVERY_EPISODES All 100 matched cases, including non-recoveries.
if nargin<2,visible='on';end
assert(strcmp(results.status,'complete') && numel(results.scenarios)==100);
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root,'Simulation'));
s=thesis_plot_style;names={'PD','Initial','Final'};
labels={'PD','Initial network','Retrained network'};
colors=[s.colors.PD;s.colors.NeuralD;s.colors.retrained];
[fig,tl,ax]=thesis_figure(3,1,'Recovery across 100 matched scenarios',s,visible);
fig.Position(4)=20;maximum=0;xmaximum=0;records=cell(300,1);index=0;
for c=1:3
    recovered5=0;
    for n=1:100
        p=results.scenarios(n);d=p.(names{c});
        use=d.time>=p.last_end-1e-9;
        t=d.time(use)-p.last_end;y=d.angle_deg(use);
        m=evaluate_control_episode(d.time,d.q,p.parameters.q_0, ...
            d.torque_total_Nm,d.derivative_Nm,p.last_end);
        recovered5=recovered5+m.recovered;
        index=index+1;
        records{index}=table(repmat(p.seed,numel(t),1),repmat(string(names{c}),numel(t),1),t,y, ...
            'VariableNames',{'Seed','Controller','RelativeTime_s','PointingError_deg'});
        maximum=max(maximum,max(y));xmaximum=max(xmaximum,max(t));
        % Log display only: retain exact zero samples in the exported data.
        y(y==0)=NaN;
        patch(ax(c),'XData',[t;NaN],'YData',[y;NaN],'FaceColor','none', ...
            'EdgeColor',colors(c,:),'EdgeAlpha',.15,'LineWidth',s.line_width);
    end
    count=nnz(results.per_episode.Recovered & results.per_episode.Controller==names{c});
    title(ax(c),{labels{c};sprintf('$5^\\circ$: %d/100; $0.5^\\circ$: %d/100',recovered5,count)}, ...
        'Interpreter',s.interpreter,'FontSize',s.legend_font);
    set(ax(c),'YScale','log','YTick',10.^(-4:2));
    yline(ax(c),.5,'k--','LineWidth',1.1,'HandleVisibility','off');
    yline(ax(c),5,':','Color',[.35 .35 .35],'LineWidth',1.1,'HandleVisibility','off');
    ylabel(ax(c),'$\theta_e\,[\mathrm{deg}]$','FontSize',s.label_font);
    if c<3,ax(c).XTickLabel=[];end
end
% Fixed lower display bound avoids numerical-zero noise setting the scale.
for c=1:3,ylim(ax(c),[1e-4 10^ceil(log10(maximum))]);xlim(ax(c),[0 xmaximum]);end
linkaxes(ax,'xy');
xlabel(ax(3),'Time since last disturbance end $[\mathrm{s}]$','FontSize',s.label_font);
h=plot(ax(1),NaN,NaN,'Color',[.45 .45 .45],'LineWidth',s.line_width);
ht=plot(ax(1),NaN,NaN,'k--','LineWidth',1.1);
h5=plot(ax(1),NaN,NaN,':','Color',[.35 .35 .35],'LineWidth',1.1);
lg=legend(ax(1),[h ht h5],{'Individual episodes','$0.5^\circ$','$5^\circ$'}, ...
    'Orientation','horizontal','Box','off','Interpreter',s.interpreter,'FontSize',s.legend_font);
lg.Layout.Tile='north';
thesis_export_figure(fig,tl,fullfile(root,'Generated','Thesis_Draft_Figures','RetrainingRecoveryEpisodes'),s);
writetable(vertcat(records{:}),fullfile(root,'Generated','outputs','chapter06','retraining_recovery_traces.csv'));
end
