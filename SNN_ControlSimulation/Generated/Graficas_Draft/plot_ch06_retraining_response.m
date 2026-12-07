function plot_ch06_retraining_response(results,visible,figure_folder)
%PLOT_CH06_RETRAINING_RESPONSE Matched true pointing error and applied D.
if nargin<2,visible='on';end
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
if nargin<3,figure_folder=fullfile(root,'Generated','Thesis_Draft_Figures');end
p=results.scenarios(results.representative_index);
names={'PD','Initial','Final'};s=thesis_plot_style;
colors=[s.colors.PD;s.colors.NeuralD;s.colors.retrained];lines={'-','--','-.'};
[fig,tl,ax]=thesis_figure(4,1,sprintf('Three-controller comparison - seed %d',p.seed),s,visible);
handles=gobjects(1,3); torque_limit=0;angle_limit=0;
for c=1:3
    d=p.(names{c});
    handles(c)=plot(ax(1),d.time,d.angle_deg,lines{c},'Color',colors(c,:),'LineWidth',s.line_width);
    angle_limit=max(angle_limit,max(d.angle_deg));
    torque_limit=max(torque_limit,max(abs(d.derivative_Nm),[],'all')*1e3);
    for j=1:3
        stairs(ax(j+1),d.time,d.derivative_Nm(:,j)*1e3,lines{c},'Color',colors(c,:),'LineWidth',s.line_width);
    end
end
ylabel(ax(1),'$\theta_e\,[\mathrm{deg}]$','FontSize',s.label_font);ylim(ax(1),[0 max(1e-6,1.1*angle_limit)]);
components='xyz';
for j=1:3
    ylabel(ax(j+1),sprintf('$\\tau_{D,%c}\\,[\\mathrm{mN\\,m}]$',components(j)),'FontSize',s.label_font);
    ylim(ax(j+1),[-1 1]*max(1e-6,1.1*torque_limit));
end
onsets=unique(p.parameters.excitation_info.start_times(:));
for j=1:4
    xlim(ax(j),[0 120]);ax(j).XTick=0:20:120;
    if j<4,ax(j).XTickLabel=[];end
    for time=onsets.'
        xline(ax(j),time,s.lines.disturbance,'Color',s.colors.disturbance,'LineWidth',s.marker_width,'HandleVisibility','off');
    end
end
marker=plot(ax(1),NaN,NaN,s.lines.disturbance,'Color',s.colors.disturbance,'LineWidth',s.marker_width);
lg=legend(ax(1),[handles marker],{'PD','Initial','Final','Disturbance onset'}, ...
    'Orientation','horizontal','Box','off','Interpreter',s.interpreter,'FontSize',s.legend_font);lg.Layout.Tile='north';
linkaxes(ax,'x');xlabel(ax(4),'Time $[\mathrm{s}]$','FontSize',s.label_font);
thesis_export_figure(fig,tl,fullfile(figure_folder,'RetrainingResponse'),s);
end
