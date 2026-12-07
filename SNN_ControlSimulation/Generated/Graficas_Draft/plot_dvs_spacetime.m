function plot_dvs_spacetime(on,off,end_time,episode,visible)
%PLOT_DVS_SPACETIME Full saved cloud; time increases towards screen right.
% Cached regeneration:
% d=load('Generated/outputs/dvs_thesis_figures/episode_0001_plot_data.mat');
% plot_dvs_spacetime(d.on,d.off,d.t(end),1,'off');
if nargin<5,visible='on';end
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
s=thesis_plot_style;
on_color=[0 0 1];off_color=[1 0 0]; % Match the supplied example.
[fig,tl,axes_handles]=thesis_figure(1,1,sprintf('DVS space-time activity - episode %d',episode),s,visible);
fig.Position(4)=10.6;ax=axes_handles(1);
plot3(ax,on(:,1),on(:,2),on(:,3),'.','Color',on_color,'MarkerSize',2,'LineStyle','none');
plot3(ax,off(:,1),off(:,2),off(:,3),'.','Color',off_color,'MarkerSize',2,'LineStyle','none');
% Elongated space-time volume and oblique elevation, keeping increasing time
% directed rightwards. Image row v still increases downwards.
set(ax,'XDir','normal','YDir','normal','ZDir','reverse', ...
    'XLim',[0 end_time],'YLim',[1 256],'ZLim',[1 256], ...
    'XTick',0:30:end_time,'YTick',[64 128 192],'ZTick',[1 128 256], ...
    'Projection','orthographic');
view(ax,[-40 28]);pbaspect(ax,[3.8 1 1]);
xlabel(ax,'Time $[\mathrm{s}]$','FontSize',s.label_font);
ylabel(ax,'$u\,[\mathrm{px}]$','FontSize',s.label_font);
zlabel(ax,'$v\,[\mathrm{px}]$','FontSize',s.label_font,'Interpreter',s.interpreter);
h1=plot3(ax,NaN,NaN,NaN,'.','Color',on_color,'MarkerSize',12,'LineStyle','none');
h2=plot3(ax,NaN,NaN,NaN,'.','Color',off_color,'MarkerSize',12,'LineStyle','none');
lg=legend(ax,[h1 h2],{'ON','OFF'},'Orientation','horizontal','Box','off', ...
    'Interpreter',s.interpreter,'FontSize',s.legend_font);lg.Layout.Tile='north';
thesis_export_figure(fig,tl,fullfile(root,'Generated','Thesis_Draft_Figures','DVS_Events_SpaceTime'),s);
end
