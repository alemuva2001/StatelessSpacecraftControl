function results = plot_episode_disturbance_torques(episode,visible)
%PLOT_EPISODE_DISTURBANCE_TORQUES Saved rectangular excitation, not control torque.
% addpath('Generated/Graficas_Draft');
% results = plot_episode_disturbance_torques;       % EKF episode 72
% results = plot_episode_disturbance_torques(72,'off');
% Reconstructs the saved p_time/p_val table with flat (previous-value)
% interpolation. Does not run Simulink or draw finite pulses as Dirac impulses.
if nargin<1, episode=72; end
if nargin<2, visible='on'; end
validateattributes(episode,{'numeric'},{'scalar','integer','positive'});
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
files=dir(fullfile(root,'Data_EKF','**',sprintf('ep_%04d_states.mat',episode)));
assert(numel(files)==1,'Expected exactly one saved state file for episode %d.',episode);
source=fullfile(files(1).folder,files(1).name);
d=load(source,'meta','time'); p=d.meta.parameters;
breaks=double(p.p_time(:)); values=double(p.p_val);
assert(size(values,1)==3 && size(values,2)==numel(breaks));
assert(all(diff(breaks)>0) && all(isfinite(values),'all'));
start_time=double(d.time(1)); end_time=double(d.time(end));
assert(breaks(1)<=start_time && breaks(end)>=end_time);
% Include every actual transition. stairs preserves the true 0.1 s widths,
% independently of the simulation's state sample grid.
t=unique([start_time;breaks(breaks>start_time & breaks<end_time);end_time]);
tau=interp1(breaks,values.',t,'previous');
axis_column=strings(0,1); starts=[]; stops=[]; amplitude=[];
axis_names=["x","y","z"];
for j=1:3
    for k=1:numel(breaks)-1
        if values(j,k)~=0 && breaks(k)>=start_time && breaks(k)<end_time
            axis_column(end+1,1)=axis_names(j); %#ok<AGROW>
            starts(end+1,1)=breaks(k); %#ok<AGROW>
            stops(end+1,1)=min(breaks(k+1),end_time); %#ok<AGROW>
            amplitude(end+1,1)=values(j,k); %#ok<AGROW>
        end
    end
end
assert(~isempty(starts),'No nonzero disturbances in this episode.');
pulses=table(axis_column,starts,stops,stops-starts,amplitude*1e3, ...
    'VariableNames',{'axis','start_s','end_s','duration_s','amplitude_mNm'});
assert(all(abs(pulses.duration_s-0.1)<1e-9), ...
    'This figure is intended for the original 0.1 s rectangular pulses.');
s=thesis_plot_style;
[fig,tl,ax]=thesis_figure(3,1,sprintf('Disturbance torques - episode %d',episode),s,visible);
limit=max(abs(values),[],'all')*1e3*1.15;
for j=1:3
    stairs(ax(j),t,tau(:,j)*1e3,'Color',s.colors.components(j,:), ...
        'LineStyle','-','LineWidth',s.line_width);
    yline(ax(j),0,'Color',s.colors.disturbance,'LineWidth',s.axes_width, ...
        'HandleVisibility','off');
    ylabel(ax(j),sprintf('$\\tau_{d,%s}^{\\mathrm{B}}\\,[\\mathrm{mN\\,m}]$',axis_names(j)));
    ylim(ax(j),[-limit limit]);
end
linkaxes(ax(1:3),'x'); xlim(ax(3),[start_time end_time]);
ax(1).XTickLabel=[]; ax(2).XTickLabel=[];
xlabel(ax(3),'Time $[\mathrm{s}]$');
handles=gobjects(3,1);
for j=1:3
    handles(j)=plot(ax(1),NaN,NaN, ...
        'Color',s.colors.components(j,:),'LineStyle','-','LineWidth',s.line_width);
end
lg=legend(ax(1),handles,{'$x$ axis','$y$ axis','$z$ axis'}, ...
    'Orientation','horizontal','Box','off','Interpreter',s.interpreter,'FontSize',s.legend_font);
lg.Layout.Tile='north';
figure_folder=fullfile(root,'Generated','Thesis_Draft_Figures');
base=fullfile(figure_folder,sprintf('DisturbanceTorques_EKF_Episode_%04d',episode));
thesis_export_figure(fig,tl,base,s);
output=fullfile(root,'Generated','outputs','disturbance_torques');
if ~isfolder(output), mkdir(output); end
stem=sprintf('episode_%04d',episode);
writetable(pulses,fullfile(output,[stem '_pulses.csv']));
results=struct('source_file',source,'episode',episode,'time',t,'torque_Nm',tau, ...
    'p_time',breaks,'p_val',values,'pulses',pulses, ...
    'interpolation','Flat / previous-value hold; exact saved breakpoints', ...
    'figure_basename',base);
save(fullfile(output,[stem '_disturbance_data.mat']),'results');
fid=fopen(fullfile(output,[stem '_README.md']),'w'); assert(fid>=0);
cleanup=onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'# Prescribed disturbance torques: episode %d\n\n',episode);
fprintf(fid,'Source: `%s`. This is the saved disturbance table, not the controller torque.\n\n',source);
fprintf(fid,'Original Data_EKF rectangular pulses, with flat interpolation. Duration is 0.1 s, with no visual broadening. Three panels show x/y/z torques over the full saved simulation, all with solid lines and a common vertical scale. Units: mN m.\n\n');
fprintf(fid,'No Simulink rerun or random generation. No smoothing or linear interpolation between pulses. Figure exports: PDF, PNG and FIG in Generated/Thesis_Draft_Figures.\n');
disp(pulses);
fprintf('Figure saved: %s\n',base);
end
