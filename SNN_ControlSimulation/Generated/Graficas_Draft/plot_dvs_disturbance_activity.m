function info=plot_dvs_disturbance_activity(episode,visible)
%PLOT_DVS_DISTURBANCE_ACTIVITY Prescribed disturbance and own-model activity.
% addpath('Generated/Graficas_Draft'); plot_dvs_disturbance_activity(1,'off');
% Uses cached counts from plot_dvs_thesis_results and original saved metadata.
% No simulation, smoothing, time shift, or pulse widening.
if nargin<1,episode=1;end
if nargin<2,visible='on';end
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
cache=fullfile(root,'Generated','outputs','dvs_thesis_figures', ...
    sprintf('episode_%04d_plot_data.mat',episode));
if ~isfile(cache),plot_dvs_thesis_results(episode,'off');end
d=load(cache,'t','own','info'); t=d.t; counts=d.own;
source=d.info.source; loaded=load(source,'meta');p=loaded.meta.parameters;
assert(size(counts,1)==numel(t) && size(counts,2)==2);
assert(all(diff(t)>0) && all(counts>=0,'all'));
breaks=double(p.p_time(:));values=double(p.p_val);
assert(size(values,1)==3 && size(values,2)==numel(breaks) && all(diff(breaks)>0));
last=t(end);
torque_time=unique([0;breaks(breaks>0 & breaks<last);last]);
% Previous-value interpolation preserves the exact saved rectangular widths.
tau=interp1(breaks,values.',torque_time,'previous');
magnitude=vecnorm(tau,2,2)*1e3;
active=any(values~=0,1).';
starts=breaks(active & ~[false;active(1:end-1)]);
starts=starts(starts>=0 & starts<=last);
s=thesis_plot_style;
[fig,tl,ax]=thesis_figure(2,1,sprintf('DVS activity and disturbance onsets - episode %d',episode),s,visible);
fig.Position(4)=11.2;
h1=plot(ax(1),t,counts(:,1),'Color',s.colors.true,'LineWidth',s.line_width);
h2=plot(ax(2),t,counts(:,2),'Color',s.colors.estimated,'LineWidth',s.line_width);
limit=max(counts,[],'all')*1.06;
for j=1:2
    ylabel(ax(j),'Active pixels','FontSize',s.label_font);
    ylim(ax(j),[0 max(1,limit)]);
end
title(ax(1),'\textbf{ON activity}','FontSize',s.label_font);
title(ax(2),'\textbf{OFF activity}','FontSize',s.label_font);
for j=1:2
    for tt=starts.'
        xline(ax(j),tt,s.lines.disturbance,'Color',s.colors.disturbance, ...
            'LineWidth',s.marker_width,'HandleVisibility','off');
    end
    xlim(ax(j),[0 last]);ax(j).XTick=0:20:last;
    if j<2,ax(j).XTickLabel=[];end
end
linkaxes(ax,'x');xlabel(ax(2),'Time $[\mathrm{s}]$','FontSize',s.label_font);
% One shared external legend; dummy handles do not add data to the plot.
lh1=plot(ax(1),NaN,NaN,'Color',s.colors.true,'LineWidth',s.line_width);
lh2=plot(ax(1),NaN,NaN,'Color',s.colors.estimated,'LineWidth',s.line_width);
lm=plot(ax(1),NaN,NaN,s.lines.disturbance,'Color',s.colors.disturbance,'LineWidth',s.marker_width);
lg=legend(ax(1),[lh1 lh2 lm],{'ON','OFF','Disturbance onset'}, ...
    'Orientation','horizontal','Box','off','Interpreter',s.interpreter,'FontSize',s.legend_font);
lg.Layout.Tile='north';
base=fullfile(root,'Generated','Thesis_Draft_Figures','DVS_Disturbance_Activity');
thesis_export_figure(fig,tl,base,s);
info=struct('episode',episode,'source',source, ...
    'selection','First saved Data_DVS episode; same episode as the DVS/V2E comparison.', ...
    'initialization','First sample excluded from ON and OFF counts.', ...
    'event_definition','Number of active pixels per polarity and saved 0.01 s interval; own model only.', ...
    'torque_definition','Euclidean norm of the prescribed three-axis disturbance; excludes controller torque.', ...
    'pulse_rendering','Only dotted onset markers are shown; the torque data are retained for provenance.', ...
    'disturbance_onsets_s',starts, ...
    'interpretation','Temporal association in a closed-loop simulation, not an isolated causal comparison.', ...
    'time_processing','Original timestamps; no smoothing, shifts, or interpolation of event counts.');
out=fullfile(root,'Generated','outputs','dvs_thesis_figures');
save(fullfile(out,sprintf('episode_%04d_disturbance_activity.mat',episode)), ...
    't','counts','torque_time','tau','magnitude','info');
writetable(array2table([torque_time tau*1e3 magnitude], ...
    'VariableNames',{'time_s','tau_x_mNm','tau_y_mNm','tau_z_mNm','tau_norm_mNm'}), ...
    fullfile(out,sprintf('episode_%04d_disturbance_torque.csv',episode)));
fid=fopen(fullfile(out,sprintf('episode_%04d_disturbance_activity.json',episode)),'w');
assert(fid>=0);cleanup=onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(info,PrettyPrint=true));
disp(info);
end
