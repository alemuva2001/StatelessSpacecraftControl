function info=plot_ch06_firing_torque(results,visible)
%PLOT_CH06_FIRING_TORQUE Temporal relation between firing and generated D.
% Total spikes per input = f_l * number of units * four internal steps.
% Linear count axis; initialization before 1 s is omitted from display only.
if nargin<2,visible='on';end
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
out=fullfile(root,'Generated','outputs','chapter06');
if nargin<1 || isempty(results)
    loaded=load(fullfile(out,'representative_episode.mat'),'results');results=loaded.results;
end
p=results.scenarios(results.representative_index);d=p.Final;
t=d.time(:); firing=d.activity(:,6:8);torque=d.derivative_Nm*1e3;
assert(isequal(size(firing),[numel(t) 3]) && isequal(size(torque),size(firing)));
assert(all(isfinite([firing(:);torque(:)])) && all(firing>=0 & firing<=1,'all'));
assert(p.parameters.W==256 && p.parameters.H==256,'Check layer dimensions for another input resolution.');
layer_units=[8*256*256,16*128*128,32*64*64];internal_steps=4;
spike_count=firing.*(internal_steps*layer_units);
assert(max(abs(spike_count-round(spike_count)),[],'all')<1e-6, ...
    'Saved mean firing fractions do not reconstruct integer spike counts.');
spike_count=round(spike_count);
firing_display_start_s=1;
firing_display_mask=t>=firing_display_start_s;
assert(any(firing_display_mask));
% Check against the saved unclipped output. Clipping, if present, is explicit.
raw=d.activity(:,9:11)*1e3;clipped=logical(d.activity(:,12));
assert(max(abs(raw(~clipped,:)-torque(~clipped,:)),[],'all')<1e-8);
s=thesis_plot_style;layer_colors=s.colors.layers;torque_colors=s.colors.torque_components;
layer_lines={'-','--','-.'};
[fig,tl,ax]=thesis_figure(2,1,sprintf('Neural firing and torque - seed %d',p.seed),s,visible);
fig.Position(4)=12;
handles=gobjects(1,7);
for j=1:3
    handles(j)=plot(ax(1),t(firing_display_mask),spike_count(firing_display_mask,j),layer_lines{j}, ...
        'Color',layer_colors(j,:),'LineWidth',s.line_width);
    handles(j+3)=stairs(ax(2),t,torque(:,j),'Color',torque_colors(j,:),'LineWidth',s.line_width);
end
set(ax(1),'YScale','linear');ylim(ax(1),[0 max(1,1.1*max(spike_count(firing_display_mask,:),[],'all'))]);
ylabel(ax(1),'Spikes per input','FontSize',s.label_font);
ylabel(ax(2),'$\tau_D\,[\mathrm{mN\,m}]$','FontSize',s.label_font);
limit=max(1e-6,1.1*max(abs(torque),[],'all'));ylim(ax(2),[-limit limit]);
onsets=unique(p.parameters.excitation_info.start_times(:));
for k=1:2
    xlim(ax(k),[t(1) t(end)]);ax(k).XTick=0:20:t(end);
    for instant=onsets.'
        xline(ax(k),instant,s.lines.disturbance,'Color',s.colors.disturbance, ...
            'LineWidth',s.marker_width,'HandleVisibility','off');
    end
end
ax(1).XTickLabel=[];linkaxes(ax,'x');xlabel(ax(2),'Time $[\mathrm{s}]$','FontSize',s.label_font);
handles(7)=plot(ax(1),NaN,NaN,s.lines.disturbance,'Color',s.colors.disturbance,'LineWidth',s.marker_width);
lg=legend(ax(1),handles,{'$L_1$','$L_2$','$L_3$','$\tau_{D,x}$','$\tau_{D,y}$','$\tau_{D,z}$','Disturbance onset'}, ...
    'NumColumns',3,'Orientation','horizontal','Box','off','Interpreter',s.interpreter,'FontSize',s.legend_font);
lg.Layout.Tile='north';
thesis_export_figure(fig,tl,fullfile(root,'Generated','Thesis_Draft_Figures','NeuralFiringAndTorque'),s);
info=struct('seed',p.seed,'time_s',t,'mean_spike_fraction',firing,'generated_D_torque_mNm',torque, ...
    'spike_count_per_input',spike_count,'units_per_layer',layer_units,'internal_steps',internal_steps, ...
    'firing_display_start_s',firing_display_start_s,'firing_display_mask',firing_display_mask, ...
    'raw_network_D_torque_mNm',raw,'clipped',clipped,'disturbance_onsets_s',onsets, ...
    'description','Same final-network trajectory and physical timestamps. Total spikes per input=f_l*units*4 internal steps; repeated firing by one unit contributes repeatedly. Linear count axis; initialization samples t<1 s omitted from firing display and axis scaling only, retained in raw exports. Full torque trace shown. Torque is the generated derivative action used by the controller, not total P+D+gyro torque.');
save(fullfile(out,'neural_firing_and_torque.mat'),'info');
writetable(array2table([t spike_count firing torque], ...
    'VariableNames',{'time_s','spikes_layer1','spikes_layer2','spikes_layer3', ...
    'f_layer1','f_layer2','f_layer3','D_x_mNm','D_y_mNm','D_z_mNm'}), ...
    fullfile(out,'neural_firing_and_torque.csv'));
fprintf('Saved two-panel firing/torque figure for seed %d (%d clipped samples).\n',p.seed,nnz(clipped));
end
