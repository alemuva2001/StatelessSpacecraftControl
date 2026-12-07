function info=plot_neurald_torque_prediction(visible)
%PLOT_NEURALD_TORQUE_PREDICTION Offline teacher versus neural torque, 3 axes.
% Generate data with generate_neurald_torque_prediction.py before calling.
if nargin<1,visible='on';end
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
out=fullfile(root,'Generated','outputs','neurald_torque_prediction');
d=load(fullfile(out,'prediction.mat'));info=jsondecode(fileread(fullfile(out,'manifest.json')));
assert(strcmp(info.trajectory_controller,'PD') && info.NeuralD==0 && info.NeuralP==0, ...
    'This observer comparison requires PD-controlled trajectories, not NeuralD control.');
assert(strcmp(info.weights_sha256,'1d520d90a46b6e0675ebbb2813efcb93aea113b75de6e20bdf60ab0cd052af52'), ...
    'This thesis figure requires the original IAC weights. Regenerate its data.');
assert(strcmp(info.normalization_sha256,'cd938f6809ce31345ef2aa8c5d5863fa79cb99ae445617bfb5c8283b66c76aad'), ...
    'This thesis figure requires original IAC normalization.');
t=double(d.time(:));target=double(d.target_Nm)*1e3;prediction=double(d.prediction_Nm)*1e3;
assert(isequal(size(target),[numel(t) 3]) && isequal(size(prediction),size(target)));
assert(all(isfinite([target(:);prediction(:)])) && all(diff(t)>0));
s=thesis_plot_style;
[fig,tl,ax]=thesis_figure(3,1,sprintf('IAC NeuralD observer on PD trajectory - episode %d',d.episode),s,visible);
fig.Position(4)=14.4;
names='xyz';limit=max(abs([target(:);prediction(:)]))*1.08;
for j=1:3
    h1=plot(ax(j),t,target(:,j),s.lines.true,'Color',s.colors.true,'LineWidth',s.line_width);
    h2=plot(ax(j),t,prediction(:,j),s.lines.estimated,'Color',s.colors.estimated,'LineWidth',s.line_width);
    for ts=d.disturbance_onsets_s(:).'
        xline(ax(j),ts,s.lines.disturbance,'Color',s.colors.disturbance,'LineWidth',s.marker_width,'HandleVisibility','off');
    end
    ylabel(ax(j),sprintf('$\\tau_{D,%c}\\,[\\mathrm{mN\\,m}]$',names(j)),'FontSize',s.label_font);
    xlim(ax(j),[t(1) t(end)]);ylim(ax(j),[-limit limit]);ax(j).XTick=0:20:t(end);
    if j<3,ax(j).XTickLabel=[];end
    if j==1
        hm=plot(ax(j),NaN,NaN,s.lines.disturbance,'Color',s.colors.disturbance,'LineWidth',s.marker_width);
        handles=[h1 h2 hm];
    end
end
linkaxes(ax,'x');xlabel(ax(3),'Time $[\mathrm{s}]$','FontSize',s.label_font);
lg=legend(ax(1),handles,{'PD target','NeuralD observer','Disturbance onset'}, ...
    'Orientation','horizontal','Box','off','Interpreter',s.interpreter,'FontSize',s.legend_font);
lg.Layout.Tile='north';
thesis_export_figure(fig,tl,fullfile(root,'Generated','Thesis_Draft_Figures','NeuralD_TorquePrediction'),s);
end
