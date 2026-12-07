function results=plot_ch06_disturbance_profiles(visible)
%PLOT_CH06_DISTURBANCE_PROFILES Six actual ZOH excitation-generator profiles.
% Illustrative parameters, not a new spacecraft/control experiment.
if nargin<1,visible='on';end
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root,'Simulation'));
out=fullfile(root,'Generated','outputs','chapter06');
if ~isfolder(out),mkdir(out);end
families={'impulse','long_pulse','smooth_pulse','double_pulse','oscillatory','damped_sine'};
labels={'Short rectangular pulse','Long rectangular pulse','Smooth pulse', ...
    'Double pulse','Oscillatory burst','Damped sinusoid'};
dt=.1; amplitude=1e-3; onset=1; reference_duration=.1;
s=thesis_plot_style;
[fig,tl,ax]=thesis_figure(3,2,'Normalized disturbance profile families',s,visible);
fig.Position(4)=16;
profiles=cell(1,numel(families)); statistics=cell(1,numel(families));
for k=1:numel(families)
    [time,torque,info]=generate_excitation_profiles(onset,repmat(amplitude,3,1), ...
        dt,families{k},40,false,struct('vary_parameters',false,'recovery_margin',30));
    time=time(:); signal=torque(1,:).';
    impulse=sum(abs(signal(1:end-1)).*diff(time));
    assert(abs(impulse-amplitude*reference_duration)<1e-12);
    profiles{k}=struct('family',families{k},'time_s',time,'torque_Nm',signal,'generator_info',info);
    statistics{k}=struct('Family',string(families{k}),'ReferenceAmplitude_mNm',amplitude*1e3, ...
        'AbsoluteImpulse_Nms',impulse,'PeakAbsoluteTorque_mNm',max(abs(signal))*1e3, ...
        'Duration_s',info.durations(1)); %#ok<AGROW>
    stairs(ax(k),time,signal*1e3,'Color',s.colors.PD,'LineWidth',s.line_width);
    xlim(ax(k),[0 7]); ylim(ax(k),[-.6 1.1]); ax(k).XTick=0:2:6;
    text(ax(k),.97,.91,labels{k},'Units','normalized','HorizontalAlignment','right', ...
        'VerticalAlignment','top','FontSize',s.legend_font,'Interpreter',s.interpreter);
    % Shared labels preserve the standard font profile in the narrow panels.
    if k<=4,ax(k).XTickLabel=[];end
end
xlabel(tl,'Time $[\mathrm{s}]$','Interpreter',s.interpreter,'FontSize',s.label_font);
ylabel(tl,'Disturbance torque $[\mathrm{mN\,m}]$','Interpreter',s.interpreter,'FontSize',s.label_font);
thesis_export_figure(fig,tl,fullfile(root,'Generated','Thesis_Draft_Figures','GeneralizationDisturbances'),s);
results=struct('profiles',[profiles{:}],'statistics',struct2table([statistics{:}]),'dt_s',dt, ...
    'reference_duration_s',reference_duration,'onset_s',onset, ...
    'description','Illustrative generator settings: reference amplitude 1 mN m; long/smooth 1 s; oscillatory 1 Hz/two cycles; damped 1 Hz/tau=1 s. Actual campaign profile parameters can vary.');
save(fullfile(out,'disturbance_profiles.mat'),'results');
writetable(results.statistics,fullfile(out,'disturbance_profile_statistics.csv'));
disp(results.statistics);
end
