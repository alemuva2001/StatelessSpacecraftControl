function results = plot_pd_control_results(episode,visible,include_torque)
%PLOT_PD_CONTROL_RESULTS True attitude error and applied total PD+gyro torque.
% addpath('Generated/Graficas_Draft'); results = plot_pd_control_results;
% results = plot_pd_control_results(72,'off');
% results = plot_pd_control_results(72,'off',false); % Update error figure only
% Uses saved Data_EKF states and control signals; no Simulink rerun.
if nargin<1, episode=72; end
if nargin<2, visible='on'; end
if nargin<3, include_torque=true; end
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
files=dir(fullfile(root,'Data_EKF','**',sprintf('ep_%04d_states.mat',episode)));
assert(numel(files)==1,'Expected one saved state file for episode %d.',episode);
source=fullfile(files(1).folder,files(1).name);
d=load(source,'meta','time','time_control','q_sim','angular_error_deg', ...
    'torque_total','torque_applied_p','torque_applied_d');
p=d.meta.parameters;
assert(p.Ideal==0 && p.NeuralP==0 && p.NeuralD==0, ...
    'This plot requires conventional PD with EKF feedback.');
t=double(d.time(:)); tc=double(d.time_control(:));
q=double(d.q_sim); torque=double(d.torque_total);
assert(isequal(size(q),[numel(t) 4]) && isequal(size(torque),[numel(tc) 3]));
assert(all(diff(t)>0) && all(diff(tc)>0) && all(isfinite([q(:);torque(:)])));
decomposition_error=max(abs(torque-d.torque_applied_p-d.torque_applied_d),[],'all');
assert(decomposition_error<1e-10,'Total applied control torque does not match P+gyro plus D.');
% Shortest 3D attitude separation, invariant to quaternion sign.
qunit=q./vecnorm(q,2,2); reference=double(p.q_0(:)); reference=reference/norm(reference);
% q_e = inverse(q_true) Hamilton-product q_reference, scalar first.
qv=qunit(:,2:4); rv=repmat(reference(2:4).',numel(t),1);
q_error=[qunit*reference, ...
    qunit(:,1).*rv-reference(1)*qv-cross(qv,rv,2)];
flip=q_error(:,1)<0;
q_error(flip,:)=-q_error(flip,:); % Shortest-rotation hemisphere for presentation
assert(max(abs(vecnorm(q_error,2,2)-1))<1e-12 && norm(q_error(1,2:4))<1e-12);
half_cos=abs(qunit*reference);
angle=rad2deg(2*acos(min(1,max(0,half_cos))));
assert(max(abs(angle-double(d.angular_error_deg(:))))<1e-5, ...
    'Recomputed reference-attitude angle disagrees with saved episode metrics.');
pt=double(p.p_time(:)); pv=double(p.p_val);
active=any(pv~=0,1).';
starts=pt(active & ~[false;active(1:end-1)] & pt>=t(1) & pt<=t(end));
s=thesis_plot_style;
figure_folder=fullfile(root,'Generated','Thesis_Draft_Figures');
[fig,tl,ax]=thesis_figure(4,1,sprintf('PD attitude error - episode %d',episode),s,visible);
names='xyz'; component_limit=max(abs(q_error(:,2:4)),[],'all')*1.1;
for j=1:3
    h=plot(ax(j),t,q_error(:,j+1),'Color',s.colors.true,'LineWidth',s.line_width);
    yline(ax(j),0,'Color',s.colors.disturbance,'LineWidth',s.axes_width,'HandleVisibility','off');
    ylabel(ax(j),sprintf('$q_{e,%c}$',names(j)));
    ylim(ax(j),[-component_limit component_limit]);
    ax(j).XTickLabel=[];
    if j==1, first=h; end
end
plot(ax(4),t,angle,'Color',s.colors.true,'LineWidth',s.line_width);
ylim(ax(4),[0 max(angle)*1.1]); ylabel(ax(4),'$\theta_e\,[\mathrm{deg}]$');
for j=1:4, onset_lines(ax(j),starts,s); end
marker=plot(ax(1),NaN,NaN,s.lines.disturbance,'Color',s.colors.disturbance,'LineWidth',s.marker_width);
linkaxes(ax,'x'); xlim(ax(end),[t(1) t(end)]);
xlabel(ax(end),'Time $[\mathrm{s}]$');
lg=legend(ax(1),[first marker],{'Attitude error','Disturbance onset'}, ...
    'Orientation','horizontal','Box','off','Interpreter',s.interpreter,'FontSize',s.legend_font);
lg.Layout.Tile='north';
thesis_export_figure(fig,tl,fullfile(figure_folder,'PD_PointingError'),s);
if include_torque
[fig,tl,ax]=thesis_figure(3,1,sprintf('PD applied control torque - episode %d',episode),s,visible);
names='xyz'; handles=gobjects(4,1);
limit=max(abs(torque),[],'all')*1e3*1.1;
for j=1:3
    stairs(ax(j),tc,torque(:,j)*1e3,'Color',s.colors.components(j,:), ...
        'LineStyle','-','LineWidth',s.line_width);
    onset_lines(ax(j),starts,s);
    yline(ax(j),0,'Color',s.colors.disturbance,'LineWidth',s.axes_width,'HandleVisibility','off');
    ylabel(ax(j),sprintf('$\\tau_{c,%c}^{\\mathrm{B}}\\,[\\mathrm{mN\\,m}]$',names(j)));
    ylim(ax(j),[-limit limit]); xlim(ax(j),[tc(1) tc(end)]);
    if j<3, ax(j).XTickLabel=[]; end
    handles(j)=plot(ax(1),NaN,NaN,'-','Color',s.colors.components(j,:),'LineWidth',s.line_width);
end
handles(4)=plot(ax(1),NaN,NaN,s.lines.disturbance,'Color',s.colors.disturbance,'LineWidth',s.marker_width);
linkaxes(ax,'x'); xlabel(ax(end),'Time $[\mathrm{s}]$');
lg=legend(ax(1),handles,{'$x$ axis','$y$ axis','$z$ axis','Disturbance onset'}, ...
    'Orientation','horizontal','Box','off','Interpreter',s.interpreter,'FontSize',s.legend_font);
lg.Layout.Tile='north';
thesis_export_figure(fig,tl,fullfile(figure_folder,'PD_ControlTorque'),s);
end
output=fullfile(root,'Generated','outputs','pd_control_results');
if ~isfolder(output), mkdir(output); end
results=struct('episode',episode,'source',source,'time',t,'time_control',tc, ...
    'attitude_error_deg',angle,'true_attitude_error_quaternion',q_error, ...
    'error_quaternion_sign_flips',nnz(flip),'reference_quaternion',reference, ...
    'control_torque_Nm',torque,'disturbance_start_s',starts, ...
    'max_torque_decomposition_error',decomposition_error, ...
    'peak_attitude_error_deg',max(angle),'final_attitude_error_deg',angle(end), ...
    'max_abs_control_torque_mNm',max(abs(torque),[],1)*1e3, ...
    'angle_definition','2 acos(abs(dot(unit q_true, unit q_initial))); shortest full-attitude angle, not an optical-axis-only error', ...
    'torque_definition','Saved torque_total: applied proportional plus gyroscopic branch plus derivative branch; excludes prescribed disturbance torque');
save(fullfile(output,sprintf('episode_%04d_control_results.mat',episode)),'results');
writetable(table(t,q_error(:,2),q_error(:,3),q_error(:,4),angle, ...
    'VariableNames',{'time_s','q_error_x','q_error_y','q_error_z','attitude_error_deg'}), ...
    fullfile(output,sprintf('episode_%04d_attitude_error.csv',episode)));
writetable(array2table([tc torque*1e3],'VariableNames', ...
    {'time_s','torque_x_mNm','torque_y_mNm','torque_z_mNm'}), ...
    fullfile(output,sprintf('episode_%04d_control_torque.csv',episode)));
fid=fopen(fullfile(output,'README.md'),'w'); assert(fid>=0);
cleanup=onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'# Conventional PD results: episode %d\n\nSource: `%s`.\n\n',episode,source);
fprintf(fid,'PD_PointingError has four panels: the three dimensionless vector components of q_e = inverse(q_true) Hamilton-product q_initial, followed by the shortest full-attitude rotation angle in degrees. The error quaternion uses the nonnegative scalar hemisphere for presentation. This is computed from true attitude, not the EKF estimate or q_error_control. The angle is checked against the saved angular_error_deg signal.\n\n');
fprintf(fid,'PD_ControlTorque uses saved torque_total, checked against torque_applied_p + torque_applied_d. This includes PD and gyroscopic compensation and excludes prescribed disturbance torque. The legacy torque_pid field is D-only and is not used. Units: mN m. A staircase represents the sampled control torque, without smoothing.\n\n');
fprintf(fid,'Both figures mark disturbance onsets, use physical saved timestamps and the shared thesis style (17 cm, 14/16/14 pt). Insert at full text width to preserve font sizes; shrinking to 0.5 linewidth also halves text size.\n\n');
fprintf(fid,'Peak attitude error: %.10g deg. Final attitude error: %.10g deg.\n\n',max(angle),angle(end));
fprintf(fid,'Run: addpath(''Generated/Graficas_Draft''); results = plot_pd_control_results(%d);\n',episode);
fprintf('Episode %d: peak error %.6g deg; final error %.6g deg.\n',episode,max(angle),angle(end));
fprintf('Maximum absolute applied control torque [mN m]: %s\n',mat2str(results.max_abs_control_torque_mNm,6));
end

function onset_lines(ax,starts,s)
for instant=starts.'
    xline(ax,instant,s.lines.disturbance,'Color',s.colors.disturbance, ...
        'LineWidth',s.marker_width,'HandleVisibility','off');
end
end
