function results = verify_spacecraft_model(options)
%VERIFY_SPACECRAFT_MODEL Torque-free verification of the actual Simulink plant.
%   addpath('Generated/Graficas_Draft'); results = verify_spacecraft_model;
%   results = verify_spacecraft_model(struct('Visible','off'));
%
% Copies Model/Attitude Dynamics into an isolated harness, without editing
% Model.slx or executing its full-system InitFcn (Python, sensors and SNN).
% The copied dynamics/kinematics and normalization wiring remain unchanged.
% Saves raw states, settings, diagnostics, a reusable harness and thesis plots.
% Figures: Generated/Thesis_Draft_Figures. Data: Generated/outputs/model_verification.
% Options: Inertia, InitialQuaternion (scalar first), InitialAngularVelocity,
% Duration, Step, RefineStep, RelativeTolerance, Visible, OutputDir.
if nargin<1, options=struct(); end
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
defaults=struct('Inertia',diag([0.004 0.006 0.008]), ...
    'InitialQuaternion',[0.9;0.1;-0.2;0.3]/sqrt(0.95), ...
    'InitialAngularVelocity',[0.1;0.15;0.2], ...
    'Duration',120,'Step',0.1,'RefineStep',true, ...
    'RelativeTolerance',1e-6,'Visible','on', ...
    'OutputDir',fullfile(root,'Generated','outputs','model_verification'));
assert(isstruct(options)&&isscalar(options),'Options must be a scalar struct.');
unknown=setdiff(fieldnames(options),fieldnames(defaults));
assert(isempty(unknown),'Unknown option: %s',strjoin(unknown,', '));
names=fieldnames(options);
for k=1:numel(names), defaults.(names{k})=options.(names{k}); end
o=defaults;
validateattributes(o.Inertia,{'double'},{'size',[3 3],'real','finite'});
assert(norm(o.Inertia-o.Inertia.','fro')<1e-14 && all(eig(o.Inertia)>0), ...
    'Inertia must be symmetric positive definite.');
assert(max(eig(o.Inertia))<=sum(eig(o.Inertia))/2+eps, ...
    'Principal moments must satisfy the physical triangle inequality.');
validateattributes(o.InitialQuaternion,{'double'},{'numel',4,'real','finite'});
assert(abs(norm(o.InitialQuaternion)-1)<1e-12,'Initial quaternion must have unit norm.');
validateattributes(o.InitialAngularVelocity,{'double'},{'numel',3,'real','finite'});
assert(norm(o.InitialAngularVelocity)>0,'Use a nonzero initial angular velocity.');
validateattributes(o.Duration,{'double'},{'scalar','finite','positive'});
validateattributes(o.Step,{'double'},{'scalar','finite','positive'});
validateattributes(o.RelativeTolerance,{'double'},{'scalar','finite','positive'});
assert(abs(o.Duration/o.Step-round(o.Duration/o.Step))<1e-9, ...
    'Duration must be a multiple of Step.');
o.InitialQuaternion=o.InitialQuaternion(:);
o.InitialAngularVelocity=o.InitialAngularVelocity(:);
if ~isfolder(o.OutputDir), mkdir(o.OutputDir); end
figure_dir=fullfile(root,'Generated','Thesis_Draft_Figures');
if ~isfolder(figure_dir), mkdir(figure_dir); end
source_file=fullfile(root,'Simulation','Model.slx');
previous_path=path;
path_cleanup=onCleanup(@() path(previous_path)); %#ok<NASGU>
addpath(fullfile(root,'Simulation'),'-begin');
source_was_loaded=bdIsLoaded('Model');
load_system(source_file);
source_cleanup=onCleanup(@() close_source(source_was_loaded)); %#ok<NASGU>
assert(strcmp(get_param('Model','FileName'),source_file), ...
    'A different Model.slx is loaded; close it before running this verification.');
assert(strcmp(get_param('Model','Dirty'),'off'), ...
    'Save or discard existing Model edits before verifying the on-disk model.');
harness='TorqueFreeVerification';
assert(~bdIsLoaded(harness),'Close the existing TorqueFreeVerification harness first.');
new_system(harness);
harness_cleanup=onCleanup(@() close_system(harness,0)); %#ok<NASGU>
plant=[harness '/Attitude Dynamics'];
add_block('Model/Attitude Dynamics',plant,'Position',[210 80 400 190]);
add_block('simulink/Sources/Constant',[harness '/Zero torque'], ...
    'Value','zeros(3,1)','SampleTime','0','Position',[40 110 110 140]);
add_line(harness,'Zero torque/1','Attitude Dynamics/1');
add_log(harness,'Omega','omega_body','Attitude Dynamics/1',[480 80 590 110]);
add_log(harness,'Quaternion','quaternion_attitude','Attitude Dynamics/2',[480 150 590 180]);
add_log(harness,'Torque','torque_body','Zero torque/1',[210 240 320 270]);
% Follow the actual q output wiring, not a hard-coded normalization block name.
q_port=get_param([plant '/q'],'PortHandles');
q_line=get_param(q_port.Inport,'Line');
normalizer=get_param(q_line,'SrcBlockHandle');
assert(strcmp(get_param(normalizer,'ReferenceBlock'),'vrlib/Utilities/Normalize Vector'), ...
    'The attitude output must come directly from the model normalization block.');
normalizer_ports=get_param(normalizer,'PortHandles');
raw_line=get_param(normalizer_ports.Inport,'Line');
raw_source=get_param(raw_line,'SrcPortHandle');
assert(strcmp(get_param(get_param(raw_source,'Parent'),'BlockType'),'Integrator'), ...
    'Expected the original continuous integrator before normalization.');
% Observe the internal state independently without changing its connections.
add_block('simulink/Sinks/To Workspace',[plant '/Raw quaternion log'], ...
    'VariableName','quaternion_raw','SaveFormat','Timeseries', ...
    'MaxDataPoints','inf','SampleTime','0','Position',[750 540 875 570]);
raw_sink=get_param([plant '/Raw quaternion log'],'PortHandles');
add_line(plant,raw_source,raw_sink.Inport,'autorouting','on');
workspace=get_param(harness,'ModelWorkspace');
assignin(workspace,'I',o.Inertia);
assignin(workspace,'q_0',o.InitialQuaternion);
assignin(workspace,'w_0',o.InitialAngularVelocity);
assignin(workspace,'dt_control',o.Step);
set_param(harness,'SolverType','Fixed-step','Solver','ode4', ...
    'FixedStep',num2str(o.Step,17),'StartTime','0', ...
    'StopTime',num2str(o.Duration,17),'ReturnWorkspaceOutputs','on', ...
    'SaveTime','on','TimeSaveName','tout','SignalLogging','off');
% Keep generated compilation files out of the source directory.
filegen=Simulink.fileGenControl('getConfig');
filegen_cleanup=onCleanup(@() Simulink.fileGenControl('setConfig','config',filegen)); %#ok<NASGU>
Simulink.fileGenControl('set','CacheFolder',fullfile(o.OutputDir,'cache'), ...
    'CodeGenFolder',fullfile(o.OutputDir,'codegen'),'createDir',true);
save_system(harness,fullfile(o.OutputDir,'TorqueFreeVerification.slx'));
fprintf('Torque-free test: original plant, ode4, dt=%.4g s, T=%.4g s.\n',o.Step,o.Duration);
nominal=run_case(harness,o);
summary=case_summary(nominal,o.Step,o.RelativeTolerance);
refined=[];
if o.RefineStep
    assignin(workspace,'dt_control',o.Step/2);
    set_param(harness,'FixedStep',num2str(o.Step/2,17));
    refined=run_case(harness,o);
    summary=[summary;case_summary(refined,o.Step/2,o.RelativeTolerance)];
end
writetable(summary,fullfile(o.OutputDir,'verification_summary.csv'));
results=struct('settings',o,'figure_directory',figure_dir,'nominal',nominal,'refined',refined, ...
    'summary',summary,'matlab_version',version,'source_file',source_file);
save(fullfile(o.OutputDir,'verification_data.mat'),'results');
style=thesis_plot_style;
make_plots(nominal,style,o.Visible,figure_dir);
write_notes(results,fullfile(o.OutputDir,'VERIFICATION.md'));
disp(summary);
if ~all(summary.within_tolerance)
    warning('ThesisVerification:Tolerance', ...
        'At least one diagnostic exceeds the declared tolerance. Inspect the summary; do not claim verification passed.');
end
fprintf('Results saved to %s\n',o.OutputDir);
end

function add_log(model,name,variable,source,position)
add_block('simulink/Sinks/To Workspace',[model '/' name], ...
    'VariableName',variable,'SaveFormat','Timeseries', ...
    'MaxDataPoints','inf','SampleTime','0','Position',position);
add_line(model,source,[name '/1'],'autorouting','on');
end

function close_source(was_loaded)
if ~was_loaded && bdIsLoaded('Model'), close_system('Model',0); end
end

function d=run_case(harness,o)
out=sim(harness);
w=out.get('omega_body'); q=out.get('quaternion_attitude'); tau=out.get('torque_body');
qr=out.get('quaternion_raw');
d.time=w.Time(:); d.omega_body=reshape(w.Data,[],3);
d.quaternion_attitude=reshape(q.Data,[],4);
d.torque_body=reshape(tau.Data,[],3);
d.quaternion_raw=reshape(qr.Data,[],4);
assert(isequal(w.Time,q.Time)&&isequal(w.Time,tau.Time)&&isequal(w.Time,qr.Time), ...
    'Logged signals must have identical physical timestamps.');
assert(size(d.quaternion_raw,1)==numel(d.time) && ...
    all(isfinite([d.omega_body d.quaternion_raw d.quaternion_attitude]),'all'), ...
    'Incomplete or nonfinite plant state.');
assert(d.time(end)>=o.Duration-1e-10,'Simulation ended prematurely.');
assert(all(d.torque_body==0,'all'),'Torque-free test received a nonzero torque.');
d.quaternion_norm=vecnorm(d.quaternion_attitude,2,2);
d.quaternion_raw_norm=vecnorm(d.quaternion_raw,2,2);
% R_B^W from the scalar-first Hamilton convention used by plant Omega.
% Use the model output directly. No postprocessing normalization is applied.
unit=d.quaternion_attitude;
d.angular_momentum_body=(o.Inertia*d.omega_body.').';
d.angular_momentum_inertial=zeros(size(d.angular_momentum_body));
for k=1:numel(d.time)
    a=unit(k,1); v=unit(k,2:4).';
    skew=[0 -v(3) v(2);v(3) 0 -v(1);-v(2) v(1) 0];
    R=(a*a-v.'*v)*eye(3)+2*(v*v.')+2*a*skew;
    d.angular_momentum_inertial(k,:)=(R*d.angular_momentum_body(k,:).').';
end
d.angular_momentum_norm=vecnorm(d.angular_momentum_body,2,2);
d.rotational_energy=0.5*sum(d.omega_body.*d.angular_momentum_body,2);
d.momentum_vector_relative_error=vecnorm( ...
    d.angular_momentum_inertial-d.angular_momentum_inertial(1,:),2,2) ...
    /norm(d.angular_momentum_inertial(1,:));
d.momentum_norm_relative_error= ...
    (d.angular_momentum_norm-d.angular_momentum_norm(1))/d.angular_momentum_norm(1);
d.energy_relative_error= ...
    (d.rotational_energy-d.rotational_energy(1))/d.rotational_energy(1);
d.quaternion_norm_error=d.quaternion_norm-1;
d.quaternion_raw_norm_error=d.quaternion_raw_norm-1;
end

function t=case_summary(d,step,tolerance)
values=[max(d.momentum_vector_relative_error), ...
    max(abs(d.momentum_norm_relative_error)),max(abs(d.energy_relative_error)), ...
    max(abs(d.quaternion_norm_error)), ...
    max(abs(d.quaternion_raw_norm_error))];
t=table(step,values(1),values(2),values(3),values(4),values(5), ...
    max(vecnorm(d.torque_body,2,2)),tolerance,all(values(1:4)<=tolerance), ...
    'VariableNames',{'step_s','max_relative_h_vector_error','max_relative_h_norm_error', ...
    'max_relative_energy_error','max_output_quaternion_norm_error', ...
    'max_raw_quaternion_norm_error','max_applied_torque_Nm', ...
    'declared_tolerance','within_tolerance'});
end

function make_plots(d,s,visible,folder)
[fig,tl,ax]=thesis_figure(4,1,'Torque-free angular momentum',s,visible);
labels={'$h_x^{\mathrm{W}}\,[\mathrm{N\,m\,s}]$', ...
    '$h_y^{\mathrm{W}}\,[\mathrm{N\,m\,s}]$', ...
    '$h_z^{\mathrm{W}}\,[\mathrm{N\,m\,s}]$','$\|\mathbf{h}\|\,[\mathrm{N\,m\,s}]$'};
values=[d.angular_momentum_inertial d.angular_momentum_norm];
for j=1:4
    hp=plot(ax(j),d.time,values(:,j),'Color',s.colors.true,'LineWidth',s.line_width);
    hr=yline(ax(j),values(1,j),'--','Color',s.colors.disturbance,'LineWidth',s.line_width);
    if j==1, p=hp; r=hr; end
    ylabel(ax(j),labels{j});
    % Physical panel shows invariance without visually exaggerating roundoff.
    pad=max(abs(values(1,j))*0.02,d.angular_momentum_norm(1)*0.005);
    ylim(ax(j),[values(1,j)-pad values(1,j)+pad]);
end
finish(fig,tl,ax,p,r,s,d.time,fullfile(folder,'ModelVerification_AngularMomentum'));
[fig,tl,ax]=thesis_figure(2,1,'Torque-free rotational kinetic energy',s,visible);
p=plot(ax(1),d.time,d.rotational_energy,'Color',s.colors.true,'LineWidth',s.line_width);
r=yline(ax(1),d.rotational_energy(1),'--','Color',s.colors.disturbance,'LineWidth',s.line_width);
ylabel(ax(1),'$T_{\mathrm{rot}}\,[\mathrm{J}]$');
ylim(ax(1),d.rotational_energy(1)*[0.98 1.02]);
plot(ax(2),d.time,d.energy_relative_error,'Color',s.colors.true,'LineWidth',s.line_width);
yline(ax(2),0,'--','Color',s.colors.disturbance,'LineWidth',s.line_width);
ylabel(ax(2),'$(T-T_0)/T_0$');
error_limits(ax(2),d.energy_relative_error);
finish(fig,tl,ax,p,r,s,d.time,fullfile(folder,'ModelVerification_RotationalEnergy'));
[fig,tl,ax]=thesis_figure(2,1,'Model output attitude quaternion norm',s,visible);
p=plot(ax(1),d.time,d.quaternion_norm,'Color',s.colors.true,'LineWidth',s.line_width);
r=yline(ax(1),1,'--','Color',s.colors.disturbance,'LineWidth',s.line_width);
ylabel(ax(1),'$\|\mathbf{q}\|$'); ylim(ax(1),[0.98 1.02]);
plot(ax(2),d.time,d.quaternion_norm_error,'Color',s.colors.true,'LineWidth',s.line_width);
yline(ax(2),0,'--','Color',s.colors.disturbance,'LineWidth',s.line_width);
ylabel(ax(2),'$\|\mathbf{q}\|-1$');
error_limits(ax(2),d.quaternion_norm_error);
finish(fig,tl,ax,p,r,s,d.time,fullfile(folder,'ModelVerification_QuaternionNorm'));
end

function error_limits(ax,values)
limits=[min([values;0]) max([values;0])];
padding=max(diff(limits)*0.1,eps);
ylim(ax,limits+[-padding padding]);
end

function finish(fig,tl,ax,p,r,s,time,basename)
linkaxes(ax,'x'); xlim(ax(end),[time(1) time(end)]);
for j=1:numel(ax)-1, ax(j).XTickLabel=[]; end
xlabel(ax(end),'Time $[\mathrm{s}]$');
lg=legend(ax(1),[p r],{'Simulation','Theoretical reference'}, ...
    'Orientation','horizontal','Box','off','FontSize',s.legend_font,'Interpreter',s.interpreter);
lg.Layout.Tile='north';
thesis_export_figure(fig,tl,basename,s);
end

function write_notes(r,path)
f=fopen(path,'w'); assert(f>=0,'Cannot write verification notes.');
c=onCleanup(@() fclose(f)); %#ok<NASGU>
o=r.settings;
fprintf(f,'# Torque-free spacecraft model verification\n\n');
fprintf(f,'Source: `%s`, subsystem `Attitude Dynamics`. MATLAB %s.\n\n',r.source_file,r.matlab_version);
fprintf(f,'The harness copies the original subsystem unchanged and drives its sole torque input with exactly zero. No controller, estimator, camera, event conversion or Python callback is run. Model.slx is not saved or modified.\n\n');
fprintf(f,'- Solver: fixed-step ode4. Duration: %.8g s. Nominal step: %.8g s.\n',o.Duration,o.Step);
fprintf(f,'- Inertia [kg m^2]: `%s`.\n',mat2str(o.Inertia,12));
fprintf(f,'- Initial scalar-first quaternion: `%s`.\n',mat2str(o.InitialQuaternion.',12));
fprintf(f,'- Initial body angular velocity [rad/s]: `%s`.\n',mat2str(o.InitialAngularVelocity.',12));
fprintf(f,'- Declared diagnostic tolerance: %.4g (relative h vector, h norm, energy; absolute output q norm error). This is a chosen numerical criterion, not a physical accuracy specification.\n\n',o.RelativeTolerance);
fprintf(f,'h_B = I omega_B; h_W = R_B^W(q) h_B; T = omega_B^T I omega_B / 2. The R_B^W convention follows the Hamilton scalar-first Omega block. The inertial vector and its norm are checked separately. Body components need not be constant.\n\n');
fprintf(f,'The plotted quaternion is the actual normalized q output of the copied Model.slx subsystem. It is logged and used directly, without postprocessing normalization. The model normalization block feeds the attitude output, rotation matrix, attitude error and kinematic feedback. Its unit output norm checks an imposed constraint, not independent preservation of the internal integrator norm. The raw continuous-integrator state is separately logged as quaternion_raw and its norm error is retained as a diagnostic.\n\n');
fprintf(f,'No custom integration/normalization function is used. The original continuous Simulink integrators and ode4 solver are retained.\n\n');
fprintf(f,'The physical-value panels use a small fixed margin around the conserved value. Signed energy and quaternion errors are shown separately. Full momentum errors are saved in verification_data.mat and summarized in verification_summary.csv. No smoothing or removal of samples.\n\n');
fprintf(f,'Figures use the common thesis helpers (14/16/14 pt, 17 cm, vector PDF, 600 dpi PNG, editable FIG). A half-step run, when enabled, is a convergence diagnostic; only the nominal run is plotted.\n\n');
fprintf(f,'Figure directory: `%s`.\n\n',r.figure_directory);
fprintf(f,'Reproduce from the repository root:\n```matlab\naddpath(''Generated/Graficas_Draft'');\nresults = verify_spacecraft_model;\n```\n\n');
fprintf(f,'The initial state is deliberately nontrivial and deterministic. These are verification settings, not the zero-rate initialization used for controlled dataset episodes. Conservation checks are necessary but do not establish correctness of the sensor or EKF.\n');
end
