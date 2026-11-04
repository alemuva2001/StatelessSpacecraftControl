% MonteCarlo.m — script with optional settings supplied through mc_options.
% Example: mc_options = struct('vary',{{'velocity','inertia'}}); MonteCarlo
% Without mc_options, all parameter groups vary.
clearvars -except mc_options;
if ~exist('mc_options','var'), mc_options=struct(); end
assert(isstruct(mc_options) && isscalar(mc_options),'mc_options debe ser una estructura escalar.');
dataset_options=mc_options;
clear mc_options; % Options apply to this invocation only.
set(0, 'DefaultFigureWindowStyle', 'normal');

tic;
% =========================================================================
% CONFIGURATION
% =========================================================================
episodes_per_type = 200;                % Casos por tipo de experimento
initial_episode   = 1;                  % Primer episodio de esta ejecución
num_episodes      = episodes_per_type;  % Casos por llamada
sim_time          = 100;                % Perturbations
sim_time_         = 120;                % Simulation time
dt                = 0.01;               % Simulation timestep
dt_control        = dt*10;              % Controller timestep
dt                = dt*10;              % Same frequency for speed and test
tau_f             = 0.1;                % Derivative-output filter
alpha_f           = exp(-dt_control/tau_f);

base_seed = 10;
experiment_names = {'velocity', 'attitude', 'inertia', 'perturbation'};
selected={};

if isfield(dataset_options,'vary')
    selected=cellstr(lower(string(dataset_options.vary)));
end

assert(all(ismember(selected,experiment_names)), ...
    'Opciones: velocity, attitude, inertia, perturbation.');

if isempty(selected),selected=experiment_names;end
selected=experiment_names(ismember(experiment_names,selected)); % Stable folder order.
experiment_name=strjoin(selected,'_');

if numel(selected)==4,experiment_name='all';end

simulation_dir = fileparts(mfilename('fullpath'));
project_root = fileparts(simulation_dir);
addpath(simulation_dir);
data_dir = fullfile(project_root,'MonteCarlo'); 


% Optional overrides for reproducible small checks; normal interactive defaults above.
allowed_options={'vary','initial_episode','num_episodes','sim_time_','data_dir','seed','fail_fast','star_seed','NeuralD','Ideal','save_events'};
assert(all(ismember(fieldnames(dataset_options),allowed_options)), 'Unknown dataset_options field.');
if isfield(dataset_options,'initial_episode'), initial_episode=dataset_options.initial_episode; end
if isfield(dataset_options,'num_episodes'), num_episodes=dataset_options.num_episodes; end
if isfield(dataset_options,'sim_time_'), sim_time_=dataset_options.sim_time_; end
if isfield(dataset_options,'data_dir'), data_dir=dataset_options.data_dir; end
if isfield(dataset_options,'seed'), base_seed = dataset_options.seed; end

last_episode = initial_episode + num_episodes - 1;
assert(initial_episode >= 1 && num_episodes >= 1 && ...
       initial_episode == fix(initial_episode) && num_episodes == fix(num_episodes), ...
       'initial_episode y num_episodes deben ser enteros positivos.');

% Funcionamiento de la simulación
Ideal         = 1;  % Usa omega y q_err ideales [1] o Usa omega y q_err estimados [0]
USE_SNN       = 1;  % Compila la red al iniciar la simulación [1] o no la compila [0]
PD_CONTROLLER = 1;  % Para ajustar la diferencia de timestep entre simulacion y estimacion [1] (Dejar siempre a 1)
NeuralD       = 1;  % Utiliza como componente derivativa la red [1] o el PD convencional [0]    
NeuralP       = 0;  % Utiliza como componente proporcional la red [1] o el PD convencional [0]

for option_name = {'NeuralD','Ideal'}
    key=option_name{1};
    if isfield(dataset_options,key), eval([key '=dataset_options.(key);']); end
end
USE_SNN = double(NeuralD || NeuralP);

label_torque_tolerance = 1e-10; % N*m; valida T_D=-K_D*omega seleccionada por Ideal

controller_name='PD';
if NeuralD,controller_name='NeuralD';end
data_dir=fullfile(data_dir,experiment_name,controller_name);

% Criterios de evaluacion
recovery_threshold_deg = 5.0;
recovery_hold_s = 2;
instability_error_threshold_deg = 90;
instability_trend_min_error_deg = 60;
instability_trend_threshold_deg_s = 1;
instability_window_s = 5;
instability_trend_window_s = 10;
% Umbral solo diagnostico para comparar velocidad estimada y real.
reference_rate_tolerance = 0.01; % rad/s; no invalida la etiqueta del controlador
review_dir = fullfile(data_dir,'review');
unstable_dir = fullfile(data_dir,'unstable');

if ~exist(data_dir, 'dir')
    mkdir(data_dir);
end
if ~exist(review_dir,'dir'), mkdir(review_dir); end
if ~exist(unstable_dir,'dir'), mkdir(unstable_dir); end
fprintf('Saving data to: %s\n', data_dir);

% --- Fixed parameters (do not vary between episodes) ---
FOV = deg2rad(60);
W = 1024/4; H = 1024/4;
f = W / (2*tan(FOV/2));
cx = W/2; cy = H/2;
sigma = 1;
k_ev1 = 50; k_ev2 = 1; Th_ON = 5; Th_OFF = -5;

% Fixed inertia tensor (tuned PID works for this configuration)
I = diag([0.040, 0.060, 0.080])/10;

% Kalman Filter Initialization
sigma_q = 1e-12;    % attitude noise
sigma_w = 1e-6;     % velocity noise
P0 = diag([sigma_q, sigma_q, sigma_q, sigma_q, sigma_w, sigma_w, sigma_w]); % Covariance matrix initialization

%w_0 = [0.0 0.0 0.0]; %(2*rand(3,1) - 1) * w_max;

% Fixed PID gains (tuned for this inertia)
wn = 0.5; zeta = sqrt(2)/2;
% El termino proporcional utiliza q_e,v, aproximadamente theta_e/2.
Kp_x = 2*I(1,1)*(wn^2); Kd_x = I(1,1)*2*zeta*wn; Ki_x = 0.0;
Kp_y = 2*I(2,2)*(wn^2); Kd_y = I(2,2)*2*zeta*wn; Ki_y = 0.0;
Kp_z = 2*I(3,3)*(wn^2); Kd_z = I(3,3)*2*zeta*wn; Ki_z = 0.0;

% Base conditions: restored before applying selected random groups.
base_parameters=struct( ...
    'q_0',[1 0 0 0], ...
    'w_0',zeros(3,1),'I',I, ...
    'p_time',[0 19.9 20 20.1 1000], ...
    'p_val',zeros(3,5));

% Same generator for the fixed base pulse and the random disturbances.
excitation_options=struct('vary_parameters',true,'recovery_margin',30);
[base_parameters.p_time,base_parameters.p_val,base_parameters.excitation_info] = ...
    generate_excitation_profiles(20,[.004;-.004;.004],dt,"impulse", ...
        sim_time_,false,excitation_options);

% Editable random ranges; gains remain tuned to nominal inertia.
speed_max=0.2;                  % rad/s, vector magnitude
attitude_max_deg=45;            % +/- degrees per Euler angle
inertia_scale_range=[0.25 4];   % 
inertia_shape_range=[0.6 1.4];

% Fixed stars for all episodes and selected groups.
star_seed=9001;
if isfield(dataset_options,'star_seed'),star_seed=dataset_options.star_seed;end
rng(star_seed,'twister');
[stars,s_intensity]=generateStars(200,1000,5000);

% Simulation options
sim_options.SolverType = 'Fixed-step';
sim_options.Solver     = 'ode4';
sim_options.FixedStep  = string(dt);
sim_options.StartTime  = '0';
sim_options.SrcWorkspace = 'current'; % Use the script workspace.
sim_options.StopTime   = num2str(sim_time_);

failed_episodes = [];
review_episodes = [];

fprintf('Monte Carlo: %d episodios, del %d al %d\n', ...
        num_episodes, initial_episode, last_episode);

for ep = initial_episode:last_episode

    episode_seed = base_seed + ep;
    rng(episode_seed, 'twister');

    fprintf('[%03d/%03d] %s | Semilla: %d\n', ...
            ep,last_episode,experiment_name,episode_seed);

    % ALWAYS draw every group, in the same order, regardless of selection.
    Euler=deg2rad(attitude_max_deg)*(2*rand(1,3)-1); % roll, pitch, yaw
    random_parameters.q_0=eul2quat(Euler([3 2 1]));
    direction=randn(3,1); direction=direction/norm(direction);
    random_parameters.w_0=speed_max*rand*direction;
    scale=inertia_scale_range(1)+diff(inertia_scale_range)*rand;
    abc=[.005 .003 .001].*(inertia_shape_range(1)+diff(inertia_shape_range)*rand(1,3));
    
    % Positive a,b,c ensure physical principal-moment triangle inequalities.
    random_parameters.I=scale*diag([abc(2)+abc(3),abc(1)+abc(3),abc(1)+abc(2)]);
    p1=randi([-8,8],3,1);p2=randi([-8,8],3,1);p3=randi([-8,8],3,1);
    [random_parameters.p_time,random_parameters.p_val,random_parameters.excitation_info] = ...
        generate_excitation_profiles([], [p1 p2 p3]*1e-3,dt,"random", ...
            sim_time_,false,excitation_options);

    applied_parameters=base_parameters;
    for group=selected
        switch group{1}
            case 'velocity'
                applied_parameters.w_0=random_parameters.w_0;
            case 'attitude'
                applied_parameters.q_0=random_parameters.q_0;
            case 'inertia'
                applied_parameters.I=random_parameters.I;
            case 'perturbation'
                applied_parameters.p_time=random_parameters.p_time;
                applied_parameters.p_val=random_parameters.p_val;
                applied_parameters.excitation_info=random_parameters.excitation_info;
        end
    end

    q_0=applied_parameters.q_0;
    w_0=applied_parameters.w_0;
    I=applied_parameters.I;
    p_time=applied_parameters.p_time;
    p_val=applied_parameters.p_val;
    R_c=quat2rotm(q_0);A_0=R_c;
    excitation_info=applied_parameters.excitation_info;
    disturbance_end=excitation_info.last_disturbance_end;

    % --- Simulate ---
    % No sobrescribir episodios ya generados, tampoco los pendientes de revision.
    assert(~isfile(fullfile(data_dir,sprintf('ep_%04d_states.mat',ep))) && ...
        ~isfile(fullfile(review_dir,sprintf('ep_%04d_states.mat',ep))), ...
        'El episodio %d ya existe. Cambia initial_episode o data_dir.',ep);
    for check_dir = {data_dir,review_dir,unstable_dir}
        assert(~isfile(fullfile(check_dir{1},sprintf('ep_%04d_events.mat',ep))) && ...
               ~isfile(fullfile(check_dir{1},sprintf('ep_%04d_states.mat',ep))), ...
               'Episode %d already exists in %s.',ep,check_dir{1});
    end
    episode_timer = tic;
    try
        result = sim(fullfile(simulation_dir,'Model.slx'), sim_options);
        sim_elapsed = toc(episode_timer);
    catch ME
        fprintf('FAILED — %s\n', getReport(ME,'extended','hyperlinks','off'));
        if isfield(dataset_options,'fail_fast') && dataset_options.fail_fast, rethrow(ME); end
        failed_episodes(end+1) = ep;
        continue;
    end

    % --- Registrar y clasificar; no borrar episodios por falta de convergencia ---
    omega_sim  = result.w;
    torque_pid = result.T_control_D; % legacy field: D only
    kp = [Kp_x Kp_y Kp_z];
    if ismember('q_error_control',result.who)
        q_error_control = result.q_error_control;
    elseif Ideal
        q_error_control = result.errorR;
    else
        q_error_control = result.error;
    end
    if ismember('T_control_P',result.who)
        torque_p = result.T_control_P;
        torque_p_source = 'measured conventional P+gyro branch';
    else
        if Ideal, w_teacher=result.w; else, w_teacher=result.w_corr; end
        torque_p = q_error_control(:,2:4).*kp + cross(w_teacher,(I*w_teacher')',2);
        torque_p_source = 'reconstructed P+gyro, verified against total-D';
    end
    torque_total = result.T_control_PID;
    % Applied branches differ from the conventional teacher when a SNN controls.
    if NeuralP
        torque_applied_p = result.T_SNN_P;
    else
        torque_applied_p = torque_p;
    end
    torque_neural_d_raw = [];
    if NeuralD
        if ismember('T_SNN_D',result.who)
            torque_neural_d_raw = result.T_SNN_D;
        else
            torque_neural_d_raw = result.T_control_SNN;
        end
        % Model/Discrete Transfer Fcn: (1-alpha_f)/(z-alpha_f), zero IC.
        % Includes one sample of delay; reconstruct independently of total torque.
        torque_applied_d = filter([0 1-alpha_f],[1 -alpha_f],torque_neural_d_raw,[],1);
    else
        torque_applied_d = torque_pid;
    end
    q_sim = result.q;
    time = result.tout(:);
    event_time = time;
    time_control = result.tout_control(:);
    omega_estimated = result.w_corr;

    % --- Pack tensors: [T, 2, H, W] ---
    eventos_4d    = cat(4, result.Events_ON, result.Events_OFF);
    events_matrix = permute(eventos_4d, [4, 1, 2, 3]);

    % Error angular real respecto a la referencia inicial; q y -q equivalentes.
    state_times_valid = size(q_sim,1)==numel(time) && size(omega_sim,1)==numel(time) && ...
        numel(time)>1 && all(isfinite(time)) && all(diff(time)>0);
    numerical_valid = all(isfinite(q_sim),'all') && all(isfinite(omega_sim),'all') && ...
        all(isfinite(torque_p),'all') && all(isfinite(q_error_control),'all') && ...
        all(isfinite(torque_total),'all') && all(isfinite(torque_pid),'all') && all(isfinite(omega_estimated),'all') && ...
        all(isfinite(events_matrix),'all') && all(vecnorm(q_sim,2,2)>1e-12);
    angular_error_deg = NaN(size(time));
    recovered = false; recovery_time_s = NaN; recovery_start_s = NaN;
    residual_error_deg = NaN; peak_error_deg = NaN;
    terminal_error_deg = NaN; terminal_error_slope_deg_s = NaN;
    instability_detected = false; instability_type = 'not_evaluated';
    last_disturbance_end = disturbance_end;
    if state_times_valid && numerical_valid
        q_unit = q_sim ./ vecnorm(q_sim,2,2);
        cosine = abs(q_unit * (q_0(:)/norm(q_0)));
        angular_error_deg = rad2deg(2*acos(min(1,max(0,cosine))));
        peak_error_deg = max(angular_error_deg);
        residual_error_deg = mean(angular_error_deg(time>=time(end)-5));
        terminal_error_deg = angular_error_deg(end);
        final_window = time >= time(end)-instability_window_s;
        if nnz(final_window) >= 2
            persistent_large_error = mean(angular_error_deg(final_window)) >= instability_error_threshold_deg;
        else
            persistent_large_error = false;
        end
        trend_window = time >= time(end)-instability_trend_window_s;
        if nnz(trend_window) >= 2
            trend_coefficients = polyfit(time(trend_window),angular_error_deg(trend_window),1);
            terminal_error_slope_deg_s = trend_coefficients(1);
        end
        worsening_large_error = terminal_error_deg >= instability_trend_min_error_deg && ...
            terminal_error_slope_deg_s >= instability_trend_threshold_deg_s;
        instability_detected = persistent_large_error || worsening_large_error;
        if persistent_large_error
            instability_type = 'persistent_large_attitude_error';
        elseif worsening_large_error
            instability_type = 'increasing_large_attitude_error';
        else
            instability_type = 'not_detected_by_operational_criterion';
        end
        after = find(time>=last_disturbance_end);
        if ~isempty(after)
            last_above = find(angular_error_deg(after)>recovery_threshold_deg,1,'last');
            candidate = 1;
            if ~isempty(last_above), candidate=last_above+1; end
            if candidate<=numel(after)
                idx = after(candidate);
                recovered = time(end)-time(idx)>=recovery_hold_s-1e-8;
                if recovered
                    recovery_start_s = time(idx);
                    recovery_time_s = time(idx)-last_disturbance_end;
                end
            end
        end
    end
    % No alinear por indice ni interpolar silenciosamente frecuencias diferentes.
    synchronized = state_times_valid && size(events_matrix,4)==numel(event_time) && ...
        size(torque_pid,1)==numel(time_control) && ...
        isequal(size(torque_p),[numel(time_control),3]) && ...
        isequal(size(torque_total),[numel(time_control),3]) && ...
        isequal(size(q_error_control),[numel(time_control),4]) && ...
        size(omega_estimated,1)==numel(time_control) && ...
        numel(time_control)==numel(event_time);
    if synchronized
        synchronized = all(isfinite(time_control)) && all(diff(time_control)>0) && ...
            all(abs(time_control-event_time)<1e-8);
    end
    reference_rate_error = NaN(size(time_control));
    rate_error_under_diagnostic_tolerance = false(size(time_control));
    expected_torque_D = NaN(size(torque_pid));
    label_torque_error = NaN(size(time_control));
    label_torque_error_max = NaN;
    expected_torque_P = NaN(size(torque_p));
    label_torque_p_error = NaN(size(time_control));
    label_torque_decomposition_error = NaN(size(time_control));
    torque_gyro = NaN(size(torque_p));
    if synchronized && numerical_valid
        reference_rate_error = vecnorm(omega_estimated-omega_sim,2,2);
        rate_error_under_diagnostic_tolerance = reference_rate_error<=reference_rate_tolerance;
        if Ideal
            expected_torque_D = -omega_sim .* [Kd_x Kd_y Kd_z];
            omega_control = omega_sim;
        else
            expected_torque_D = -omega_estimated .* [Kd_x Kd_y Kd_z];
            omega_control = omega_estimated;
        end
        label_torque_error = vecnorm(torque_pid-expected_torque_D,2,2);
        torque_gyro = cross(omega_control,(I*omega_control')',2);
        pure_torque_P = q_error_control(:,2:4).*kp;
        % Fixed target contract: P plus gyro, never accept pure P silently.
        expected_torque_P = pure_torque_P + torque_gyro;
        assert(isequal(size(torque_applied_p),size(torque_p)) && ...
            isequal(size(torque_applied_d),size(torque_pid)), 'Applied branch log size mismatch.');
        label_torque_decomposition_error = vecnorm(torque_total-torque_applied_d-torque_applied_p,2,2);
        label_torque_p_error = vecnorm(torque_p-expected_torque_P,2,2);
    end
    % T_D debe concordar con la velocidad seleccionada en el controlador:
    % real si Ideal~=0, estimada si Ideal==0. El error del EKF es diagnostico.
    label_consistent = synchronized && numerical_valid && ...
        all(isfinite(label_torque_error)) && max(label_torque_error)<=label_torque_tolerance && ...
        all(isfinite(label_torque_p_error)) && max(label_torque_p_error)<=label_torque_tolerance && ...
        all(isfinite(label_torque_decomposition_error)) && max(label_torque_decomposition_error)<=1e-9;
    reference_valid = label_consistent;
    completed_horizon = ~isempty(time) && isfinite(time(end)) && time(end)>=sim_time_-1e-8;
    recovered = recovered && completed_horizon;
    if ~recovered
        recovery_time_s = NaN; recovery_start_s = NaN;
    end
    % Include every valid teacher-labelled episode except operationally unstable ones.
    % Recovery remains a separate outcome metric; non-recovered but finite episodes
    % can still teach the derivative branch how the PD teacher responds off-nominal.
    training_ready = label_consistent && numerical_valid && synchronized && completed_horizon && ~instability_detected;
    % Alias antiguo: ahora es tiempo desde el final de la ultima perturbacion.
    convergence_time = recovery_time_s;

    % --- Save ---
    meta = struct( ...
        'episode',          ep, ...
        'w0',               w_0', ...
        'convergence_time', convergence_time, ...
        'sim_duration',     sim_elapsed ...
    );
    meta.episode_seed = episode_seed;
    meta.selected_groups = selected;
    meta.star_seed = star_seed;
    meta.base_parameters = base_parameters;
    meta.random_parameters = random_parameters;
    meta.applied_parameters = applied_parameters;
    meta.experiment_name = experiment_name;
    meta.derivative_filter = struct('tau_f',tau_f,'alpha_f',alpha_f, ...
        'numerator',[0 1-alpha_f],'denominator',[1 -alpha_f], ...
        'source','reconstructed from raw NeuralD; zero initial state; one sample delay');
    meta.recovered = recovered;
    meta.label_torque_p_error_max = max(label_torque_p_error);
    meta.label_torque_decomposition_error_max = max(label_torque_decomposition_error);
    meta.torque_p_source = torque_p_source;
    meta.target_kind = 'p_plus_gyro';
    meta.applied_torque_definition = 'torque_total = torque_applied_p + torque_applied_d; torque_p is conventional P+gyro teacher';
    meta.torque_p_definition = '+Kp .* q_error_control(:,2:4) + omega x (I*omega); excludes D';
    meta.quaternion_error_definition = 'inv(q_selected) Hamilton-product q_0; scalar first; no hemisphere flip';
    meta.recovery_time_s = recovery_time_s;
    meta.recovery_start_s = recovery_start_s;
    meta.last_disturbance_end = last_disturbance_end;
    meta.recovery_threshold_deg = recovery_threshold_deg;
    meta.recovery_hold_s = recovery_hold_s;
    meta.peak_error_deg = peak_error_deg;
    meta.residual_error_deg = residual_error_deg;
    meta.terminal_error_deg = terminal_error_deg;
    meta.terminal_error_slope_deg_s = terminal_error_slope_deg_s;
    meta.instability_detected = instability_detected;
    meta.instability_type = instability_type;
    meta.instability_error_threshold_deg = instability_error_threshold_deg;
    meta.instability_trend_min_error_deg = instability_trend_min_error_deg;
    meta.instability_trend_threshold_deg_s = instability_trend_threshold_deg_s;
    meta.instability_window_s = instability_window_s;
    meta.instability_trend_window_s = instability_trend_window_s;
    meta.numerical_valid = numerical_valid;
    meta.synchronized = synchronized;
    meta.reference_valid = reference_valid;
    meta.label_consistent = label_consistent;
    meta.label_torque_tolerance = label_torque_tolerance;
    meta.label_torque_decomposition_tolerance = 1e-9;
    if all(isfinite(label_torque_error)), label_torque_error_max=max(label_torque_error); end
    meta.label_torque_error_max = label_torque_error_max;
    meta.completed_horizon = completed_horizon;
    meta.estimator_rate_error_rms = sqrt(mean(reference_rate_error.^2));
    sorted_rate_error = sort(reference_rate_error);
    meta.estimator_rate_error_p95 = sorted_rate_error(max(1,ceil(0.95*numel(sorted_rate_error))));
    meta.estimator_rate_error_max = max(reference_rate_error);
    meta.estimator_rate_diagnostic_tolerance = reference_rate_tolerance;
    meta.estimator_rate_fraction_below_tolerance = mean(rate_error_under_diagnostic_tolerance);
    meta.training_ready = training_ready;
    meta.parameters = struct('dt',dt,'dt_control',dt_control,'q_0',q_0,'I',I, ...
        'Kp',[Kp_x Kp_y Kp_z],'Kd',[Kd_x Kd_y Kd_z], ...
        'stars',stars,'s_intensity',s_intensity,'p_time',p_time,'p_val',p_val, ...
        'USE_SNN',USE_SNN,'NeuralD',NeuralD,'NeuralP',NeuralP,'PD_CONTROLLER',PD_CONTROLLER, ...
        'Ideal',Ideal);
    % El cargador toma los pares del directorio raiz Data; aislar fallos claros.
    episode_dir = data_dir;
    if ~training_ready
        if instability_detected
            episode_dir = unstable_dir;
        else
            episode_dir = review_dir;
        end
        review_episodes(end+1) = ep;
    end

    if ~isfield(dataset_options,'save_events') || dataset_options.save_events
        save(sprintf('%s/ep_%04d_events.mat', episode_dir, ep), ...
             'events_matrix','event_time', '-v7.3');
    end
    
    % Necesarios para auditar las etiquetas, independientemente de GUARDA_VEL.
    save(sprintf('%s/ep_%04d_states.mat', episode_dir, ep), ...
        'torque_p','kp','q_error_control','expected_torque_P','label_torque_p_error', ...
        'torque_neural_d_raw','torque_total','torque_applied_p','torque_applied_d','torque_gyro','label_torque_decomposition_error','torque_pid','omega_sim','omega_estimated','q_sim','time','time_control', ...
        'expected_torque_D','label_torque_error','angular_error_deg', ...
        'reference_rate_error','rate_error_under_diagnostic_tolerance','meta');

    fprintf('GUARDADO | %.1fs | recuperado=%d | residual=%.3f deg | recuperacion=%.1fs | T_D consistente=%d | listo=%d\n', ...
        sim_elapsed,recovered,residual_error_deg,recovery_time_s,label_consistent,training_ready);

    clear eventos_4d result events_matrix omega_sim torque_pid meta omega_norm;
    Simulink.sdi.clear;
end

% --- Summary ---
n_saved = num_episodes - length(failed_episodes);
fprintf('\n════════════════════════════════════════════\n');
fprintf('Saved: %d/%d episodes\n', n_saved, num_episodes);
fprintf('Entrenables: %d | Revision/inestables: %d (%s, %s)\n', ...
    n_saved-numel(review_episodes),numel(review_episodes),review_dir,unstable_dir);
if ~isempty(failed_episodes)
    fprintf('Failed: %s\n', num2str(failed_episodes));
    fprintf('Rerun with: EPISODES_TO_RERUN = [%s]\n', num2str(failed_episodes));
end
fprintf('════════════════════════════════════════════\n');

