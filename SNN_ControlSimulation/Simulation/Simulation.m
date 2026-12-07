%% Spacecraft Attitude Control Simulation
% Runs Model.slx with configurable conventional PD/EKF or hybrid SNN
close all;
clear all;
set(0, 'DefaultFigureWindowStyle', 'alwaysontop');

% Global LaTeX interpreter and font settings for figures
set(groot, 'defaultTextInterpreter', 'latex');
set(groot, 'defaultAxesTickLabelInterpreter', 'latex');
set(groot, 'defaultLegendInterpreter', 'latex');
set(groot, 'defaultAxesFontSize', 14);
set(groot, 'defaultTextFontSize', 16);
set(groot, 'defaultLegendFontSize', 14);

% Simulation mode flags
Ideal         = 0;  % 1: use true omega and q_err; 0: use EKF-estimated states
USE_SNN       = 1;  % 1: enable SNN Python bridge; 0: disable SNN blocks
NeuralD       = 1;  % 1: use SNN for derivative torque; 0: conventional D branch
NeuralP       = 0;  % 1: use SNN for proportional torque; 0: conventional P branch

%% Sensor and Spacecraft Parameters
% Event camera intrinsics
FOV = deg2rad(60);
W = 1024 / 4;             % Horizontal resolution [px]
H = 1024 / 4;             % Vertical resolution [px]
f = W / (2 * tan(FOV/2)); % Focal length [px]
sigma = 1;                % Star Gaussian spread function standard deviation [px]
cx = W / 2;
cy = H / 2;

% Event generation model parameters
k_ev1 = 50;
k_ev2 = 1;
Th_ON = 5;
Th_OFF = -5;

% Spacecraft principal moments of inertia [kg*m^2]
Ix_set = [0.080 0.080 0.060 0.060 0.040 0.040];
Iy_set = [0.060 0.040 0.080 0.040 0.060 0.080];
Iz_set = [0.040 0.060 0.040 0.080 0.080 0.060];
I = diag([Ix_set(5), Iy_set(5), Iz_set(5)]) / 10;

% Initial angular velocity and attitude
w_0 = [0.0, 0.0, 0.0]'; % [rad/s]

roll  = deg2rad(-45 + 90 * rand); fprintf("roll: %.2f deg\t",  rad2deg(roll));
pitch = deg2rad(-45 + 90 * rand); fprintf("pitch: %.2f deg\t", rad2deg(pitch));
yaw   = deg2rad(-45 + 90 * rand); fprintf("yaw: %.2f deg\n",   rad2deg(yaw));

R_c = eul2rotm([yaw, pitch, roll]); % Initial camera/body rotation matrix
q_0 = eul2quat([yaw, pitch, roll]); % Initial attitude quaternion (scalar-first)
A_0 = R_c;

% EKF initial covariance matrix
sigma_q = 1e-12; % Attitude process noise
sigma_w = 1e-6;  % Angular rate process noise
P0 = diag([sigma_q, sigma_q, sigma_q, sigma_q, sigma_w, sigma_w, sigma_w]);

% Synthetic star field
r = 100;
[stars, s_intensity] = generateStars(r, 1000, 5000);

figure('Name', 'Star Field')
gcf.Units = 'centimeters';
gcf.Position = [2, 2, 12, 8];
scatter3(stars(:,1), stars(:,2), stars(:,3), 50 * s_intensity, 'filled')
axis('equal')
hold on; grid on; grid minor;
drawCamera(R_c);
title('\textbf{Celestial Sphere}', 'FontSize', 18);
xlabel('Coordinate $X$', 'FontSize', 16);
ylabel('Coordinate $Y$', 'FontSize', 16);
zlabel('Coordinate $Z$', 'FontSize', 16);
set(gca, 'XTickLabel', [], 'YTickLabel', [], 'ZTickLabel', []);

% PD controller gains
wn = 0.5;
zeta = sqrt(2) / 2;
Ix = I(1,1); Iy = I(2,2); Iz = I(3,3);

Kp_x = 2 * Ix * (wn^2);   Kd_x = Ix * 2 * zeta * wn;    Ki_x = 0;
Kp_y = 2 * Iy * (wn^2);   Kd_y = Iy * 2 * zeta * wn;    Ki_y = 0;
Kp_z = 2 * Iz * (wn^2);   Kd_z = Iz * 2 * zeta * wn;    Ki_z = 0;

% Simulation timing options
sim_time  = 100;        % Perturbation window [s]
sim_time_ = 120;        % Total simulation duration [s]
dt = 0.1;               % Simulation timestep
dt_control = dt;        % Control timestep

% First-order low-pass filter for derivative SNN output
tau_f = 0.1; % Filter time constant [s]
alpha_f = exp(-dt_control / tau_f);

% External disturbance torques (three random rectangular impulses)
p1 = randi([-8, 8], 3, 1);
p2 = randi([-8, 8], 3, 1);
p3 = randi([-8, 8], 3, 1);
p_val = [zeros(3,2), p1, zeros(3,2), p2, zeros(3,2), p3, zeros(3,2)] * 1e-3;

pt1 = randi([5, int32(sim_time/3 - 5)]);
pt2 = randi([int32(sim_time/3 + 5), int32(2*sim_time/3 - 5)]);
pt3 = randi([int32(2*sim_time/3 + 5), int32(sim_time - 20)]);
p_time = [0, pt1-0.1, pt1, pt1+0.1, pt2-0.1, pt2, pt2+0.1, pt3-0.1, pt3, pt3+0.1, 1000];
disturbance_starts = [pt1; pt2; pt3];

% Disturbance profile generator
if exist('generate_excitation_profiles', 'file')
    excitation_options = struct('vary_parameters', true, 'recovery_margin', 30);
    [p_time, p_val, excitation_info] = generate_excitation_profiles( ...
        [], [p1 p2 p3] * 1e-3, dt, "impulse", sim_time_, true, excitation_options);
    disturbance_starts = unique(excitation_info.start_times(:));
    fprintf('Last disturbance ends at %.1f s (recovery margin: %.1f s).\n', ...
        excitation_info.last_disturbance_end, excitation_info.recovery_margin_actual);
end

sim_options.SolverType = 'Fixed-step';
sim_options.Solver     = 'ode4';
sim_options.FixedStep  = string(dt);
sim_options.StartTime  = '0';
sim_options.StopTime   = 'sim_time_';

%% Run Simulink Model
tic;
result = sim('Model.slx', sim_options);
fprintf("Simulation complete: %.3f s\n", toc)

%% Star Detection in Simulated Camera Frames
N = length(stars);
time_max = length(result.tout);
stars_c = result.starsSeen;
u = zeros(N, time_max);
v = zeros(N, time_max);

tic;
for t = 1:time_max
    frame = result.image(:, :, t);
    [rows, cols] = find(frame > 160);
    n_detected = min(length(rows), N);
    u(1:n_detected, t) = cols(1:n_detected);
    v(1:n_detected, t) = rows(1:n_detected);
end
fprintf('Star detection: %.4f s\n', toc);

%% Real vs. Predicted Star Trajectories
u_pred = result.u_meas';
v_pred = result.v_meas';
time_max_control = sim_time_ / dt_control + 1;

tic;
figure('Name', 'Prediction Image')
hold on;
for t = 1:time_max_control
    intensity = t / time_max;
    color = [min([1-intensity, 0.8]), min([1-intensity, 0.8]), min([1-intensity, 0.8])];
    plot(u(:, t), v(:, t), 'LineStyle', 'none', 'Marker', '.', 'Color', color)

    color_pred = [1, min([1-intensity, 0.8]), min([1-intensity, 0.8])];
    plot(u_pred(:, t), v_pred(:, t), 'LineStyle', 'none', 'Marker', '.', 'Color', color_pred)
end

axis([0, W, 0, H])

% Initial and final star position markers
plot(u(:, 1), v(:, 1), 'LineStyle', 'none', 'Marker', '*', 'Color', 'r')
plot(u(:, end), v(:, end), 'LineStyle', 'none', 'Marker', '*', 'Color', 'g')
plot(u_pred(:, 2), v_pred(:, 2), 'LineStyle', 'none', 'Marker', 'o', 'Color', 'r')
plot(u_pred(:, end), v_pred(:, end), 'LineStyle', 'none', 'Marker', 'o', 'Color', 'g')

title('\textbf{Real vs Predicted Trajectory}', 'Interpreter', 'latex', 'FontSize', 18)
ylabel('$v$ [px]', 'Interpreter', 'latex', 'FontSize', 16);
xlabel('$u$ [px]', 'Interpreter', 'latex', 'FontSize', 16);

% Dummy handles for clean legend entries
h_real      = plot(NaN, NaN, '-', 'Color', 'k', 'LineWidth', 1.5);
h_pred      = plot(NaN, NaN, '-', 'Color', 'r', 'LineWidth', 1.5);
h_init_real = plot(NaN, NaN, '*', 'Color', 'r', 'MarkerSize', 8);
h_end_real  = plot(NaN, NaN, '*', 'Color', 'g', 'MarkerSize', 8);
h_init_pred = plot(NaN, NaN, 'o', 'Color', 'r', 'MarkerSize', 8);
h_end_pred  = plot(NaN, NaN, 'o', 'Color', 'g', 'MarkerSize', 8);

legend([h_real, h_pred, h_init_real, h_end_real, h_init_pred, h_end_pred], ...
    {'Real trajectory', 'Predicted trajectory', ...
     'Real initial position', 'Real final position', ...
     'Predicted initial position', 'Predicted final position'}, ...
    'Location', 'eastoutside', 'Interpreter', 'latex', 'FontSize', 11);

set(gca, 'YDir', 'reverse', 'TickLabelInterpreter', 'latex');
daspect([1 1 1])
fprintf("Prediction comparison: %.3f s\n", toc)

%% Angular Velocities
tic;
figure();
plot(result.tout, result.w, 'LineWidth', 2)
hold on
plot(result.tout_control, result.w_corr, 'LineWidth', 2, 'LineStyle', '--')
grid on; grid minor;
title("\textbf{Angular Velocities}")
ylabel("$\omega\;[rad/s]$")
xlabel("Time $[s]$")
legend('$\omega_x$', '$\omega_y$', '$\omega_z$', '$\omega_{pred,x}$', '$\omega_{pred,y}$', '$\omega_{pred,z}$');
fprintf("Angular velocities: %.3f s\n", toc)

%% Euler Angles (from DCM)
roll_hist  = zeros(time_max, 1);
pitch_hist = zeros(time_max, 1);
yaw_hist   = zeros(time_max, 1);

tic;
for i = 1:time_max
    eul = rotm2eul(result.A_BN(:, :, i));
    roll_hist(i)  = eul(3);
    pitch_hist(i) = eul(2);
    yaw_hist(i)   = eul(1);
end

figure()
subplot(3, 1, 1); plot(result.tout, roll_hist,  'LineWidth', 2); grid on; grid minor; legend('roll')
subplot(3, 1, 2); plot(result.tout, pitch_hist, 'LineWidth', 2); grid on; grid minor; legend('pitch')
subplot(3, 1, 3); plot(result.tout, yaw_hist,   'LineWidth', 2); grid on; grid minor; legend('yaw')
fprintf("Euler angles: %.3f s\n", toc)

%% Attitude Quaternions
tic;
f_quat = figure();
q_labels = {'$q_0$', '$q_1$', '$q_2$', '$q_3$'};
for k = 1:4
    subplot(4, 1, k)
    plot(result.tout, result.q(:, k), 'LineWidth', 1.5)
    hold on
    plot(result.tout_control, result.q_corr(:, k), 'LineStyle', '--', 'LineWidth', 1.5)
    grid on; grid minor;
    ylabel(q_labels{k})
    if k == 1
        title("\textbf{Quaternions}")
        legend('Real', 'Predicted', 'Location', 'best')
    end
    if k == 4
        xlabel("Time $[s]$")
    end
end
fprintf("Quaternions: %.3f s\n", toc)

%% Attitude Error and Control Torques
tic;
f_ErrorTorque = figure();

ax1 = subplot(4, 1, 1);
hold on
xline(disturbance_starts, 'Color', 'k', 'LineStyle', '--', 'LineWidth', 1.5, 'HandleVisibility', 'off');
plot(result.tout, result.errorR(:, 2:4), 'LineWidth', 1.5)
grid on; grid minor;
title('\textbf{Quaternion error}', 'FontSize', 18)
xlabel("Time $[s]$")
legend('$e_{q2}$', '$e_{q3}$', '$e_{q4}$', 'Location', 'best')
hold off

% Reference conventional PD + gyroscopic torque logged directly from Simulink
t_ctrl = result.tout_control(:);
torque_pd_ref = result.T_control_P + result.T_control_D;

% Assemble enabled neural torque components
torque_neural = [];
neural_label = '';
if NeuralD
    if ismember('T_SNN_D', result.who)
        t_nd = interp1(result.tout(:), result.T_SNN_D, t_ctrl, 'previous');
    else
        t_nd = interp1(result.tout(:), result.T_control_SNN, t_ctrl, 'previous');
    end
    torque_neural = t_nd;
    neural_label = 'NeuralD';
end

if NeuralP
    t_np = interp1(result.tout(:), result.T_SNN_P, t_ctrl, 'previous');
    if isempty(torque_neural)
        torque_neural = t_np;
        neural_label = 'NeuralP';
    else
        torque_neural = torque_neural + t_np;
        neural_label = 'NeuralP + NeuralD';
    end
end

torque_axes = gobjects(1, 3);
axis_names = {'X', 'Y', 'Z'};
for axis_index = 1:3
    torque_axes(axis_index) = subplot(4, 1, axis_index + 1);
    hold on
    xline(disturbance_starts, 'Color', 'k', 'LineStyle', '--', 'LineWidth', 1.5, 'HandleVisibility', 'off');
    plot(t_ctrl, torque_pd_ref(:, axis_index), 'LineWidth', 1.5, 'Color', '#0072BD', 'DisplayName', 'PD + gyro');
    if ~isempty(torque_neural)
        plot(t_ctrl, torque_neural(:, axis_index), 'LineWidth', 1.5, 'LineStyle', '--', ...
            'Color', '#D95319', 'DisplayName', neural_label);
    end
    grid on; grid minor;
    title(sprintf('Torque %s Axis', axis_names{axis_index}));
    ylabel('$[Nm]$');
    xlabel('Time $[s]$');
    legend('show', 'Location', 'best');
    hold off
end

% Synchronize time-axis zoom across error and torque subplots
linkaxes([ax1, torque_axes], 'x');
xlim([0 sim_time_])
fprintf("Error and control torques: %.3f s\n", toc)

%% 3D Event Stream Visualization
result.Events_ON(:, :, 1) = zeros(size(W, H));
idx_ON  = find(result.Events_ON);
idx_OFF = find(result.Events_OFF);

[y_ON, x_ON, t_ON]    = ind2sub(size(result.Events_ON), idx_ON);
[y_OFF, x_OFF, t_OFF] = ind2sub(size(result.Events_ON), idx_OFF);

event_time = result.tout(:);
assert(numel(event_time) == size(result.Events_ON, 3) && ...
       numel(event_time) == size(result.Events_OFF, 3), ...
       'Event map length does not match result.tout.');

time_ON  = event_time(t_ON);
time_OFF = event_time(t_OFF);

figure('Name', 'Events Image');
plot3(time_ON, x_ON, y_ON, 'b', 'LineStyle', 'none', 'Marker', '.');
hold on
plot3(time_OFF, x_OFF, y_OFF, 'r', 'LineStyle', 'none', 'Marker', '.');
axis([event_time(1), event_time(end), 0, W, 0, H])
daspect('auto')
pbaspect([3 1 H/W])
set(gca, 'ZDir', 'reverse');
set(gca, 'XDir', 'reverse');
grid on; grid minor;
xlabel('Time [s]')
