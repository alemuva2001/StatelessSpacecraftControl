%% SNN Controller Telemetry Monitor
% Plots spiking layer firing rates and GRU activation from a simulation result.
% Expects 'result' in the MATLAB workspace.

% Extract time and telemetry array across supported Simulink output formats
if isa(result.SNN_activity, 'timeseries')
    sim_time = result.SNN_activity.Time;
    telemetry_data = result.SNN_activity.Data;
elseif isstruct(result.SNN_activity) && isfield(result.SNN_activity, 'signals')
    sim_time = result.SNN_activity.time;
    telemetry_data = result.SNN_activity.signals.values;
else
    sim_time = result.tout;
    telemetry_data = result.SNN_activity;
end

% Ensure [N x 4] orientation
if size(telemetry_data, 2) > size(telemetry_data, 1) && size(telemetry_data, 1) == 4
    telemetry_data = telemetry_data';
end

fr_layer1 = telemetry_data(:, 1);
fr_layer2 = telemetry_data(:, 2);
fr_layer3 = telemetry_data(:, 3);
gru_act   = telemetry_data(:, 4);

fig = figure('Name', 'SNN Controller Telemetry', 'NumberTitle', 'off', ...
             'Color', 'w', 'Position', [100, 100, 1000, 800]);

% Firing rates of convolutional spiking layers 1 and 2
subplot(3, 1, 1);
plot(sim_time, fr_layer1, 'b', 'LineWidth', 1.5); hold on;
plot(sim_time, fr_layer2, 'r', 'LineWidth', 1.5);
title('Spiking Layer Activity (Firing Rate)');
ylabel('Firing Rate');
legend('Conv Layer 1 (Spikes)', 'Conv Layer 2 (Spikes)', 'Location', 'best');
grid on;
set(gca, 'FontSize', 11);

% Firing rate of spiking layer 3
subplot(3, 1, 2);
plot(sim_time, fr_layer3, 'm', 'LineWidth', 1.5);
title('Spiking Layer 3 Activity');
ylabel('Firing Rate');
grid on;
set(gca, 'FontSize', 11);

% Recurrent GRU hidden state magnitude
subplot(3, 1, 3);
plot(sim_time, gru_act, 'k', 'LineWidth', 1.5);
title('Temporal Integration (GRU Activity)');
xlabel('Simulation Time (s)', 'FontWeight', 'bold');
ylabel('Mean Absolute Activation');
grid on;
set(gca, 'FontSize', 11);

linkaxes(findall(fig, 'type', 'axes'), 'x');
