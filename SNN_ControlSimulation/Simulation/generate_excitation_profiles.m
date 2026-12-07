function [p_time, p_val, info] = generate_excitation_profiles(start_times, amplitudes, dt, profile, stop_time, show_plot, options)
%GENERATE_EXCITATION_PROFILES Generate 3-axis disturbance torque profiles
%for simulation
%   [p_time, p_val, info] = generate_excitation_profiles(start_times, amplitudes, dt, ...
%       profile, stop_time, show_plot, options)
%
%   Inputs:
%     start_times - 1xN common start times [s], 3xN per-axis start times, or []
%                   to sample independent random times (requires stop_time).
%     amplitudes  - 3xN reference amplitudes [Nm] of a 0.1 s rectangular pulse.
%                   Every profile preserves the per-axis absolute impulse |A|*0.1.
%     dt          - Fixed simulation timestep [s] (must evenly divide 0.1 s).
%     profile     - Profile name, 3x1 per-axis names, 3xN matrix, or []/"random".
%                   Types: impulse, long_pulse, smooth_pulse, double_pulse,
%                          oscillatory, damped_sine.
%     stop_time   - Final lookup table timestamp [s] (default: 1000).
%     show_plot   - Logical flag to display a 3-axis preview (default: true).
%     options     - Optional struct with fields:
%                     vary_parameters (default false): randomize duration/freq/tau.
%                     recovery_margin (default 30): free recovery time [s] at end.
%
%   Outputs:
%     p_time      - 1xM breakpoint time vector [s] for Flat (zero-order hold) lookup.
%     p_val       - 3xM torque values [Nm] (overlapping profiles are summed).
%     info        - Struct recording selected profiles, timing, and impulse metadata.

    assert(~isempty(start_times) || nargin >= 5, ...
        'Specify stop_time when sampling random start times.');
    if nargin < 4, profile = []; end
    if nargin < 5, stop_time = 1000; end
    if nargin < 6, show_plot = true; end
    if nargin < 7, options = struct(); end

    [starts, selected, options, random_times] = parse_inputs( ...
        start_times, amplitudes, dt, profile, stop_time, show_plot, options);

    N = size(amplitudes, 2);
    shapes           = cell(3, N);
    durations        = zeros(3, N);
    frequencies      = NaN(3, N);
    decay_constants  = NaN(3, N);
    signed_impulse   = zeros(3, N);
    absolute_impulse = zeros(3, N);
    peak             = zeros(3, N);

    % 1. Build normalized waveforms (each preserves |A| * 0.1 Nm*s)
    for j = 1:N
        for axis = 1:3
            [unit_shape, freq, tau] = build_waveform(selected(axis, j), dt, options.vary_parameters);
            waveform = double(amplitudes(axis, j)) * unit_shape;

            shapes{axis, j}           = waveform;
            durations(axis, j)        = numel(waveform) * dt;
            frequencies(axis, j)      = freq;
            decay_constants(axis, j)  = tau;
            absolute_impulse(axis, j) = sum(abs(waveform)) * dt;
            signed_impulse(axis, j)   = sum(waveform) * dt;
            peak(axis, j)             = max(abs(waveform));
        end
    end

    % 2. Sample random start times (if requested) and verify recovery margin
    if random_times
        starts = sample_start_times(durations, dt, stop_time, options.recovery_margin);
    end

    end_times = starts + durations;
    last_end  = max(end_times, [], 'all');
    assert(last_end <= stop_time - options.recovery_margin + 1e-9, ...
        'Disturbances violate the required final recovery margin.');

    % 3. Assemble common Flat-lookup breakpoint grid and sum overlapping profiles
    start_ticks = round(starts / dt);
    ticks = [0, round(stop_time / dt)];
    for j = 1:N
        for axis = 1:3
            ticks = [ticks, start_ticks(axis, j) + (0:numel(shapes{axis, j}))]; %#ok<AGROW>
        end
    end
    ticks  = unique(ticks);
    p_time = ticks * dt;
    p_val  = zeros(3, numel(ticks));

    for j = 1:N
        for axis = 1:3
            waveform = shapes{axis, j};
            local    = ticks - start_ticks(axis, j);
            active   = local >= 0 & local < numel(waveform);
            p_val(axis, active) = p_val(axis, active) + waveform(local(active) + 1);
        end
    end

    % 4. Package metadata struct
    info = struct( ...
        'generator_version',               2, ...
        'profiles',                        selected, ...
        'start_times',                     starts, ...
        'durations',                       durations, ...
        'end_times',                       end_times, ...
        'last_disturbance_end',            last_end, ...
        'frequency_hz',                    frequencies, ...
        'decay_tau_s',                     decay_constants, ...
        'options',                         options, ...
        'random_times',                    random_times, ...
        'recovery_margin_actual',          stop_time - last_end, ...
        'reference_amplitudes',            double(amplitudes), ...
        'reference_duration',              0.1, ...
        'absolute_impulse_per_excitation', absolute_impulse, ...
        'signed_impulse_per_excitation',   signed_impulse, ...
        'peak_per_excitation',             peak, ...
        'dt',                              dt, ...
        'stop_time',                       stop_time, ...
        'interpolation',                   'Flat', ...
        'absolute_impulse_total',          sum(abs(p_val(:, 1:end-1)) .* diff(p_time), 2));

    % 5. Optional 3-axis preview figure
    if show_plot
        plot_profiles(p_time, p_val, starts, selected, stop_time, last_end);
    end
end

%% Local Helper Functions

function [starts, selected, options, random_times] = parse_inputs(start_times, amplitudes, dt, profile, stop_time, show_plot, options)
%PARSE_INPUTS Validate arguments and resolve per-axis excitation profile names.
    assert(isstruct(options) && isscalar(options), 'options must be a scalar struct.');
    assert(all(ismember(fieldnames(options), {'vary_parameters', 'recovery_margin'})), ...
        'Unknown field in options. Allowed fields: vary_parameters, recovery_margin.');
    if ~isfield(options, 'vary_parameters'), options.vary_parameters = false; end
    if ~isfield(options, 'recovery_margin'), options.recovery_margin = 30; end

    validateattributes(options.vary_parameters, {'logical', 'numeric'}, {'scalar', 'binary'});
    validateattributes(options.recovery_margin, {'numeric'}, {'scalar', 'real', 'finite', 'nonnegative'});
    validateattributes(show_plot,  {'logical', 'numeric'}, {'scalar', 'binary'});
    validateattributes(amplitudes, {'numeric'}, {'real', 'finite', '2d', 'nonempty', 'size', [3 NaN]});
    validateattributes(dt,         {'numeric'}, {'real', 'finite', 'scalar', 'positive'});
    validateattributes(stop_time,  {'numeric'}, {'real', 'finite', 'scalar', 'positive'});

    N = size(amplitudes, 2);
    random_times = isempty(start_times);
    if random_times
        starts = zeros(3, N);
    else
        validateattributes(start_times, {'numeric'}, {'real', 'finite', 'nonempty', 'positive'});
        if isvector(start_times) && numel(start_times) == N
            starts = repmat(double(start_times(:)'), 3, 1);
        else
            assert(isequal(size(start_times), [3 N]), 'start_times must have N elements or size 3xN.');
            starts = double(start_times);
        end
    end

    % Ensure dt evenly resolves the 0.1 s reference pulse and all timestamps
    assert(dt <= 0.1 + 1e-12 && abs(0.1 / dt - round(0.1 / dt)) < 1e-8, ...
        'dt must evenly divide 0.1 s (e.g., 0.1, 0.05, or 0.01).');
    assert(all(abs(starts(:) / dt - round(starts(:) / dt)) < 1e-8), ...
        'All start_times must be integer multiples of dt.');
    assert(abs(stop_time / dt - round(stop_time / dt)) < 1e-8, ...
        'stop_time must be an integer multiple of dt.');
    if ~random_times
        assert(all(diff(starts, 1, 2) > 0, 'all'), 'start_times must strictly increase along each axis.');
    end

    % Expand scalar or 3x1 profile specifications to a 3xN string matrix
    valid_names = ["impulse", "long_pulse", "smooth_pulse", "double_pulse", "oscillatory", "damped_sine"];
    if isempty(profile), profile = "random"; end
    selected = string(profile);
    if isscalar(selected)
        selected = repmat(selected, 3, N);
    elseif isvector(selected) && numel(selected) == 3
        selected = repmat(selected(:), 1, N);
    else
        assert(isequal(size(selected), [3 N]), 'profile must be a scalar, 3-element vector, or 3xN matrix.');
    end
    assert(all(ismember(selected(:), [valid_names, "random"])), ...
        'Unknown profile name. See help generate_excitation_profiles.');

    % Draw independent random profiles for any "random" entries
    random_idx = find(selected == "random");
    if ~isempty(random_idx)
        selected(random_idx) = valid_names(randi(numel(valid_names), numel(random_idx), 1));
    end
end

function [shape, freq_out, tau_out] = build_waveform(profile_name, dt, vary_params)
%BUILD_WAVEFORM Construct a unit-amplitude waveform scaled to 0.1 s absolute impulse.
    pulse_duration = 1;
    frequency      = 1;
    decay          = 1;
    freq_out       = NaN;
    tau_out        = NaN;

    if vary_params
        if ismember(profile_name, ["long_pulse", "smooth_pulse"])
            choices = [0.5 1 2];
            pulse_duration = choices(randi(numel(choices)));
        end
        if ismember(profile_name, ["oscillatory", "damped_sine"])
            choices = [0.5 1];
            frequency = choices(randi(numel(choices)));
        end
        if profile_name == "damped_sine"
            choices = [0.5 1 2];
            decay = choices(randi(numel(choices)));
        end
    end

    switch profile_name
        case "impulse"
            shape = ones(1, round(0.1 / dt));
        case "long_pulse"
            shape = ones(1, round(pulse_duration / dt));
        case "smooth_pulse"
            t = (0:round(pulse_duration / dt) - 1) * dt;
            shape = sin(pi * t / pulse_duration);
        case "double_pulse"
            width = round(0.1 / dt);
            shape = zeros(1, round(1.1 / dt));
            shape(1:width) = 1;
            shape(round(1 / dt) + (1:width)) = 1;
        case "oscillatory"
            t = (0:round((2 / frequency) / dt) - 1) * dt;
            shape = sin(2 * pi * frequency * t);
            freq_out = frequency;
        case "damped_sine"
            duration = ceil(5 * decay * frequency) / frequency;
            t = (0:round(duration / dt) - 1) * dt;
            shape = exp(-t / decay) .* sin(2 * pi * frequency * t);
            freq_out = frequency;
            tau_out  = decay;
    end

    % Clean numerical zeros and normalize to match a 0.1 s unit pulse impulse
    shape(abs(shape) < 1e-14) = 0;
    shape = shape * (0.1 / (sum(abs(shape)) * dt));
end

function starts = sample_start_times(durations, dt, stop_time, recovery_margin)
%SAMPLE_START_TIMES Draw independent start times in separated non-overlapping windows.
    N = size(durations, 2);
    starts = zeros(3, N);
    edges = linspace(5, stop_time - recovery_margin, N + 1);

    for j = 1:N
        left  = edges(j) + 2.5 * (j > 1);
        right = edges(j + 1) - 2.5 * (j < N);
        for axis = 1:3
            lo = ceil((left - 1e-10) / dt);
            hi = floor((right - durations(axis, j) + 1e-10) / dt);
            assert(hi >= lo, 'Profile does not fit within timing margins: increase stop_time or reduce N.');
            starts(axis, j) = randi([lo hi]) * dt;
        end
    end
end

function plot_profiles(p_time, p_val, starts, selected, stop_time, last_end)
%PLOT_PROFILES Display a reusable 3-axis stairstep preview of the disturbance torques.
    figure_tag = 'ExcitationProfilesPreview';
    existing = findall(groot, 'Type', 'figure', 'Tag', figure_tag);
    if isempty(existing)
        fig = figure('Name', 'Applied Disturbance Profiles', 'NumberTitle', 'off', ...
            'Tag', figure_tag, 'WindowStyle', 'normal', 'Color', 'w', ...
            'Position', [100 100 1100 800]);
    else
        fig = existing(1);
        clf(fig);
        figure(fig);
    end

    N = size(starts, 2);
    layout = tiledlayout(fig, 3, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
    axes_handles = gobjects(3, 1);
    axis_names = {'X', 'Y', 'Z'};
    colors = [0 0.4470 0.7410; 0.8500 0.3250 0.0980; 0.4660 0.6740 0.1880];
    display_end = min(stop_time, last_end + 5);

    for axis = 1:3
        ax = nexttile(layout);
        axes_handles(axis) = ax;

        stairs(ax, p_time, p_val(axis, :), 'LineWidth', 1.8, 'Color', colors(axis, :));
        hold(ax, 'on');
        yline(ax, 0, ':', 'Color', [0.5 0.5 0.5]);
        for j = 1:N
            xline(ax, starts(axis, j), '--', 'Color', [0.55 0.55 0.55]);
        end

        labels = strings(1, N);
        for j = 1:N
            name_clean = char(replace(selected(axis, j), "_", " "));
            labels(j) = string(sprintf('%d: %s (%.1f s)', j, name_clean, starts(axis, j)));
        end
        title(ax, sprintf('%s axis | %s', axis_names{axis}, char(strjoin(labels, ' | '))), ...
            'Interpreter', 'none');
        ylabel(ax, sprintf('$T_%s$ [N m]', lower(axis_names{axis})), 'Interpreter', 'latex');
        grid(ax, 'on');
        box(ax, 'on');
        xlim(ax, [0 display_end]);
    end

    xlabel(axes_handles(3), 'Time [s]', 'Interpreter', 'none');
    linkaxes(axes_handles, 'x');
    drawnow;
end
