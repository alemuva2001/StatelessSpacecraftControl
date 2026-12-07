function compare_events()
%COMPARE_EVENTS Compare the custom Simulink event model against the V2E reference.
%   Reads 'result' from the base MATLAB workspace, computes per-frame
%   accuracy and F1 scores for ON/OFF channels, and plays a side-by-side video.

    result = evalin('base', 'result');
    ev_own = cat(4, result.Events_ON, result.Events_OFF);

    if isa(result, 'Simulink.SimulationOutput')
        ev_v2e = result.get('Events_Matrix_Val');
    else
        ev_v2e = result.Events_Matrix_Val;
    end

    % Print summary diagnostics for both event tensors
    fprintf('Event Comparison Diagnostics\n');
    print_tensor_summary('Model (Events_ON/OFF)', ev_own);
    print_tensor_summary('V2E (Events_Matrix_Val)', ev_v2e);

    [data_own, t] = extract_data(ev_own);
    [data_v2e, ~] = extract_data(ev_v2e);
    data_own = fix_dims(data_own);
    data_v2e = fix_dims(data_v2e);

    [H, W, ~, N_own] = size(data_own);
    N_v2e = size(data_v2e, 4);
    N = min(N_own, N_v2e);

    if isempty(t)
        try
            t_sim = result.tout;
            if length(t_sim) >= N
                t = t_sim(1:N);
            else
                t = [t_sim; zeros(N - length(t_sim), 1)];
            end
        catch
            try
                dt_val = evalin('base', 'dt');
            catch
                dt_val = 0.1;
            end
            t = (0:N-1)' * dt_val;
        end
    end

    data_own = logical(data_own(:, :, :, 1:N));
    data_v2e_bin = data_v2e(:, :, :, 1:N) > 0;

    fprintf('Resolution: %dx%d | Frames: %d\n', H, W, N);
    fprintf('V2E total ON: %d | V2E total OFF: %d\n', ...
        sum(data_v2e_bin(:,:,1,:), 'all'), sum(data_v2e_bin(:,:,2,:), 'all'));

    % Per-frame accuracy and F1 metrics
    stats = struct('acc', zeros(N, 1), 'f1_on', zeros(N, 1), 'f1_off', zeros(N, 1));
    for k = 1:N
        own = [data_own(:,:,1,k), data_own(:,:,2,k)];
        v2e = [data_v2e_bin(:,:,1,k), data_v2e_bin(:,:,2,k)];
        stats.acc(k) = sum(own(:) == v2e(:)) / numel(own);

        % ON channel F1 score
        tp = sum(data_own(:,:,1,k) & data_v2e_bin(:,:,1,k), 'all');
        fp = sum(data_own(:,:,1,k) & ~data_v2e_bin(:,:,1,k), 'all');
        fn = sum(~data_own(:,:,1,k) & data_v2e_bin(:,:,1,k), 'all');
        stats.f1_on(k) = 2 * tp / max(2 * tp + fp + fn, 1);

        % OFF channel F1 score
        tp = sum(data_own(:,:,2,k) & data_v2e_bin(:,:,2,k), 'all');
        fp = sum(data_own(:,:,2,k) & ~data_v2e_bin(:,:,2,k), 'all');
        fn = sum(~data_own(:,:,2,k) & data_v2e_bin(:,:,2,k), 'all');
        stats.f1_off(k) = 2 * tp / max(2 * tp + fp + fn, 1);
    end

    % Figure 1: Event counts and classification metrics over time
    figure('Name', 'Event Comparison Metrics', 'NumberTitle', 'off', ...
           'Position', [100 500 900 350], 'Color', 'w');

    subplot(1, 2, 1);
    plot(t(1:N), sum(reshape(data_own(:,:,1,:), [], N))', 'g-', 'LineWidth', 1); hold on;
    plot(t(1:N), sum(reshape(data_v2e_bin(:,:,1,:), [], N))', 'g--', 'LineWidth', 1);
    plot(t(1:N), sum(reshape(data_own(:,:,2,:), [], N))', 'r-', 'LineWidth', 1);
    plot(t(1:N), sum(reshape(data_v2e_bin(:,:,2,:), [], N))', 'r--', 'LineWidth', 1);
    legend('ON Model', 'ON V2E', 'OFF Model', 'OFF V2E', 'Location', 'best');
    xlabel('Time (s)');
    ylabel('Active Pixels');
    title('Events per Frame');
    grid on;

    subplot(1, 2, 2);
    plot(t(1:N), stats.f1_on, 'g-', 'LineWidth', 1); hold on;
    plot(t(1:N), stats.f1_off, 'r-', 'LineWidth', 1);
    plot(t(1:N), stats.acc, 'b-', 'LineWidth', 1);
    legend('F1 ON', 'F1 OFF', 'Accuracy', 'Location', 'best');
    xlabel('Time (s)');
    ylabel('Score');
    title('Frame-wise Metrics');
    ylim([0 1.05]);
    grid on;

    % Figure 2: Side-by-side real-time event playback
    fig2 = figure('Name', 'DVS Event Playback', 'NumberTitle', 'off', ...
                  'Position', [100 50 1000 550], 'Color', 'w');

    ax_own = subplot(1, 2, 1);
    h_own = imshow(zeros(H, W, 3), 'Parent', ax_own);
    title_own = title(ax_own, 'Model  t=0.00s', 'FontSize', 12, 'Interpreter', 'none');
    xlabel(ax_own, 'Green: ON | Red: OFF', 'FontSize', 10);

    ax_v2e = subplot(1, 2, 2);
    h_v2e = imshow(zeros(H, W, 3), 'Parent', ax_v2e);
    title_v2e = title(ax_v2e, 'V2E  t=0.00s', 'FontSize', 12, 'Interpreter', 'none');
    xlabel(ax_v2e, 'Green: ON | Red: OFF', 'FontSize', 10);

    sgtitle('DVS Model vs. V2E Event Comparison', 'FontWeight', 'bold', ...
            'FontSize', 14, 'Interpreter', 'none');

    fprintf('Playing event animation. Close the figure window to stop.\n');

    while ishandle(fig2)
        t_start = tic;
        for k = 1:N
            if ~ishandle(fig2), break; end

            % Render ON events in green and OFF events in red
            img_own = zeros(H, W, 3);
            img_own(:,:,2) = double(data_own(:,:,1,k));
            img_own(:,:,1) = double(data_own(:,:,2,k));

            img_v2e = zeros(H, W, 3);
            img_v2e(:,:,2) = double(data_v2e_bin(:,:,1,k));
            img_v2e(:,:,1) = double(data_v2e_bin(:,:,2,k));

            set(h_own, 'CData', img_own);
            set(h_v2e, 'CData', img_v2e);
            set(title_own, 'String', sprintf('Model  t=%.3f s', t(k)));
            set(title_v2e, 'String', sprintf('V2E  t=%.3f s', t(k)));

            drawnow limitrate;

            if k < N
                target_sim_elapsed = t(k+1) - t(1);
                wait_time = target_sim_elapsed - toc(t_start);
                if wait_time > 0
                    pause(wait_time);
                end
            end
        end

        if ishandle(fig2)
            pause(1.0);
        end
    end

    fprintf('\nSummary Statistics:\n');
    fprintf('  Mean Accuracy: %.1f%%\n', mean(stats.acc) * 100);
    fprintf('  Mean F1 ON:    %.4f\n', mean(stats.f1_on));
    fprintf('  Mean F1 OFF:   %.4f\n', mean(stats.f1_off));
end

function print_tensor_summary(label, ev)
    if isempty(ev)
        fprintf('  %s is empty.\n', label);
    elseif isa(ev, 'timeseries')
        fprintf('  %s (timeseries): size=%s, max=%f, sum=%f\n', ...
            label, num2str(size(ev.Data)), max(ev.Data(:)), sum(ev.Data(:)));
    elseif isa(ev, 'Simulink.SimulationData.Signal')
        fprintf('  %s (Signal): size=%s, max=%f, sum=%f\n', ...
            label, num2str(size(ev.Values.Data)), max(ev.Values.Data(:)), sum(ev.Values.Data(:)));
    else
        fprintf('  %s (%s): size=%s, max=%f, sum=%f\n', ...
            label, class(ev), num2str(size(ev)), max(ev(:)), sum(ev(:)));
    end
end

function [data, t] = extract_data(ev)
    if isa(ev, 'timeseries')
        data = ev.Data; t = ev.Time;
    elseif isa(ev, 'Simulink.SimulationData.Signal')
        data = ev.Values.Data; t = ev.Values.Time;
    else
        data = squeeze(ev); t = [];
    end
end

function data = fix_dims(data)
    if ndims(data) == 4 && size(data, 4) == 2
        data = permute(data, [1 2 4 3]);
    end
end
