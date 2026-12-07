%% Real-Time 2D Event Stream Animation (dt = 0.1 s)
% Expects x_ON, y_ON, t_ON, x_OFF, y_OFF, t_OFF, W, and H in the workspace.

dt = 0.1; % Frame interval [s]
T_max_idx = max([max(t_ON), max(t_OFF)]);

% Create 2D dark-background figure
fig = figure('Name', 'DVS Animation - Real Time', 'Color', 'k', 'Position', [100, 100, 600, 600]);
ax = axes('Parent', fig, 'Color', 'k');
hold(ax, 'on');

axis(ax, [1, W, 1, H]);
set(ax, 'YDir', 'reverse');
daspect(ax, [1 1 1]);
set(ax, 'XColor', 'w', 'YColor', 'w');

% Initialize empty scatter plot handles for ON (green) and OFF (red) events
plot_ON  = plot(ax, NaN, NaN, 'g.', 'MarkerSize', 8);
plot_OFF = plot(ax, NaN, NaN, 'r.', 'MarkerSize', 8);

disp('Playing 2D event animation at 10 Hz (real time)...');

for i = 1:T_max_idx
    tic;

    % Select events belonging to frame index i
    mask_ON  = (t_ON == i);
    mask_OFF = (t_OFF == i);

    set(plot_ON, 'XData', x_ON(mask_ON), 'YData', y_ON(mask_ON));
    set(plot_OFF, 'XData', x_OFF(mask_OFF), 'YData', y_OFF(mask_OFF));

    physical_time = i * dt;
    title(ax, sprintf('DVS Camera | Time: %.1f s', physical_time), 'Color', 'w', 'FontSize', 14);
    drawnow;

    % Pace playback to match physical frame interval
    render_time = toc;
    wait_time = dt - render_time;
    if wait_time > 0
        pause(wait_time);
    end
end

disp('Animation complete.');
