function explorador_pixeles(Events_ON, Events_OFF, t)
%EXPLORADOR_PIXELES Interactive pixel activity heatmap and time-series viewer.
%   explorador_pixeles(Events_ON, Events_OFF) displays the cumulative event
%   activity map (left) and the ON/OFF time series at any clicked pixel (right).
%
%   explorador_pixeles(Events_ON, Events_OFF, t) uses the optional time
%   vector t (length T) for the horizontal axis of the time-series plot.

    assert(ndims(Events_ON) == 3 && isequal(size(Events_ON), size(Events_OFF)), ...
        'Events_ON and Events_OFF must be 3D arrays [H x W x T] of identical size.');

    % Convert to double so logical simulation outputs work cleanly
    Events_ON  = double(Events_ON);
    Events_OFF = double(Events_OFF);
    [H, W, steps] = size(Events_ON);

    if nargin < 3 || isempty(t)
        t = 1:steps;
        x_label = 'Time Step';
    else
        t = t(:)';
        assert(numel(t) == steps, 'Time vector length must match size(Events_ON, 3).');
        x_label = 'Time [s]';
    end

    % Accumulate total ON + OFF event activity across time and pick initial pixel
    activity_map = sum(abs(Events_ON) + abs(Events_OFF), 3);
    [max_val, max_idx] = max(activity_map(:));
    if max_val > 0
        [r0, c0] = ind2sub([H, W], max_idx);
    else
        r0 = ceil(H / 2);
        c0 = ceil(W / 2);
    end

    figure('Name', 'Pixel Activity Explorer', 'NumberTitle', 'off', ...
           'Color', 'w', 'Position', [100, 100, 1100, 480]);

    % Left panel: cumulative event activity heatmap with active pixel marker
    ax1 = subplot(1, 2, 1);
    img = imagesc(ax1, activity_map);
    axis(ax1, 'image');
    colorbar(ax1);
    hold(ax1, 'on');
    marker = plot(ax1, c0, r0, 'ro', 'MarkerSize', 9, 'LineWidth', 1.8, 'HitTest', 'off');
    hold(ax1, 'off');
    title(ax1, 'Total Event Activity (ON + OFF) - Click a pixel');
    xlabel(ax1, 'Column [px]');
    ylabel(ax1, 'Row [px]');

    % Right panel: ON/OFF event time evolution for the selected pixel
    ax2 = subplot(1, 2, 2);
    line_on = plot(ax2, t, squeeze(Events_ON(r0, c0, :)), 'LineWidth', 1.5, 'DisplayName', 'Events ON');
    hold(ax2, 'on');
    line_off = plot(ax2, t, squeeze(Events_OFF(r0, c0, :)), 'LineWidth', 1.5, 'DisplayName', 'Events OFF');
    hold(ax2, 'off');
    grid(ax2, 'on');
    legend(ax2, 'show', 'Location', 'best');
    title(ax2, sprintf('Pixel Evolution: Row %d, Col %d', r0, c0));
    xlabel(ax2, x_label);
    ylabel(ax2, 'Event Value');

    % Bind click callback on the heatmap image
    set(img, 'ButtonDownFcn', @(~, ~) update_pixel_plot(ax1, ax2, Events_ON, Events_OFF, line_on, line_off, marker));
end

function update_pixel_plot(ax1, ax2, Events_ON, Events_OFF, line_on, line_off, marker)
%UPDATE_PIXEL_PLOT Update the right-hand ON/OFF time series and marker on click.
    coords = get(ax1, 'CurrentPoint');
    c = round(coords(1, 1));
    r = round(coords(1, 2));

    [H, W, ~] = size(Events_ON);
    if r >= 1 && r <= H && c >= 1 && c <= W
        set(marker,   'XData', c, 'YData', r);
        set(line_on,  'YData', squeeze(Events_ON(r, c, :)));
        set(line_off, 'YData', squeeze(Events_OFF(r, c, :)));
        title(ax2, sprintf('Pixel Evolution: Row %d, Col %d', r, c));
    end
end
