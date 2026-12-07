%% Real-Time DVS vs. Frame Camera Visualization and Optional MP4 Export
% Synchronizes event and intensity streams using their respective time
% vectors (t_ev, t_real) to prevent drift when logged at different rates.

video_filename = 'Simulacion_DVS.mp4'; % Output video filename
fps = 30;                              % Playback and export frame rate [Hz]
record_mp4 = false;                    % Set true to also write an MP4 file

% 1. Locate simulation output in the workspace (EventCamera.slx or Model.slx)
sim_src = [];
if exist('out', 'var') && (isprop(out, 'Events') || isfield(out, 'Events'))
    sim_src = out;
    mode_src = 'EventCamera';
elseif exist('result', 'var') && (isprop(result, 'Events') || isfield(result, 'Events'))
    sim_src = result;
    mode_src = 'EventCamera';
elseif exist('Events', 'var') && exist('Real', 'var')
    sim_src = struct('Events', Events, 'Real', Real);
    mode_src = 'EventCamera';
elseif exist('result', 'var') && (isprop(result, 'Events_ON') || isfield(result, 'Events_ON'))
    sim_src = result;
    mode_src = 'Model';
elseif exist('out', 'var') && (isprop(out, 'Events_ON') || isfield(out, 'Events_ON'))
    sim_src = out;
    mode_src = 'Model';
else
    error(['No simulation output found in the workspace. ', ...
           'Run EventCamera.slx (produces ''out'') or Model.slx (produces ''result'') first.']);
end

% 2. Extract signal arrays and independent time vectors
if strcmp(mode_src, 'EventCamera')
    [ev_data, t_ev]    = unpack_sim_signal(sim_src.Events, sim_src);
    [img_data, t_real] = unpack_sim_signal(sim_src.Real, sim_src);

    n_ev   = get_num_frames(ev_data);
    n_real = get_num_frames(img_data);

    if isempty(t_ev),   t_ev   = (0:n_ev-1)' / fps;   end
    if isempty(t_real), t_real = (0:n_real-1)' / fps; end

    get_ev_rgb    = @(idx) extract_event_rgb_frame(ev_data, idx);
    get_img_frame = @(idx) extract_real_frame(img_data, idx);
else
    [ev_on_data, t_ev] = unpack_sim_signal(sim_src.Events_ON, sim_src);
    [ev_off_data, ~]   = unpack_sim_signal(sim_src.Events_OFF, sim_src);
    [img_data, t_real] = unpack_sim_signal(sim_src.RealImage, sim_src);

    n_ev   = min(get_num_frames(ev_on_data), get_num_frames(ev_off_data));
    n_real = get_num_frames(img_data);

    if isempty(t_ev),   t_ev   = (0:n_ev-1)' / fps;   end
    if isempty(t_real), t_real = (0:n_real-1)' / fps; end

    get_ev_rgb    = @(idx) build_on_off_rgb(ev_on_data, ev_off_data, idx);
    get_img_frame = @(idx) extract_real_frame(img_data, idx);
end

t_ev   = t_ev(1:n_ev);
t_real = t_real(1:n_real);

% 3. Build a common time grid at constant FPS and map nearest frame indices
t_start = max(t_ev(1), t_real(1));
t_end   = min(t_ev(end), t_real(end));
t_grid  = (t_start : (1/fps) : t_end)';
num_steps = numel(t_grid);

idx_ev_sync   = interp1(t_ev,   (1:n_ev)',   t_grid, 'nearest', 'extrap');
idx_real_sync = interp1(t_real, (1:n_real)', t_grid, 'nearest', 'extrap');

fprintf('Mode: %s | Event frames: %d (dt=%.4fs) | Real frames: %d (dt=%.4fs)\n', ...
    mode_src, n_ev, mean(diff(t_ev)), n_real, mean(diff(t_real)));
fprintf('Synchronized duration: %.2f s (%d steps at %d FPS).\n', ...
    t_end - t_start, num_steps, fps);

% 4. Initialize side-by-side figure
first_ev_frame  = get_ev_rgb(idx_ev_sync(1));
first_img_frame = get_img_frame(idx_real_sync(1));

f = figure('Name', 'DVS vs Real (Real Time)', 'Position', [100, 100, 1100, 480], 'Color', 'w');

ax1 = subplot(1, 2, 1);
h_ev = imshow(first_ev_frame, 'Parent', ax1);
title_ev = title(ax1, sprintf('Events - Time: %.3f s', t_grid(1)), 'FontSize', 12, 'Interpreter', 'none');

ax2 = subplot(1, 2, 2);
h_img = imshow(first_img_frame, 'Parent', ax2);
title_img = title(ax2, sprintf('Real Image - Time: %.3f s', t_grid(1)), 'FontSize', 12, 'Interpreter', 'none');

% 5. Real-time synchronized playback (1 simulated second = 1 wall-clock second)
disp('Starting real-time playback...');
figure(f);
drawnow;

clock_start = tic;
k = 1;
while k <= num_steps && ishandle(f)
    t_current = t_grid(k);

    set(h_ev,  'CData', get_ev_rgb(idx_ev_sync(k)));
    set(h_img, 'CData', get_img_frame(idx_real_sync(k)));

    title_ev.String  = sprintf('Events - Time: %.2f s', t_current);
    title_img.String = sprintf('Real Image - Time: %.2f s', t_current);

    drawnow limitrate;

    elapsed_real = toc(clock_start);
    target_time  = t_grid(k) - t_start;
    wait_time    = target_time - elapsed_real;

    if wait_time > 0
        pause(wait_time);
        k = k + 1;
    else
        % Skip ahead to stay aligned with wall-clock time if rendering lags
        next_k = find((t_grid - t_start) >= elapsed_real, 1, 'first');
        if isempty(next_k)
            break;
        end
        k = max(k + 1, next_k);
    end
end
drawnow;
disp('Real-time playback complete.');

% 6. Optional synchronized MP4 export
if record_mp4
    fprintf('Saving synchronized MP4 at %d FPS to %s...\n', fps, video_filename);
    v = VideoWriter(video_filename, 'MPEG-4');
    v.FrameRate = fps;
    v.Quality = 95;
    open(v);
    cleanup_video = onCleanup(@() close(v));

    for k = 1:num_steps
        frame_ev   = to_uint8_rgb(get_ev_rgb(idx_ev_sync(k)));
        frame_real = to_uint8_rgb(get_img_frame(idx_real_sync(k)));

        if size(frame_real, 1) ~= size(frame_ev, 1) || size(frame_real, 2) ~= size(frame_ev, 2)
            frame_real = imresize(frame_real, [size(frame_ev, 1), size(frame_ev, 2)]);
        end

        % Concatenate side-by-side: [Events | white divider | Real Image]
        sep = uint8(255 * ones(size(frame_ev, 1), 8, 3));
        combined = [frame_ev, sep, frame_real];

        % Enforce even dimensions for MPEG-4 encoding
        [height, width, ~] = size(combined);
        combined = combined(1:(height - rem(height, 2)), 1:(width - rem(width, 2)), :);

        writeVideo(v, combined);
    end

    clear cleanup_video;
    fprintf('Video saved to: %s\n', fullfile(pwd, video_filename));
end

%% Local Helper Functions
function [data, t] = unpack_sim_signal(sig, parent_obj)
    if isa(sig, 'Simulink.SimulationData.Signal')
        sig = sig.Values;
    end
    if isa(sig, 'timeseries')
        t = double(sig.Time(:));
        data = sig.Data;
        if sig.IsTimeFirst && ndims(data) >= 3
            data = permute(data, [2:ndims(data), 1]);
        end
    else
        data = sig;
        t = [];
        if isprop(parent_obj, 'tout') || isfield(parent_obj, 'tout')
            t = double(parent_obj.tout(:));
        end
    end
end

function n = get_num_frames(mat)
    nd = ndims(mat);
    if nd <= 2
        n = 1;
    else
        n = size(mat, nd);
    end
end

function rgb = extract_event_rgb_frame(ev_data, idx)
    if ndims(ev_data) == 4
        rgb = ev_data(:, :, :, idx);
    elseif ndims(ev_data) == 3 && size(ev_data, 3) == 3
        rgb = ev_data;
    else
        ev_slice = double(ev_data(:, :, idx));
        rgb = cat(3, ev_slice > 0, ev_slice < 0, zeros(size(ev_slice)));
    end
end

function rgb = build_on_off_rgb(ev_on, ev_off, idx)
    if ndims(ev_on) == 4
        G = double(ev_on(:, :, 1, idx) > 0);
        R = double(ev_off(:, :, 1, idx) > 0);
    else
        G = double(ev_on(:, :, idx) > 0);
        R = double(ev_off(:, :, idx) > 0);
    end
    rgb = cat(3, R, G, zeros(size(R)));
end

function img = extract_real_frame(img_data, idx)
    if ndims(img_data) == 4
        img = img_data(:, :, :, idx);
        if size(img, 3) == 3 && ~isa(img, 'uint8')
            img = 0.2989 * img(:,:,1) + 0.5870 * img(:,:,2) + 0.1140 * img(:,:,3);
        elseif size(img, 3) == 1
            img = img(:, :, 1);
        end
    elseif ndims(img_data) == 3
        img = img_data(:, :, idx);
    else
        img = img_data;
    end
    if isfloat(img) && max(img(:)) > 1.0
        img = uint8(img);
    end
end

function out_rgb = to_uint8_rgb(frame)
    if isa(frame, 'uint8')
        u8 = frame;
    elseif islogical(frame)
        u8 = uint8(frame) * 255;
    else
        mx = max(frame(:));
        if mx <= 1.0
            u8 = uint8(max(0, min(1, double(frame))) * 255);
        else
            u8 = uint8(max(0, min(255, double(frame))));
        end
    end
    if size(u8, 3) == 1
        out_rgb = repmat(u8, [1, 1, 3]);
    else
        out_rgb = u8(:, :, 1:3);
    end
end
