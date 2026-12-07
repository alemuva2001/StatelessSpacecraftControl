function drawCamera(R_c)
%DRAWCAMERA Plot the camera origin and rotated RGB body axes in 3D space.
%   R_c is the 3x3 rotation matrix from camera frame to world frame.

    % Plot camera center at the origin
    plot3(0, 0, 0, 'ks', 'MarkerSize', 10, 'MarkerFaceColor', 'k', 'DisplayName', 'Camera');
    hold on;

    % Local camera basis vectors
    local_X = [1; 0; 0]; % Right
    local_Y = [0; 1; 0]; % Down
    local_Z = [0; 0; 1]; % Optical axis (forward)

    % Rotate basis vectors into the world frame
    world_X = R_c * local_X;
    world_Y = R_c * local_Y;
    world_Z = R_c * local_Z;

    axis_length = 250;
    v_X = world_X * axis_length;
    v_Y = world_Y * axis_length;
    v_Z = world_Z * axis_length;

    % Plot X (red), Y (green), and Z (blue) camera axes
    quiver3(0, 0, 0, v_X(1), v_X(2), v_X(3), 0, ...
        'Color', 'r', 'LineWidth', 2, 'MaxHeadSize', 0.5, 'DisplayName', 'X_c (Right)');
    quiver3(0, 0, 0, v_Y(1), v_Y(2), v_Y(3), 0, ...
        'Color', 'g', 'LineWidth', 2, 'MaxHeadSize', 0.5, 'DisplayName', 'Y_c (Down)');
    quiver3(0, 0, 0, v_Z(1), v_Z(2), v_Z(3), 0, ...
        'Color', 'b', 'LineWidth', 2, 'MaxHeadSize', 0.5, 'DisplayName', 'Z_c (Optical)');
end
