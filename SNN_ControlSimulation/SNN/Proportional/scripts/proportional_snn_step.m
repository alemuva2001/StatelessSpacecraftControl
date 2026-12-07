function [torque, telemetry] = snn_controller_P(event_matrix, USE_SNN)
%SNN_CONTROLLER_P Simulink interface for the proportional SNN controller.
%   Calls the Python proportional_inference module to map a two-channel
%   event frame [H, W, 2] to a 3-axis proportional + gyroscopic torque [Nm].

    % Declare Python and conversion calls as extrinsic for Simulink code generation
    coder.extrinsic('py.importlib.import_module');
    coder.extrinsic('py.importlib.reload');
    coder.extrinsic('py.proportional_inference.initialize');
    coder.extrinsic('py.proportional_inference.step');
    coder.extrinsic('cell2mat');
    coder.extrinsic('cell');
    coder.extrinsic('double');

    if nargin < 2
        USE_SNN = 1;
    end

    torque = zeros(3, 1);
    telemetry = zeros(4, 1);
    if USE_SNN == 0
        return;
    end

    % Initialize the Python module once per simulation run
    persistent initialized
    if isempty(initialized)
        mod = py.importlib.import_module('proportional_inference');
        py.importlib.reload(mod);
        py.proportional_inference.initialize();
        initialized = true;
    end

    % Pass event_matrix directly to Python (uses memoryview for NumPy 2.x compatibility)
    py_out = py.proportional_inference.step(event_matrix);

    % Convert Python list output to a MATLAB double vector
    out_array = double(cell2mat(cell(py_out)));

    torque(1) = out_array(1);
    torque(2) = out_array(2);
    torque(3) = out_array(3);
end
