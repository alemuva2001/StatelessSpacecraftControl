# Simulation Folder Guide

MATLAB scripts and Simulink models for closed-loop spacecraft attitude simulation, dataset generation, Monte Carlo robustness testing, event-camera validation, and post-processing analysis.

---

## 1. Simulink Models

| File | Description |
| :--- | :--- |
| `Model.slx` | Main closed-loop spacecraft attitude control model (rigid-body dynamics, star-field camera, custom DVS event model, optional V2E validation branch, EKF estimator, conventional PD + gyro controller, and `NeuralD` / `NeuralP` Python bridges). |
| `EventCamera.slx` | Standalone event-camera testbench comparing real intensity frames against generated events without the attitude control loop. |

---

## 2. Core Closed-Loop Simulation

### `Simulation.m`
Runs a single closed-loop episode of `Model.slx` and plots the celestial sphere, star trajectories, angular velocities, Euler angles, quaternions, attitude error vs. control torques, and the 3D event stream.

- **Key flags (top of script):** 
    - `Ideal`: The PD controller uses the attitude directly from the dynamic model or the attitude provided by the EKF.
    - `USE_SNN`: Enables the initialization of the python environment during the simulation.
    - `NeuralD`: Enable the use of the Derivative SNN
    - `NeuralP`: Enable the use of the Proportional SNN (The Proportional SNN do not works, but the structure of Model.slx is implemented).

- **Direct dependencies:** `Model.slx`, `generateStars.m`, `drawCamera.m`, and optionally `generate_excitation_profiles.m`.

### `generateStars.m`
Generates a uniformly distributed synthetic star field on the celestial sphere with random relative intensities in the range `[0.2, 1.0]`.
```matlab
[stars, s_intensity] = generateStars(num_stars, min_dist, max_dist);

[stars, s_intensity] = generateStars(100, 1000, 5000);
```

### `drawCamera.m`
Plots the camera optical center and rotated RGB body-frame axes (`X_c`, `Y_c`, `Z_c`) on the current 3D axes.
```matlab
drawCamera(R_c);
```

### `generate_excitation_profiles.m`
Builds 3-axis disturbance torque lookup tables (`p_time`, `p_val`) for the simulation, preserving the reference absolute impulse $|A| \cdot 0.1\text{ Nm}\cdot\text{s}$ across all 6 profile types (`impulse`, `long_pulse`, `smooth_pulse`, `double_pulse`, `oscillatory`, `damped_sine`).
```matlab
opts = struct('vary_parameters', true, 'recovery_margin', 30);
[p_time, p_val, info] = generate_excitation_profiles([], [p1 p2 p3]*1e-3, dt, "impulse", 120, true, opts);
```



---

## 3. Dataset Generation & Monte Carlo Campaigns

### `dataset_generation.m`
Generates batches of labeled episodes for supervised training, EKF evaluation (`V2E = 0`), or DVS/V2E validation (`V2E = 1`). Audits P/D label consistency and separates unstable or non-ready episodes into `review/` and `unstable/`.
```matlab
dataset_options = struct('num_episodes', 200, 'Ideal', 0, 'V2E', 0);
dataset_generation
```
Set `'V2E', 1` to enable the V2E branch at `dt = 0.01 s` and save `ep_XXXX_dvs.mat`.

### `MonteCarlo.m`
Runs seeded Monte Carlo robustness sweeps comparing conventional `PD` vs. `NeuralD` across `velocity`, `attitude`, `inertia`, and `perturbation` parameter groups, with optional recorded-episode replay (`replay_states_file`).
```matlab
mc_options = struct('vary', {{'velocity', 'inertia'}}, 'NeuralD', 1, 'Ideal', 1, 'num_episodes', 200);
MonteCarlo
```

### `configure_v2e_validation.m` & `initialize_v2e_validation.m`
- `configure_v2e_validation(model_file, enabled)`: Toggles the `V2E_Validation` subsystem and its `Events_Matrix_Val` logger in memory without modifying `Model.slx` on disk.
- `initialize_v2e_validation(project_root, dt)`: Called from the `Model.slx` `InitFcn` when `V2E = 1`; reloads `Simulation/frame2events.py` and synchronizes its frame interval with Simulink `dt`.
- `frame2events.py`: Python wrapper around the V2E `EventEmulator` used by `Model.slx` (`V2E_Validation`) to generate reference ON/OFF event frames from grayscale images.

---

## 4. Event-Camera (DVS / V2E) Validation & Playback

### `compare_events.m`
Computes per-frame accuracy and ON/OFF F1 scores comparing `result.Events_ON`/`Events_OFF` against `result.Events_Matrix_Val` (V2E), and plays both event streams side by side in real time.
```matlab
compare_events
```

### `evaluate_dvs_v2e.m`
Function-based DVS vs. V2E evaluator on an exact shared sampling grid (no interpolation). Computes pooled Precision, Recall, F1, IoU, and count RMSE, plots ON/OFF event counts, and optionally exports PDF, PNG, and CSV files.
```matlab
out = evaluate_dvs_v2e(result.Events_ON, result.Events_OFF, result.Events_Matrix_Val, result.tout, ...
    ExportFolder='DVS_validation');
```

### `plot_dvs_validation.m`
Standalone script version of DVS/V2E evaluation reading `result` from the base workspace. Displays the metrics table, plots ON/OFF event counts, stores `dvs_validation` in the workspace, and exports PDF, PNG, and CSV files to `Simulation/DVS_validation/`.
```matlab
plot_dvs_validation
```

### `DVS_Comparison.m`
Synchronized real-time side-by-side viewer for DVS events vs. intensity frames (works with either `EventCamera.slx` output `out` or `Model.slx` output `result`). Set `record_mp4 = true` to export `Simulacion_DVS.mp4`.
```matlab
DVS_Comparison
```

### `EventosAnimation.m`
Real-time 2D dark-background playback (10 Hz) of ON (green) and OFF (red) events using the `x_ON`, `y_ON`, `t_ON`, `x_OFF`, `y_OFF`, `t_OFF`, `W`, and `H` variables created by `Simulation.m`.
```matlab
EventosAnimation
```

### `explorador_pixeles.m`
Interactive pixel debugger: displays the cumulative `ON + OFF` event heatmap on the left and plots the `Events_ON` / `Events_OFF` time series for any clicked pixel on the right.
```matlab
explorador_pixeles(result.Events_ON, result.Events_OFF, result.tout)
```

---

## 5. Control & SNN Evaluation Scripts

### `evaluate_control_episode.m`
Computes physical closed-loop metrics for an episode: peak/final/residual attitude error (deg), squared-torque effort integrals (`J_total`, `J_D`), peak torques, and recovery times at 5 deg, 1 deg, and 0.5 deg thresholds (requiring a 2 s hold).
```matlab
[metrics, err_deg] = evaluate_control_episode(result.tout, result.q, q_0, ...
    result.T_control_PID, result.T_control_D, excitation_info.last_disturbance_end);
```

### `evaluate_torque_error.m`
Compares `T_SNN_D` (or legacy `T_control_SNN`) against conventional `T_control_D` using zero-order-hold alignment when sampling grids differ. Prints per-axis MSE, RMSE, MAE, and global MSE, and optionally plots torque overlays, residuals, and an MSE bar chart.
```matlab
eval_res = evaluate_torque_error(result);        % with plots
eval_res = evaluate_torque_error(result, false); % metrics only
```

### `plot_torque_error.m`
Generates a combined 4x2 figure showing quaternion attitude error, 3-axis conventional D vs. SNN torques, per-axis torque errors with MSE annotations, and exports a vector PDF to `SimSNN-PD.pdf`.
```matlab
plot_torque_error
```

### `SNN_monitor.m`
Plots internal `NeuralD` telemetry logged in `result.SNN_activity`: spiking firing rates of Conv-LIF layers 1–3 and mean absolute GRU activation. Requires uncommenting `To Workspace14` (`SNN_activity`) in `Model.slx` before simulating with `USE_SNN = 1` and `NeuralD = 1`.
```matlab
SNN_monitor
```
