# Thesis Figures and Analysis Scripts

MATLAB and Python scripts (located in `Graficas_Draft/`) used to generate the quantitative tables, summary datasets, and publication-ready figures (`.pdf`, `.png`, `.fig`) for the thesis.

> **Note:** All figure scripts read pre-saved simulation datasets (`Data_D/`, `Data_DVS/`, `Data_EKF/`, `MonteCarlo/`, and intermediate `.mat` files under `Generated/outputs/`) and export figures to `Generated/Thesis_Draft_Figures/`.

---

## 1. Shared Plot Style & Export Helpers

| File | Function | Outputs |
| :--- | :--- | :--- |
| `thesis_plot_style.m` | Defines shared visual settings (`standard` and `compact` profiles: dimensions, LaTeX font sizes, line widths, 600 DPI PNG, and color palette). | Style struct `s`. |
| `thesis_figure.m` | Creates a `tiledlayout` figure using `thesis_plot_style` without modifying global MATLAB `groot` defaults. | `[fig, tl, ax]` handles. |
| `thesis_export_figure.m` | Exports a figure layout at its physical dimensions to `.fig`, vector `.pdf`, and 600 DPI `.png`. | `<basename>.fig`, `<basename>.pdf`, `<basename>.png`. |

---

## 2. Spacecraft Dynamics Verification

| File | Function | Outputs |
| :--- | :--- | :--- |
| `verify_spacecraft_model.m` | Runs torque-free conservation checks on `Model.slx` (angular momentum, rotational kinetic energy, and quaternion unit norm). | `ModelVerification_AngularMomentum`, `ModelVerification_RotationalEnergy`, `ModelVerification_QuaternionNorm` (`.pdf`/`.png`/`.fig`), plus `verification_data.mat` and `verification_summary.csv`. |

---

## 3. Event-Camera (DVS / V2E) Validation

| File | Function | Outputs |
| :--- | :--- | :--- |
| `analyze_dvs_dataset.py` | Computes pixel-level binary occupancy metrics (Precision, Recall, F1, IoU, count RMSE) across all saved `Data_DVS` episodes. | `per_episode_metrics.csv`, `pooled_metrics.csv`, `summary_metrics.csv`, `analysis_manifest.json`, `table_DVS_ValidationResults.tex`. |
| `plot_dvs_thesis_results.m` | Plots ON/OFF event counts comparing the custom Simulink DVS model against V2E. | `DVS_Comparison` (`.pdf`/`.png`/`.fig`). |
| `plot_dvs_disturbance_activity.m` | Plots prescribed disturbance torques alongside resulting DVS event activity for the reference episode. | `DVS_Disturbance_Activity` (`.pdf`/`.png`/`.fig`). |
| `plot_dvs_spacetime.m` | Renders the 3D space-time `(t, x, y)` ON/OFF event cloud of the saved DVS episode. | `DVS_Events_SpaceTime` (`.pdf`/`.png`/`.fig`). |

---

## 4. EKF Estimator & Conventional PD Baseline

| File | Function | Outputs |
| :--- | :--- | :--- |
| `analyze_ekf_results.m` | Evaluates EKF quaternion and angular-velocity estimation errors across all `Data_EKF` episodes. | `EKF_QuaternionComparison`, `EKF_AngularVelocityComparison`, `EKF_RMSE_Distributions` (`.pdf`/`.png`/`.fig`), `ekf_analysis.mat`, `per_episode_metrics.csv`, `rmse_summary.csv`, `table_quaternion_rmse.tex`, `table_angular_velocity_rmse.tex`. |
| `analyze_pd_performance.m` | Computes closed-loop PD baseline statistics (peak/residual attitude error, recovery times, control effort) over `Data_EKF`. | `pd_performance.mat`, `per_episode_metrics.csv`, `performance_summary.csv`, `excluded_files.csv`, `table_PD_Performance.tex`. |
| `audit_pd_residual_precision.py` | Audits near-zero residual attitude angles directly from saved PD state logs. | `per_episode.csv`, `summary.csv`, `summary.json`. |
| `plot_pd_control_results.m` | Plots true attitude pointing error and applied total PD + gyro torque for a representative `Data_EKF` episode. | `PD_PointingError`, `PD_ControlTorque` (`.pdf`/`.png`/`.fig`). |
| `plot_episode_disturbance_torques.m` | Plots the 3-axis rectangular disturbance pulses of a saved `Data_EKF` episode (e.g., episode 72). | `DisturbanceTorques_EKF_Episode_0072` (`.pdf`/`.png`/`.fig`), `*_disturbance_data.mat`, `*_pulses.csv`. |

---

## 5. Derivative SNN (`NeuralD`) — Offline Prediction & Nominal Closed-Loop

| File | Function | Outputs |
| :--- | :--- | :--- |
| `evaluate_neurald_iac_predictions.py` | Computes offline observer RMSE of the initial `IAC` `NeuralD` model on PD-controlled episodes. | `evaluation_rmse.mat`, `per_episode_rmse.csv`, `rmse_summary.csv`, `manifest.json`, `table_NeuralD_PredictionRMSE.tex`. |
| `generate_neurald_torque_prediction.py` | Exports 3-axis offline torque prediction traces (`T_SNN_D` vs. `T_D`) from the evaluation cohort. | `prediction.mat`, `prediction.csv`, `per_episode_rmse.csv`, `manifest.json`. |
| `plot_neurald_torque_prediction.m` | Plots the 3-axis offline teacher vs. `NeuralD` torque prediction traces. | `NeuralD_TorquePrediction` (`.pdf`/`.png`/`.fig`). |
| `generate_neurald_closed_loop.m` | Runs paired PD vs. `IAC` `NeuralD` closed-loop impulse simulations. | Archived paired simulation runs under `Generated/outputs/neurald_closed_loop/`. |
| `analyze_neurald_closed_loop.m` | Aggregates metrics across the 100 paired PD vs. `IAC` closed-loop episodes and plots the recovery ensemble. | `NeuralD_RecoveryEpisodes` (`.pdf`/`.png`/`.fig`), `paired_results.mat`, `per_episode.csv`, `summary.csv`, `manifest.json`. |
| `plot_neurald_pointing_error.m` | Plots true quaternion error components and total pointing error angle for the representative PD vs. Hybrid pair. | `NeuralD_PointingError` (`.pdf`/`.png`/`.fig`), `representative_attitude_errors.mat`, `representative_attitude_errors.csv`. |

---

## 6. Generalization & Monte Carlo Campaigns

| File | Function | Outputs |
| :--- | :--- | :--- |
| `identify_generalization_checkpoint.py` | Verifies which archived `NeuralD` checkpoint produced the Monte Carlo campaign via causal output replay. | `checkpoint_replay_identification.json`. |
| `analyze_generalization_campaigns.m` | Audits and aggregates all 2,700 paired scenarios (2,000 main `MonteCarlo` across 4 groups + 700 extended operating-limit bands). | `generalization_results.mat`, `campaign_summary.csv`, `metric_statistics.csv`, `numerical_review_cases.csv`. |
| `plot_generalization_campaigns.m` | Generates all generalization and operating-limit figures from `generalization_results.mat`. | `MonteCarloAttitudeGeneralization`, `MonteCarloVelocityGeneralization`, `MonteCarloInertiaGeneralization`, `MonteCarloDisturbanceGeneralization`, `MonteCarloRecoverySummary`, `ExtendedOperatingLimitsRecovery`, `OperatingLimitsExamples` (`.pdf`/`.png`/`.fig`), plus `*_bins.csv` and `selected_operating_examples.*`. |

---

## 7. Chapter 6 — Retraining, Firing Activity & Final Network Evaluation

| File | Function | Outputs |
| :--- | :--- | :--- |
| `evaluate_final_neurald_on_saved_scenarios.m` | Replays the final fine-tuned `NeuralD` network on the 100 saved nominal scenarios. | Completed episode logs and `summary.mat` under `Generated/outputs/chapter06/`. |
| `analyze_ch06_retraining.m` | Compares PD, initial `IAC`, and final fine-tuned `NeuralD` across all 100 matched scenarios. | `retraining_results.mat`, `retraining_per_episode.csv`, `retraining_summary.csv`, `retraining_README.txt`, and calls table/figure generators below. |
| `write_ch06_retraining_table.m` | Formats the nominal PD vs. `IAC` vs. final `NeuralD` comparison table (including 0.5 deg recovery). | `table_RetrainingPerformance.tex`. |
| `complete_ch06_statistics.py` | Compiles Chapter 6 neural-activity summary tables from audited results. | `activity_full100_summary.csv`, `activity_full100_manifest.json`, `campaign_check.json`, `table_activity.tex`. |
| `plot_ch06_retraining_response.m` | Plots matched pointing error and applied derivative torque comparing PD, `IAC`, and final `NeuralD`. | `RetrainingResponse` (`.pdf`/`.png`/`.fig`). |
| `plot_ch06_recovery_episodes.m` | Plots all 100 matched recovery trajectories aligned to the end of the final disturbance. | `RetrainingRecoveryEpisodes` (`.pdf`/`.png`/`.fig`), `retraining_recovery_traces.csv`. |
| `plot_ch06_disturbance_profiles.m` | Plots the 6 zero-order-hold excitation profiles used in the generalization study. | `GeneralizationDisturbances` (`.pdf`/`.png`/`.fig`), `disturbance_profiles.mat`, `disturbance_profile_statistics.csv`. |
| `plot_ch06_firing_torque.m` | Plots total spiking activity alongside generated derivative torque on the representative episode. | `NeuralFiringAndTorque` (`.pdf`/`.png`/`.fig`), `neural_firing_and_torque.mat`, `neural_firing_and_torque.csv`. |
| `plot_ch06_neural_activity.m` | Plots final-network firing-rate time series and pooled activity-bin results. | `EventNeuralActivity`, `ActivityGroupedResults` (`.pdf`/`.png`/`.fig`), `representative_neural_activity.csv`. |
| `plot_ch06_activity_available.m` | Generates a provisional partial activity preview from completed episodes. | `ActivityGroupedResults_Provisional` (`.pdf`/`.png`/`.fig`), `activity_available.mat`. |
| `plot_ch06_episode.m` | Exports an individual completed scenario comparison during campaign generation. | `representative_episode.mat`, `representative_comparison.csv`. |
| `validate_ch06_plots.m` | Runs layout QA checks on Chapter 6 figures using completed scenario data. | QA verification output in `Thesis_Draft_Figures/validation_ch06/`. |
