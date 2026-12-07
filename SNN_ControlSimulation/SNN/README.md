# SNN Controllers

This directory contains the PyTorch / `snntorch` neural controllers that map star-field event-camera (DVS) frames directly to 3-axis spacecraft attitude control torques.

> **Status note:** The **Derivative branch (`Derivative/` — `NeuralD`)** is fully operational and validated in closed-loop simulation. The **Proportional branch (`Proportional/` — `NeuralP`)** is **not operational**: it does not currently work in closed loop and requires architectural improvements and training before it can be used for control.

---

## 1. Derivative Branch (`Derivative/` — `NeuralD`)

`NeuralD` replaces the derivative damping term of the conventional PD controller:

$$\mathbf{T}_D = -\mathbf{K}_d \odot \boldsymbol{\omega}$$

using only the two-channel ON/OFF event stream `[2, 256, 256]` produced by the star-field event camera.

### Architecture (`SpikingSatelliteController`)

Implemented in `Derivative/snn_controller.py`:

1. **Spiking Convolutional Encoder** (4 internal spike steps, learnable LIF decay $\beta$, fast-sigmoid surrogate gradient):
   - `Conv2d(2 -> 8, k=7, s=1, p=3)` + `LIF1` ($\beta_0 = 0.90$)
   - `Conv2d(8 -> 16, k=3, s=2, p=1)` + `LIF2` ($\beta_0 = 0.85$)
   - `Conv2d(16 -> 32, k=3, s=2, p=1)` + `LIF3` ($\beta_0 = 0.80$)
2. **Spatial Pooling & Feature Projection:**
   - Concatenates mean spike rate and final membrane potential (`64` channels) -> `AdaptiveAvgPool2d(8, 8)` -> `Linear(4096 -> 128) + LayerNorm + SiLU`.
3. **Temporal Integration & Torque Readout:**
   - `GRUCell(128 -> 128)` -> `temporal_head` (`LayerNorm -> Linear(128 -> 64) -> SiLU -> Linear(64 -> 3)`) to infer angular-rate damping across consecutive event frames.
   - Parallel `instant_head` (`Linear(128 -> 3)`) scaled by `0.25` for fast response to sharp disturbances.
   - Denormalized to physical Nm using dataset statistics (`torque_peak`, `torque_mean`) and smoothed in Simulink by a discrete first-order low-pass filter ($\tau_f = 0.1\text{ s}$).

### Files in `Derivative/`

| File / Folder | Purpose |
| :--- | :--- |
| `snn_controller.py` | `SpikingSatelliteController` definition and `_preprocess_frame` input normalizer. |
| `snn_inference.py` | MATLAB/Simulink bridge (`initialize`, `reset`, `step`) returning `[Tx, Ty, Tz]` plus firing-rate/GRU telemetry. |
| `training_common.py` | Shared TBPTT supervised training loop, episode dataset loader, and checkpointing. |
| `supervised_train.py` | Training entry point for macOS (MPS / CPU). |
| `supervised_train_NVIDIA.py` | Training entry point for NVIDIA GPUs (CUDA). |
| `compute_dataset_stats.py` | Computes `torque_mean`, `torque_std`, and `torque_peak` across episodes and saves `dataset_stats.npz`. |
| `plot_dataset.py` | Interactive Matplotlib viewer with slider to inspect episode PID torques. |
| `Weights/` | Saved `.pth` checkpoints: `IAC/best_model.pth` (initial 150-episode PD model), `finetune/` (final 250-episode model + `dataset_stats.npz`), and `best_model.pth` (active copy loaded by default). |

### Training & Usage

```bash
# 1. Compute normalization statistics (saved to dataset_stats.npz)
python SNN/Derivative/compute_dataset_stats.py

# 2. Train the derivative SNN
python SNN/Derivative/supervised_train.py          # macOS / MPS / CPU
python SNN/Derivative/supervised_train_NVIDIA.py   # NVIDIA CUDA
```

In Simulink (`Simulation/Model.slx`), `snn_inference.py` is loaded automatically in the `InitFcn` when `USE_SNN = 1`. Enable `NeuralD = 1` in `Simulation/Simulation.m` to close the loop with the derivative SNN.

---

## 2. Proportional Branch (`Proportional/` — `NeuralP`)

> **Not operational:** This branch is an experimental prototype and **does not currently work in closed-loop control**. The architecture needs further improvement and retraining before enabling `NeuralP = 1` in `Model.slx`.

`NeuralP` is intended to replace the proportional + gyroscopic compensation branch ($\mathbf{T}_P = \mathbf{K}_p \odot \mathbf{q}_{e,v} + \boldsymbol{\omega} \times (\mathbf{I}\boldsymbol{\omega})$) directly from event frames while retaining attitude-error memory across silent intervals.

### Current Prototype Files (`Proportional/scripts/`)

| File | Purpose |
| :--- | :--- |
| `proportional_model.py` | `ProportionalSNN` (2-layer Conv-LIF + spatial pooling + `GRUCell` + gated non-leaky error state) and `build_model`. |
| `neurald_transfer_model.py` | `NeuralDTransferSNN`, reusing the frozen `NeuralD` 3-layer Conv-LIF encoder with a trainable recurrent proportional head. |
| `proportional_data.py` & `episode_store.py` | Episode loading, splitting, `p_plus_gyro` label checks, and RAM/streaming cache. |
| `torque_objective.py` | Standard MSE and amplitude-balanced torque loss weighting. |
| `train.py` | TBPTT training script (scratch, `NeuralD` encoder transfer, or fine-tuning). |
| `proportional_inference.py` & `proportional_snn_step.m` | Simulink interface (`initialize`, `reset`, `step`). Outputs zero torque with a warning if no `.pt` checkpoint is present, so `Model.slx` runs safely when `NeuralP = 0`. |
