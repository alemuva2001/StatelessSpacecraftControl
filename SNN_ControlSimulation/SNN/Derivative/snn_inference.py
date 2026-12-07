"""Inference bridge connecting the derivative SNN controller to MATLAB/Simulink.

MATLAB usage:
    % Initialize once at simulation start:
    py.importlib.import_module('snn_inference');
    py.snn_inference.initialize('../SNN/Derivative/Weights/best_model.pth');

    % Per simulation step:
    torque = py.snn_inference.step(event_matrix);  % event_matrix: [H, W, 2]

    % Reset between episodes:
    py.snn_inference.reset();
"""

import os
import sys

import numpy as np
import torch

_SNN_DIR = os.path.dirname(os.path.realpath(__file__))
if _SNN_DIR not in sys.path:
    sys.path.insert(0, _SNN_DIR)

from snn_controller import SpikingSatelliteController, _preprocess_frame

# Inference configuration (must match the trained checkpoint architecture)
CONFIG = {
    "num_steps": 4,
    "hidden_gru": 128,
    "input_size": 256,
    "use_output_filter": False,  # Recurrent state already provides temporal smoothing
    "alpha_min": 0.08,           # Strong smoothing near rest to suppress jitter
    "alpha_max": 0.45,           # Faster response for large torque commands
    "alpha_t_ref": 0.25,         # Normalized torque fraction reaching alpha_max
    "zero_thresh_ratio": 0.005,  # Deadband ratio (0.5% of peak) when filtering is enabled
    "data_dir": os.path.abspath(os.path.join(_SNN_DIR, "../../Data_D")),
    "stats_filename": "dataset_stats.npz",
    "weights_dir": os.path.join(_SNN_DIR, "Weights"),
}

_model = None
_state = None
_stats = None
_device = None
_last_torque = None


def initialize(model_path: str = None):
    """Load the trained SNN weights and dataset normalization statistics."""
    global _model, _state, _stats, _device

    _device = torch.device("cpu")

    # Resolve dataset statistics path regardless of working directory
    data_dir = CONFIG["data_dir"]
    if not os.path.exists(data_dir):
        for candidate in [
            os.path.normpath(os.path.join(_SNN_DIR, data_dir)),
            os.path.join(_SNN_DIR, "Weights", "finetune"),
            os.path.join(_SNN_DIR, "Weights", "finetune_ideal"),
            os.path.abspath(os.path.join(_SNN_DIR, "../../Data")),
        ]:
            if os.path.exists(os.path.join(candidate, CONFIG["stats_filename"])):
                data_dir = candidate
                break

    stats_path = os.path.join(data_dir, CONFIG["stats_filename"])
    if not os.path.exists(stats_path):
        raise FileNotFoundError(
            f"Normalization stats file not found: '{stats_path}'. "
            "Provide the statistics matching the loaded weights."
        )

    s = np.load(stats_path)
    _stats = {k: torch.tensor(s[k], dtype=torch.float32) for k in s.files}
    print(f"[SNN] Loaded stats from {stats_path}")
    print(f"[SNN]   torque_mean = {_stats['torque_mean'].numpy()}")
    print(f"[SNN]   torque_peak = {_stats['torque_peak'].numpy()}")

    # Resolve default checkpoint path if none was provided
    if model_path is None:
        weights_dir = CONFIG["weights_dir"]
        if not os.path.exists(weights_dir):
            alt_w = os.path.normpath(os.path.join(_SNN_DIR, weights_dir))
            if os.path.exists(alt_w):
                weights_dir = alt_w
        model_path = os.path.join(weights_dir, "best_model.pth")

    _model = SpikingSatelliteController(
        num_steps=CONFIG["num_steps"],
        hidden_gru=CONFIG["hidden_gru"],
        learn_beta=True,
    ).to(_device)

    try:
        state_dict = torch.load(model_path, map_location=_device)

        # Strip '_orig_mod.' prefix if the checkpoint was saved from torch.compile()
        clean_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("_orig_mod."):
                clean_state_dict[k.replace("_orig_mod.", "")] = v
            else:
                clean_state_dict[k] = v

        _model.load_state_dict(clean_state_dict)
        print(f"[SNN] Model loaded from {model_path}")
    except FileNotFoundError:
        print(f"\n[WARNING] Model checkpoint not found at {model_path}.")
        print("[WARNING] Initialized with random weights (safe to ignore if USE_SNN=0).")
    except RuntimeError as exc:
        raise RuntimeError(
            "[SNN] Checkpoint does not match the current network architecture. "
            "Retrain with supervised_train.py or supervised_train_NVIDIA.py."
        ) from exc

    _model.eval()
    reset()
    print("[SNN] Ready for inference.")


def reset():
    """Reset internal SNN membrane potentials and GRU hidden state."""
    global _state, _last_torque
    if _model is None:
        raise RuntimeError("Call initialize() before reset().")
    _state = _model.init_state(batch_size=1, device=_device)
    _last_torque = None
    print("[SNN] Internal state reset.")


def step(raw_event_matrix) -> list:
    """Process one [H, W, 2] event frame and return [Tx, Ty, Tz] plus telemetry."""
    global _state, _last_torque

    if _model is None or _state is None:
        raise RuntimeError("Call initialize() before step().")

    try:
        arr = np.asarray(memoryview(raw_event_matrix), dtype=np.float32)
    except Exception:
        try:
            arr = np.array(raw_event_matrix, dtype=np.float32)
        except Exception:
            arr = np.array(list(raw_event_matrix), dtype=np.float32)

    # Preprocess and resize input frame to [1, 2, input_size, input_size]
    tensor_in = _preprocess_frame(arr, CONFIG["input_size"], _device)

    with torch.no_grad():
        torque_norm, _state, metrics = _model(tensor_in, _state)

    torque_real = (
        torque_norm.squeeze().cpu() * _stats["torque_peak"] + _stats["torque_mean"]
    )
    torque_real_np = torque_real.numpy().copy()

    if CONFIG.get("use_output_filter", False):
        # Optional amplitude-dependent exponential moving average (EMA) filter
        alpha_min = CONFIG.get("alpha_min", 0.08)
        alpha_max = CONFIG.get("alpha_max", 0.45)
        t_ref_ratio = CONFIG.get("alpha_t_ref", 0.25)
        zero_ratio = CONFIG.get("zero_thresh_ratio", 0.005)
        peak_np = _stats["torque_peak"].numpy()

        if _last_torque is None:
            _last_torque = torque_real_np.copy()

        for i in range(3):
            mag = abs(torque_real_np[i]) / peak_np[i]
            scale = min(1.0, mag / t_ref_ratio)
            alpha_i = alpha_min + (alpha_max - alpha_min) * scale

            _last_torque[i] = alpha_i * torque_real_np[i] + (1.0 - alpha_i) * _last_torque[i]

            if abs(_last_torque[i]) < zero_ratio * peak_np[i]:
                _last_torque[i] = 0.0
    else:
        _last_torque = torque_real_np

    return _last_torque.tolist() + [
        metrics.get("fr_layer1", 0.0),
        metrics.get("fr_layer2", 0.0),
        metrics.get("fr_layer3", 0.0),
        metrics.get("gru_abs", 0.0),
    ]


if __name__ == "__main__":
    print("Running SNN inference smoke test...")
    initialize()

    # Empty frame (expected torque near zero)
    dummy_frame = np.zeros((256, 512, 2), dtype=np.float32)
    torque = step(dummy_frame)
    print(f"Empty frame -> torque: {[f'{v:.6f}' for v in torque]} Nm")

    # Sparse random events
    np.random.seed(42)
    rand_on = np.random.binomial(1, 0.05, (256, 512)).astype(np.float32)
    rand_off = np.random.binomial(1, 0.05, (256, 512)).astype(np.float32)
    random_frame = np.stack([rand_on, rand_off], axis=-1)
    torque2 = step(random_frame)
    print(f"Random frame -> torque: {[f'{v:.6f}' for v in torque2]} Nm")
    print("Inference smoke test completed.")
