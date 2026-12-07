"""Frame-to-event converter using the V2E emulator for MATLAB/Simulink.

Converts grayscale uint8 frames into a two-channel event matrix:
channel 0 for ON events (intensity increase) and channel 1 for OFF events
(intensity decrease).

MATLAB/Simulink usage:
    % InitFcn callback:
    py.importlib.reload(py.importlib.import_module('frame2events'));
    py.frame2events.reset();

    % Per-step call:
    events = double(py.frame2events.process(frame));
"""

import array
import os
import sys

import numpy as np

# Prevent OpenMP runtime conflicts when running PyTorch inside MATLAB on macOS.
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from v2ecore.emulator import EventEmulator

# Default V2E emulator parameters
POS_THRES = 0.1           # ON log-intensity contrast threshold
NEG_THRES = 0.1           # OFF log-intensity contrast threshold
SIGMA_THRES = 0.00        # Pixel threshold mismatch standard deviation
CUTOFF_HZ = 0.0           # Photoreceptor low-pass cutoff frequency (0 = instantaneous)
LEAK_RATE_HZ = 0.0        # Pixel leak event rate in Hz
REFRACTORY_PERIOD_S = 0.0 # Pixel refractory period in seconds
SHOT_NOISE_RATE_HZ = 0.0  # Shot noise rate per pixel in Hz
DEVICE = "cpu"            # Execution device ('cpu' or 'cuda')
DT = 0.01                 # Default frame time step in seconds


def _to_numpy_2d(frame):
    """Convert a MATLAB or array-like frame input into a 2D float64 array."""
    try:
        arr = np.array(frame, dtype=np.float64)
    except Exception:
        arr = np.array(list(frame), dtype=np.float64)

    if arr.ndim == 1:
        n = arr.size
        side = int(np.sqrt(n))
        if side * side == n:
            arr = arr.reshape(side, side)
        else:
            raise ValueError(f"frame2events: 1D frame with {n} elements is not square")

    if arr.ndim != 2:
        if arr.ndim == 3 and arr.shape[2] == 3:
            arr = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[:, :, 0]
        else:
            raise ValueError(f"frame2events: unexpected frame shape {arr.shape}")

    return arr


class Frame2EventConverter:
    """Stateful wrapper around V2E EventEmulator for step-by-step simulation."""

    def __init__(self, pos_thres=POS_THRES, neg_thres=NEG_THRES, dt=DT):
        self.pos_thres = pos_thres
        self.neg_thres = neg_thres
        self.dt = dt
        self.emulator = None
        self._call_count = 0

    def reset(self):
        """Reset internal emulator state and frame counter."""
        self.emulator = None
        self._call_count = 0
        print("[frame2events] Reset OK (V2E Emulator)", file=sys.stderr)

    def process(self, frame):
        """Process a grayscale [H, W] frame and return flattened [H, W, 2] events."""
        self._call_count += 1
        arr = _to_numpy_2d(frame)
        H, W = arr.shape

        if self.emulator is not None:
            if self.emulator.output_width != W or self.emulator.output_height != H:
                print(
                    f"[frame2events] Resolution change detected: "
                    f"{self.emulator.output_height}x{self.emulator.output_width} -> {H}x{W}. "
                    f"Resetting emulator.",
                    file=sys.stderr,
                )
                self.reset()
                self._call_count = 1

        if self.emulator is None:
            # Lazily initialize the emulator using the incoming frame dimensions.
            self.emulator = EventEmulator(
                pos_thres=self.pos_thres,
                neg_thres=self.neg_thres,
                sigma_thres=SIGMA_THRES,
                cutoff_hz=CUTOFF_HZ,
                leak_rate_hz=LEAK_RATE_HZ,
                refractory_period_s=REFRACTORY_PERIOD_S,
                shot_noise_rate_hz=SHOT_NOISE_RATE_HZ,
                device=DEVICE,
                output_width=W,
                output_height=H,
            )
            # The first frame initializes the V2E baseline and emits no events.
            t_frame = 0.0
            _ = self.emulator.generate_events(arr, t_frame)
            events_matrix = np.zeros((H, W, 2), dtype=np.float64)
            return array.array("d", events_matrix.flatten(order="F"))

        t_frame = (self._call_count - 1) * self.dt
        events = self.emulator.generate_events(arr, t_frame)

        # Accumulate ON and OFF event counts into an [H, W, 2] tensor.
        events_matrix = np.zeros((H, W, 2), dtype=np.float64)

        if events is not None and len(events) > 0:
            xs = events[:, 1].astype(np.int32)
            ys = events[:, 2].astype(np.int32)
            pols = events[:, 3]

            valid_mask = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
            on_mask = (pols > 0) & valid_mask
            off_mask = (pols < 0) & valid_mask

            np.add.at(events_matrix[:, :, 0], (ys[on_mask], xs[on_mask]), 1.0)
            np.add.at(events_matrix[:, :, 1], (ys[off_mask], xs[off_mask]), 1.0)

        # Flatten in column-major (Fortran) order for MATLAB compatibility.
        return array.array("d", events_matrix.flatten(order="F"))


# Module-level singleton exposed to MATLAB/Simulink
_converter = Frame2EventConverter()


def reset(dt=None):
    """Reset state and optionally synchronize the frame interval with Simulink."""
    if dt is not None:
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("frame2events: dt must be finite and positive")
        _converter.dt = dt
    _converter.reset()


def process(frame):
    """Process one grayscale [H, W] frame and return flattened [H, W, 2] events."""
    return _converter.process(frame)
