"""Compute and save torque normalization statistics across all dataset episodes.

Run once before training, or whenever the dataset is regenerated.
Output: Data/dataset_stats.npz relative to the project root.
"""

import glob
import os

import numpy as np
import scipy.io

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../Data"))


def compute_stats():
    all_t = []

    state_files = sorted(glob.glob(os.path.join(DATA_DIR, "ep_*_states.mat")))
    if not state_files:
        raise FileNotFoundError(f"No episode state files found in '{DATA_DIR}'")

    print(f"Analyzing {len(state_files)} episodes...")

    for path in state_files:
        d = scipy.io.loadmat(path)
        all_t.append(d["torque_pid"].astype(np.float32))

    t = np.concatenate(all_t, axis=0)  # (N_total, 3)

    # Compute per-axis mean to center targets around zero
    torque_mean = t.mean(axis=0)
    t_centered = t - torque_mean

    # Compute global maximum absolute amplitude per axis (MaxAbs scaling)
    torque_peak = np.max(np.abs(t_centered), axis=0)  # (3,)
    stats = {
        "torque_mean": torque_mean,
        "torque_std": t.std(axis=0),
        "torque_peak": torque_peak.astype(np.float32),
    }
    # Guard against division by zero on constant axes
    stats["torque_std"] = np.where(stats["torque_std"] < 1e-8, 1.0, stats["torque_std"])

    out_path = os.path.join(DATA_DIR, "dataset_stats.npz")
    np.savez(out_path, **stats)

    print(f"\nStatistics saved to: {out_path}")
    print(f"  torque_mean = {stats['torque_mean']}")
    print(f"  torque_std  = {stats['torque_std']}")
    print(f"  torque_peak = {stats['torque_peak']}")
    print("\nRun supervised_train.py to train with these normalization stats.")


if __name__ == "__main__":
    compute_stats()
