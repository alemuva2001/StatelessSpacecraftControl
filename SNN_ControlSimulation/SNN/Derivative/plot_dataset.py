"""Interactive Matplotlib viewer for inspecting episode PID torques in the dataset."""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import numpy as np
import scipy.io

DEFAULT_DATA = str(Path(__file__).resolve().parents[2] / "Data")


class DatasetViewer:
    """Interactive plot window with slider and navigation buttons for dataset episodes."""

    def __init__(self, data_dir=DEFAULT_DATA):
        self.data_dir = data_dir

        # Discover all available episode indices
        self.episodes = []
        for f in os.listdir(data_dir):
            if f.startswith("ep_") and f.endswith("_states.mat"):
                ep_num = int(f.split("_")[1])
                self.episodes.append(ep_num)
        self.episodes.sort()

        if not self.episodes:
            print(f"No episodes found in {data_dir}")
            return

        self.current_idx = 0

        # Create figure and leave bottom margin for interactive controls
        self.fig, self.axes = plt.subplots(1, 3, figsize=(15, 5))
        plt.subplots_adjust(bottom=0.25)

        axfreq = plt.axes([0.2, 0.1, 0.6, 0.03])
        self.slider = Slider(
            ax=axfreq,
            label="Episode",
            valmin=self.episodes[0],
            valmax=self.episodes[-1],
            valinit=self.episodes[0],
            valstep=1,
        )
        self.slider.on_changed(self.update)

        axprev = plt.axes([0.1, 0.1, 0.05, 0.03])
        self.bprev = Button(axprev, "<")
        self.bprev.on_clicked(self.prev)

        axnext = plt.axes([0.85, 0.1, 0.05, 0.03])
        self.bnext = Button(axnext, ">")
        self.bnext.on_clicked(self.next)

        self.lines = [None, None, None]
        self.plot_current()
        plt.show()

    def load_episode(self, ep_num):
        """Load the PID torque array for a given episode number."""
        filepath = os.path.join(self.data_dir, f"ep_{ep_num:04d}_states.mat")
        if not os.path.exists(filepath):
            return None
        data = scipy.io.loadmat(filepath)
        if "torque_pid" not in data:
            return None
        return data["torque_pid"]

    def plot_current(self):
        """Render the 3-axis torque trajectories for the currently selected episode."""
        ep_num = self.episodes[self.current_idx]
        torque = self.load_episode(ep_num)

        if torque is None:
            self.fig.suptitle(f"Episode {ep_num} not found or invalid", fontsize=14, color="red")
            for ax in self.axes:
                ax.clear()
            self.fig.canvas.draw_idle()
            return

        t = np.arange(torque.shape[0]) * 0.1
        titles = ["X-Axis Torque (Roll)", "Y-Axis Torque (Pitch)", "Z-Axis Torque (Yaw)"]

        self.fig.suptitle(f"PID Torque - Dataset (Episode {ep_num})", fontsize=14, fontweight="bold")

        for i in range(3):
            if self.lines[i] is None:
                self.lines[i], = self.axes[i].plot(t, torque[:, i], color="#1f77b4", linewidth=1.5)
                self.axes[i].set_title(titles[i])
                self.axes[i].set_xlabel("Time [s]")
                self.axes[i].set_ylabel("Torque [Nm]")
                self.axes[i].grid(True, linestyle="--", alpha=0.7)
            else:
                self.lines[i].set_ydata(torque[:, i])
                self.lines[i].set_xdata(t)

            # Rescale axes dynamically for the current episode
            self.axes[i].relim()
            self.axes[i].autoscale_view()

        self.fig.canvas.draw_idle()

    def update(self, val):
        """Slider callback: jump to the selected or nearest available episode."""
        ep_num = int(self.slider.val)
        if ep_num in self.episodes:
            self.current_idx = self.episodes.index(ep_num)
        else:
            self.current_idx = np.argmin(np.abs(np.array(self.episodes) - ep_num))
            self.slider.set_val(self.episodes[self.current_idx])
            return
        self.plot_current()

    def next(self, event):
        if self.current_idx < len(self.episodes) - 1:
            self.current_idx += 1
            self.slider.set_val(self.episodes[self.current_idx])

    def prev(self, event):
        if self.current_idx > 0:
            self.current_idx -= 1
            self.slider.set_val(self.episodes[self.current_idx])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interactive dataset torque viewer.")
    parser.add_argument(
        "-d",
        "--dir",
        type=str,
        default=DEFAULT_DATA,
        help="Dataset directory (default: Data at project root)",
    )
    args = parser.parse_args()

    DatasetViewer(args.dir)
