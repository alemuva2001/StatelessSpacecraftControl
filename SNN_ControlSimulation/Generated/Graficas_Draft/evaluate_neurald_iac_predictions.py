"""Offline observer RMSE of ORIGINAL IAC NeuralD on PD-CONTROLLED Data episodes.

Run with the project .venv Python. No learning or Simulink simulation.
Original weights and original normalization are pinned by SHA-256. Independent
episodes are batched, with chronological LIF/GRU state retained within each.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time

import h5py
import numpy as np
from scipy.io import loadmat, savemat
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "SNN/Derivative"))
from snn_controller import SpikingSatelliteController

WEIGHTS_HASH = "1d520d90a46b6e0675ebbb2813efcb93aea113b75de6e20bdf60ab0cd052af52"
STATS_HASH = "cd938f6809ce31345ef2aa8c5d5863fa79cb99ae445617bfb5c8283b66c76aad"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def latex_number(x):
    return f"${x:.4f}$"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    assert args.batch_size > 0
    assert args.device != "mps" or torch.backends.mps.is_available(), "MPS is unavailable."
    torch.set_num_threads(4)
    device = torch.device(args.device)
    output = ROOT / "Generated/outputs/neurald_iac_prediction_rmse"
    traces = output / "episodes"
    traces.mkdir(parents=True, exist_ok=True)
    weights = ROOT / "SNN/Derivative/Weights/IAC/best_model.pth"
    assert sha(weights) == WEIGHTS_HASH, "The specified original weights changed."
    archived = subprocess.check_output(
        ["git", "-c", "core.fsmonitor=false", "show", "43970ba:./Data/dataset_stats.npz"], cwd=ROOT
    )
    assert hashlib.sha256(archived).hexdigest() == STATS_HASH
    (output / "original_IAC_dataset_stats.npz").write_bytes(archived)
    stats = np.load(io.BytesIO(archived))
    local_stats = ROOT / "Data_D3/dataset_stats_legacy150.npz"
    with np.load(local_stats) as local:
        assert set(local.files) == set(stats.files)
        for key in stats.files:
            np.testing.assert_array_equal(local[key], stats[key])
    mean = torch.tensor(stats["torque_mean"], dtype=torch.float32, device=device)
    scale = torch.tensor(stats["torque_peak"], dtype=torch.float32, device=device)
    model = SpikingSatelliteController(num_steps=4, hidden_gru=128).to(device).eval()
    state_dict = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}, strict=True)
    data = ROOT / "Data"
    state_files = {int(p.stem.split("_")[1]): p for p in data.rglob("ep_*_states.mat")}
    event_files = {int(p.stem.split("_")[1]): p for p in data.rglob("ep_*_events.mat")}
    episodes = []
    for ep, path in sorted(state_files.items()):
        metadata = loadmat(path, simplify_cells=True)["meta"]
        parameters = metadata.get("parameters", {})
        if parameters.get("NeuralD") == 0 and parameters.get("NeuralP") == 0:
            assert parameters["Ideal"] == 1, "This protocol uses ideal conventional PD reference."
            episodes.append(ep)
    assert len(episodes) >= 2, "Insufficient PD-controlled episodes."
    records = []
    for ep in episodes:
        assert ep in state_files and ep in event_files, f"Missing episode {ep}."
        d = loadmat(state_files[ep], simplify_cells=True)
        target = np.asarray(d["torque_pid"], dtype=np.float64)
        t = np.asarray(d["time_control"], dtype=np.float64).ravel()
        m = d["meta"]
        p = m["parameters"]
        assert p["NeuralD"] == 0 and p["NeuralP"] == 0 and p["Ideal"] == 1, "Neural controller must NOT act on the trajectory."
        for flag in ["numerical_valid", "synchronized", "reference_valid", "label_consistent", "completed_horizon"]:
            assert bool(m[flag]), f"Invalid episode {ep}: {flag}."
        assert target.shape == (1201, 3) and len(t) == len(target) and np.isfinite(target).all()
        np.testing.assert_allclose(np.diff(t), 0.1, rtol=0, atol=1e-10)
        np.testing.assert_allclose(target, -np.asarray(d["omega_sim"]) * p["Kd"], rtol=0, atol=1e-10)
        np.testing.assert_allclose(d["torque_total"], d["torque_p"] + target, rtol=0, atol=1e-10)
        with h5py.File(event_files[ep], "r") as f:
            assert f["events_matrix"].shape == (1201, 256, 256, 2)
            np.testing.assert_allclose(np.asarray(f["event_time"]).ravel(), t, rtol=0, atol=1e-9)
        records.append(dict(episode=ep, target=target, time=t, state_file=state_files[ep], event_file=event_files[ep],
                            state_sha256=sha(state_files[ep]), event_sha256=sha(event_files[ep]),
                            flagged_unstable=bool(m.get("instability_detected", False)),
                            NeuralD=int(p["NeuralD"]), NeuralP=int(p["NeuralP"]), Ideal=int(p["Ideal"])))
    manifest = dict(weights_file=str(weights), weights_sha256=WEIGHTS_HASH, original_stats_sha256=STATS_HASH,
                    original_stats_git_source="43970ba:./Data/dataset_stats.npz",
                    local_equivalent_stats=str(local_stats), device=str(device), torch_version=torch.__version__,
                    batch_size=args.batch_size, evaluation_episodes=episodes, num_steps=4, input_size=256,
                    recurrent_state="Initialized once per episode, retained chronologically for every frame; independent batch members.",
                    output="Raw neural prediction after inverse ORIGINAL normalization; no filtering, clipping, shifting or smoothing.",
                    target="Saved torque_pid, verified as -Kd * omega_sim; derivative torque only, in N m.",
                    trajectory_controller="PD", NeuralD=0, NeuralP=0, Ideal=1, data_directory=str(data),
                    cohort="All complete Data episodes with NeuralD=0, NeuralP=0, Ideal=1. PD controls the spacecraft; IAC network is replayed offline only and cannot affect the saved trajectory.",
                    provenance_limit="The original checkpoint does not retain a historical training/validation filename manifest; no stronger historical non-exposure claim is made.",
                    initial_frame="Included; no frame is dropped.", statistic="One component RMSE per episode; mean, sample SD (N-1), maximum across episodes, in mN m.")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    pending = []
    for r in records:
        cache = traces / f"ep_{r['episode']:04d}_prediction.npz"
        if cache.exists():
            with np.load(cache) as c:
                assert str(c["weights_sha256"]) == WEIGHTS_HASH and str(c["stats_sha256"]) == STATS_HASH
                assert str(c["event_sha256"]) == r["event_sha256"] and str(c["state_sha256"]) == r["state_sha256"]
                assert c["prediction_Nm"].shape == r["target"].shape
        else:
            pending.append(r)
    start = time.monotonic()
    print(f"IAC weights verified; original normalization recovered; {len(records)} valid episodes, {len(pending)} pending; device={device}.", flush=True)
    for batch_start in range(0, len(pending), args.batch_size):
        batch = pending[batch_start:batch_start + args.batch_size]
        handles = [h5py.File(r["event_file"], "r") for r in batch]
        state = model.init_state(len(batch), device)
        predicted = []
        try:
            with torch.inference_mode():
                for k in range(1201):
                    # HDF5 reversed MATLAB dimensions: [T,W,H,C] -> [B,C,H,W].
                    frame = np.stack([np.asarray(f["events_matrix"][k]).transpose(2, 1, 0) for f in handles])
                    x = torch.from_numpy(np.ascontiguousarray(frame)).to(device=device, dtype=torch.float32)
                    y, state, _ = model(x, state, collect_metrics=False)
                    predicted.append(y * scale + mean)
                    if k % 100 == 0:
                        if device.type == "mps":
                            torch.mps.synchronize()
                        print(f"Batch {batch_start // args.batch_size + 1}, episodes {[r['episode'] for r in batch]}, frame {k+1}/1201, elapsed {time.monotonic()-start:.1f}s", flush=True)
            prediction = torch.stack(predicted).cpu().numpy().astype(np.float64)
            assert prediction.shape == (1201, len(batch), 3) and np.isfinite(prediction).all()
            for j, r in enumerate(batch):
                np.savez_compressed(traces / f"ep_{r['episode']:04d}_prediction.npz", time=r["time"],
                                    prediction_Nm=prediction[:, j, :], target_Nm=r["target"],
                                    weights_sha256=WEIGHTS_HASH, stats_sha256=STATS_HASH,
                                    state_sha256=r["state_sha256"], event_sha256=r["event_sha256"])
        finally:
            for f in handles:
                f.close()
        del state, predicted, prediction
        if device.type == "mps":
            torch.mps.empty_cache()
    rows = []
    for r in records:
        with np.load(traces / f"ep_{r['episode']:04d}_prediction.npz") as d:
            np.testing.assert_array_equal(d["target_Nm"], r["target"])
            rmse = np.sqrt(np.mean((d["prediction_Nm"] - d["target_Nm"]) ** 2, axis=0)) * 1e3
        rows.append(dict(episode=r["episode"], samples=len(r["time"]), flagged_unstable=r["flagged_unstable"],
                         rmse_x_mNm=rmse[0], rmse_y_mNm=rmse[1], rmse_z_mNm=rmse[2]))
    write_csv(output / "per_episode_rmse.csv", rows)
    rmse = np.array([[r[f"rmse_{axis}_mNm"] for axis in "xyz"] for r in rows])
    summary = []
    for j, axis in enumerate("xyz"):
        v = rmse[:, j]
        summary.append(dict(component=axis, episodes=len(v), mean_rmse_mNm=v.mean(),
                            sample_std_rmse_mNm=v.std(ddof=1), maximum_rmse_mNm=v.max(),
                            maximum_episode=episodes[int(v.argmax())]))
    write_csv(output / "rmse_summary.csv", summary)
    savemat(output / "evaluation_rmse.mat", dict(episodes=np.array(episodes), rmse_mNm=rmse,
                                                mean_rmse_mNm=rmse.mean(0), sample_std_rmse_mNm=rmse.std(0, ddof=1),
                                                max_rmse_mNm=rmse.max(0), weights_sha256=WEIGHTS_HASH, stats_sha256=STATS_HASH))
    lines = [r"\begin{table}[H]", r"    \centering",
             rf"    \caption{{Derivative torque prediction RMSE across the {len(records)} PD-controlled evaluation episodes, expressed in $\mathrm{{mN\,m}}$.}}",
             r"    \label{tab:NeuralD_PredictionRMSE}", r"    \small", r"    \begin{tabular}{@{}lccc@{}}",
             r"        \toprule", r"        \textbf{Component} & \textbf{Mean RMSE} & \textbf{Standard deviation} & \textbf{Maximum RMSE} \\", r"        \midrule"]
    for s in summary:
        cells = [latex_number(s[k]) for k in ["mean_rmse_mNm", "sample_std_rmse_mNm", "maximum_rmse_mNm"]]
        lines.append(rf"        $\tau_{{D,{s['component']}}}$ & " + " & ".join(cells) + r" \\")
    lines += [r"        \bottomrule", r"    \end{tabular}", r"\end{table}"]
    (output / "table_NeuralD_PredictionRMSE.tex").write_text("\n".join(lines) + "\n")
    manifest["runtime_s"] = time.monotonic() - start
    manifest["sources"] = [{k: str(v) if isinstance(v, Path) else v for k, v in r.items() if k not in ["time", "target"]} for r in records]
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    assert sha(weights) == WEIGHTS_HASH
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
