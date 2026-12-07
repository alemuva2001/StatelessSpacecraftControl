"""Export original IAC prediction traces from the same cohort as the RMSE table.

The default illustrative episode is nearest the cohort median combined RMSE.
Uses verified cached predictions; no training, inference or Simulink rerun.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.io import loadmat, savemat

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_HASH = "1d520d90a46b6e0675ebbb2813efcb93aea113b75de6e20bdf60ab0cd052af52"
STATS_HASH = "cd938f6809ce31345ef2aa8c5d5863fa79cb99ae445617bfb5c8283b66c76aad"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", type=int, default=None)
    args = parser.parse_args()
    evaluation = ROOT / "Generated/outputs/neurald_iac_prediction_rmse"
    audit = json.loads((evaluation / "manifest.json").read_text())
    assert audit["weights_sha256"] == WEIGHTS_HASH and audit["original_stats_sha256"] == STATS_HASH
    assert audit["trajectory_controller"] == "PD" and audit["NeuralD"] == 0 and audit["NeuralP"] == 0
    with (evaluation / "per_episode_rmse.csv").open() as f:
        rows = list(csv.DictReader(f))
    if args.episode is None:
        combined = np.array([np.linalg.norm([float(r[f"rmse_{a}_mNm"]) for a in "xyz"]) for r in rows])
        args.episode = int(rows[int(np.argmin(abs(combined - np.median(combined))))]["episode"])
        selection = "Nearest median combined component RMSE across all PD-controlled evaluation episodes."
    else:
        selection = "Explicit episode selection from the PD-controlled evaluation cohort."
    assert args.episode in audit["evaluation_episodes"]
    source = next(r for r in audit["sources"] if r["episode"] == args.episode)
    state_file = Path(source["state_file"])
    event_file = Path(source["event_file"])
    weights_file = Path(audit["weights_file"])
    stats_file = evaluation / "original_IAC_dataset_stats.npz"
    assert sha(weights_file) == WEIGHTS_HASH and sha(stats_file) == STATS_HASH
    assert sha(state_file) == source["state_sha256"] and sha(event_file) == source["event_sha256"]
    cache = evaluation / "episodes" / f"ep_{args.episode:04d}_prediction.npz"
    with np.load(cache) as saved:
        assert str(saved["weights_sha256"]) == WEIGHTS_HASH and str(saved["stats_sha256"]) == STATS_HASH
        t, prediction, target = saved["time"].copy(), saved["prediction_Nm"].copy(), saved["target_Nm"].copy()
    original = loadmat(state_file, simplify_cells=True)
    p = original["meta"]["parameters"]
    assert p["NeuralD"] == 0 and p["NeuralP"] == 0 and p["Ideal"] == 1
    np.testing.assert_array_equal(target, original["torque_pid"])
    np.testing.assert_array_equal(t, original["time_control"].ravel())
    np.testing.assert_allclose(target, -original["omega_sim"] * p["Kd"], rtol=0, atol=1e-10)
    assert target.shape == prediction.shape == (len(t), 3) and np.isfinite(prediction).all()
    breaks = np.asarray(p["p_time"]).ravel()
    active = np.any(np.asarray(p["p_val"]) != 0, axis=0)
    starts = breaks[active & ~np.r_[False, active[:-1]] & (breaks <= t[-1])]
    rmse = np.sqrt(np.mean((prediction - target) ** 2, axis=0))
    with (evaluation / "per_episode_rmse.csv").open() as f:
        row = next(r for r in csv.DictReader(f) if int(r["episode"]) == args.episode)
    np.testing.assert_allclose(rmse * 1000, [float(row[f"rmse_{a}_mNm"]) for a in "xyz"], rtol=0, atol=1e-12)
    output = ROOT / "Generated/outputs/neurald_torque_prediction"
    if output.exists() and (output / "manifest.json").exists():
        old = json.loads((output / "manifest.json").read_text())
        if old.get("weights_sha256") != WEIGHTS_HASH:
            base = ROOT / "Generated/outputs/previous_prototype/neurald_torque_prediction_later_weights"
            archive, index = base, 1
            while archive.exists():
                archive = base.with_name(base.name + f"_{index}")
                index += 1
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(output), str(archive))
    output.mkdir(parents=True, exist_ok=True)
    with np.load(stats_file) as stats:
        scale, mean = stats["torque_peak"].tolist(), stats["torque_mean"].tolist()
    info = dict(
        episode=args.episode, states_file=str(state_file), events_file=str(event_file),
        weights_file=str(weights_file), weights_sha256=WEIGHTS_HASH,
        model_version="Original IAC NeuralD", normalization_file=str(stats_file),
        normalization_sha256=STATS_HASH, torque_mean=mean, torque_peak=scale,
        sampling_interval_s=float(np.diff(t)[0]), samples=len(t),
        target="Saved torque_pid = -Kd * omega_sim; derivative branch only; PD controls with Ideal=1.",
        trajectory_controller="PD", NeuralD=0, NeuralP=0, Ideal=1,
        output="Raw IAC prediction after inverse original normalization; no external output filter.",
        selection=selection,
        evaluation_cohort=audit["evaluation_episodes"], validation_provenance=audit["provenance_limit"],
        prediction_cache=str(cache), prediction_cache_sha256=sha(cache),
        evaluation_manifest=str(evaluation / "manifest.json"),
        initial_sample="Included, as in evaluation and original inference.",
        temporal_processing=audit["recurrent_state"], inference_device=audit["device"],
        target_units="N m", rmse_Nm=rmse.tolist())
    savemat(output / "prediction.mat", dict(time=t, target_Nm=target, prediction_Nm=prediction,
                                            disturbance_onsets_s=starts, episode=args.episode))
    np.savez_compressed(output / "prediction.npz", time=t, target=target, prediction=prediction)
    np.savetxt(output / "prediction.csv", np.column_stack([t, target, prediction]), delimiter=",",
               header="time_s,target_x_Nm,target_y_Nm,target_z_Nm,prediction_x_Nm,prediction_y_Nm,prediction_z_Nm", comments="")
    (output / "manifest.json").write_text(json.dumps(info, indent=2))
    (output / "README.md").write_text(
        "# Original IAC NeuralD illustrative prediction\n\n"
        f"Episode {args.episode} of Data, from the same {len(audit['evaluation_episodes'])}-episode PD-controlled cohort as the RMSE table. "
        f"Selection: {selection}\n\n"
        "Weights: SNN/Derivative/Weights/IAC/best_model.pth, paired with original IAC normalization. "
        "Hashes, source paths, cached inference and component RMSEs are recorded in manifest.json. "
        "The previous neural-controlled Data_D3 evaluation is not used.\n\n"
        "NeuralD=0, NeuralP=0, Ideal=1: PD drives the spacecraft using real states. "
        "Saved teacher: -Kd * omega_sim. This is an offline observer comparison with raw neural prediction, "
        "not a new closed-loop simulation. Recurrent state is retained chronologically within the episode; "
        "no filtering, smoothing or time shift is applied.\n\n"
        "Export: .venv/bin/python Generated/Graficas_Draft/generate_neurald_torque_prediction.py\n\n"
        "Plot: addpath('Generated/Graficas_Draft'); plot_neurald_torque_prediction;\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
