# NeuralP — Proportional + Gyroscopic SNN Controller

Event-based neural controller trained to replace the proportional and gyroscopic compensation branch of the spacecraft attitude controller (`T_P + gyro`), kept separate from the derivative branch (`NeuralD`).

## Control Target

Given two-channel ON/OFF event frames from the star-field DVS sensor, the network predicts the three-axis torque in Nm:

```text
q_e     = inv(q) ⊗ q_0                           # scalar-first, no hemisphere flip
T_PG    = Kp .* q_e(2:4) + omega × (I * omega)   # proportional + gyroscopic term
T_total = T_PG + T_D
```

Because `T_PG` already includes gyroscopic compensation, the `NeuralP` switch in `Model.slx` replaces the combined P + gyro branch directly (do not add a second gyroscopic feedforward term).

## Folder Layout

- `scripts/proportional_model.py` — `ProportionalSNN` (2-layer Conv-LIF + spatial pooling + GRU + gated non-leaky error memory) and `build_model` factory.
- `scripts/neurald_transfer_model.py` — `NeuralDTransferSNN`, which freezes the 3-layer Conv-LIF visual encoder from a pretrained `NeuralD` checkpoint and trains only the recurrent proportional head.
- `scripts/proportional_data.py` & `scripts/episode_store.py` — Episode loader, train/val/test splitting, `p_plus_gyro` target verification, and RAM/streaming cache.
- `scripts/torque_objective.py` — Standard MSE and amplitude-balanced torque loss weighting (`--loss balanced`).
- `scripts/train.py` — Chronological TBPTT training script (supports training from scratch, transfer from `NeuralD`, and fine-tuning an existing `NeuralP` checkpoint).
- `scripts/proportional_inference.py` & `scripts/proportional_snn_step.m` — Python/Simulink inference bridge (`initialize`, `reset`, `step`).
- `outputs/` — Saved checkpoints (`best.pt`, `best_mse.pt`, `last.pt`) and training logs.

## Architecture Notes

Both model variants use a gated residual error state that freezes whenever an event frame is completely silent:

```text
e_k = (1 - g_k) * e_{k-1} + delta_k
```

This prevents the proportional torque estimate from decaying during quiescent periods when no stars trigger events. The initial DVS transient frame (`k = 0`) is zeroed out consistently in both training and Simulink inference.

- **`ProportionalSNN`:** Input area-pooled to `size x size` (default `64x64`), 2 Conv-LIF layers, configurable spatial pooling (`--feature-grid`, `--spatial-reduction average|learned`), `GRUCell`, and gated error head.
- **`NeuralDTransferSNN`:** Uses `256x256` input with 4 internal spike steps through the frozen `NeuralD` visual encoder (`8x8` pooling -> 128-dim projection), followed by a trainable `GRUCell(131 -> 128)` and gated error head.

## Training

Datasets are generated with `Simulation/dataset_generation.m` (`Ideal = 1`, `NeuralD = 0`, `NeuralP = 0`, `USE_SNN = 0`), which stores `events_matrix` in `ep_XXXX_events.mat` and `torque_p` (`target_kind = 'p_plus_gyro'`) in `ep_XXXX_states.mat`.

### Train from scratch
```bash
python SNN/Proportional/scripts/train.py \
    --data Data \
    --out SNN/Proportional/outputs/my_run \
    --epochs 30 --chunk 128 --size 64 --device auto
```

For higher resolutions (`--size 128` or `256`), pass `--cache-mode stream` to load one episode at a time instead of caching the entire dataset in RAM.

### Transfer learning from a pretrained NeuralD encoder
```bash
python SNN/Proportional/scripts/train.py \
    --data Data \
    --out SNN/Proportional/outputs/transfer_run \
    --size 256 --cache-mode stream --epochs 30 \
    --encoder-checkpoint SNN/Derivative/Weights/best_model.pth
```

### Fine-tune an existing NeuralP checkpoint
```bash
python SNN/Proportional/scripts/train.py \
    --data Data \
    --out SNN/Proportional/outputs/finetune_run \
    --size 256 --cache-mode stream --epochs 20 --lr 1e-4 \
    --init-checkpoint SNN/Proportional/outputs/run_original_data_neurald_encoder_mps/best_mse.pt
```

### Useful training flags
- `--loss mse|balanced`: `balanced` upweights low-torque samples below `--torque-threshold` (default `0.1`) by `--low-torque-factor` (default `1 / threshold^2`).
- `--lr-scheduler plateau|none`: `ReduceLROnPlateau` is enabled by default (`--lr-patience 5`, `--lr-factor 0.5`, `--min-lr 1e-6`).
- `--overfit-episode N`: Sanity check that trains and replays a single episode.

Every training run saves `best.pt` (best validation objective), `best_mse.pt` (best validation MSE), `last.pt`, `split.json`, and `history.json`.

## Simulink Integration

`Model.slx` initializes `proportional_inference` in its `InitFcn` when `USE_SNN == 1` and calls `step()` at each `dt = 0.1 s` control step via `proportional_snn_step.m`.

By default, `proportional_inference.py` loads:
```text
SNN/Proportional/outputs/run_original_data_neurald_encoder_mps/best_mse.pt
```

To test a different checkpoint without editing the code, either pass its path to `initialize(checkpoint)` or call `set_checkpoint_override(path)` from MATLAB before running `sim('Model.slx')`:

```matlab
py.proportional_inference.set_checkpoint_override(fullfile(pwd, 'SNN/Proportional/outputs/run_150ep_mps/best.pt'));
```
