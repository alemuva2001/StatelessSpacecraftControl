"""Independent bridge: initialize(checkpoint), reset(), step(H,W,2) -> 3 Nm."""
from pathlib import Path
import os
import numpy as np
import torch
from proportional_model import build_model, preprocess, device_auto
from proportional_data import TARGET_KIND

DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / 'outputs' / 'run_original_data_neurald_encoder_mps' / 'best_mse.pt'


class Predictor:
    def __init__(self, checkpoint=None, device='auto'):
        self.device = device_auto() if device=='auto' else device
        ckpt_path = Path(checkpoint) if checkpoint is not None else Path(os.environ.get('SNN_P_CHECKPOINT',str(DEFAULT_CHECKPOINT)))
        if ckpt_path.is_file():
            ck=torch.load(ckpt_path,map_location='cpu',weights_only=False)
            if ck.get('target_kind') != TARGET_KIND:
                raise ValueError('Checkpoint must explicitly declare target_kind=p_plus_gyro')
            self.model=build_model(ck['config']).to(self.device).eval()
            try:
                self.model.load_state_dict(ck['model'],strict=True)
            except RuntimeError as exc:
                raise RuntimeError(
                    f'NeuralP checkpoint incompatible with current architecture: {ckpt_path}. '
                    'The weights must match the architecture declared in checkpoint config.'
                ) from exc
            self.scale = torch.tensor(ck['scale'], device=self.device)
            self.dt = ck['dt']
            self.sensor_shape = tuple(ck['sensor_shape'])
            print(f"[SNN_P] Model loaded from {ckpt_path}")
        else:
            self.model = None
            self.scale = None
            self.dt = None
            self.sensor_shape = None
            print(f"[WARNING] Proportional SNN checkpoint not found at '{ckpt_path}'.")
            print("[WARNING] NeuralP will output zero torque (safe to ignore when NeuralP=0).")
        self.reset()

    def reset(self):
        self.state = self.model.initial(device=self.device) if self.model is not None else None
        self.first = True

    @torch.no_grad()
    def step(self, frame):
        if self.model is None:
            return [0.0, 0.0, 0.0]
        try:
            a=np.asarray(memoryview(frame),dtype=np.float32)
        except Exception:
            try:
                a=np.asarray(frame,dtype=np.float32)
            except Exception:
                a=np.array(list(frame),dtype=np.float32)
        if a.shape != (*self.sensor_shape,2):
            raise ValueError(f'Expected {(*self.sensor_shape,2)}, got {a.shape}')
        x=preprocess(torch.from_numpy(a.transpose(2,0,1).copy())[None].to(self.device),self.model.config['size'])
        # Initial DVS transient is not motion. Same convention in exporter/train.
        if self.first:
            x.zero_(); self.first=False
        y,self.state=self.model(x,self.state)
        return (y[0]*self.scale).cpu().tolist()


_predictor=None


def set_checkpoint_override(checkpoint=''):
    """Temporary selection survives InitFcn/module reload; no state reset here."""
    previous=os.environ.get('SNN_P_CHECKPOINT','')
    checkpoint=str(checkpoint)
    if checkpoint:
        path=Path(checkpoint).resolve()
        if not path.is_file(): raise FileNotFoundError(path)
        os.environ['SNN_P_CHECKPOINT']=str(path)
    else:
        os.environ.pop('SNN_P_CHECKPOINT',None)
    return previous

def initialize(checkpoint=None, device='cpu'):
    global _predictor
    _predictor=Predictor(checkpoint,str(device))

def reset():
    if _predictor is None: raise RuntimeError('Call initialize first')
    _predictor.reset()

def step(frame):
    if _predictor is None: raise RuntimeError('Call initialize first')
    return _predictor.step(frame)

