"""Read the shared dataset_generation.m pairs. Never use torque_pid as P."""
from pathlib import Path
import json
import h5py
import numpy as np
import scipy.io
import torch
from proportional_model import preprocess

TARGET_KIND = "p_plus_gyro"


def event_path(states_path):
    p=Path(states_path)
    if not p.name.endswith('_states.mat'):
        raise ValueError('Expected ep_XXXX_states.mat from dataset_generation.m')
    return p.with_name(p.name.replace('_states.mat','_events.mat'))


def sensor_shape(states_path):
    with h5py.File(event_path(states_path),'r') as f:
        # MATLAB C,H,W,T -> HDF5 T,W,H,C
        shape=f['events_matrix'].shape
        if len(shape)!=4 or shape[-1]!=2: raise ValueError('Expected MATLAB events_matrix [2,H,W,T]')
        return shape[2],shape[1]


def load_episode(path, size=64):
    states=scipy.io.loadmat(path,simplify_cells=True)
    meta=states.get('meta',{})
    if isinstance(meta,dict) and (not meta.get('completed_horizon',True) or not meta.get('training_ready',True)):
        raise ValueError(f'{path}: episode incomplete or not marked training_ready')
    if 'torque_p' not in states:
        raise ValueError(f'{path}: missing torque_p. Regenerate with dataset_generation.m; torque_pid is D.')
    with h5py.File(event_path(path),'r') as f:
        x=np.asarray(f['events_matrix']).transpose(0,3,2,1).copy()
        t=np.asarray(f['event_time']).reshape(-1)
    y=np.asarray(states['torque_p']).reshape(-1,3)
    control_time=np.asarray(states['time_control']).reshape(-1)
    kp=np.asarray(states['kp']).reshape(-1)
    if x.ndim!=4 or x.shape[1]!=2 or y.shape!=(len(x),3): raise ValueError(f'{path}: invalid dimensions')
    if len(t)!=len(x) or len(t)<2 or not np.isfinite(t).all() or not np.all(np.diff(t)>0):
        raise ValueError(f'{path}: invalid timestamps')
    if control_time.shape!=t.shape or not np.allclose(t,control_time,rtol=0,atol=1e-8):
        raise ValueError('Event and label timestamps differ')
    if not np.isfinite(y).all() or kp.shape!=(3,) or not np.isfinite(kp).all() or np.any(kp<=0):
        raise ValueError('Invalid labels/gains')
    qe=np.asarray(states['q_error_control']).reshape(-1,4)
    if qe.shape!=(len(t),4):
        raise ValueError('Invalid q_error_control shape')
    expected_pure_p = qe[:,1:]*kp
    if 'torque_gyro' not in states:
        raise ValueError('P+gyro target requires the separate torque_gyro diagnostic')
    gyro = np.asarray(states['torque_gyro']).reshape(-1,3)
    if gyro.shape != y.shape or not np.isfinite(gyro).all():
        raise ValueError('Invalid torque_gyro')
    if meta.get('target_kind',TARGET_KIND) != TARGET_KIND:
        raise ValueError('Dataset target_kind is not p_plus_gyro')
    if not np.allclose(y, expected_pure_p + gyro, atol=1e-10, rtol=0):
        raise ValueError('Target must be +Kp*q_error_vector + torque_gyro; pure P is not accepted')
    if not np.allclose(y[0],0,atol=1e-9): raise ValueError('Reset requires initial attitude at reference')
    frames=torch.cat([preprocess(torch.from_numpy(a),size) for a in np.array_split(x,max(1,(len(x)+63)//64))])
    frames[0].zero_() # startup flash ignored identically by inference
    return frames,torch.tensor(y,dtype=torch.float32),t,kp


def make_split(folder,seed=42):
    manifest_path=Path(folder)/'dataset_manifest.json'
    if manifest_path.exists():
        return scene_split(folder)
    # Old D-only episodes remain usable for D, but are explicitly excluded from P.
    files=[]; skipped=0
    for p in sorted(Path(folder).glob('ep_*_states.mat')):
        names={n for n,_,_ in scipy.io.whosmat(p)}
        if 'torque_p' not in names:
            skipped+=1; continue
        if not event_path(p).exists(): raise FileNotFoundError(event_path(p))
        files.append(p.name)
    print(f'P episodes: {len(files)}; skipped legacy D-only episodes: {skipped}',flush=True)
    if len(files)<3: raise ValueError('Generate at least three complete P-labelled episodes with dataset_generation.m')
    np.random.default_rng(seed).shuffle(files)
    n=max(1,round(len(files)*0.15))
    return {'train':files[2*n:],'val':files[n:2*n],'test':files[:n]}


def scene_split(folder):
    """Use the fixed scene partition, never randomly split its variants."""
    folder=Path(folder)
    manifest=json.loads((folder/'dataset_manifest.json').read_text())
    if (manifest.get('status')!='complete' or manifest.get('split_kind') not in ('scene','fixed_episodes')
            or manifest.get('target_kind')!=TARGET_KIND):
        raise ValueError('Scene dataset must be complete and declare P+gyro labels')
    split=manifest['split']
    if set(split)!={'train','val','test'}:
        raise ValueError('Unexpected split groups')
    verify_split(split)
    names=[n for group in split.values() for n in group]
    cases=manifest['cases']
    if len(names)!=len(set(names)) or len(cases)!=len(names) or {c['name'] for c in cases}!=set(names):
        raise ValueError('Duplicate or missing episodes in scene manifest')
    if {p.name for p in folder.glob('ep_*_states.mat')}!=set(names):
        raise ValueError('Dataset files differ from scene manifest')
    owners={}; seeds={}; references={}
    for case in cases:
        name=case['name']; group=case['group']; scene=case['scene']
        if Path(name).name!=name or group not in split or name not in split[group]:
            raise ValueError('Invalid episode or group in scene manifest')
        if owners.setdefault(scene,group)!=group:
            raise ValueError('Scene/seed leakage between partitions')
        if manifest['split_kind']=='scene' and seeds.setdefault(case['seed'],scene)!=scene:
            raise ValueError('Scene/seed leakage between partitions')
        path=folder/name
        if not event_path(path).is_file(): raise FileNotFoundError(event_path(path))
        meta=scipy.io.loadmat(path,variable_names=['meta'],simplify_cells=True)['meta']
        if (meta.get('scene_id')!=scene
                or meta.get('dataset_group')!=group or not meta.get('training_ready',False)):
            raise ValueError(f'{name}: metadata disagrees with scene manifest')
        if manifest['split_kind']=='scene' and meta.get('scene_seed')!=case['seed']:
            raise ValueError(f'{name}: seed disagrees with scene manifest')
        params=meta['parameters']
        reference=references.setdefault(scene,params)
        for key in ('q_0','stars','s_intensity','I','Kp','Kd'):
            if not np.array_equal(params[key],reference[key]):
                raise ValueError(f'{name}: inconsistent scene {key}')
    print('Fixed scene split: '+', '.join(f'{g}: {len(split[g])} episodes / {sum(v==g for v in owners.values())} scenes' for g in split),flush=True)
    return split


def overfit_scene_split(folder, scene):
    """Replay all directions from one TRAIN scene; no held-out scores."""
    original=scene_split(folder)
    manifest=json.loads((Path(folder)/'dataset_manifest.json').read_text())
    cases=[c for c in manifest['cases'] if c['scene']==scene]
    if len(cases)!=26 or any(c['name'] not in original['train'] for c in cases):
        raise ValueError('Choose a training scene with all 26 directions; validation/test are reserved')
    directions={tuple(np.sign(c['direction'])) for c in cases}
    expected={(x,y,z) for x in (-1,0,1) for y in (-1,0,1) for z in (-1,0,1) if (x,y,z)!=(0,0,0)}
    if directions!=expected:
        raise ValueError('Scene does not contain all 26 signed directions')
    return {'train':[c['name'] for c in cases],'val':[],'test':[]}


def verify_split(split):
    groups=[set(split[k]) for k in ('train','val','test')]
    if any(not g for g in groups) or any(groups[i]&groups[j] for i in range(3) for j in range(i)):
        raise ValueError('Empty or overlapping episode splits')
