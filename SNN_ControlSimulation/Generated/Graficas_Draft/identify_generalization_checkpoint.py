"""Identify archived NeuralD by causal output replay, without new simulation.

Historical files lack a checkpoint hash. Agreement is replay evidence, not a
historically recorded hash. Test all three saved candidates, both HDF5 spatial
orientations, then verify the matching candidate on one case from every band.
"""
from pathlib import Path
import sys,json,hashlib
import h5py,numpy as np,torch
from scipy.io import loadmat
from scipy.signal import lfilter

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'SNN/Derivative'))
from snn_controller import SpikingSatelliteController
OUT=ROOT/'Generated/outputs/generalization_thesis';OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2)
sources=ROOT/'Generated/outputs/neurald_limits'
candidates={
    'IAC':(ROOT/'SNN/Derivative/Weights/IAC/best_model.pth',ROOT/'Data_D3/dataset_stats_legacy150.npz'),
    'finetune_151_250':(ROOT/'SNN/Derivative/Weights/finetune_151_250/best_model.pth',ROOT/'Data_D3/dataset_stats.npz'),
    'final_finetune_ideal':(ROOT/'SNN/Derivative/Weights/best_model.pth',ROOT/'Data_D/dataset_stats.npz')}

def replay(path,weights,stats,swap,frames=256):
    d=loadmat(path,simplify_cells=True);event=path.with_name(path.name.replace('_states','_events'))
    m=SpikingSatelliteController().eval();raw=torch.load(weights,map_location='cpu',weights_only=True)
    m.load_state_dict({k.removeprefix('_orig_mod.'):v for k,v in raw.items()})
    s=np.load(stats);mean=torch.tensor(s['torque_mean'],dtype=torch.float32);peak=torch.tensor(s['torque_peak'],dtype=torch.float32)
    state=m.init_state(1,'cpu');pred=[]
    with h5py.File(event) as h,torch.inference_mode():
        t=np.asarray(h['event_time']).ravel();np.testing.assert_allclose(t,d['time_control'],atol=1e-9,rtol=0)
        for i in range(frames):
            arr=np.asarray(h['events_matrix'][i],dtype=np.float32)
            x=torch.from_numpy(np.ascontiguousarray(arr.transpose(2,1,0) if swap else arr.transpose(2,0,1))).unsqueeze(0)
            y,state,_=m(x,state,collect_metrics=False);pred.append((y.squeeze(0)*peak+mean).numpy())
    pred=np.asarray(pred,dtype=float);f=d['meta']['derivative_filter']
    filtered=lfilter(np.asarray(f['numerator'],float),np.asarray(f['denominator'],float),pred,axis=0)
    actual=np.asarray(d['torque_applied_d'])[:frames]
    return {'max_abs_error_Nm':float(np.max(abs(filtered-actual))),
        'rmse_Nm':float(np.sqrt(np.mean((filtered-actual)**2))), 'frames':frames,
        'state_file':str(path),'event_file':str(event),'swap_spatial_axes':swap}

if '--montecarlo-only' in sys.argv:
    report=json.loads((OUT/'checkpoint_replay_identification.json').read_text())
    best=report['best_candidate'];w,s=candidates[best['candidate']];verification=[]
    for group in ['velocity','attitude','inertia','perturbation']:
        path=ROOT/'MonteCarlo'/group/'NeuralD'/'ep_0001_states.mat'
        row=replay(path,w,s,best['swap_spatial_axes'],256);row['group']=group;verification.append(row)
        print('MonteCarlo',group,'max error',row['max_abs_error_Nm'],flush=True)
    report['montecarlo_verification']=verification
    report['matched_main_campaign']=all(r['max_abs_error_Nm']<report['tolerance_Nm'] for r in verification)
    (OUT/'checkpoint_replay_identification.json').write_text(json.dumps(report,indent=2))
    print('Matched main campaign:',report['matched_main_campaign'],flush=True)
    raise SystemExit(0)

sample=sorted((sources/'velocity_05_10').rglob('ep_0001_states.mat'))[0]
tests=[]
for name,(w,s) in candidates.items():
    for swap in [True,False]:
        row=replay(sample,w,s,swap,128);row['candidate']=name;tests.append(row)
        print(name,'swap',swap,'max error',row['max_abs_error_Nm'],flush=True)
best=min(tests,key=lambda r:r['max_abs_error_Nm']);verification=[]
if best['max_abs_error_Nm']<1e-9:
    name=best['candidate'];w,s=candidates[name]
    for band in sorted(p for p in sources.iterdir() if p.is_dir()):
        path=sorted(band.rglob('ep_0001_states.mat'))[0]
        row=replay(path,w,s,best['swap_spatial_axes'],256);row['band']=band.name;verification.append(row)
        print('Band',band.name,'max error',row['max_abs_error_Nm'],flush=True)
    matched=all(r['max_abs_error_Nm']<1e-9 for r in verification)
else:matched=False
report=dict(candidate_tests=tests,best_candidate=best,verification=verification,matched_all_bands=matched,
    provenance='Inferred by causal replay among available checkpoints; historical episode files did not record their weights hash.',
    tolerance_Nm=1e-9)
if matched:
    w,s=candidates[best['candidate']]
    report.update(weights=str(w),weights_sha256=hashlib.sha256(w.read_bytes()).hexdigest(),
        normalization=str(s),normalization_sha256=hashlib.sha256(s.read_bytes()).hexdigest())
(OUT/'checkpoint_replay_identification.json').write_text(json.dumps(report,indent=2))
print('Matched all bands:',matched,flush=True)
