"""Audit near-zero residual angles directly from saved PD states.

Use atan2 of the relative quaternion vector/scalar, retaining small rotations
that the acos(inner product) expression loses near unity. No simulations.
"""
from pathlib import Path
import csv,json,argparse
import numpy as np
from scipy.io import loadmat

ROOT=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser()
parser.add_argument('--campaign',choices=['Main','Extended'],default='Main')
args=parser.parse_args()
OUT=ROOT/'Generated/outputs/chapter06/editorial/pd_residual_audit'
if args.campaign=='Extended':OUT=OUT/'extended'
OUT.mkdir(parents=True,exist_ok=True)
with (ROOT/'Generated/outputs/generalization_thesis/per_episode.csv').open() as f:
    records=[r for r in csv.DictReader(f) if r['Campaign']==args.campaign and r['Controller']=='PD' and int(r['PairReview'])==0]
assert len(records)==(2000 if args.campaign=='Main' else 649)
rows=[]
for k,record in enumerate(records):
    p=Path(record['Source'])
    d=loadmat(p,simplify_cells=True,variable_names=['q_sim','time','meta','omega_sim'])
    t=np.asarray(d['time']).ravel();q=np.asarray(d['q_sim'],dtype=np.float64)
    meta=d['meta'];ref=np.asarray(meta['parameters']['q_0'],dtype=np.float64).ravel()
    q=q/np.linalg.norm(q,axis=1,keepdims=True);ref=ref/np.linalg.norm(ref)
    scalar=q[:,0]*ref[0]+q[:,1:]@ref[1:]
    vector=q[:,0,None]*ref[1:]-ref[0]*q[:,1:]-np.cross(q[:,1:],ref[1:])
    stable=2*np.degrees(np.arctan2(np.linalg.norm(vector,axis=1),np.abs(scalar)))
    former=2*np.degrees(np.arccos(np.clip(np.abs(scalar),0,1)))
    final=t>=t[-1]-5
    rows.append(dict(group=record['Band'],episode=int(record['Episode']),source=str(p),
        stored_residual_deg=float(record['Residual_deg']),acos_residual_deg=float(former[final].mean()),
        atan2_residual_deg=float(stable[final].mean()),atan2_max_final5_deg=float(stable[final].max()),
        max_final5_speed_rad_s=float(np.linalg.norm(d['omega_sim'][final],axis=1).max()),
        final_disturbance_end_s=float(record['LastEnd_s']),
        selected_feedback_mode=int(meta['parameters']['Ideal'])))
    if (k+1)%500==0:print(f'Audited {k+1}/{len(records)} records',flush=True)
with (OUT/'per_episode.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
summary=[]
groups=['velocity','attitude','inertia','perturbation'] if args.campaign=='Main' else sorted({r['group'] for r in rows})
for group in groups:
    a=[r for r in rows if r['group']==group];v=np.array([r['atan2_residual_deg'] for r in a])
    expected=500 if args.campaign=='Main' else (49 if group=='inertia_low' else 100)
    assert len(a)==expected
    summary.append(dict(group=group,episodes=len(a),mean_atan2_residual_deg=float(v.mean()),
        maximum_episode_atan2_residual_deg=float(v.max()),minimum_episode_atan2_residual_deg=float(v.min()),
        maximum_final5_sample_angle_deg=max(r['atan2_max_final5_deg'] for r in a),
        mean_stored_residual_deg=float(np.mean([r['stored_residual_deg'] for r in a])),
        feedback_modes=sorted(set(r['selected_feedback_mode'] for r in a))))
with (OUT/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2),flush=True)
