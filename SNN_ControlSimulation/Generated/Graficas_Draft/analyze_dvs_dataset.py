"""Compute thesis occupancy metrics from every saved Data_DVS episode.

MATLAB v7.3 arrays are streamed in native HDF5 order (time, polarity, x, y).
Exclude the first saved sample of each episode from BOTH models and polarities.
No interpolation, temporal shifts, source-file modifications, or trajectory reruns.
"""
from pathlib import Path
import csv
import json
import numpy as np
import h5py

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'Generated/outputs/dvs_dataset_analysis'
OUT.mkdir(parents=True,exist_ok=True)
FIRST_SAMPLE=1  # Zero-based index: exclude the initialization sample.
files=sorted((ROOT/'Data_DVS').rglob('ep_*_dvs.mat'))
assert files, 'No DVS episodes found'
rows=[]
for path in files:
    with h5py.File(path,'r') as f:
        t=np.asarray(f['event_time']).ravel()
        assert np.all(np.isfinite(t)) and np.all(np.diff(t)>0)
        n=len(t);shape=f['events_on'].shape
        used=n-FIRST_SAMPLE
        assert used>0
        assert shape==(n,256,256) and f['events_off'].shape==shape
        assert f['events_v2e'].shape==(n,2,256,256)
        assert bool(f['meta/completed_horizon'][0,0])
        assert bool(f['meta/parameters/V2E'][0,0])
        dt=float(f['meta/parameters/dt'][0,0])
        assert np.allclose(np.diff(t),dt,rtol=0,atol=1e-9)
        assert np.isclose(float(f['meta/parameters/v2e/dt'][0,0]),dt)
        episode=int(f['meta/episode'][0,0])
        squares=np.zeros(2,dtype=np.int64)
        TP=np.zeros(2,dtype=np.int64);FP=TP.copy();FN=TP.copy()
        own_total=TP.copy();ref_total=TP.copy()
        for a in range(FIRST_SAMPLE,n,64):
            b=min(a+64,n)
            own=np.stack([f['events_on'][a:b],f['events_off'][a:b]],axis=1)>0
            ref=f['events_v2e'][a:b]>0
            ca=np.count_nonzero(own,axis=(2,3));cb=np.count_nonzero(ref,axis=(2,3))
            diff=ca.astype(np.int64)-cb.astype(np.int64)
            squares+=np.sum(diff*diff,axis=0)
            tp=np.count_nonzero(own & ref,axis=(0,2,3))
            ac=ca.sum(axis=0);bc=cb.sum(axis=0)
            TP+=tp;FP+=ac-tp;FN+=bc-tp;own_total+=ac;ref_total+=bc
        for j,polarity in enumerate(['ON','OFF']):
            denom=int(2*TP[j]+FP[j]+FN[j]);assert denom>0
            rows.append(dict(episode=episode,polarity=polarity,samples=used,dt_s=dt,
                active_pixel_count_rmse=float(np.sqrt(squares[j]/used)),
                F1=float(2*TP[j]/denom),TP=int(TP[j]),FP=int(FP[j]),FN=int(FN[j]),
                own_active_pixel_total=int(own_total[j]),v2e_active_pixel_total=int(ref_total[j]),
                count_squared_error_sum=int(squares[j]),source=str(path.relative_to(ROOT))))
        print(f'Episode {episode:04d}: '+', '.join(f"{r['polarity']} RMSE={r['active_pixel_count_rmse']:.6f}, F1={r['F1']:.6f}" for r in rows[-2:]),flush=True)
assert len(set(r['episode'] for r in rows))*2==len(rows)

def write_csv(name,data):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)

write_csv('per_episode_metrics.csv',rows)
summary=[];pooled=[]
for polarity in ['ON','OFF']:
    subset=[r for r in rows if r['polarity']==polarity]
    for key in ['active_pixel_count_rmse','F1']:
        v=np.array([r[key] for r in subset])
        summary.append(dict(polarity=polarity,metric=key,episodes=len(v),
            mean=float(v.mean()),sample_std=float(v.std(ddof=1)),minimum=float(v.min()),maximum=float(v.max())))
    tp=sum(r['TP'] for r in subset);fp=sum(r['FP'] for r in subset);fn=sum(r['FN'] for r in subset)
    pooled.append(dict(polarity=polarity,pooled_F1=2*tp/(2*tp+fp+fn),
        pooled_active_pixel_count_rmse=float(np.sqrt(sum(r['count_squared_error_sum'] for r in subset)/sum(r['samples'] for r in subset)))))
write_csv('summary_metrics.csv',summary);write_csv('pooled_metrics.csv',pooled)
(OUT/'analysis_manifest.json').write_text(json.dumps(dict(episodes=len(files),files=[str(p.relative_to(ROOT)) for p in files],
    definition='RMSE of active pixel counts per saved time bin; F1 pooled over all pixel/time pairs within each episode; mean and sample standard deviation across episodes.',
    first_sample='excluded from both models and both polarities in every episode',
    first_retained_zero_based_index=FIRST_SAMPLE,
    temporal_alignment='saved common event_time; no shifts or interpolation',
    polarity_order=['ON','OFF']),indent=2))
latex=r'''\begin{table}[H]
    \centering
    \caption{Agreement between the proposed model and V2E across
    the 10 evaluated simulation episodes.}
    \label{tab:DVS_ValidationResults}
    \small
    \setlength{\tabcolsep}{6pt}
    \begin{tabular}{@{}lcc@{}}
        \toprule
        Polarity & Active-pixel-count RMSE & F1 score \\
        \midrule
'''
for r in pooled:
    latex+='        $\\mathrm{'+r['polarity']+'}$ & $'+f"{r['pooled_active_pixel_count_rmse']:.4f}"+'$ & $'+f"{r['pooled_F1']:.4f}"+'$ \\\\\n'
latex+=r'''        \bottomrule
    \end{tabular}
\end{table}
'''
(OUT/'table_DVS_ValidationResults.tex').write_text(latex)
print('SUMMARY',json.dumps(summary,indent=2));print('POOLED',json.dumps(pooled,indent=2))
