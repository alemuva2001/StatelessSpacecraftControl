"""Prepare Chapter 6 editorial tables from existing audited results only."""
from pathlib import Path
import csv,json
import numpy as np
from scipy.io import loadmat

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'Generated/outputs/chapter06/editorial'
OUT.mkdir(parents=True,exist_ok=True)

def write_csv(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

r=loadmat(ROOT/'Generated/outputs/chapter06/retraining_results.mat',simplify_cells=True)['results']
x=np.asarray(r['activity']);assert x.shape==(120100,16)
assert len(np.unique(x[:,0]))==100
included=x[x[:,1]>=1];assert len(included)==119100
rho=np.mean(included[:,2:4],axis=1)
cuts=np.quantile(rho[rho>0],[.25,.5,.75])
groups=[('Zero',rho==0),('Q1',(rho>0)&(rho<=cuts[0])),
        ('Q2',(rho>cuts[0])&(rho<=cuts[1])),('Q3',(rho>cuts[1])&(rho<=cuts[2])),('Q4',rho>cuts[2])]
rows=[]
for label,mask in groups:
    z=included[mask];f=np.median(z[:,7:10],axis=0)*100
    rows.append(dict(regime=label,samples=len(z),episodes=len(np.unique(z[:,0])),
        median_f1_percent=float(f[0]),median_f2_percent=float(f[1]),median_f3_percent=float(f[2]),
        median_target_norm_mNm=float(np.median(z[:,15])),median_torque_error_mNm=float(np.median(z[:,14]))))
assert sum(v['samples'] for v in rows)==len(included)
write_csv(OUT/'activity_full100_summary.csv',rows)
(OUT/'activity_full100_manifest.json').write_text(json.dumps(dict(source='Generated/outputs/chapter06/retraining_results.mat',
    columns='Seed,time,ON occupancy,OFF occupancy,active L1-L3,mean spikes L1-L3,raw torque XYZ,clipping,error norm mNm,target norm mNm',
    episode_count=100,included_samples=len(included),sample_filter='time >= 1 s; initial samples remain in source files',
    activity_definition='rho=(ON occupancy+OFF occupancy)/2; quartiles of positive rho; zero is a separate group',
    positive_activity_quartiles=cuts.tolist(),firing_definition='mean spikes per neuron and internal processing step; dimensionless, displayed as percent',
    errors='Norm of actually applied neural D minus same-trajectory conventional EKF teacher, in mN m',
    zero_sample_fraction=float(np.mean(rho==0))),indent=2))

tex=r'''\begin{table}[H]
    \centering
    \caption{Median neural firing fractions, target torque norm and prediction error grouped by input activity across the 100 retrained-network episodes.}
    \label{tab:Ch06_ActivityStatistics}
    \small
    \setlength{\tabcolsep}{4pt}
    \begin{tabular}{@{}lrrrrrr@{}}
        \toprule
        Regime & Samples & $f_1$ [\%] & $f_2$ [\%] & $f_3$ [\%] & $\|\tau_D\|_2$ & $e_\tau$ \\
        \midrule
'''
for a in rows:
    tex+=f"        {a['regime']} & {a['samples']} & {a['median_f1_percent']:.4f} & {a['median_f2_percent']:.4f} & {a['median_f3_percent']:.4f} & {a['median_target_norm_mNm']:.4f} & {a['median_torque_error_mNm']:.4f}"+r' \\'+'\n'
tex+=r'''        \bottomrule
    \end{tabular}
    \par\smallskip
    \footnotesize Torque norms and errors are expressed in $\mathrm{mN\,m}$. Q1--Q4 are quartiles of strictly positive input activity; zero activity is treated separately.
\end{table}
'''
(OUT/'table_activity.tex').write_text(tex)

with (ROOT/'Generated/outputs/generalization_thesis/campaign_summary.csv').open() as f:allrows=list(csv.DictReader(f))
checks={}
for campaign in ['Main','Extended']:
    z=[a for a in allrows if a['Campaign']==campaign and a['Controller']=='NeuralD']
    checks[campaign]=dict(pairs=sum(int(a['Cases']) for a in z),eligible=sum(int(a['MatchedCleanPairs']) for a in z),
        recovered=sum(int(a['Recovered05Clean']) for a in z),review=sum(int(a['PairsForReview']) for a in z))
assert checks['Main']==dict(pairs=2000,eligible=2000,recovered=1769,review=0)
assert checks['Extended']==dict(pairs=700,eligible=649,recovered=467,review=51)
(OUT/'campaign_check.json').write_text(json.dumps(checks,indent=2))
print(tex);print('CAMPAIGNS',checks)
