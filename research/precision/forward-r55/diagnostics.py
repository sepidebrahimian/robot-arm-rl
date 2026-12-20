"""Diagnostic-only plots: first mild wide increase and decrease by case ID, fixed before holdout."""
from pathlib import Path
import csv,gzip,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent
rows=[json.loads(line) for line in gzip.open(P/'run/test-traces.jsonl.gz','rt')]
keys=sorted({r['id'] for r in rows})
cases=[next(x for x in keys if '-' + k + '-0-mild-' in x) for k in ('upW','dnW')]
arm=['zero','integral','55101','55202','55303','55404','55505']
with (P/'R55-residual-diagnostics.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['case','arm','late_mean_abs_trim_nm','late_trim_cap_pct','late_mean_trim_nm','late_mean_applied_elbow_nm','late_joint1_rmse_deg','late_joint2_rmse_deg'])
 for r in rows:
  tr=r['tr']; st=r['ev']['t']; sub=[v for v in tr if st+1+1e-9<v['t']<=st+2.4+1e-9]
  if not sub:continue
  delta=np.array([v['delta'] for v in sub]); e=np.rad2deg([v['q'] for v in sub]);u=np.array([v['u'] for v in sub])
  w.writerow([r['id'],r['arm'],abs(delta).mean(),100*(abs(delta)>=.99*.6).mean(),delta.mean(),u[:,1].mean(),*np.sqrt(np.mean(e**2,axis=0))])
fig,ax=plt.subplots(2,2,sharex='col',figsize=(11,6.6),layout='constrained')
fig.suptitle('R55 / preselected examples / thin lines: individual DDPG seeds',weight='bold')
for col,k in enumerate(cases):
 for a in ax[:,col]:
  a.axvline(0,color='#707787',lw=.8,ls='--');a.axvspan(1.,2.4,color='#BCD9D5',alpha=.25)
  a.spines[['top','right']].set_visible(False)
 ax[0,col].axhspan(-.75,.75,color='#D8DEEF',alpha=.32);ax[1,col].axhline(.6,color='#707787',lw=.8,ls=':');ax[1,col].axhline(-.6,color='#707787',lw=.8,ls=':')
 for row in [next(r for r in rows if r['id']==k and r['arm']==a) for a in arm]:
  a=row['arm']; tr=row['tr']; t=np.array([v['t'] for v in tr])-row['ev']['t'];e=np.rad2deg(np.array([v['q'] for v in tr])[:,1]);d=np.array([v['delta'] for v in tr])
  colr={'zero':'#182C44','integral':'#266B78'}.get(a,'#B9712E');alpha=1 if a in arm[:2] else .40;lw=1.5 if a in arm[:2] else .9
  for i,val in enumerate((e,d)):ax[i,col].plot(t,val,label={'zero':'Adaptive base','integral':'Integral','55101':'DDPG (5 seeds)'}.get(a,'_'),color=colr,alpha=alpha,lw=lw)
  ax[0,col].set_title(f"{'Wide increase' if col==0 else 'Wide decrease'}: {row['ev']['before']:.2f} → {row['ev']['after']:.2f} kg")
 ax[1,col].set_xlabel('Seconds after load event')
ax[0,0].set_ylabel('Joint 2 signed tracking error (°)');ax[1,0].set_ylabel('Elbow residual before total cap (N·m)');ax[0,0].legend(loc='upper right',fontsize=8)
for ext in ('svg','png','pdf'):fig.savefig(P/f'R55-example-traces.{ext}',dpi=180)
