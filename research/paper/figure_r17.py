"""Show all frozen R17 refinements, including failures of the friction gate."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from figures import OUT, COL, save, panel
p=Path('runs/guarded-r17')
data=json.loads((p/'result.json').read_text())
assert set(data['screen'])=={'clean','mild'}
seeds=('11','22','33');noise=('clean','mild')
fig,axs=plt.subplots(2,2,figsize=(10,6.1),sharex=True,layout='constrained')
rows=[]; df={}
for j,n in enumerate(noise):
    a=data['screen'][n]
    for i,seed in enumerate(seeds):
        r=a['policies'][seed]['summary']
        locks=json.loads((p/f'lock-{seed}.json').read_text())['arms']
        for k,m in enumerate(('imitation','raw','balanced')):
            u=r[m];d=u['stratum_reduction_pct']
            eligible=None if m=='imitation' else locks[m]['selected']['eligible']
            rows.append([n,seed,m,u['completed'],u['attempted'],u['rmse_deg'],u['reduction_pct'],d['B'],d['C'],d['D'],u['vs_imitation_pct'],eligible,u['claim_gate']])
            for t,rr in enumerate((u['reduction_pct'],d['C'])):
                if rr is None:
                    axs[t,j].text(i+(k-1)*.23,1,'Incomplete',rotation=90,color=COL[k],va='bottom',ha='center',fontsize=7)
                else:
                    axs[t,j].bar(i+(k-1)*.23,rr,.2,color=COL[k],label=['Imitation only','Raw return','Balanced return'][k] if i==0 and t==0 and j==0 else None)
    axs[0,j].set_title(['Clean feedback','Matched mild measurement noise'][j],loc='left')
    for t in (0,1):
        axs[t,j].axhline(0,color='#273d53',lw=.8)
        axs[t,j].set_xticks(range(3),[f'Seed {s}' for s in seeds])
        axs[t,j].set_xlabel('' if t==0 else 'Independent policy initialization seed')
    axs[0,j].axhline(50,color='#94a2b3',linestyle='--',lw=.8)
for i,l in enumerate(['Overall RMSE reduction (%)','Friction-only RMSE reduction (%)']):
    lo=min(a.get_ylim()[0] for a in axs[i]); hi=max(a.get_ylim()[1] for a in axs[i])
    for a in axs[i]:a.set_ylim(lo,hi);panel(a,l)
axs[0,0].legend(frameon=False,fontsize=8,ncols=1,loc='best')
fig.suptitle('R17   Fresh matched screen | Positive values favor the learned policy over computed torque')
save(fig,'R17_balanced_return_ablation',['noise','policy_seed','method','completed','attempted','rmse_deg','overall_reduction_pct','mass_reduction_pct','friction_reduction_pct','combined_reduction_pct','vs_imitation_pct','tune_eligible','full_gate_passed'],rows)
