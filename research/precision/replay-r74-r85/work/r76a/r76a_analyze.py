from pathlib import Path
import csv, json
from itertools import product
import numpy as np
from r76a import SEEDS,groups,criteria,stats
D=Path('run')
src=json.loads((D/'scores.json').read_text())
locked=json.loads((D/'selected-all.json').read_text())
assert len(src)==1+len(locked)+len(SEEDS) and len(locked)==10 and all(len(r)==64 for r in src.values())
case_ids=[v['case']['id'] for v in src['dob']]
assert len(set(case_ids))==64 and all([v['case']['id'] for v in r]==case_ids for r in src.values())
g={k:groups(r) for k,r in src.items()}
summ=[]
for s in SEEDS:
 a,b=f'{s}-mask',f'{s}-bounds'; A,B=g[a],g[b]
 ca,cb=criteria(A,g['dob']),criteria(B,g['dob'])
 old,new=A['changed']['late'][1],B['changed']['late'][1]
 x=dict(seed=s,masked=old,bounds=new,delta=old-new,percent=100*(old-new)/old,qualifies=old-new>=.025 and old-new>=.05*old and cb[0]==0 and cb[1]==0,
 test_mask_criteria=ca,test_bounds_criteria=cb,val_mask_criteria=locked[a]['criterion'],val_bounds_criteria=locked[b]['criterion'],
 val_mask_steps=locked[a]['t'],val_bounds_steps=locked[b]['t'])
 summ.append(x)
rows=[]
for k,details in src.items():
 for plant,noise,tier in sorted({tuple(v['case'][q] for q in ('plant','noise','tier')) for v in details}):
  cut=[v for v in details if tuple(v['case'][q] for q in ('plant','noise','tier'))==(plant,noise,tier)]
  s=stats(cut); sat=np.mean([v['score']['near_motor'] for v in cut],axis=0)
  rows.append(dict(policy=k,plant=plant,noise=noise,tier=tier,n=s['n'],shoulder_RMSE_deg=s['late'][0],elbow_RMSE_deg=s['late'][1],fail=s['fail'],
     effort_sum_Nm2s=s['effort'],sustained=s['sustained'],finish=s['finish'],shoulder_motor_sat99=sat[0],elbow_motor_sat99=sat[1]))
with open(D/'R76A-strata.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
out=dict(controllers=len(src),cases=len(case_ids),rollouts=len(src)*len(case_ids),qualifying=sum(x['qualifies'] for x in summ),pass_rule=sum(x['qualifies'] for x in summ)>=4,
 deltas_deg=[x['delta'] for x in summ],r76_pairs=summ,groups=g)
(D/'R76A-summary.json').write_text(json.dumps(out,indent=2))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(7,4.4),layout='constrained')
idx=np.arange(len(summ))
ax.bar(idx-.18,[x['masked'] for x in summ],.36,label='Bounds hidden',color='#476CA7')
ax.bar(idx+.18,[x['bounds'] for x in summ],.36,label='Bounds observed',color='#C57136')
ax.axhline(g['dob']['changed']['late'][1],color='#2B7E67',linestyle='--',label='DOB (no learned correction)')
ax.set(xticks=idx,xticklabels=[x['seed'] for x in summ],xlabel='Paired training seed',ylabel='Mean late-window elbow RMSE (deg)',title='R76A | Locked evaluation on changed cases')
ax.legend(frameon=False)
for ext in ('png','svg','pdf'):fig.savefig(D/f'R76A-paired.{ext}',dpi=180)
print(json.dumps({k:v for k,v in out.items() if k!='groups'},indent=2))
