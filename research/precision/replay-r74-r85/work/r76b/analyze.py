from pathlib import Path
import csv,json
import numpy as np
from r76b import D,SEEDS,m
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
h=lambda p:sha256(p.read_bytes()).hexdigest()
locked=m.load(D/'selected-all.json')
mode=__import__('sys').argv[1]
if mode=='lock':
 assert len(locked)==10 and not (D/'test-fits.json').exists()
 with ZipFile('R76B-selection-locked.zip','w',ZIP_DEFLATED) as z:
  for f in ('r76b.py','PROTOCOL.md','analyze.py','run/selected-all.json','run/test-cases.json'):z.write(f)
  for k,x in locked.items():
   p=D/k/f"{x['t']}.zip"
   assert h(p)==x['sha'];z.write(p,str(p.relative_to(D.parent)))
 with ZipFile('R76B-selection-locked.zip') as z:assert z.testzip() is None
 print(h(Path('R76B-selection-locked.zip')))
 raise SystemExit
src=m.load(D/'scores.json')
assert len(src)==16 and len(locked)==10 and all(len(r)==64 for r in src.values())
cases=[v['case']['id'] for v in src['dob']]
assert len(set(cases))==64 and all([v['case']['id'] for v in r]==cases for r in src.values())
g={k:m.groups(r) for k,r in src.items()}
summary=[]
for s in SEEDS:
 a,b=f'{s}-linear',f'{s}-smooth'; A,B=g[a],g[b]
 ca,cb=m.criteria(A,g['dob']),m.criteria(B,g['dob']); old,new=A['changed']['late'][1],B['changed']['late'][1]
 summary.append(dict(seed=s,linear=old,smooth=new,delta=old-new,percent=100*(old-new)/old,
  qualifies=old-new>=.025 and old-new>=.05*old and cb[0]==0 and cb[1]==0,
  linear_guards=ca,smooth_guards=cb,val_linear=locked[a]['criterion'],val_smooth=locked[b]['criterion'],
  sham0_elbow_extra=B['sham0']['late'][1]-g['dob']['sham0']['late'][1],
  shamL_elbow_extra=B['shamL']['late'][1]-g['dob']['shamL']['late'][1]))
rows=[]
for k,details in src.items():
 for plant,noise,tier in sorted({tuple(v['case'][q] for q in ('plant','noise','tier')) for v in details}):
  cut=[v for v in details if tuple(v['case'][q] for q in ('plant','noise','tier'))==(plant,noise,tier)]
  s=m.stats(cut); sat=np.mean([v['score']['near_motor'] for v in cut],axis=0)
  rows.append(dict(policy=k,plant=plant,noise=noise,tier=tier,n=s['n'],shoulder_RMSE_deg=s['late'][0],elbow_RMSE_deg=s['late'][1],fail=s['fail'],
     effort_sum_Nm2s=s['effort'],sustained=s['sustained'],finish=s['finish'],shoulder_motor_sat99=sat[0],elbow_motor_sat99=sat[1]))
with open(D/'R76B-strata.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
out=dict(controllers=len(src),cases=len(cases),rollouts=len(src)*len(cases),failures=sum(v['score']['complete']==False for r in src.values() for v in r),
 qualifying=sum(x['qualifies'] for x in summary),pass_rule=sum(x['qualifies'] for x in summary)>=4,pairs=summary,groups=g)
(D/'R76B-summary.json').write_text(json.dumps(out,indent=2))
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(7,4.4),layout='constrained')
idx=np.arange(len(summary))
ax.bar(idx-.18,[x['linear'] for x in summary],.36,label='Original piecewise linear',color='#476CA7')
ax.bar(idx+.18,[x['smooth'] for x in summary],.36,label='Locally smoothed',color='#C57136')
ax.axhline(g['dob']['changed']['late'][1],color='#2B7E67',linestyle='--',label='DOB (no learned correction)')
ax.set(xticks=idx,xticklabels=[x['seed'] for x in summary],xlabel='Paired training seed',ylabel='Mean late-window elbow RMSE (deg)',title='R76B | Locked evaluation on changed cases')
ax.legend(frameon=False)
for ext in ('png','svg','pdf'):fig.savefig(D/f'R76B-paired.{ext}',dpi=180)
print(json.dumps({k:v for k,v in out.items() if k!='groups'},indent=2))
