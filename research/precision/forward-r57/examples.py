"""Fixed examples before results: first stressed wide removal in each route family."""
from pathlib import Path
import gzip,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent;D=P/'run'
L=json.loads((D/'lock.json').read_text())
families=('offset-harmonic','gated-sine')
cases=[next(c for c in L['cases'] if c['plant']=='dnW' and c['noise']=='stress' and c['route']['family']==f) for f in families]
ids=[c['id'] for c in cases]; rows={}
for line in gzip.open(D/'traces.jsonl.gz','rt'):
 r=json.loads(line)
 if r['id'] in ids and r['arm'] in ('zero','integral','sym','asym'):
  rows.setdefault(r['id'],[]).append(r)
fig,ax=plt.subplots(2,2,figsize=(11,6),sharex='col',layout='constrained')
fig.suptitle('R57 / fixed examples of wide, high-noise unloading / faint traces are each seed',weight='bold')
for i,c in enumerate(cases):
 for j in range(2):
  p=ax[j,i];p.axvspan(1.,2.4,color='#CAE2DA',alpha=.38);p.axhspan(-.75,.75,color='#D8DEEF',alpha=.48);p.axvline(0,color='#707787',lw=.8,ls='--');p.spines[['top','right']].set_visible(False)
  for r in rows[c['id']]:
   m=r['arm'];z=r['tr'];t=np.array([v['t'] for v in z])-r['ev']['t'];e=np.rad2deg([v['q'][j] for v in z]);label={'zero':'Adaptive','integral':'Integral','sym':'Symmetric map','asym':'Asymmetric map'}[m]
   if r['seed'] not in (None,55101):label='_'
   p.plot(t,e,color={'zero':'#213547','integral':'#7486AB','sym':'#BB731F','asym':'#16765D'}[m],alpha=.46 if r['seed'] is not None else 1,lw=.83 if r['seed'] is not None else 1.3,label=label)
 ax[0,i].set_title(f"{families[i]}: {c['before']:.2f} → {c['after']:.2f} kg");ax[1,i].set_xlabel('Seconds after simulated removal')
ax[0,0].set_ylabel('Joint 1 signed error (degrees)');ax[1,0].set_ylabel('Joint 2 signed error (degrees)');ax[0,0].legend(fontsize=8,loc='best')
for ext in ('svg','png','pdf'):fig.savefig(P/f'R57-unload-examples.{ext}',dpi=180)
