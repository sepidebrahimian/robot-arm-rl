"""Audit R40 measured screen output and paired effects, and render comparisons."""
import gzip,json,zipfile
import numpy as np
from r40 import P, MODES, SEEDS, WARM, dump, sha
O=P/'run'
episode=json.loads((O/'screen-episodes.json').read_text())
s=json.loads((O/'screen-summary.json').read_text())
lookup={(r['case'],r['noise'],k):r for k,v in episode.items() for r in v}
seen=set();steps=0
with gzip.open(O/'screen-traces.jsonl.gz','rt') as raw:
 for line in raw:
  r=json.loads(line); key=(r['case'],r['noise'],r['mode']); assert key not in seen;seen.add(key)
  ys=r['trace'];m=lookup[key];steps+=len(ys);e=np.zeros(2);q=[]
  for i,t in enumerate(ys):
   assert t['k']==i+1 and all(abs(x)<=b for x,b in zip(t['u'],[20,8]))
   q.append(np.square(np.rad2deg(t['q'])));e+=t['dt']*np.square(t['u'])
  comp=len(ys)==200 and ys[-1]['trunc'] and not any(x['term'] for x in ys)
  assert len(ys)==m['count'] and comp==m['complete'] and ys[-1]['reason']==m['reason']
  assert np.allclose(np.sqrt(sum(q)/len(q)),m['rmse'],atol=1e-12,rtol=0) and np.allclose(e,m['effort'],atol=1e-12,rtol=0)
assert len(seen)==len(lookup)==192
assert s['completed']==sum(r['complete'] for r in lookup.values())
pair={};warm={}
for seed in SEEDS:
 a,b=[O/f'{m}-{seed}' for m in MODES]
 arrays=[json.loads((d/'behavior.json').read_text()) for d in (a,b)]
 for i,(l,r) in enumerate(zip(*arrays,strict=True)):
  assert l['perturb']==r['perturb'] and l['step']==r['step']==i
  for x in (l,r):assert np.allclose(np.array(x['absolute_action'])-x['center'],x['perturb'],atol=1e-15,rtol=0)
 assert len(arrays[0])==WARM and all(x['center']==[0.,0.] for x in arrays[0])
 warm[str(seed)]={}
 for mode,p in zip(MODES,(a,b)):
  table=json.loads((p/'endings.json').read_text());q=[x for x in table if x['step']<=WARM]
  z=json.loads((p/'selection.json').read_text());assert sha(p/f"at{z['step']}.zip")==z['sha']
  for step in (3000,6000,10000):
   with zipfile.ZipFile(p/f'at{step}.zip') as inner:
    meta=json.loads(inner.read('data'))
    assert meta['num_timesteps']==step and meta['_n_updates']==step-WARM
    assert not {'behavior','warm_gen','mode'} & meta.keys()
  warm[str(seed)][mode]=dict(completed=sum(y['reason']=='time_limit' for y in q),failed=sum(y['reason']!='time_limit' for y in q),selected_steps=z['step'])
 for noise in ('clean','mild'):
  aa={(x['case']):x for x in episode[f'zero-{seed}'] if x['noise']==noise}
  bb={(x['case']):x for x in episode[f'gravity-{seed}'] if x['noise']==noise}
  co=[(a,bb[k]) for k,a in aa.items() if a['complete'] and bb[k]['complete']]
  pair[f'{seed}-{noise}']=dict(paired=len(co),zero_complete=sum(x['complete'] for x in aa.values()),gravity_complete=sum(x['complete'] for x in bb.values()),paired_scores=[float(np.mean([x[i]['rmse'] for x in co])) for i in (0,1)] if co else None)
dump(P/'verification.json',dict(rollouts=len(seen),decisions=steps,raw_scores_independently_recomputed=True,matched_warmup_perturbations=WARM*len(SEEDS),paired=pair,warmup=warm))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(10.5,4.2),dpi=180)
for ax,n in zip(axes,('clean','mild')):
 for j,seed in enumerate(SEEDS):
  for i,(m,col) in enumerate([('zero','#475569'),('gravity','#0369a1')]):
   c=s['groups'][f'{m}-{seed}'][f'{n}-all'];p=j+(i-.5)*.24
   if c['rmse'] is not None:
    v=np.mean(c['rmse'])
    ax.bar(p,v,width=.22,color=col,label=m.title()+' warm-up' if j==0 else None)
    ax.annotate(f"{c['complete']}/12",(p,v),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
   else:ax.annotate('0/12',(p,.24),ha='center',fontsize=8,color=col)
 for b,ls,col in [('nominal','--','#a16207'),('adaptive',':','#0f766e')]:
  c=s['groups'][b][f'{n}-all']
  if c['rmse'] is not None:ax.axhline(np.mean(c['rmse']),linestyle=ls,color=col,label=b.title()+' CT')
 ax.set_yscale('log');ax.set_ylim(.16,150);ax.set_xticks(range(len(SEEDS)),[str(k) for k in SEEDS]);ax.set_title(n.title()+' measurements')
 ax.grid(axis='y',alpha=.14);ax.set_axisbelow(True)
axes[0].set_ylabel('Mean RMSE on completed rollouts (deg, log scale)')
fig.suptitle('R40 · Only the first 2,000 training actions were centered differently',fontweight='bold',y=.99)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.07),ncol=4,frameon=False,fontsize=8)
fig.text(.5,.036,'All plotted groups completed 12 of 12 episodes; lower angular error is better.',ha='center',color='#475569')
fig.subplots_adjust(left=.085,right=.97,top=.81,bottom=.22,wspace=.25)
fig.savefig(P/'R40-comparison.png',dpi=180);fig.savefig(P/'R40-comparison.svg')
