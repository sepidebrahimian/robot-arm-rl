"""Recompute R45 metrics from saved held-out traces, summary and plots."""
import csv, gzip, hashlib, json
from pathlib import Path
import numpy as np
from runner import ROOT, SEEDS, BUDGET, OPTIONS, cases, key, lock_items, sha, save, Route, LIMIT, NOISE, rng

def within(x,y,atol=1.e-10):
 np.testing.assert_allclose(x,y,rtol=0.,atol=atol)

assert lock_items()==json.loads((ROOT/'freeze.json').read_text())
eligible={}
for seed in SEEDS:
 for arm in OPTIONS:
  path=ROOT/f'{seed}-{arm}'
  vals=json.loads((path/'validation.json').read_text())
  assert [x['step'] for x in vals]==list(BUDGET)
  for v in vals:
   assert v['updates']==max(0,v['step']-5000)
   assert sha(path/f'checkpoint-{v["step"]}.zip')==v['sha256']
   assert key(v['validation'],v['step'])==tuple(v['criterion'])
  winner=min(vals,key=lambda x:x['criterion'])
  choice=json.loads((path/'selected.json').read_text())
  assert choice['step']==winner['step'] and choice['sha256']==winner['sha256']
  eligible[f'{seed}-{arm}']=winner['criterion'][0]<12

defs={r['case']:r for r in cases()['test']}
episodes=json.loads((ROOT/'screen-episodes.json').read_text())
records={(e['method'],e['case']):e for e in episodes}
labels=['ct','adaptive']+[f'{s}-{a}' for s in SEEDS for a in OPTIONS]
assert len(records)==len(episodes)==len(defs)*len(labels)==576
checked=set(); trace_count=0
with gzip.open(ROOT/'screen-traces.jsonl.gz','rt') as f:
 for line in f:
  v=json.loads(line); label,c=v['method'],v['case']; dat=v['trace']
  rec=records[label,c]; d=defs[c]; N=len(dat)
  assert (label,c) not in checked and N==rec['steps']
  checked.add((label,c)); trace_count+=N
  us=np.array([r['u'] for r in dat]);taus=np.array([r['action'] for r in dat])*LIMIT
  ee=np.array([r['q'] for r in dat]);dt=np.array([r['dt'] for r in dat]);ts=np.array([r['t'] for r in dat]);full=dat[-1]
  assert full['reason']==rec['reason'] and np.all(abs(us)<=LIMIT)
  assert rec['complete']==(N==200 and full['h_end'] and not full['t_end'])
  assert all(not(r['t_end'] or r['h_end']) and r['reason'] is None for r in dat[:-1])
  within(taus,us)
  within(dt,np.diff(np.r_[0.,ts]))
  within(ee,[Route(d['route_values']).at(r['t'])[0]-np.asarray(r['z'][:2]) for r in dat])
  within([r['n'] for r in dat],rng(*d['noise_seed']).normal(size=(201,4))[:N]*NOISE)
  within(rec['rmse'],np.sqrt(np.mean((ee*(180/np.pi))**2,axis=0)))
  within(rec['effort'],np.sum(dt[:,None]*us**2,axis=0))
  within(rec['near'],np.mean(abs(us)>=.99*LIMIT,axis=0))
assert set(records)==checked

def span(rows):
 if not rows:return None
 return dict(joints=np.mean([r['rmse'] for r in rows],axis=0).tolist(),
             mean=float(np.mean([r['rmse'] for r in rows])),
             effort=np.mean([r['effort'] for r in rows],axis=0).tolist())

def comp(x,y,cs):
 paired=[(records[x,c],records[y,c]) for c in cs if records[x,c]['complete'] and records[y,c]['complete']]
 r={'compared':len(cs),'common_complete':len(paired),
    'complete_x':sum(records[x,c]['complete'] for c in cs),'complete_y':sum(records[y,c]['complete'] for c in cs)}
 if paired:
  x0,y0=map(span,zip(*paired))
  r.update(x=x0,y=y0,mean_delta=x0['mean']-y0['mean'],
           joint_delta=(np.asarray(x0['joints'])-y0['joints']).tolist(),
           effort_delta=(np.asarray(x0['effort'])-y0['effort']).tolist(),
           both_joint_wins=sum(all(i<j for i,j in zip(u['rmse'],v['rmse'])) for u,v in paired))
 return r

groups={'all':list(defs),'positive':[c for c,r in defs.items() if r['payload']>0],
        **{str(p):[c for c,r in defs.items() if r['payload']==p] for p in sorted(set(r['payload'] for r in defs.values()))}}
by_group={}
for g,ids in groups.items():
 gs={}
 for label in labels:
  complete=[records[label,c] for c in ids if records[label,c]['complete']]
  gs[label]=dict(attempted=len(ids),complete=len(complete),complete_only=span(complete))
 by_group[g]=dict(method=gs,
    payload_minus_zero={str(s):comp(f'{s}-payload',f'{s}-zero',ids) for s in SEEDS},
    versus_fixed={k:comp(k,'ct',ids) for k in labels[2:]},
    versus_adaptive={k:comp(k,'adaptive',ids) for k in labels[2:]})
summary=dict(episodes=len(episodes),completed=sum(r['complete'] for r in episodes),
             decisions=trace_count,eligible_validation=eligible,by_group=by_group)
save(ROOT/'verified-summary.json',summary)
with (ROOT/'screen-episodes.csv').open('w',newline='') as f:
 cols=['method','case','route','start','payload','complete','reason','steps','rmse_q1_deg','rmse_q2_deg','effort_q1_nmsq_s','effort_q2_nmsq_s']
 w=csv.writer(f);w.writerow(cols)
 for x in episodes:
  w.writerow([x[k] for k in cols[:8]]+x['rmse']+x['effort'])

import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
grid=sorted(set(r['payload'] for r in defs.values()))
palette={'ct':'#303030','adaptive':'#006400','zero':'#377eb8','payload':'#d95f02'}
for k in labels:
 arm=k.split('-')[-1]; label={'ct':'Fixed CT','adaptive':'Adaptive R14','zero':'DDPG without payload','payload':'DDPG with payload'}[arm]
 first=k in ['ct','adaptive',f'{SEEDS[0]}-zero',f'{SEEDS[0]}-payload']
 ds=[by_group[str(p)]['method'][k] for p in grid]
 axs[0].plot(grid,[v['complete_only']['mean'] if v['complete_only'] else np.nan for v in ds],
       'o-' if k in ('ct','adaptive') else '.--',c=palette[arm],alpha=.85,label=label if first else None)
 axs[1].plot(grid,[v['complete']/v['attempted'] for v in ds],'.-',c=palette[arm],alpha=.72)
axs[0].set_ylabel('Mean of joint RMSEs (deg), completed only')
axs[0].set_yscale('log')
axs[1].set_ylabel('Completed proportion (12 per seed/load)')
axs[1].set_ylim(-.03,1.05)
for ax in axs: ax.set_xlabel('Held-out tip payload (kg)'); ax.grid(alpha=.22)
axs[0].legend(fontsize=8);fig.suptitle('R45: effect of training payload coverage (3 paired DDPG seeds, 20k steps each)')
for suf in ('png','svg','pdf'):fig.savefig(ROOT/f'R45-payload-coverage.{suf}',dpi=180)
print('AUDITED',summary['episodes'],summary['completed'],summary['decisions'],eligible,flush=True)
for g in ('all','positive','0.0'):
 print(g,json.dumps(by_group[g]['payload_minus_zero'],ensure_ascii=False),flush=True)
