"""Recompute R47 metrics from saved held-out traces, summary and plots."""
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

c=cases(); defs={r['case']:r for r in c['primary']+c['ood']}
episodes=json.loads((ROOT/'screen-episodes.json').read_text())
records={(e['method'],e['case']):e for e in episodes}
labels=['ct','adaptive']+[f'{s}-{a}' for s in SEEDS for a in OPTIONS]
assert len(records)==len(episodes)==len(defs)*len(labels)==432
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
  rec['signed_mean_torque']=np.mean(us,axis=0).tolist()
  if label not in ('ct','adaptive'):
   ref=Route(d['route_values'])
   start=np.r_[ref.at(0)[0]+np.deg2rad(d['offset']),np.zeros(2)]
   initial=start+np.asarray(dat[0]['n'])
   def row(m,a):return np.r_[m[:2]/np.pi,m[2:]/8,a].astype(np.float32)
   history=[row(initial,[0.,0.])]*4
   for k,x in enumerate(dat):
    z=(start if k==0 else np.asarray(dat[k-1]['z']))+np.asarray(x['n'])
    qr,vref,aref=ref.at(0. if k==0 else ts[k-1])
    q,qd=z[:2],z[2:]
    current=np.r_[q/np.pi,qd/8,(qr-q)/np.pi,(vref-qd)/10,aref/2].astype(np.float32)
    expected=np.r_[current,np.concatenate(history) if label.endswith('-hist') else np.zeros(24,np.float32)]
    assert np.array_equal(expected,np.asarray(x['obs'],np.float32))
    history=[row(z,x['action'])]+history[:3]
  within(rec['rmse'],np.sqrt(np.mean((ee*(180/np.pi))**2,axis=0)))
  within(rec['effort'],np.sum(dt[:,None]*us**2,axis=0))
  within(rec['near'],np.mean(abs(us)>=.99*LIMIT,axis=0))
assert set(records)==checked

def span(rows):
 if not rows:return None
 return dict(joints=np.mean([r['rmse'] for r in rows],axis=0).tolist(),
             mean=float(np.mean([r['rmse'] for r in rows])), signed_mean_torque=np.mean([r['signed_mean_torque'] for r in rows],axis=0).tolist(),
             effort=np.mean([r['effort'] for r in rows],axis=0).tolist(), near=np.mean([r['near'] for r in rows],axis=0).tolist())

def comp(x,y,cs):
 paired=[(records[x,c],records[y,c]) for c in cs if records[x,c]['complete'] and records[y,c]['complete']]
 r={'compared':len(cs),'common_complete':len(paired),
    'complete_x':sum(records[x,c]['complete'] for c in cs),'complete_y':sum(records[y,c]['complete'] for c in cs)}
 if paired:
  x0,y0=map(span,zip(*paired))
  r.update(x=x0,y=y0,mean_delta=x0['mean']-y0['mean'],
           joint_delta=(np.asarray(x0['joints'])-y0['joints']).tolist(),
           effort_delta=(np.asarray(x0['effort'])-y0['effort']).tolist(), near_delta=(np.asarray(x0['near'])-y0['near']).tolist(),
           both_joint_wins=sum(all(i<j for i,j in zip(u['rmse'],v['rmse'])) for u,v in paired))
 return r

groups={s:[case for case,r in defs.items() if r['split']==s] for s in ('primary','ood')}
groups['primary_light']=[c for c in groups['primary'] if defs[c]['payload']<=.12]
by_group={}
for g,ids in groups.items():
 gs={}
 for label in labels:
  complete=[records[label,c] for c in ids if records[label,c]['complete']]
  gs[label]=dict(attempted=len(ids),complete=len(complete),complete_only=span(complete))
 by_group[g]=dict(method=gs,hist_minus_one={str(s):comp(f'{s}-hist',f'{s}-one',ids) for s in SEEDS},
    versus_fixed={k:comp(k,'ct',ids) for k in labels[2:]},
    versus_adaptive={k:comp(k,'adaptive',ids) for k in labels[2:]})

prim=by_group['primary']; light=by_group['primary_light']; wins={}
for s in SEEDS:
 rec=prim['hist_minus_one'][str(s)]
 wins[str(s)]=bool(rec['common_complete']>=18 and all(x<=-.10 for x in rec.get('joint_delta',[])))
holdouts_ok=all(prim['hist_minus_one'][str(s)]['complete_x']>=prim['hist_minus_one'][str(s)]['complete_y'] for s in SEEDS)
light_ok=all(light['method'][f'{s}-hist']['complete']==light['method'][f'{s}-hist']['attempted'] for s in SEEDS)
elig=all(eligible[f'{s}-hist'] for s in SEEDS)
gate=dict(wins=wins,all_hist_eligible=elig,perfect_hist_light=light_ok,
     completion_nonworse_each_seed=holdouts_ok,outcome_supported=bool(sum(wins.values())>=4 and holdouts_ok and light_ok and elig))
training_finished={}
for s in SEEDS:
 for a in OPTIONS:
  path=ROOT/f'{s}-{a}/episodes.jsonl'
  if not path.is_file():
   training_finished[f'{s}-{a}']=dict(episode_logs_recovered=False,ended=None,complete=None,unfinished_at_end=None)
   continue
  ends=[json.loads(l) for l in path.read_text().splitlines()]
  assert ends and all(0.<=z['mp']<=.55 for z in ends)
  steps=[z['step'] for z in ends]
  assert all(0<u<v for u,v in zip(steps,steps[1:])) and steps[-1]<=100000
  training_finished[f'{s}-{a}']=dict(ended=len(ends),complete=sum(x['end']=='time_limit' for x in ends),unfinished_at_end=steps[-1]!=100000)
summary=dict(episodes=len(episodes),completed=sum(r['complete'] for r in episodes),
     decisions=trace_count,eligible_validation=eligible,training_episodes=training_finished,
     by_group=by_group,gate=gate)
save(ROOT/'verified-summary.json',summary)
with (ROOT/'screen-episodes.csv').open('w',newline='') as f:
 cols=['method','case','split','route','start','payload','complete','reason','steps','rmse_q1_deg','rmse_q2_deg','effort_q1_nmsq_s','effort_q2_nmsq_s','near_q1','near_q2','signed_torque_q1_nm','signed_torque_q2_nm']
 w=csv.writer(f);w.writerow(cols)
 for x in episodes:
  w.writerow([x[k] for k in cols[:9]]+x['rmse']+x['effort']+x['near']+x['signed_mean_torque'])
with (ROOT/'validation-curve.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['seed','arm','step','attempted','failed','rmse_completed_mean_deg','selected'])
 for s in SEEDS:
  for a in OPTIONS:
   root=ROOT/f'{s}-{a}'; chosen=json.loads((root/'selected.json').read_text())['step']
   for row in json.loads((root/'validation.json').read_text()):
    w.writerow([s,a,row['step'],12,row['criterion'][0],row['criterion'][1] if row['criterion'][0]<12 else '',row['step']==chosen])
print('AUDITED',summary['episodes'],summary['completed'],summary['decisions'],json.dumps(gate),flush=True)
for g in groups:
 for s,t in by_group[g]['hist_minus_one'].items():
  print(g,s,t.get('mean_delta'),t['common_complete'],t['complete_x'],t['complete_y'],flush=True)
