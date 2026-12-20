"""Read-only analysis of frozen R45 data. No training or rerun."""
import csv,gzip,hashlib,json,math
from collections import Counter
from pathlib import Path
import numpy as np
P=Path(__file__).parent.resolve()
SRC=P.parent/'r45_ddpg'
SEEDS=(45101,45202,45303)
M=['ct','adaptive']+[f'{s}-{a}' for s in SEEDS for a in ('zero','payload')]
MEAS=['q1','q2','mean','effort1','effort2','near1','near2']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def csvout(n,arr):
 with (P/n).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in arr for k in r)))
  w.writeheader();w.writerows(arr)
def mean(a):return float(np.mean(a)) if len(a) else None

cases={c['case']:c for c in load(SRC/'cases.json')['test']}
old={(r['method'],r['case']):r for r in load(SRC/'screen-episodes.json')}
published={(r['method'],r['case']):r for r in csv.DictReader((SRC/'screen-episodes.csv').open())}
assert len(cases)==72 and set(old)==set(published) and len(old)==576
rows=[]
with gzip.open(SRC/'screen-traces.jsonl.gz','rt') as f:
 for line in f:
  z=json.loads(line); xs=z['trace']; m,c=z['method'],z['case']; case=cases[c]; e=old[m,c]; pub=published[m,c]
  n=len(xs); dt=np.array([r['dt'] for r in xs]);u=np.array([r['u'] for r in xs]);q=np.rad2deg([r['q'] for r in xs])
  # Recompute after-action native per-joint score and actual applied torque.
  rmse=np.sqrt(np.mean(q**2,axis=0));eff=(dt[:,None]*u**2).sum(axis=0);near=np.mean(np.abs(u)>=.99*np.array([20,8]),axis=0)
  complete=(n==200 and xs[-1]['h_end'] and not xs[-1]['t_end'])
  assert complete==e['complete']==(pub['complete']=='True')
  assert n==e['steps']==int(pub['steps']) and case['route']==int(pub['route']) and case['payload']==float(pub['payload'])
  assert xs[-1]['reason']==e['reason']==pub['reason']
  assert np.all(np.abs(u)<=np.array([20,8])) and np.all(dt>0)
  np.testing.assert_allclose(rmse,e['rmse'],atol=1.e-10,rtol=0.)
  np.testing.assert_allclose(eff,e['effort'],atol=1.e-10,rtol=0.)
  np.testing.assert_allclose(near,e['near'],atol=1.e-10,rtol=0.)
  np.testing.assert_allclose([*rmse,*eff], [float(pub[k]) for k in ('rmse_q1_deg','rmse_q2_deg','effort_q1_nmsq_s','effort_q2_nmsq_s')],atol=1.e-10,rtol=0.)
  rows.append(dict(method=m,case=c,route=case['route'],load=case['payload'],start=case['start'],
      steps=n,complete=complete,reason=e['reason'],q1=float(rmse[0]),q2=float(rmse[1]),mean=float(rmse.mean()),
      effort1=float(eff[0]),effort2=float(eff[1]),near1=float(near[0]),near2=float(near[1]),duration=float(dt.sum()),
      signed1=float(q[:,0].mean()),signed2=float(q[:,1].mean()),
      torque1=float(np.average(u[:,0],weights=dt)),torque2=float(np.average(u[:,1],weights=dt))))
data={(r['method'],r['case']):r for r in rows}
assert set(data)==set(old)
fail=[r for r in rows if not r['complete']]
assert len(rows)==576 and len(fail)==16 and sum(r['route']==2 for r in fail)==14 and sum(r['steps'] for r in rows)==114408
assert all(r['load']<=.177 and r['method'].endswith('-payload') for r in fail)
single=[]; paired=[]; signed=[]
for m in M:
 for i in range(3):
  box=[r for r in rows if r['method']==m and r['route']==i]; valid=[r for r in box if r['complete']]
  single.append(dict(method=m,route=i,attempted=len(box),complete=len(valid),failures=len(box)-len(valid),
    failure_rate=1-len(valid)/len(box),**{k:mean([r[k] for r in valid]) for k in MEAS}))
 for route in ['all',0,1,2]:
  for load_ in [0.,.549]:
   box=[r for r in rows if r['method']==m and (route=='all' or route==r['route']) and r['load']==load_]
   for state in ('complete','failed'):
    cur=[r for r in box if r['complete']==(state=='complete')]
    signed.append(dict(method=m,route=route,load=load_,subset=state,attempted=len(box),episodes=len(cur),
       steps=sum(r['steps'] for r in cur),**{k:mean([r[k] for r in cur]) for k in ('signed1','signed2','torque1','torque2','q1','q2')}))
for s in SEEDS:
 for i in range(3):
  c=[k for k,r in cases.items() if r['route']==i]
  a=[data[f'{s}-zero',k] for k in c];b=[data[f'{s}-payload',k] for k in c]
  p=[(x,y) for x,y in zip(a,b) if x['complete'] and y['complete']]
  rec=dict(seed=s,route=i,attempted=len(c),zero_fail=sum(not r['complete'] for r in a),payload_fail=sum(not r['complete'] for r in b),paired=len(p))
  for k in MEAS:
   rec['zero_'+k]=mean([x[k] for x,y in p]);rec['payload_'+k]=mean([y[k] for x,y in p]);rec['delta_'+k]=mean([y[k]-x[k] for x,y in p])
  paired.append(rec)
train=[];validation=[]
for m in M[2:]:
 source=SRC/m
 eps=[json.loads(line) for line in (source/'episodes.jsonl').read_text().splitlines() if line.strip()]
 states=Counter(e['end'] for e in eps); covered=sum(e['episode']['l'] for e in eps)
 assert eps[-1]['step']==covered and 0<=20000-covered<200 and set(states)<=set(('angle_limit','speed_limit','time_limit'))
 train.append(dict(method=m,episodes=len(eps),completed=states['time_limit'],angle_limit=states['angle_limit'],speed_limit=states['speed_limit'],
   failed=states['angle_limit']+states['speed_limit'],finished_steps=covered,unfinished_steps=20000-covered))
 sel=load(source/'selected.json')['step']
 for v in load(source/'validation.json'):
  assert sha(source/f"checkpoint-{v['step']}.zip")==v['sha256']
  scores=[r for r in v['validation'] if r['complete']]
  validation.append(dict(method=m,steps=v['step'],selected=v['step']==sel,attempted=len(v['validation']),completed=len(scores),
   failed=len(v['validation'])-len(scores),rmse=mean([float(np.mean(r['rmse'])) for r in scores]),
   joint1=mean([r['rmse'][0] for r in scores]), joint2=mean([r['rmse'][1] for r in scores])))
for n,r in [('route-method.csv',single),('route-paired.csv',paired),('signed-error-torque.csv',signed),('training-end-reasons.csv',train),('validation-checkpoints.csv',validation),('screen-derived.csv',rows),('screen-failures.csv',fail)]:
 csvout(n,r)
sources=['cases.json','screen-episodes.csv','screen-episodes.json','screen-traces.jsonl.gz']
sources += [f'{m}/{p}' for m in M[2:] for p in ('episodes.jsonl','validation.json','selected.json')]
summary=dict(attempted=len(rows),failures=len(fail),complete=len(rows)-len(fail),decisions=sum(r['steps'] for r in rows),
 failure_by_route=dict(sorted(Counter(r['route'] for r in fail).items())),
 route_second_harmonic={r['route']:r['route_values']['cycles'][1] for r in cases.values()},
 route_method=single, route_paired=paired,signed=signed,training=train,validation=validation,
 hashes={p:sha(SRC/p) for p in sources})
(P/'R45-posthoc-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
print('VERIFIED',len(rows), len(fail),summary['failure_by_route'],summary['decisions'],flush=True)
for p in paired:
 print('PAIRED',p['seed'],p['route'],p['paired'],*[round(p[k],3) for k in ('delta_q1','delta_q2','delta_mean')],p['payload_fail'],flush=True)
for p in signed:
 if p['route']=='all' and p['method'].endswith('-zero') and p['subset']=='complete':
  print('SIGNED',p['method'],p['load'],*[round(p[k],3) for k in ('signed1','signed2','torque1','torque2','q1','q2')],flush=True)
for p in validation: print('VAL',p['method'],p['steps'],p['failed'],p['rmse'],flush=True)
