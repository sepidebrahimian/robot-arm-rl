"""Recompute R55 metrics and check causal controls from traces without importing the run adapter."""
import csv,gzip,hashlib,json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
D=P/'run'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
L=read(D/'lock.json')
assert all(sha(P.parent/f)==h for f,h in L['sha'].items())
m=read(D/'test.json')
assert len(m)==24*7
idx={(r['case']['id'],r['arm']):r for r in m};assert len(idx)==len(m)
evidence={}; counts={}
assert len(set(z['id'] for s in L['splits'].values() for z in s))==sum(map(len,L['splits'].values()))
assert len(set(z['test_seed'] for s in L['splits'].values() for z in s))==sum(map(len,L['splits'].values()))
def valmetric(x):
 scores={v['id']:v for v in x['scores']}
 assert set(scores)=={v['id'] for v in L['splits']['val']}
 return np.mean([(scores[c['id']]['late'][1] if scores[c['id']]['late'] is not None else 20.)+20*(not scores[c['id']]['complete']) for c in L['splits']['val'] if not c['plant'].startswith('sham')])
for seed in L['seeds']:
 d=D/str(seed);cv=read(d/'validation.json')
 assert [z['steps'] for z in cv]==L['budgets']
 for z in cv:
  assert sha(d/f"{z['steps']}.zip")==z['sha']; assert all(x['id'].startswith('val-') for x in z['scores']); assert z['objective']==valmetric(z)
 assert read(d/'selected.json')==min(cv,key=lambda z:(z['objective'],z['steps']))
vals=read(D/'integral-val.json')
assert [v['gain'] for v in vals]==L['gains'] and all(v['objective']==valmetric(v) for v in vals)
gain=min(vals,key=lambda z:(z['objective'],z['gain']))['gain']
for line in gzip.open(D/'test-traces.jsonl.gz','rt'):
 j=json.loads(line); key=(j['id'],j['arm']); assert key not in evidence
 row=idx[key];s=row['score'];c=row['case'];tr=j['tr']; delta=np.array([v['delta'] for v in tr]); base=np.array([v['base'] for v in tr])
 raw=np.array([v['raw'] for v in tr]); u=np.array([v['u'] for v in tr]); pre=np.array([v['integral_before'] for v in tr]);post=np.array([v['integral_after'] for v in tr]); ep=np.array([v['measured_error2'] for v in tr])
 t=np.array([v['t'] for v in tr])-c['event_step']*.02; e=np.rad2deg([v['q'] for v in tr]); dt=np.array([v['dt'] for v in tr])
 assert j['ev']['before']==c['before'] and j['ev']['after']==c['after'] and j['ev']['k']==c['event_step']
 assert np.array_equal(j['ev']['ref_qdot'],[0.,0.]) and np.array_equal(j['ev']['ref_qddot'],[0.,0.])
 assert np.array_equal(j['ev']['z'],tr[c['event_step']-1]['z'])
 assert np.all(abs(delta)<=.60+1e-12) and np.array_equal(base[:,0],raw[:,0]) and np.allclose(raw[:,1],base[:,1]+delta,atol=1e-14)
 assert np.allclose(u,np.clip(raw,[-20,-8],[20,8]),rtol=0,atol=4e-15)
 assert pre[0]==0. and np.array_equal(pre[1:],post[:-1])
 freeze=(((raw[:,1]>=8)|(delta>=.6-1e-10))&(ep>0)) | (((raw[:,1]<=-8)|(delta<=-.6+1e-10))&(ep<0))
 assert np.array_equal(np.where(freeze,pre,np.clip(pre+.02*ep,-.20,.20)),post)
 if key[1]=='zero':assert not np.any(delta)
 if key[1]=='integral':assert np.allclose(delta,np.clip(gain*pre,-.60,.60),rtol=0,atol=1e-15)
 assert len(tr)==s['steps'] and s['complete']==(len(tr)==200 and tr[-1]['trunc'] and not tr[-1]['term'])
 assert np.allclose(s['rmse'],np.sqrt((e**2).mean(axis=0)))
 assert np.allclose(s['effort'],np.sum(dt[:,None]*u**2,axis=0))
 assert np.allclose(s['near'],(abs(u)>=[19.8,7.92]).mean(axis=0))
 mask=(t>1+1e-9)&(t<=2.4+1e-9);ok=(np.max(abs(e),axis=1)<=.75+1e-12)
 if mask.any():assert np.allclose(s['late'],np.sqrt((e[mask]**2).mean(axis=0)))
 final=(t>=2.2-1e-10)&(t<=2.4+1e-10)
 assert s['sustained']==(final.sum()==11 and ok[final].all())
 evidence[key]=True;counts[key[0]]=counts.get(key[0],0)+len(tr)
assert set(evidence)==set(idx)
print('AUDITED',len(evidence),'episodes;',sum(counts.values()),'native decisions; 15 immutable checkpoints; integral gain',gain)
