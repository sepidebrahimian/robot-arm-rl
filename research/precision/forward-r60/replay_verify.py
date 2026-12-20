"""Reconstruct every stored learned-policy observation and rerun 34 fresh full episodes."""
import gzip,json
from pathlib import Path
import numpy as np
import r49,r55,r56,r60
P=Path(__file__).parent
D=P/'run'
L=json.loads((D/'lock.json').read_text())
fits=json.loads((D/'fits.json').read_text()); files={c['id']:c for c in L['cases']}
cases=[next(c for c in L['cases'] if c['plant']=='dnW' and c['noise']=='stress' and c['tier']=='moving' and c['route']['family']==f)['id'] for f in ('blend-e','blend-f')]
policies={s:r56.policy(s,L) for s in r55.SEEDS}
buffers={s:[[],[]] for s in r55.SEEDS}; reruns=0
for ln in gzip.open(D/'traces.jsonl.gz','rt'):
 r=json.loads(ln); c=files[r['id']]; seed=r['seed']; mode=r['arm']; tr=r['tr']
 if seed:
  ny=r49.tape(c['test_seed'],c['noise'])
  z=np.array([v['z_pre'] for v in tr]); y=(z+ny[:len(tr)])[np.maximum(0,np.arange(len(tr))-(0 if r['interface']=='guard' else 2))]
  age=(np.arange(len(tr))-np.maximum(0,np.arange(len(tr))-(0 if r['interface']=='guard' else 2)))
  if r['interface']=='cv':y[:,:2]+=age[:,None]*.02*y[:,2:]
  ref=r60.ref_of(c['route'])
  times=np.r_[0.,[v['t'] for v in tr[:-1]]]; refs=np.array([ref.at(t) for t in times])
  err=refs[:,0]-y[:,:2];derr=refs[:,1]-y[:,2:]
  assert np.max(abs(err[:,1]-[v['measured_error2'] for v in tr]))<1e-13
  b=np.array([v['base'][1] for v in tr]);tip=np.r_[0.,[v['post'][4] for v in tr[:-1]]]
  tau=np.r_[0.,[v['u'][1] for v in tr[:-1]]];inte=np.array([v['integral_before'] for v in tr])
  ob=np.clip(np.c_[err/.12,derr/.8,refs[:,1]/1.8,refs[:,2]/10.,tip/.55,b/8.,tau/8.,inte/.20],-10,10).astype(np.float32)
  buffers[seed][0].append(ob);buffers[seed][1].append(np.array([v['delta'] for v in tr]))
 if c['id'] in cases:
  e=r60.Task([c],fits,capture=True);e.mode=mode;e.interface=r['interface']
  pi=policies[seed] if seed else r55.zero if mode=='zero' else r55.gain(24)
  r60.score(e,c,pi);assert e.trace==tr and e.ev==r['ev'] and e.x.tolist()==r['x']
  reruns+=1
n=0;worst=0.
for s,(obs,d) in buffers.items():
 ob=np.concatenate(obs);delta=np.concatenate(d)
 got=np.concatenate([policies[s](v,None)[:,0] for v in np.array_split(ob,20)])*.60
 err=np.max(abs(got-delta));worst=max(err,worst)
 # CPU matrix-vector vs matrix-matrix can round differently. Verify worst batched differences individually.
 bad=np.flatnonzero(abs(got-delta)>3.0e-7)
 if len(bad):
  for i in bad:
   expect=float(np.clip(policies[s](ob[i],None)[0],-1.,1.))*.60
   assert abs(expect-delta[i])<1.0e-13,(s,i,expect,delta[i],err)
 print('ACTOR',s,'batch_max',float(err),'scalar_exact_checks',len(bad),flush=True)
 n+=len(delta)
assert reruns==42
print('REPLAYED',reruns,'fresh native episodes exactly;',n,'learned decisions independently verified via batched frozen actors; largest numeric delta',worst)
