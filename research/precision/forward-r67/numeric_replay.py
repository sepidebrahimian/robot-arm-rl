"""R67 numerical-fidelity erratum. No sealed choices, parameters or caps changed."""
import gzip,json,sys
import numpy as np
from stable_baselines3 import DDPG
import r67 as x
D=x.D
old=x.Task.step
def corrected(self,a):
 return old(self,np.asarray(a,dtype=np.float64))
def check_preserved():
 L=x.js(D/'lock.json'); a=x.js(D/'selection.json'); assert a['validation_sha']==x.r49.sha(D/'validation.json') and a['lock_sha']==x.r49.sha(D/'lock.json')
 assert L==json.loads(json.dumps(x.freeze()))
 return L,a
def diagnose():
 L,a=check_preserved()
 te=[c for c in L['splits']['test'] if c['tier']=='moving'];fc=x.js(D/'test-fits.json')
 model=DDPG.load(x.ROOT/L['learned']['path'],device='cpu')
 # Locate first available unfinished moving result, based on the interrupted stream.
 import itertools
 with gzip.open(D/'moving.jsonl.gz','rt') as f: seen=sum(1 for _ in f)
 c=te[seen//5]; pi=(x.const((0.,0.)),x.const((1.,1.)),x.const(a['scalar']),x.const(a['axis']),lambda o,t:model.predict(o,deterministic=True)[0])[seen%5]
 ex=x.r56.policy(55101,L);e=x.Task(te,fc,ex,capture=True)
 obs,_=e.reset(options=dict(case=c));n=0
 while True:
  act=pi(obs,e)
  try:obs,_,t,u,_=old(e,act)
  except AssertionError:
   a32=.5*(np.clip(np.asarray(act),-1.,1.)+1.);a64=.5*(np.clip(np.asarray(act,dtype=float),-1.,1.)+1.)
   bad=(1.-a32)*e.dob+a32*e.rl;good=(1.-a64)*e.dob+a64*e.rl
   assert np.asarray(act).dtype==np.float32 and (np.max(abs(bad)-x.CAP)>1e-10 or np.max(abs(e.anchor+bad)-x.LIM)>1e-10)
   assert np.all(abs(good)<=x.CAP+1e-10) and np.all(abs(e.anchor+good)<=x.LIM+1e-10)
   print('ROUNDING_REPRODUCED',c['id'],seen%5,n,act.tolist(),bad.tolist(),good.tolist(),e.anchor.tolist(),flush=True)
   corrected(e,act); return
  n+=1
  if t or u:raise RuntimeError('No rounding failure found at interrupted case')
def fixture():
 L,_=check_preserved(); F=x.js(x.ROOT/'r65/run/fits.json'); prior=x.js(x.ROOT/'r65/run/lock.json')
 c=prior['cases'][0];ex=x.r56.policy(55101,L)
 a=x.Task([c],F,ex,capture=True);b=x.r66.Task([c],F,ex,capture=True)
 pi=lambda o,t:np.array([.1739215+.41721*np.sin(t.k)],dtype=np.float32)
 assert x.r60.score(a,c,pi)==x.r60.score(b,c,pi)
 n=0
 for u,v in zip(a.trace,b.trace):
  assert all(u[k]==v[k] for k in v if k!='alpha') and u['alpha']==[v['alpha']]*2
  n+=1
 assert n==200
 print('NUMERIC R66 FLOAT32 EXACT STEPS',n,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='diagnose':diagnose()
 else:
  x.Task.step=corrected;fixture();x.main()
