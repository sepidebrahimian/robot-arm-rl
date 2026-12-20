import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import argparse,gzip,json
from pathlib import Path
import numpy as np
import gymnasium as gym
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback
import r49,r55,r56,r57,r58,r60,r65,r66,r67,r68
P=Path(__file__).resolve().parent
D=P/'run'; S=P.parent/'r65'/'run'
SEEDS=(70101,70202,70303,70404,70505); CHECK=(12000,24000,36000,48000)
LIM=r56.LIM; CAP=np.array([1.2,.60]); ID=min(r55.SEEDS)
SET=dict(r66.SET,buffer_size=55000)
TYPES=('sham0','shamL','tipUp','tipDown','viscUp','viscDown','bothUp','bothDown')
# Independent split templates around the same dynamics distribution. Position/derivatives generated analytically.
SPECS={
 'train':[(8.44,-6.6,4.89,-4.72,-43.1,63.4,.46),(7.24,-6.6,-4.14,5.92,-51.8,61.1,.46)],
 'val':[(8.33,-7.05,5.20,-4.51,-47.0,67.1,.48),(6.84,-7.31,-3.50,5.35,-54.1,59.1,.45)],
 'test':[(8.53,-6.89,5.43,-4.79,-44.8,65.3,.46),(6.58,-6.91,-3.69,5.32,-51.6,57.2,.43)]}
def shape(split,i):
 a,b,c,d,qa,qb,h=SPECS[split][i]
 return dict(family=f'{split}-r70-{i}',anchor=[qa,qb],amp=[[a,b],[c,d],[.73+.16*i,-.64-.19*i]],freq=[1,2,5-i],hold=h,duration=4-h,
         blend=dict(amp=[[-4.3,3.04],[3.22 if i==0 else 2.40,-1.80 if i==0 else -1.60],[.47,-.39]],freq=[1,3-i,4+i],hold=h,duration=4-h))
def cases(split):
 g=np.random.default_rng(dict(train=701631,val=702881,test=703613)[split]);out=[]
 for j,p in enumerate(TYPES):
  for i in range(2):
   rt=shape(split,i);ref=r58.ref_of(rt)
   v={k:float(np.linalg.norm(ref.at(.02*k)[1])) for k in range(52,80)}
   moved=min((k for k in v if v[k]>=.2),key=lambda k:abs(v[k]-.32))
   for n in r49.SENSOR:
    for m in range(4 if split=='train' else 1):
     if p=='sham0':b=a=0.
     elif p=='shamL' or p.startswith('visc'):b=a=g.uniform(.13,.37)
     elif p.endswith('Up'):
      b=g.uniform(.01,.17);a=b+g.uniform(.17,.34)
     else:
      a=0. if i and p=='bothDown' else g.uniform(.025,.16);b=a+g.uniform(.16,.36)
     if p.startswith(('visc','both')):
      if p.endswith('Up'):
       fr=g.uniform(.028,.047,2);fa=fr+g.uniform(.034,.064,2)
      else:
       fr=g.uniform(.068,.095,2);fa=fr-g.uniform(.027,.047,2)
     else:fr=fa=g.uniform(.039,.065,2)
     z=dict(pair=f'{split}-{p}-{i}-{n}-{m}',plant=p,route=rt,noise=n,nuisance=[float(g.uniform(.90,1.13)),float(g.uniform(.90,1.12)),*fr.tolist()],
       before=b,after=a,fr_after=fa.tolist(),start_offset=g.uniform(-1.25,1.25,2).tolist(),cal_seed=int(g.integers(10**8,2*10**9)),test_seed=int(g.integers(10**8,2*10**9)))
     for tier,k in (('rest',17+3*i),('moving',moved)):
      if split=='val' and ((tier=='moving')!=(i==j%2)):continue
      out.append(dict(z,id=f'r70-{tier}-{z["pair"]}',tier=tier,motion=tier,event_step=k))
 return sorted(out,key=lambda q:(q['tier']=='moving',q['id']))
def freeze():
 old=json.loads((S/'lock.json').read_text()); assets=old['sha'].copy()
 for j in ('r65','r66','r67','r68'):
  d=P.parent/j
  for f in (d/f'{j}.py',d/'run'/'lock.json',d/'PROTOCOL.md'):
   assets[str(f.relative_to(P.parent))]=r49.sha(f)
 for f in (P/'r70.py',P/'PROTOCOL.md'):
  assets[str(f.relative_to(P.parent))]=r49.sha(f)
 assert all(r49.sha(P.parent/p)==v for p,v in assets.items())
 x={s:cases(s) for s in ('train','val','test')};assert list(map(len,x.values()))==[256,32,64]
 assert all(0<=c['before']<=.55 and 0<=c['after']<=.55 for rows in x.values() for c in rows)
 return dict(splits=x,sha=assets,checkpoints={str(ID):old['checkpoints'][str(ID)]},seeds=SEEDS,budgets=CHECK,setup=SET,
    lim=LIM.tolist(),cap=CAP.tolist(),minutes=0,comparators=['dob','frozen','scalar','predictive'],
    architecture='22 observed features, 64x64 actor/critic, two signed coordinates, actor starts exactly at zero')
def bounds(base):
 a=np.clip(base,-LIM,LIM);return a,np.maximum(-CAP,-LIM-a),np.minimum(CAP,LIM-a)
def allocate(d,lo,hi,a):
 v=np.clip(np.asarray(a,dtype=float),-1.,1.)
 x=d+v*np.where(v>=0,hi-d,d-lo)
 return np.where(v==0.,d,np.clip(x,lo,hi))
class Task(r66.Task):
 observation_space=gym.spaces.Box(-10.,10.,shape=(22,),dtype=np.float32)
 action_space=gym.spaces.Box(-1.,1.,shape=(2,),dtype=np.float32)
 def obs(self):
  o=r60.Task.obs(self); p=self.s.physical(); self.innovation=r65.missing(self.ys,self.us,p)
  self.dob_req=r65.GAIN*self.innovation; self.anchor,sc,_,_=r57.asymmetric(self.raw,self.dob_req)
  self.dob=sc*self.dob_req; a,self.lo,self.hi=bounds(self.raw)
  self.rl=self.rl_req=np.zeros(2);self.ud=0.
  return np.clip(np.r_[o,self.innovation/CAP,self.dob/CAP,(self.dob-self.lo)/CAP,(self.hi-self.dob)/CAP,(np.asarray([p.m1,p.m2])-1.)/.30],-10,10).astype(np.float32)
 def step(self,a):
  a=np.clip(np.asarray(a,dtype=float),-1.,1.)
  dob=self.dob.copy();lo=self.lo.copy();hi=self.hi.copy(); v=allocate(dob,lo,hi,a)
  self.dob=v;out=super().step([-1.])
  if self.capture:
   r=self.trace[-1];r.update(dob=dob.tolist(),low=lo.tolist(),high=hi.tolist(),a=a.tolist(),chosen=v.tolist(),increment=(v-dob).tolist())
   for key in ('alpha','rl_req','rl','actor_elbow'):r.pop(key,None)
  return out
def metrics(e,c,pi):
 m=r60.score(e,c,pi); t=np.array([v['t'] for v in e.trace])-c['event_step']*.02;p=np.abs(np.rad2deg([v['q'] for v in e.trace]));early=(t>1e-9)&(t<=.5+1e-9)
 m['early_error_peak']=np.max(p[early],axis=0).tolist() if early.any() else None
 if 'increment' in e.trace[0]:
  v=np.array([r['increment'] for r in e.trace]); q=np.array([r['chosen'] for r in e.trace]); d=np.array([r['dob'] for r in e.trace]);a=np.array([r['a'] for r in e.trace])
  b=np.array([r['actual'] for r in e.trace]);m.update(increment_rms=np.sqrt(np.mean(v**2,axis=0)).tolist(),
   mean_abs_dob=np.mean(abs(d),axis=0).tolist(),mean_abs_total_correction=np.mean(abs(b),axis=0).tolist(),
   opposite_fraction=np.mean(v*d<0.,axis=0).tolist(),near_residual_budget=np.mean(abs(b)>=.99*CAP,axis=0).tolist(),
   action_mean=np.mean(a,axis=0).tolist(),increment_peak=np.max(abs(v),axis=0).tolist())
 return m
def objective(rows):return r66.objective(rows)
def ev(e,pi):
 return [dict(case=c,score=metrics(e,c,pi)) for c in e.records]
def prepare_fits(L):
 for sp,records in L['splits'].items():
  cache={};fits={}
  for c in records:
   if c['pair'] not in cache:cache[c['pair']]=r55.calibrate([c])[c['id']]
   fits[c['id']]=cache[c['pair']]
  r49.save(D/f'{sp}-fits.json',fits);print('FITS',sp,len(records),flush=True)
def fixture(ex,L):
 prior=json.loads((S/'lock.json').read_text())
 x=[next(c for c in prior['cases'] if c['tier']==t and c['plant']==p and c['noise']=='stress') for t,p in (('rest','viscUp'),('moving','bothDown'))]
 fits=json.loads((S/'fits.json').read_text());e=Task(x,fits,None,capture=True);b=r65.Task(x,fits,capture=True)
 count=0;k2=0
 for c in x:
  b.mode='dob';z=r60.score(e,c,lambda o,e:(0.,0.));w=r60.score(b,c,r55.zero)
  assert z==w and e.ev==b.ev and np.array_equal(e.x,b.x) and len(e.trace)==len(b.trace)==200
  common=('u','raw','z','q','post','integral_before','integral_after','base','actual','q_meas','z_pre','obs_i','est_i','est_u','observed_missing')
  assert all(all(a[k]==bb[k] for k in common) for a,bb in zip(e.trace,b.trace))
  count+=len(e.trace)
 rng=np.random.default_rng(706671)
 for _ in range(512):
  base=rng.uniform(-1.3,1.3,2)*LIM
  a,lo,hi=bounds(base); d0,sc,zz,ww=r57.asymmetric(base,rng.uniform(-2.2,2.2,2));req=rng.uniform(-2.2,2.2,2); _,sc,zz,ww=r57.asymmetric(base,req);d=sc*req
  assert np.array_equal(a,d0) and np.array_equal(allocate(d,lo,hi,[0.,0.]),d)
  for act in ([-1.,-1.],[1.,1.],[-1.,1.],[1.,-1.]):
   v=allocate(d,lo,hi,act);np.testing.assert_allclose(v,np.where(np.array(act)<0,lo,hi),rtol=0,atol=2e-15)
   assert np.all(abs(v)<=CAP+1e-14) and np.all(abs(a+v)<=LIM+1e-14);k2+=1
 return dict(exact_DOB_steps=count,algebra_endpoints=k2,expert_seed=ID,split_counts={k:len(v) for k,v in L['splits'].items()})
class Eval(BaseCallback):
 def __init__(self,env,d):
  super().__init__();self.env=env;self.d=d;self.out=[]
 def _on_step(self):
  if self.num_timesteps in CHECK:
   t=self.num_timesteps; p=self.d/f'{t}.zip'; self.model.save(p)
   s=ev(self.env,lambda o,e:self.model.predict(o,deterministic=True)[0])
   self.out.append(dict(steps=t,objective=objective(s),sha=r49.sha(p),scores=s))
   r49.save(self.d/'validation.json',self.out);print(t,self.out[-1]['objective'],flush=True)
  return True
def set_zero(model):
 import torch
 l=[m for m in model.actor.mu.modules() if isinstance(m,torch.nn.Linear)][-1]
 with torch.no_grad():l.weight.zero_();l.bias.zero_()
 model.actor_target.load_state_dict(model.actor.state_dict())
 assert np.array_equal(model.predict(np.zeros(22,dtype=np.float32),deterministic=True)[0],np.zeros(2))
def main():
 t=argparse.ArgumentParser();t.add_argument('stage',choices=['freeze','prepare','train','test']);t.add_argument('--seed',type=int);a=t.parse_args();D.mkdir(exist_ok=True)
 p=D/'lock.json'
 if a.stage=='freeze':
  assert not p.exists()
  r49.save(p,freeze());print('FROZEN',r49.sha(p),flush=True);return
 L=json.loads(p.read_text());assert L==json.loads(json.dumps(freeze())); ex=r56.policy(ID,L)
 if a.stage=='prepare':
  pr=fixture(ex,L);r49.save(D/'preflight.json',pr);print('PREFLIGHT',pr,flush=True)
  prepare_fits(L);return
 def env(s,seed=None,capture=True):return Task(L['splits'][s],json.loads((D/f'{s}-fits.json').read_text()),None,seed,capture)
 if a.stage=='train':
  assert a.seed in SEEDS;d=D/str(a.seed);d.mkdir(); cb=Eval(env('val'),d)
  model=DDPG('MlpPolicy',env('train',a.seed,False),seed=a.seed,action_noise=NormalActionNoise(np.zeros(2),.18*np.ones(2)),**SET);set_zero(model)
  print('START',a.seed,flush=True);model.learn(total_timesteps=CHECK[-1],callback=cb)
  best=min(cb.out,key=lambda z:(z['objective'],z['steps']));r49.save(d/'selected.json',best); print('FINISHED',a.seed,best['steps'],flush=True)
 else:
  te=env('test'); ref=r68.Task(te.records,te.fits,ex,capture=True)
  base={n:r67.const((a,a)) for n,a in [('dob',0.),('frozen',1.),('scalar',r68.INIT)]}
  base['predictive']=lambda o,e:e.select()
  methods={}
  for seed in SEEDS:
   fd=D/str(seed);sel=json.loads((fd/'selected.json').read_text());m=fd/f"{sel['steps']}.zip";assert r49.sha(m)==sel['sha']
   methods[str(seed)]=(lambda model:lambda o,e:model.predict(o,deterministic=True)[0])(DDPG.load(m,device='cpu'))
  out=[]
  with gzip.open(D/'traces.jsonl.gz','wt',compresslevel=3) as f:
   for idx,c in enumerate(te.records,1):
    rf=r58.ref_of(c['route']); reps=[rf.at(j*.02) for j in range(201+r68.H)]; ref.preview=[reps[j:j+r68.H+1] for j in range(201)]
    for name,pi in {**base,**methods}.items():
     e=ref if name in base else te
     score=metrics(e,c,pi);out.append(dict(case=c,arm=name,score=score,cal=e.fits[c['id']]))
     f.write(json.dumps(dict(id=c['id'],arm=name,x=e.x.tolist(),ev=e.ev,tr=e.trace),allow_nan=False,separators=(',',':'))+'\n')
    if idx%8==0:print('settings',idx,'/',len(te.records),c['tier'],flush=True)
  r49.save(D/'scores.json',out);print('TEST',len(out),flush=True)
if __name__=='__main__':main()
