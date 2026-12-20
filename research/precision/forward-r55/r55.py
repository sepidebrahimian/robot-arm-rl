import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import argparse, csv, gzip, json, hashlib, sys, time
from pathlib import Path
from dataclasses import asdict,replace
import numpy as np
import gymnasium as gym
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback
import r49,r50,r54
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.controllers import load_controller
P=Path(__file__).resolve().parent
SEEDS=(55101,55202,55303,55404,55505)
BUDGET=(8000,16000,24000); GAINS=(0,1.5,3,6,12,24)
CAP=.60; LIM=r49.LIMIT; DT=.02
SHAPES=dict(train=[
([9,-5],[8,-7],[1,-.9],3,1.16),([7,-6],[10,-7],[-1.3,1.5],4,1.26),
([7,-5],[10,-6],[1.5,-1.2],3,1.28),([9,-7],[10,-8],[-1.3,1.0],4,1.22)],
val=[([8.2,-6.2],[9.2,-7.2],[1.05,-1.2],4,1.23),([7.9,-6.4],[10,-7.5],[-1.3,1.4],3,1.24)],
test=[([8.4,-5.7],[9.6,-7.7],[1.2,-1.3],3,1.25),([8.8,-6.5],[10.5,-8.6],[-1.45,1.11],4,1.28)])
TYPES=('sham0','shamL','upN','upW','dnN','dnW')
SETUP=dict(buffer_size=36000,learning_starts=1200,batch_size=96,train_freq=(2,'step'),gradient_steps=1,learning_rate=.0004,tau=.005,gamma=.985,
 policy_kwargs=dict(net_arch=[64,64]),device='cpu',verbose=0)
def save(p,obj):r49.save(p,obj)
def shape(x):
 a,b,c,f,h=x;return dict(amp=[a,b,c],freq=[1,2,f],hold=h,duration=4-h)
def cases(split):
 g=np.random.default_rng({'train':556143,'val':551159,'test':550718}[split]); out=[]
 for p in TYPES:
  for j,route in enumerate(SHAPES[split]):
   for noise in r49.SENSOR:
    for m in range(8 if split=='train' else 1):
     if p=='sham0':b=a=0.
     elif p=='shamL':b=a=g.uniform(.13,.41)
     elif p.startswith('up'):
      b=g.uniform(0.,.21);a=b+g.uniform(*((.08,.18) if p.endswith('N') else (.23,.32)))
     else:
      a=g.uniform(0.,.20);b=a+g.uniform(*((.08,.18) if p.endswith('N') else (.23,.32)))
     if m%4==0 and split=='train' and p.startswith('up'):a,b=a-b,0.
     if m%4==0 and split=='train' and p.startswith('dn'):a,b=0.,b-a
     k=int(g.integers(30,57)) if split=='train' else (35,52)[j] if split=='val' else (39,55)[j]
     out.append(dict(id=f'{split}-{p}-{j}-{noise}-{m}',plant=p,nuisance=[g.uniform(.89,1.14),g.uniform(.89,1.15),g.uniform(.039,.065),g.uniform(.038,.065)],
         before=b,after=a,noise=noise,event_step=k,route=shape(route),start_offset=g.uniform(-1.3,1.3,2).tolist(),cal_seed=int(g.integers(10**8,2*10**9)),test_seed=int(g.integers(10**8,2*10**9))))
 return out
def freeze():
 tool=[Path(r54.__file__),Path(r49.__file__),Path(r50.__file__),P/'r55.py',P/'PROTOCOL.md']
 return dict(sha={str(f.relative_to(P.parent)):r49.sha(f) for f in tool}|r54.freeze()['sha'],seeds=SEEDS,budgets=BUDGET,gains=GAINS,cap=CAP,setup=SETUP,
             splits={s:cases(s) for s in ('train','val','test')},reward='-(elbow_error/.06)^2-.15*(shoulder_error/.06)^2-.02*(res/CAP)^2-.01 sum((applied/limits)^2), failure -50')
class Task(gym.Env):
 observation_space=gym.spaces.Box(-10.,10.,shape=(12,),dtype=np.float32)
 action_space=gym.spaces.Box(-1.,1.,shape=(1,),dtype=np.float32)
 def __init__(self,records,fits,seed=None,capture=False):
  self.records=records;self.fits=fits;self.rng=np.random.default_rng(seed);self.capture=capture
 def reset(self,seed=None,options=None):
  super().reset(seed=seed)
  c=self.c=(options or {}).get('case') or self.records[int(self.rng.integers(len(self.records)))]
  self.e=DirectTorqueEnv(r49.CFG)
  route=c['route']; self.ref=r54.Ref(r54.DOWN[route] if isinstance(route,str) else route)
  self.x=r54.start(c,self.ref); self.n=r49.tape(c['test_seed'],c['noise'])
  self.e.reset(options=dict(physical_params=r49.phys(c),reference=self.ref,state=self.x,case_id=c['id']))
  h=r49.Memory(self.e.state+self.n[0]);h.latest[:2]=self.fits[c['id']]['fit']
  self.s=r50.Scalar(h);self.ctl=load_controller(r49.CFG,self.e.nominal)
  self.k=0;self.integral=0.;self.last=0.;self.trace=[];self.ev=None
  return self.obs(),{}
 def obs(self):
  self.ctl.nominal=self.s.physical();y=self.e.state+self.n[self.k];r=self.ref.at(self.e.time_s)
  self.raw,_=self.ctl.command(y,r);ep=r[0]-y[:2];self.ep=float(ep[1])
  return np.clip(np.r_[ep/.12,(r[1]-y[2:])/.8,r[1]/1.8,r[2]/10.,self.s.latest[4]/.55,self.raw[1]/LIM[1],self.last/LIM[1],self.integral/.20],-10,10).astype(np.float32)
 def step(self,action):
  c=self.c;e=self.e;k=self.k;s=self.s
  delta=float(np.clip(action[0],-1.,1.))*CAP
  raw=self.raw.copy();raw[1]+=delta
  if k==c['event_step']:
   self.ev=dict(k=k,t=e.time_s,z=e.state.tolist(),ref_qdot=self.ref.at(e.time_s)[1].tolist(),
                ref_qddot=self.ref.at(e.time_s)[2].tolist(),before=e.plant.mp,after=c['after'])
   e.plant=replace(e.plant,mp=c['after']);e._physical_info=asdict(e.plant)
  _,_,term,trunc,inf=e.step(raw/LIM)
  self.last=float(inf['torque_nm'][1])
  pre=self.integral
  # Freeze integration when actuator OR residual saturation opposes corrective movement.
  if not ((raw[1]>=LIM[1] or delta>=CAP-1e-10) and self.ep>0 or (raw[1]<=-LIM[1] or delta<=-CAP+1e-10) and self.ep<0):
   self.integral=float(np.clip(pre+DT*self.ep,-.20,.20))
  s.push(inf['torque_nm'],e.state+self.n[k+1]);self.k+=1
  if self.capture:
   self.trace.append(dict(r49.row(k,raw,s,term,trunc,inf),base=self.raw.tolist(),delta=delta,integral_before=pre,integral_after=self.integral,measured_error2=self.ep))
  q=inf['q_error_rad']/0.06
  reward=-(q[1]**2+.15*q[0]**2+.02*(delta/CAP)**2+.01*np.sum((inf['torque_nm']/LIM)**2)+50*term)
  return self.obs(),float(reward),term,trunc,{}
def calibrate(records):
 out={}
 for c in records:
  p,tr,_,_,_=r54.calibrate(c,r54.CALS['Standard'],c['cal_seed'])
  out[c['id']]=dict(fit=p[:2].tolist(),complete=len(tr)==200 and tr[-1]['trunc'] and not tr[-1]['term'])
 return out
def roll(env,c,policy):
 obs,_=env.reset(options=dict(case=c)); tr=[]
 while True:
  obs,_,t,x,_=env.step(policy(obs,env))
  if t or x:break
 return r54.score(env.trace,c)
def zero(o,e):return (0.,)
def gain(k): return lambda o,e:(k*e.integral/CAP,)
def evaluate(env,policy):
 return [dict(id=c['id'],**roll(env,c,policy)) for c in env.records]
def objective(env,scores):
 return float(np.mean([(r['late'][1] if r['late'] is not None else 20.)+20*(not r['complete']) for c,r in zip(env.records,scores) if not c['plant'].startswith('sham')]))
def fixtures():
 for c in r54.cases():
  fits=calibrate([c]);env=Task([c],fits,capture=True)
  score=roll(env,c,zero);a=[{k:v for k,v in row.items() if k not in ('base','delta','integral_before','integral_after','measured_error2')} for row in env.trace]
  b,ev,x=r54.test(c,fits[c['id']]['fit'])
  assert a==b and env.ev==ev and np.array_equal(env.x,x) and score==r54.score(b,c)
 return dict(r54_cases_exact=24,steps_exact=4800)
class Eval(BaseCallback):
 def __init__(self,env,d):
  super().__init__();self.env=env;self.d=d;self.out=[]
 def _on_step(self):
  if self.num_timesteps in BUDGET:
   t=self.num_timesteps;p=self.d/f'{t}.zip'; self.model.save(p)
   s=evaluate(self.env,lambda obs,e:self.model.predict(obs,deterministic=True)[0])
   self.out.append(dict(steps=t,objective=objective(self.env,s),sha=r49.sha(p),scores=s))
   save(self.d/'validation.json',self.out)
   print(t,self.out[-1]['objective'],flush=True)
  return True
def main():
 t=argparse.ArgumentParser();t.add_argument('stage',choices=['freeze','prepare','train','test']);t.add_argument('--seed',type=int);a=t.parse_args()
 d=P/'run';d.mkdir(exist_ok=True);p=d/'lock.json'
 if a.stage=='freeze':
  assert not p.exists()
  save(p,freeze());print('FROZEN',r49.sha(p),flush=True);return
 data=json.loads(p.read_text());assert data==json.loads(json.dumps(freeze()))
 splits=data['splits']
 if a.stage=='prepare':
  print('FIXTURE',fixtures(),flush=True)
  for s,z in splits.items(): save(d/f'{s}-fits.json',calibrate(z)); print(s,len(z),flush=True)
  return
 def env(s,seed=None,capture=True):return Task(splits[s],json.loads((d/f'{s}-fits.json').read_text()),seed=seed,capture=capture)
 ev=env('val')
 if a.stage=='train':
  assert a.seed in SEEDS
  folder=d/str(a.seed);folder.mkdir(); cb=Eval(ev,folder)
  model=DDPG('MlpPolicy',env('train',a.seed,False),seed=a.seed,action_noise=NormalActionNoise(np.zeros(1),.18*np.ones(1)),**SETUP)
  print('START',a.seed,flush=True);model.learn(total_timesteps=BUDGET[-1],callback=cb)
  best=min(cb.out,key=lambda z:(z['objective'],z['steps'])); save(folder/'selected.json',best); print('FINISHED',a.seed,best['steps'],flush=True)
 else:
  base=[dict(gain=k,objective=objective(ev,v),scores=v) for k in GAINS if (v:=evaluate(ev,gain(k)))]
  best=min(base,key=lambda v:(v['objective'],v['gain']))
  save(d/'integral-val.json',base)
  te=env('test')
  methods=dict(zero=zero,integral=gain(best['gain']))
  for seed in SEEDS:
   fd=d/str(seed);sel=json.loads((fd/'selected.json').read_text());m=fd/f"{sel['steps']}.zip";assert r49.sha(m)==sel['sha']
   methods[str(seed)]=(lambda model:lambda o,e:model.predict(o,deterministic=True)[0])(DDPG.load(m,device='cpu'))
  out=[]
  with gzip.open(d/'test-traces.jsonl.gz','wt') as f:
   for c in te.records:
    for name,pi in methods.items():
     score=roll(te,c,pi); out.append(dict(case=c,arm=name,score=score,cal=te.fits[c['id']]))
     f.write(json.dumps(dict(id=c['id'],arm=name,x=te.x.tolist(),ev=te.ev,tr=te.trace),allow_nan=False,separators=(',',':'))+'\n')
  save(d/'test.json',out); print('TEST',len(out),'integral_gain',best['gain'],flush=True)
if __name__=='__main__':main()
