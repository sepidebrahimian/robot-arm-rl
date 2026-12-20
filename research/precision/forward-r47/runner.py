"""R46: paired TD3 causal-history ablation on native 2R environment."""
import csv, gzip, hashlib, json, os, sys, time
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
from stable_baselines3 import TD3
import gymnasium as gym
from collections import deque
from stable_baselines3.common.callbacks import BaseCallback
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.train import IndependentNoise
from run_map import CFG, LIMIT, NOISE, Route, rollout, metrics, obs as base_obs

ROOT=Path(__file__).resolve().parent
SEEDS=(47101,47202,47303,47404,47505)
BUDGET=(5000,10000,20000,40000,60000,80000,100000)
OPTIONS=('one','hist')
SETTINGS=json.loads(CFG.read_text())['training']

def rng(*nums):
 return np.random.default_rng(np.random.SeedSequence(nums))

def save(name,obj):
 p=Path(name); temp=p.with_name(p.name+'.temp')
 temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');temp.replace(p)

def sha(p):
 return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def lock_items():
 src=CFG.parent.parent/'src'/'robot_arm_rl'
 files=[ROOT/'runner.py',ROOT/'PROTOCOL.md',ROOT/'cases.json',CFG,*sorted(src.glob('*.py')),
        ROOT.parent/'r42'/'run_map.py',ROOT.parent/'r42'/'identifier_source.py']
 return {str(p.relative_to(ROOT.parent)):sha(p) for p in files}

def route_sample(g,ood=False):
 return dict(origin=[float(g.uniform(-63,-50)),float(g.uniform(60,75))],
   amplitude=[[float(g.uniform(15,24)),float(g.uniform(-18,-10))],g.uniform(-2.8,2.8,2).tolist()],
   cycles=[[1,1],[float(g.uniform(3.35,3.8)),float(g.uniform(3.35,3.8))] if ood else [int(g.integers(2,4)),int(g.integers(2,4))]])

def fixed_cases(stage):
 tag={'validation':1,'primary':2,'ood':3}[stage]
 g=rng(47900,tag); rows=[]
 levels={'validation':(0.,.093,.261,.517),'primary':(0.,.105,.287,.532),'ood':(0.,.116,.319,.543)}[stage]
 for j in range(24 if stage=='primary' else 12):
  route=route_sample(g,stage=='ood'); offset=g.uniform(-2,2,2).tolist()
  mp=levels[j%4]; phys=[*g.uniform(.8,1.2,2).tolist(),*g.uniform(.035,.065,2).tolist(),mp]
  rows.append(dict(case=f'{stage}-{j:02d}',split=stage,route=j,start=j,route_values=route,
      values=phys,offset=offset,noise_seed=[47901,tag,j],payload=mp))
 return rows

def hist_row(measure,action):
 return np.r_[measure[:2]/np.pi,measure[2:]/8,np.clip(action,-1.,1.)].astype(np.float32)

class PolicyEnv(DirectTorqueEnv):
 def __init__(self,arm):
  super().__init__(CFG)
  self.arm=arm
  self.observation_space=gym.spaces.Box(-np.inf,np.inf,shape=(34,),dtype=np.float32)
 def reset_case(self,case,tape,seed=None):
  self.tape=tape
  self.history=deque(maxlen=4)
  m1,m2,b1,b2,mp=case['values']
  return super().reset(seed=seed,options=dict(physical_params=replace(self.nominal,
    m1=m1,m2=m2,b1=b1,b2=b2,mp=mp),reference=Route(case['route_values']),
    start_offset_deg=case['offset'],case_id=case.get('case')))
 def _obs(self,target):
  measure=self._z+self.tape[self._decision_count]
  current=base_obs(measure,target)
  if not self.history:
   self.history.extend([hist_row(measure,[0.,0.])]*4)
  h=np.concatenate(self.history) if self.arm=='hist' else np.zeros(24,dtype=np.float32)
  return np.r_[current,h]
 def step(self,action):
  a=np.asarray(action,dtype=np.float64)
  if self._needs_reset or a.shape!=(2,) or not np.isfinite(a).all():
   raise ValueError('invalid action/episode')
  self.history.appendleft(hist_row(self._z+self.tape[self._decision_count],a))
  o,r,term,trunc,inf=super().step(a)
  assert np.allclose(self.history[0][-2:],inf['action_applied'],atol=6e-8,rtol=0.)
  return o,r,term,trunc,inf

class TrainEnv(PolicyEnv):
 def __init__(self,seed,arm):
  super().__init__(arm)
  self.pair_seed,self.idx=seed,-1
 def reset(self,*,seed=None,options=None):
  self.idx+=1
  g=rng(self.pair_seed,470,self.idx)
  m1,m2=g.uniform(.8,1.2,2);b1,b2=g.uniform(.035,.065,2)
  route=route_sample(g); off=g.uniform(-2,2,2)
  mp=0. if g.uniform()<.25 else float(g.uniform(0.,.55))
  tape=rng(self.pair_seed,472,self.idx).normal(size=(201,4))*NOISE
  return self.reset_case(dict(values=[m1,m2,b1,b2,mp],route_values=route,offset=off),tape,seed)

class Log(BaseCallback):
 def __init__(self,path):
  super().__init__();self.path=path
 def _on_step(self):
  if self.locals['dones'][0]:
   inf=self.locals['infos'][0]
   with self.path.open('a') as f:
    f.write(json.dumps(dict(step=self.num_timesteps,episode=inf.get('episode'),
     end=inf['end_reason'],mp=inf['physical_params']['mp']))+'\n')
  return True

def cases():
 return json.loads((ROOT/'cases.json').read_text())

def evaluate(net,m,rows,stream=None):
 e=DirectTorqueEnv(CFG) if net is None else PolicyEnv(m.split('-')[-1])
 result=[]
 for row in rows:
  tape=rng(*row['noise_seed']).normal(size=(201,4))*NOISE
  if net is None:
   z=rollout(e,row,Route(row['route_values']),tape,m)
  else:
   x,_=e.reset_case(row,tape);z=[]
   for k in range(200):
    a=net.predict(x,deterministic=True)[0]
    xp,r,term,trunc,inf=e.step(a)
    z.append(dict(k=k+1,t=inf['time_s'],dt=inf['time_s']-inf['time_before_s'],u=inf['torque_nm'].tolist(),
      q=inf['q_error_rad'].tolist(),action=inf['action_applied'].tolist(),z=inf['state_after'].tolist(),
      n=tape[k].tolist(),t_end=term,h_end=trunc,reason=inf['end_reason'],obs=x.tolist()))
    x=xp
    if term or trunc:break
  rec=dict(case=row['case'],split=row['split'],payload=row['payload'],route=row['route'],start=row['start'],**metrics(z))
  result.append(rec)
  if stream is not None:
   stream.write(json.dumps(dict(method=m,case=row['case'],trace=z),allow_nan=False)+'\n')
 return result

def key(rows,step):
 values=[np.mean(x['rmse']) for x in rows if x['complete']]
 return len(rows)-len(values),float(np.mean(values)) if values else 1.e9,step

def initialize():
 assert not (ROOT/'freeze.json').exists()
 d={s:fixed_cases(s) for s in ('validation','primary','ood')}
 assert [len(d[s]) for s in d]==[12,24,12]
 assert all(any(c['payload']==0 for c in d[s]) for s in d)
 for seed in SEEDS:
  ctrl,tr=TrainEnv(seed,'one'),TrainEnv(seed,'hist')
  for k in range(20):
   o,a=ctrl.reset(); t,b=tr.reset()
   assert np.array_equal(o[:10],t[:10]) and np.array_equal(ctrl.tape,tr.tape)
   assert a['physical_params']==b['physical_params'] and 0<=a['physical_params']['mp']<=.55
   assert np.array_equal(o[10:],np.zeros(24))
   real_hist=deque([hist_row(ctrl.state+ctrl.tape[0],[0.,0.])]*4,maxlen=4)
   assert np.array_equal(t[10:],np.concatenate(real_hist))
   for j,act in enumerate(([1.4,-1.7],[.21,.23],[.35,.17],[-.41,.63],[.11,-.33])):
    real_hist.appendleft(hist_row(ctrl.state+ctrl.tape[j],act))
    aa=ctrl.step(act);bb=tr.step(act)
    assert np.array_equal(aa[0][:10],bb[0][:10]) and aa[1:4]==bb[1:4]
    assert np.array_equal(bb[0][10:],np.concatenate(real_hist))
    for f in ('state_after','q_error_rad','action_applied','torque_nm'):
     assert np.array_equal(aa[4][f],bb[4][f])
    if aa[2] or aa[3]:break
 save(ROOT/'cases.json',d);save(ROOT/'freeze.json',lock_items())
 print('FROZEN preflight passed',sha(ROOT/'freeze.json'),flush=True)

def train(seed,arm):
 assert seed in SEEDS and arm in OPTIONS
 assert lock_items()==json.loads((ROOT/'freeze.json').read_text())
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 out=ROOT/f'{seed}-{arm}';out.mkdir(exist_ok=False)
 model=TD3(SETTINGS['policy'],TrainEnv(seed,arm),device='cpu',seed=seed,
  learning_rate=SETTINGS['learning_rate'],buffer_size=SETTINGS['buffer_size'],
  learning_starts=SETTINGS['learning_starts'],batch_size=SETTINGS['batch_size'],
  tau=SETTINGS['tau'],gamma=SETTINGS['gamma'],train_freq=(SETTINGS['train_frequency'],'step'),
  gradient_steps=SETTINGS['gradient_steps'],action_noise=IndependentNoise(SETTINGS['exploration_std'],seed),
  policy_kwargs=dict(net_arch=SETTINGS['hidden_layers'],activation_fn=torch.nn.ReLU,n_critics=2),
  replay_buffer_kwargs={'handle_timeout_termination':True})
 assert model.critic.n_critics==2 and model.replay_buffer.handle_timeout_termination
 rows=cases()['validation']; results=[]
 t0=time.monotonic(); cb=Log(out/'episodes.jsonl')
 print('START',seed,arm,'pid',os.getpid(),flush=True)
 prior=0
 for target in BUDGET:
  model.learn(target-prior,reset_num_timesteps=False,callback=cb)
  assert model.num_timesteps==target
  p=out/f'checkpoint-{target}.zip';model.save(p)
  scores=evaluate(model,f'actor-{arm}',rows)
  results.append(dict(step=target,sha256=sha(p),criterion=key(scores,target),validation=scores,
       updates=model._n_updates,seconds=time.monotonic()-t0))
  save(out/'validation.json',results)
  print('CHECKPOINT',seed,arm,results[-1]['criterion'],'updates',model._n_updates,flush=True)
  prior=target
 chosen=min(results,key=lambda x:x['criterion'])
 save(out/'selected.json',{'step':chosen['step'],'sha256':chosen['sha256'],'criterion':chosen['criterion']})
 print('FINISHED',seed,arm,chosen['step'],'elapsed',time.monotonic()-t0,flush=True)

def screen():
 assert lock_items()==json.loads((ROOT/'freeze.json').read_text())
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 methods=[('ct',None),('adaptive',None)]
 for seed in SEEDS:
  for arm in OPTIONS:
   m=f'{seed}-{arm}'; p=ROOT/m; choice=json.loads((p/'selected.json').read_text()); f=p/f'checkpoint-{choice["step"]}.zip'
   assert sha(f)==choice['sha256']
   methods.append((m,TD3.load(f,device='cpu')))
 d=cases(); rows=d['primary']+d['ood']; all=[]
 with gzip.open(ROOT/'screen-traces.jsonl.gz','wt') as f:
  for name,model in methods:
   all.extend({'method':name,**r} for r in evaluate(model,name,rows,f))
   print('SCREEN',name,flush=True)
 save(ROOT/'screen-episodes.json',all)

if __name__=='__main__':
 if sys.argv[1]=='freeze': initialize()
 elif sys.argv[1]=='train': train(int(sys.argv[2]),sys.argv[3])
 elif sys.argv[1]=='screen': screen()
 else: raise SystemExit(2)
