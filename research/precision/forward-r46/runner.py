"""R46: paired DDPG whole-reward ablation on native 2R environment."""
import csv, gzip, hashlib, json, os, sys, time
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
from stable_baselines3 import DDPG
from stable_baselines3.common.callbacks import BaseCallback
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.train import IndependentNoise
from run_map import CFG, LIMIT, NOISE, Route, rollout, metrics

ROOT=Path(__file__).resolve().parent
SEEDS=(46101,46202,46303,46404,46505)
BUDGET=(5000,10000,20000,30000,40000,50000)
OPTIONS=('native','dual')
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
 g=rng(46900,tag); rows=[]
 for j in range(24 if stage=='primary' else 12):
  route=route_sample(g,stage=='ood'); offset=g.uniform(-2,2,2).tolist()
  phys=[*g.uniform(.8,1.2,2).tolist(),*g.uniform(.035,.065,2).tolist(),0.]
  rows.append(dict(case=f'{stage}-{j:02d}',split=stage,route=j,start=j,route_values=route,
      values=phys,offset=offset,noise_seed=[46901,tag,j],payload=0.))
 return rows

def dual_reward(qe, action, terminated):
 e=float(np.mean(np.asarray(qe)**2)); u=float(np.mean(np.asarray(action)**2))
 return .5*np.exp(-e/(.35**2))+.5*np.exp(-e/(.05**2))-.005*u-10.*bool(terminated)

class TrainEnv(DirectTorqueEnv):
 def __init__(self,seed,arm):
  super().__init__(CFG)
  self.pair_seed,self.arm,self.idx=seed,arm,-1
 def reset(self,*,seed=None,options=None):
  self.idx+=1
  g=rng(self.pair_seed,470,self.idx)
  m1,m2=g.uniform(.8,1.2,2);b1,b2=g.uniform(.035,.065,2)
  route=route_sample(g)
  off=g.uniform(-2,2,2)
  mp=0.
  self.tape=rng(self.pair_seed,472,self.idx).normal(size=(201,4))*NOISE
  return super().reset(seed=seed,options=dict(physical_params=replace(self.nominal,
    m1=m1,m2=m2,b1=b1,b2=b2,mp=mp),reference=Route(route),start_offset_deg=off))
 def _obs(self,target):
  q,v=np.split(self._z+self.tape[self._decision_count],2);r,d,a=target
  x=np.r_[q/np.pi,v/8,(r-q)/np.pi,(d-v)/10,a/2].astype(np.float32)
  assert np.isfinite(x).all()
  return x

 def step(self,action):
  obs,reward,terminated,truncated,info=super().step(action)
  if self.arm=='dual':
   reward=dual_reward(info['q_error_rad'],info['action_applied'],terminated)
  return obs,float(reward),terminated,truncated,info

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
 e=DirectTorqueEnv(CFG)
 result=[]
 for row in rows:
  tape=rng(*row['noise_seed']).normal(size=(201,4))*NOISE
  z=rollout(e,row,Route(row['route_values']),tape,m,net)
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
 assert dual_reward([0,0],[0,0],False)==1. and dual_reward([0,0],[0,0],True)==-9.
 assert dual_reward([1e4,1e4],[1,1],False)==-.005
 for seed in SEEDS:
  ctrl,tr=TrainEnv(seed,'native'),TrainEnv(seed,'dual')
  for k in range(20):
   o,a=ctrl.reset(); t,b=tr.reset()
   assert np.array_equal(o,t) and np.array_equal(ctrl.tape,tr.tape)
   assert a['physical_params']==b['physical_params'] and a['physical_params']['mp']==0.
   assert all(np.array_equal(x,y) for x,y in zip(ctrl.reference.at(1.13),tr.reference.at(1.13)))
   aa=ctrl.step([.21,.23]);bb=tr.step([.21,.23])
   assert np.array_equal(aa[0],bb[0]) and aa[2:4]==bb[2:4]
   for f in ('state_after','q_error_rad','action_applied','torque_nm'):
    assert np.array_equal(aa[4][f],bb[4][f])
   assert np.isclose(bb[1],dual_reward(aa[4]['q_error_rad'],aa[4]['action_applied'],aa[2]),atol=0.)
 save(ROOT/'cases.json',d);save(ROOT/'freeze.json',lock_items())
 print('FROZEN preflight passed',sha(ROOT/'freeze.json'),flush=True)

def train(seed,arm):
 assert seed in SEEDS and arm in OPTIONS
 assert lock_items()==json.loads((ROOT/'freeze.json').read_text())
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 out=ROOT/f'{seed}-{arm}';out.mkdir(exist_ok=False)
 model=DDPG(SETTINGS['policy'],TrainEnv(seed,arm),device='cpu',seed=seed,
  learning_rate=SETTINGS['learning_rate'],buffer_size=SETTINGS['buffer_size'],
  learning_starts=SETTINGS['learning_starts'],batch_size=SETTINGS['batch_size'],
  tau=SETTINGS['tau'],gamma=SETTINGS['gamma'],train_freq=(SETTINGS['train_frequency'],'step'),
  gradient_steps=SETTINGS['gradient_steps'],action_noise=IndependentNoise(SETTINGS['exploration_std'],seed),
  policy_kwargs=dict(net_arch=SETTINGS['hidden_layers'],activation_fn=torch.nn.ReLU,n_critics=1),
  replay_buffer_kwargs={'handle_timeout_termination':True})
 assert model.critic.n_critics==1 and model.replay_buffer.handle_timeout_termination
 rows=cases()['validation']; results=[]
 t0=time.monotonic(); cb=Log(out/'episodes.jsonl')
 print('START',seed,arm,'pid',os.getpid(),flush=True)
 prior=0
 for target in BUDGET:
  model.learn(target-prior,reset_num_timesteps=False,callback=cb)
  assert model.num_timesteps==target
  p=out/f'checkpoint-{target}.zip';model.save(p)
  scores=evaluate(model,'actor',rows)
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
   methods.append((m,DDPG.load(f,device='cpu')))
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
