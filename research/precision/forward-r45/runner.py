"""R45: paired DDPG payload coverage ablation on native 2R environment."""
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
SEEDS=(45101,45202,45303)
BUDGET=(5000,10000,15000,20000)
LEVELS=(0., .055, .125, .215, .315, .405, .505, .585)
VAL=(.087,.261,.456)
TEST=(0.,.098,.177,.289,.478,.549)
OPTIONS=('zero','payload')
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

def list_routes(stage):
 # Differences in frequency, offset and phase-free harmonic signs make holdouts independent.
 if stage=='validation': cycles=([[.93,1.08],[2.6,2.1]],[[1.10,.90],[3.3,1.6]])
 else: cycles=([[.84,1.12],[2.4,3.2]],[[1.14,.86],[1.8,2.8]],[[.98,1.04],[3.6,1.7]])
 g=rng(451500, int(stage=='test'))
 return [dict(origin=[float(g.uniform(-61,-51)),float(g.uniform(62,73))],
    amplitude=[[float(g.uniform(16,23)),float(g.uniform(-17,-11))],g.uniform(-3.2,3.2,2).tolist()],
    cycles=z) for z in cycles]

def fixed_cases(stage):
 g=rng(451600,int(stage=='test'))
 levels=VAL if stage=='validation' else TEST
 rows=[]
 for j,route in enumerate(list_routes(stage)):
  for k in range(2 if stage=='validation' else 4):
   off=g.uniform(-2,2,2).tolist()
   phys=[*g.uniform(.85,1.15,2).tolist(),*g.uniform(.038,.062,2).tolist()]
   for l,mp in enumerate(levels):
    rows.append(dict(case=f'{stage}-{j}-{k}-{l}',route=j,start=k,route_values=route,
      values=[*phys,mp],offset=off,noise_seed=[451700,int(stage=='test'),j,k],payload=mp))
 return rows

class TrainEnv(DirectTorqueEnv):
 def __init__(self,seed,arm):
  super().__init__(CFG)
  self.pair_seed,self.arm,self.idx=seed,arm,-1
 def reset(self,*,seed=None,options=None):
  self.idx+=1
  g=rng(self.pair_seed,470,self.idx)
  m1,m2=g.uniform(.8,1.2,2);b1,b2=g.uniform(.035,.065,2)
  route=dict(origin=[float(g.uniform(-63,-50)),float(g.uniform(60,75))],
    amplitude=[[float(g.uniform(15,24)),float(g.uniform(-18,-10))],g.uniform(-2.8,2.8,2).tolist()],
    cycles=[[1,1],[int(g.integers(2,4)),int(g.integers(2,4))]])
  off=g.uniform(-2,2,2)
  mp=float(rng(self.pair_seed,471,self.idx).choice(LEVELS)) if self.arm=='payload' else 0.
  self.tape=rng(self.pair_seed,472,self.idx).normal(size=(201,4))*NOISE
  return super().reset(seed=seed,options=dict(physical_params=replace(self.nominal,
    m1=m1,m2=m2,b1=b1,b2=b2,mp=mp),reference=Route(route),start_offset_deg=off))
 def _obs(self,target):
  q,v=np.split(self._z+self.tape[self._decision_count],2);r,d,a=target
  x=np.r_[q/np.pi,v/8,(r-q)/np.pi,(d-v)/10,a/2].astype(np.float32)
  assert np.isfinite(x).all()
  return x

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
  rec=dict(case=row['case'],payload=row['payload'],route=row['route'],start=row['start'],**metrics(z))
  result.append(rec)
  if stream is not None:
   stream.write(json.dumps(dict(method=m,case=row['case'],trace=z),allow_nan=False)+'\n')
 return result

def key(rows,step):
 values=[np.mean(x['rmse']) for x in rows if x['complete']]
 return len(rows)-len(values),float(np.mean(values)) if values else 1.e9,step

def initialize():
 assert not (ROOT/'freeze.json').exists()
 d={s:fixed_cases(s) for s in ('validation','test')}
 assert len(d['validation'])==12 and len(d['test'])==72 and not set(VAL)&set(TEST)
 for seed in SEEDS:
  ctrl, tr=TrainEnv(seed,'zero'),TrainEnv(seed,'payload')
  seen=set()
  for k in range(40):
   o, a=ctrl.reset(); t,b=tr.reset()
   pa,pb=a['physical_params'],b['physical_params']
   assert np.array_equal(o,t) and np.array_equal(ctrl.tape,tr.tape)
   assert pa['mp']==0 and all(pa[i]==pb[i] for i in pa if i!='mp')
   seen.add(pb['mp'])
   assert all(np.array_equal(x,y) for x,y in zip(ctrl.reference.at(1.13),tr.reference.at(1.13)))
  assert len(seen)>=6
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
 rows=cases()['test']; all=[]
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
