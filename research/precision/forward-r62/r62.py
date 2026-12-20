import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import argparse,gzip,json,sys
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback
import gymnasium as gym
import r49,r55,r56,r60
P=Path(__file__).resolve().parent
D=P/'run'; BASE=P.parent
SEEDS=(62101,62202,62303,62404,62505); BUDGET=(8000,16000,24000,32000); ARMS=('blind','aware')
def read(p):return json.loads(Path(p).read_text())
def cases(split):
 tag={'train':621017,'val':621039,'test':621081}[split]
 g=np.random.default_rng(tag);out=[]
 for j in range(4 if split=='train' else 2):
  x=r60.SHAPES[j%2]
  route=dict(x, family=f'{split}-blend-{j}', anchor=(np.array(x['anchor'])+g.uniform(-2.2,2.2,2)).tolist(),
      amp=(np.array(x['amp'])+g.uniform(-.48,.48,(3,2))).tolist(),
      blend=dict(x['blend'],amp=(np.array(x['blend']['amp'])+g.uniform(-.39,.39,(3,2))).tolist()))
  ref=r60.ref_of(route)
  options={k:float(np.linalg.norm(ref.at(k*.02)[1])) for k in range(49,80)}
  moving=min((k for k in options if options[k]>=.2),key=lambda k:abs(options[k]-(.29+.023*j)))
  for t in r60.TYPES:
   for n in r49.SENSOR:
    if t=='sham0':b=a=0.
    elif t=='shamL':b=a=g.uniform(.16,.39)
    elif t.startswith('up'):
     b=g.uniform(.02,.17);a=b+g.uniform(*((.087,.19) if t.endswith('N') else (.23,.35)))
    else:
     a=0. if j%2 and t.endswith('W') else g.uniform(.03,.13);b=a+g.uniform(*((.11,.22) if t.endswith('N') else (.31,.415)))
    pair=f'{split}-{t}-{j}-{n}'
    z=dict(pair=pair,plant=t,route=route,noise=n,nuisance=[g.uniform(.90,1.14),g.uniform(.89,1.13),g.uniform(.040,.064),g.uniform(.040,.064)],before=b,after=a,
      start_offset=g.uniform(-1.3,1.3,2).tolist(),cal_seed=int(g.integers(10**8,2*10**9)),test_seed=int(g.integers(10**8,2*10**9)))
    for tier,k in (('rest',17+3*(j%2)),('moving',moving)):
     out.append(dict(z,id=f'r62-{tier}-{pair}',tier=tier,motion=tier,event_step=k))
 return out

class Task(r60.Task):
 def __init__(self,x,f,mode='asym',seed=None,capture=False,training=None,age=0,aware=False):
  super().__init__(x,f,seed=seed,capture=capture)
  low=self.observation_space.low;high=self.observation_space.high
  self.observation_space=gym.spaces.Box(np.r_[low,0].astype(np.float32),np.r_[high,1].astype(np.float32))
  self.aware=training=='aware' if training else aware
  self.mode=mode;self.training=training;self.fixed_age=age;self.interface='cv'
  self.pair_seed=0 if seed is None else seed;self.epindex=-1
 def reset(self,seed=None,options=None):
  opt=dict(options or {})
  if self.training:
   self.epindex+=1
   j=int(np.random.default_rng(np.random.SeedSequence([self.pair_seed,610,self.epindex])).integers(len(self.records)))
   opt['case']=self.records[j]
   age=int(np.random.default_rng(np.random.SeedSequence([self.pair_seed,611,self.epindex//3])).permutation(3)[self.epindex%3]) 
  else:age=self.fixed_age
  _,info=super().reset(seed=seed,options=opt)
  self.delay=age
  return self.obs(),info
 def obs(self):
  base=super().obs(); stamp=max(0,self.k-self.delay)
  self.features=np.r_[base,np.float32((self.k-stamp)/2 if self.aware else 0)]
  return self.features
 def step(self,action):
  features=self.features.copy()
  obs,_,t,x,info=super().step(action)
  if self.capture:self.trace[-1]['features']=features.tolist()
  qe=(self.ref.at(self.e.time_s)[0]-self.e.state[:2])/.06
  ap=np.asarray(self.us[-1])/r60.LIM; a=float(np.clip(action[0],-1.,1.))
  reward=-(qe[1]**2+.15*qe[0]**2+.02*a*a+.01*np.sum(ap**2)+50*t)
  return obs,float(reward),t,x,info

def lock():
 old=read(BASE/'r60/run/lock.json')
 hashes=old['sha']|{str(f.relative_to(BASE)):r49.sha(f) for f in (BASE/'r60/run/lock.json',BASE/'r61/run/lock.json',P/'r62.py',P/'PROTOCOL.md')}
 assert all(r49.sha(BASE/f)==v for f,v in hashes.items())
 spl={s:cases(s) for s in ('train','val','test')}
 assert [len(x) for x in spl.values()]==[96,48,48]
 for group in spl.values():
  for c in group:
   v=np.linalg.norm(r60.ref_of(c['route']).at(c['event_step']*.02)[1]);assert 0<=c['before']<=.55 and 0<=c['after']<=.55
   assert v==0. if c['motion']=='rest' else v>=.2
 from itertools import combinations
 assert all(not ({c['test_seed'] for c in a}&{c['test_seed'] for c in b}) for a,b in combinations([*spl.values(),old['cases'],*read(BASE/'r61/run/lock.json')['splits'].values()],2))
 return dict(sha=hashes,splits=spl,seeds=SEEDS,budgets=BUDGET,setup=r55.SETUP,checkpoints=old['checkpoints'],source_r60_sha=r49.sha(BASE/'r60/run/lock.json'))
def prepare(L):
 old=read(BASE/'r60/run/lock.json');fits=read(BASE/'r60/run/fits.json');n={}
 for age,interface in ((0,'guard'),(2,'cv')):
  for tier in ('rest','moving'):
   c=next(c for c in old['cases'] if c['tier']==tier and c['plant']=='dnW' and c['noise']=='stress')
   x=r60.Task([c],fits,capture=True);x.mode='asym';x.interface=interface
   y=Task([c],fits,capture=True,age=age)
   pi=r56.policy(55202,old)
   assert r60.score(x,c,pi)==r60.score(y,c,lambda o,e:pi(o[:-1],e)) and x.ev==y.ev
   z=Task([c],fits,capture=True,age=age,aware=True)
   assert r60.score(z,c,lambda o,e:pi(o[:-1],e))==r60.score(x,c,pi)
   for k,(b,d,v) in enumerate(zip(y.trace,z.trace,x.trace)):
    B=b.pop('features');A=d.pop('features')
    assert B[:-1]==A[:-1] and B[-1]==0 and A[-1]==min(k,age)/2 and b==d==v
   n[f'{age}-{tier}']=len(y.trace)
 c=old['cases'][0];e=Task([c],fits,capture=True,age=1);r60.score(e,c,r55.zero)
 for k,t in enumerate(e.trace):
  j=max(0,k-1);assert t['obs_i']==j and t['est_i']==k-1
  assert t['est_u']==(None if k<1 else e.trace[k-1]['u'])
  a=np.array(t['raw_sample']);a[:2]+=(k-j)*.02*a[2:];assert np.array_equal(a,t['pred'])
 n['age1']=len(e.trace)
 for seed in SEEDS:
  p,q=[Task(old['cases'],fits,seed=seed,training=a) for a in ARMS]; ages=[]
  for i in range(60):
   a,_=p.reset();b,_=q.reset();assert np.array_equal(a,b) and p.c==q.c and np.array_equal(p.n,q.n) and p.delay==q.delay
   ages.append(p.delay)
   for k in range(4):
    a=p.step([0.])[0];b=q.step([0.])[0]
    assert np.array_equal(a[:-1],b[:-1]) and a[-1]==0 and b[-1]==min(k+1,q.delay)/2
  assert [ages.count(j) for j in (0,1,2)]==[20,20,20]
 r49.save(D/'preflight.json',n);print('PREFLIGHT',n,flush=True)
 for s,x in L['splits'].items():
  fresh={};f={}
  for c in x:
   if c['pair'] not in fresh:fresh[c['pair']]=r55.calibrate([c])[c['id']]
   f[c['id']]=fresh[c['pair']]
  assert all(q['complete'] for q in f.values())
  r49.save(D/f'{s}-fits.json',f); print('PREP',s,len(x),flush=True)

class Check(BaseCallback):
 def __init__(self,dir,cases,fits,aware):
  super().__init__();self.d=dir;self.x=cases;self.f=fits;self.rows=[];self.aware=aware
 def _on_step(self):
  if self.num_timesteps not in BUDGET:return True
  k=self.num_timesteps; f=self.d/f'{k}.zip';self.model.save(f)
  vals=[]
  for age in (0,2):
   e=Task(self.x,self.f,age=age,capture=True,aware=self.aware)
   for c in self.x:
    m=r60.score(e,c,lambda o,e:self.model.predict(o,deterministic=True)[0])
    vals.append(dict(id=c['id'],age=age,score=m,plant=c['plant']))
  changed=[t['score'] for t in vals if not t['plant'].startswith('sham')]
  obj=float(np.mean([(p['late'][1] if p['late'] is not None else 20.)+20*(not p['complete']) for p in changed]))
  row=dict(step=k,failed=sum(not q['score']['complete'] for q in vals),obj=obj,sha=r49.sha(f),updates=self.model._n_updates,scores=vals)
  self.rows.append(row);r49.save(self.d/'validation.json',self.rows)
  print('CHECKPOINT',k,row['failed'],obj,flush=True)
  return True
def train(L,seed,arm):
 assert seed in SEEDS and arm in ARMS
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 x=L['splits']; f={k:read(D/f'{k}-fits.json') for k in ('train','val')}
 t=Task(x['train'],f['train'],seed=seed,training=arm)
 fd=D/f'{seed}-{arm}';fd.mkdir(); cb=Check(fd,x['val'],f['val'],arm=='aware')
 model=DDPG('MlpPolicy',t,seed=seed,action_noise=NormalActionNoise(np.zeros(1),.18*np.ones(1)),**r55.SETUP)
 print('START',seed,arm,flush=True);model.learn(total_timesteps=BUDGET[-1],callback=cb)
 b=min(cb.rows,key=lambda z:(z['failed'],z['obj'],z['step']))
 assert model.num_timesteps==BUDGET[-1]
 r49.save(fd/'selected.json',{k:b[k] for k in ('step','failed','obj','sha')});print('FINISHED',seed,arm,b['step'],flush=True)
def screen(L,part):
 methods=[('zero',r55.zero,'zero'),('integral',r55.gain(24),'integral')]
 for s in r60.SEEDS:methods.append((f'R57-{s}',(lambda pi:lambda o,e:pi(o[:-1],e))(r56.policy(s,L)),'asym'))
 for s in SEEDS:
  for a in ARMS:
   name=f'{s}-{a}';b=read(D/name/'selected.json'); f=D/name/f"{b['step']}.zip"
   assert r49.sha(f)==b['sha']
   pi=(lambda m:lambda o,e:m.predict(o,deterministic=True)[0])(DDPG.load(f,device='cpu'))
   methods.append((name,pi,'asym'))
 xs=L['splits']['test'];fits=read(D/'test-fits.json')
 selected=[(i,c,age) for i,c in enumerate(xs) for age in (0,2) if (2*i+age//2)%8==part]
 vals=[]
 with gzip.open(D/f'raw-{part}.jsonl.gz','wt') as f:
  for i,c,age in selected:
   for name,pi,mode in methods:
    e=Task([c],fits,mode=mode,capture=True,age=age,aware=name.endswith('-aware'))
    score=r60.score(e,c,pi)
    vals.append(dict(id=c['id'],age=age,name=name,score=score,mode=mode))
    f.write(json.dumps(dict(id=c['id'],age=age,name=name,mode=mode,x=e.x.tolist(),ev=e.ev,tr=e.trace),allow_nan=False,separators=(',',':'))+'\n')
   print('CASE',part,i,age,flush=True)
 r49.save(D/f'scores-{part}.json',vals)
if __name__=='__main__':
 t=argparse.ArgumentParser();t.add_argument('stage',choices=('freeze','prepare','train','screen'));t.add_argument('--seed',type=int);t.add_argument('--arm');t.add_argument('--part',type=int)
 a=t.parse_args();D.mkdir(exist_ok=True);p=D/'lock.json'
 if a.stage=='freeze':
  assert not p.exists();r49.save(p,lock());print('FROZEN',r49.sha(p),flush=True)
 else:
  L=read(p);assert L==json.loads(json.dumps(lock()))
  if a.stage=='prepare':prepare(L)
  if a.stage=='train':train(L,a.seed,a.arm)
  if a.stage=='screen':screen(L,a.part)
