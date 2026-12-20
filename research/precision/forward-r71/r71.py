import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import argparse,gzip,json
from pathlib import Path
import numpy as np
import gymnasium as gym
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback
import r49,r55,r56,r57,r58,r60,r65,r66,r67,r68,r70
P=Path(__file__).resolve().parent
D=P/'run'; S=P.parent/'r65'/'run'
SEEDS=(70101,70202,70303,70404,70505); CHECK=(12000,24000,36000,48000)
LIM=r56.LIM; CAP=np.array([1.2,.60]); ID=min(r55.SEEDS)
SET=dict(r66.SET,buffer_size=55000)
TYPES=('sham0','shamL','tipUp','tipDown','viscUp','viscDown','bothUp','bothDown')
# Independent split templates around the same dynamics distribution. Position/derivatives generated analytically.
SPECS={
 'train':[(8.31,-6.81,5.17,-4.61,-44.1,64.1,.45),(7.08,-7.07,-3.96,5.61,-52.3,59.9,.45)],
 'val':[(8.07,-6.63,5.36,-4.62,-46.1,66.4,.48),(6.92,-7.30,-3.66,5.48,-55.1,57.9,.44)],
 'test':[(8.69,-6.91,5.18,-4.81,-45.5,64.4,.46),(6.51,-7.11,-3.42,5.73,-51.0,58.4,.45)]}
def shape(split,i):
 a,b,c,d,qa,qb,h=SPECS[split][i]
 return dict(family=f'{split}-r70-{i}',anchor=[qa,qb],amp=[[a,b],[c,d],[.73+.16*i,-.64-.19*i]],freq=[1,2,5-i],hold=h,duration=4-h,
         blend=dict(amp=[[-4.3,3.04],[3.22 if i==0 else 2.40,-1.80 if i==0 else -1.60],[.47,-.39]],freq=[1,3-i,4+i],hold=h,duration=4-h))
def cases(split):
 g=np.random.default_rng(dict(train=711881,val=712879,test=713621)[split]);out=[]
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
      out.append(dict(z,id=f'r71-{tier}-{z["pair"]}',tier=tier,motion=tier,event_step=k))
 return sorted(out,key=lambda q:(q['tier']=='moving',q['id']))
def freeze():
 older=P.parent/'r70'/'run'; old=json.loads((older/'lock.json').read_text()); assets=old['sha'].copy()
 for f in (older/'lock.json',P/'r71.py',P/'PROTOCOL.md'):
  assets[str(f.relative_to(P.parent))]=r49.sha(f)
 peers={}
 for s in SEEDS:
  q=older/str(s);m=json.loads((q/'selected.json').read_text());f=q/f"{m['steps']}.zip"
  assert r49.sha(f)==m['sha'];peers[str(s)]=dict(file=str(f.relative_to(P.parent)),sha=m['sha'],step=m['steps'])
  assets[str(f.relative_to(P.parent))]=m['sha'];assets[str((q/'selected.json').relative_to(P.parent))]=r49.sha(q/'selected.json')
 assert all(r49.sha(P.parent/p)==v for p,v in assets.items())
 x={s:cases(s) for s in ('train','val','test')};assert list(map(len,x.values()))==[256,32,64]
 assert all(0<=c['before']<=.55 and 0<=c['after']<=.55 for rows in x.values() for c in rows)
 return dict(splits=x,sha=assets,checkpoints=old['checkpoints'],prior=peers,seeds=SEEDS,budgets=CHECK,setup=SET,
    lim=LIM.tolist(),cap=CAP.tolist(),comparators=['dob','frozen','scalar','predictive','direct-[seed]','projected-[seed]'],
    architecture='R70 identical measured 22 features, two 64-wide layers, one signed coordinate on estimated inertia ray')
def ray_bound(w,d,lo,hi):
 act=w!=0.
 # The elbow inertia diagonal is >0, so at least one axis always imposes a finite interval.
 l=(lo[act]-d[act])/w[act];u=(hi[act]-d[act])/w[act]
 low=float(np.max(np.minimum(l,u))); high=float(np.min(np.maximum(l,u)))
 assert low<=1e-12 and high>=-1e-12
 return min(0.,low),max(0.,high)
class Task(r70.Task):
 action_space=gym.spaces.Box(-1.,1.,shape=(1,),dtype=np.float32)
 def reset(self,*a,**kw):
  self.project=None
  return super().reset(*a,**kw)
 def obs(self):
  o=super().obs();y=self.ys[self.k]; self.mass=r65.model_terms(y[:2],y[2:],self.s.physical())[0];self.w=self.mass[:,1]
  self.bl,self.bh=ray_bound(self.w,self.dob,self.lo,self.hi)
  return o
 def projected(self,o,direct):
  v=np.asarray(direct(o,self),dtype=float)
  req=r70.allocate(self.dob,self.lo,self.hi,v)-self.dob
  b0=float(np.linalg.solve(self.mass,req)[1]);self.project=(v.tolist(),b0)
  return (0.,)
 def step(self,a):
  a=float(np.clip(a[0],-1.,1.)); p=self.project; self.project=None
  d=self.dob.copy();w=self.w.copy();lo=self.lo.copy();hi=self.hi.copy();L=self.bl;H=self.bh
  beta=a*(H if a>=0. else -L) if p is None else float(np.clip(p[1],L,H))
  increment=w*beta;v=d+increment
  assert np.all(v>=lo-1e-10) and np.all(v<=hi+1e-10)
  # Truth is never read for the action or features; score uses it offline.
  self.dob=v;out=r66.Task.step(self,[-1.])
  if self.capture:
   r=self.trace[-1];r.update(dob=d.tolist(),low=lo.tolist(),high=hi.tolist(),a=[a],chosen=v.tolist(),increment=increment.tolist(),
     inertia_ray=w.tolist(),beta_low=L,beta_high=H,beta=beta,projected_input=p)
   for key in ('alpha','rl_req','rl','actor_elbow'):r.pop(key,None)
  return out
def metrics(e,c,pi):
 m=r70.metrics(e,c,pi)
 if 'beta' in e.trace[0]:
  b=np.asarray([r['beta'] for r in e.trace]);m.update(beta_rms=float(np.sqrt(np.mean(b**2))),
   ray_limit_fraction=float(np.mean([abs(r['beta']-r['projected_input'][1])>1e-12 if r['projected_input'] is not None
                                    else abs(r['a'][0])>=.99 for r in e.trace])))
 # Offline only: direct instantaneous isolated effect of incremental torque above DOB.
 if 'increment' in e.trace[0]:
  from robot_arm_rl.dynamics import PhysicalParams,model_terms
  st=c['event_step']; vv=[]
  for k,r in enumerate(e.trace):
   p=PhysicalParams(.5,.5,*c['nuisance'][:2],*(c['fr_after'] if k>=st else c['nuisance'][2:]),9.81,c['after'] if k>=st else c['before'])
   zz=np.asarray(r['z_pre']); M=model_terms(zz[:2],zz[2:],p)[0];vv.append(np.linalg.solve(M,r['increment']))
  v=np.array(vv);m['true_increment_acc_rms']=np.sqrt(np.mean(v**2,axis=0)).tolist()
 return m
def objective(rows):return r66.objective(rows)
def fit(L):return r70.prepare_fits.__wrapped__(L) if hasattr(r70.prepare_fits,'__wrapped__') else _fit(L)
def _fit(L):
 for sp,records in L['splits'].items():
  cache={};fits={}
  for c in records:
   if c['pair'] not in cache:cache[c['pair']]=r55.calibrate([c])[c['id']]
   fits[c['id']]=cache[c['pair']]
  r49.save(D/f'{sp}-fits.json',fits);print('FITS',sp,len(records),flush=True)
def fixture(ex,L):
 prior=json.loads((S/'lock.json').read_text())
 x=[next(c for c in prior['cases'] if c['tier']==t and c['plant']==p and c['noise']=='stress') for t,p in (('rest','viscUp'),('moving','bothDown'))]
 fs=json.loads((S/'fits.json').read_text());e=Task(x,fs,None,capture=True);b=r65.Task(x,fs,capture=True)
 count=0;k2=0
 for c in x:
  b.mode='dob';z=r60.score(e,c,lambda o,e:(0.,));w=r60.score(b,c,r55.zero)
  assert z==w and e.ev==b.ev and np.array_equal(e.x,b.x) and len(e.trace)==len(b.trace)==200
  common=('u','raw','z','q','post','integral_before','integral_after','base','actual','q_meas','z_pre','obs_i','est_i','est_u','observed_missing')
  assert all(all(a[k]==bb[k] for k in common) for a,bb in zip(e.trace,b.trace))
  count+=len(e.trace)
 rng=np.random.default_rng(716671)
 from robot_arm_rl.dynamics import PhysicalParams
 for _ in range(512):
  base=rng.uniform(-1.3,1.3,2)*LIM
  a,lo,hi=r70.bounds(base);req=rng.uniform(-2.2,2.2,2); _,sc,zz,ww=r57.asymmetric(base,req);d=sc*req
  p=PhysicalParams(.5,.5,*rng.uniform(.8,1.2,2),*.05*np.ones(2),9.81,rng.uniform(0.,.55));z=rng.uniform(-2.5,2.5,2)
  M=r65.model_terms(z,[0.,0.],p)[0]; w=M[:,1];l,h=ray_bound(w,d,lo,hi)
  for act,bt in ((-1.,l),(0.,0.),(1.,h)):
   v=d+bt*w
   np.testing.assert_allclose(np.linalg.solve(M,bt*w),[0.,bt],rtol=0,atol=2e-13)
   assert np.all(abs(v)<=CAP+1e-13) and np.all(abs(a+v)<=LIM+1e-13);k2+=1
 return dict(exact_DOB_steps=count,algebra_endpoints=k2,expert_seed=ID,split_counts={k:len(v) for k,v in L['splits'].items()})
class Eval(BaseCallback):
 def __init__(self,env,d):
  super().__init__();self.env=env;self.d=d;self.out=[]
 def _on_step(self):
  if self.num_timesteps in CHECK:
   t=self.num_timesteps; p=self.d/f'{t}.zip'; self.model.save(p)
   s=[dict(case=c,score=metrics(self.env,c,lambda o,e:self.model.predict(o,deterministic=True)[0])) for c in self.env.records]
   self.out.append(dict(steps=t,objective=objective(s),sha=r49.sha(p),scores=s))
   r49.save(self.d/'validation.json',self.out);print(t,self.out[-1]['objective'],flush=True)
  return True
def set_zero(model):
 import torch
 l=[m for m in model.actor.mu.modules() if isinstance(m,torch.nn.Linear)][-1]
 with torch.no_grad():l.weight.zero_();l.bias.zero_()
 model.actor_target.load_state_dict(model.actor.state_dict())
 assert np.array_equal(model.predict(np.zeros(22,dtype=np.float32),deterministic=True)[0],np.zeros(1))
def load_model(f):
 m=DDPG.load(f,device='cpu')
 return lambda o,e:m.predict(o,deterministic=True)[0]
def trial(c):
 te=Task([c],GF,None,capture=True); direct=r70.Task([c],GF,None,capture=True); ref=r68.Task([c],GF,GEX,capture=True)
 base={n:r67.const((a,a)) for n,a in [('dob',0.),('frozen',1.),('scalar',r68.INIT)]};base['predictive']=lambda o,e:e.select()
 rf=r58.ref_of(c['route']); reps=[rf.at(j*.02) for j in range(201+r68.H)]; ref.preview=[reps[j:j+r68.H+1] for j in range(201)]
 out=[];lines=[]
 allx=[(k,ref,pi) for k,pi in base.items()]+[(f'direct-{s}',direct,p) for s,p in GDIR.items()]
 allx.extend((f'projected-{s}',te,(lambda p:lambda o,e:e.projected(o,p))(p)) for s,p in GDIR.items())
 allx.extend((s,te,p) for s,p in GM.items())
 for name,e,pi in allx:
  score=metrics(e,c,pi);out.append(dict(case=c,arm=name,score=score,cal=e.fits[c['id']]))
  lines.append(json.dumps(dict(id=c['id'],arm=name,x=e.x.tolist(),ev=e.ev,tr=e.trace),allow_nan=False,separators=(',',':'))+'\n')
 return out,lines
def main():
 t=argparse.ArgumentParser();t.add_argument('stage',choices=['freeze','prepare','train','test']);t.add_argument('--seed',type=int);a=t.parse_args();D.mkdir(exist_ok=True)
 p=D/'lock.json'
 if a.stage=='freeze':
  assert not p.exists()
  r49.save(p,freeze());print('FROZEN',r49.sha(p),flush=True);return
 L=json.loads(p.read_text());assert L==json.loads(json.dumps(freeze())); ex=r56.policy(ID,L)
 if a.stage=='prepare':
  pr=fixture(ex,L);r49.save(D/'preflight.json',pr);print('PREFLIGHT',pr,flush=True)
  fit(L);return
 def env(s,seed=None,capture=True):return Task(L['splits'][s],json.loads((D/f'{s}-fits.json').read_text()),None,seed,capture)
 if a.stage=='train':
  assert a.seed in SEEDS;d=D/str(a.seed);d.mkdir(); cb=Eval(env('val'),d)
  model=DDPG('MlpPolicy',env('train',a.seed,False),seed=a.seed,action_noise=NormalActionNoise(np.zeros(1),.18*np.ones(1)),**SET);set_zero(model)
  print('START',a.seed,flush=True);model.learn(total_timesteps=CHECK[-1],callback=cb)
  best=min(cb.out,key=lambda z:(z['objective'],z['steps']));r49.save(d/'selected.json',best); print('FINISHED',a.seed,best['steps'],flush=True)
 else:
  import torch
  torch.set_num_threads(1)
  from concurrent.futures import ProcessPoolExecutor
  import multiprocessing
  global GF,GEX,GDIR,GM
  te=env('test');GF=te.fits;GEX=ex;GDIR={s:load_model(P.parent/info['file']) for s,info in L['prior'].items()}
  GM={}
  for seed in SEEDS:
   fd=D/str(seed);sel=json.loads((fd/'selected.json').read_text());m=fd/f"{sel['steps']}.zip";assert r49.sha(m)==sel['sha']
   GM[str(seed)]=load_model(m)
  out=[]
  with gzip.open(D/'traces.jsonl.gz','wt',compresslevel=3) as f:
   with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork')) as pool:
    for idx,(xxx,lll) in enumerate(pool.map(trial,te.records),1):
     out.extend(xxx);f.writelines(lll)
     if idx%8==0:print('settings',idx,'/',len(te.records),xxx[0]['case']['tier'],flush=True)
  r49.save(D/'scores.json',out);print('TEST',len(out),flush=True)
if __name__=='__main__':main()
