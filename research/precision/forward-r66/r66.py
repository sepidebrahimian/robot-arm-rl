import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import argparse,gzip,json,sys
from dataclasses import replace,asdict
from pathlib import Path
import numpy as np
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback
import r49,r50,r54,r55,r56,r57,r58,r60,r65
P=Path(__file__).resolve().parent
D=P/'run'; S=P.parent/'r65'/'run'
SEEDS=(66101,66202,66303,66404,66505); CHECK=(8000,16000,24000,32000)
FC=(0.,.25,.5,.75,1.); LIM=r56.LIM; CAP=np.array([1.2,.60]); ID=min(r55.SEEDS)
SET=dict(buffer_size=40000, learning_starts=1200,batch_size=96,train_freq=(2,'step'),gradient_steps=1,learning_rate=.0004,tau=.005,gamma=.985,policy_kwargs=dict(net_arch=[64,64]),device='cpu',verbose=0)
TYPES=('sham0','shamL','tipUp','tipDown','viscUp','viscDown','bothUp','bothDown')
# Independent split templates around the same dynamics distribution. Position/derivatives generated analytically.
SPECS={
 'train':[(8.22,-6.5,5.08,-4.6,-44.3,64.0,.48),(7.13,-6.2,-4.01,5.64,-50.5,59.7,.45)],
 'val':[(8.05,-6.9,5.39,-4.3,-48.0,66.1,.48),(6.65,-7.2,-3.61,5.46,-53.7,57.4,.46)],
 'test':[(8.72,-6.7,5.64,-4.93,-45.2,65.8,.46),(6.42,-7.04,-3.52,5.15,-52.2,57.9,.45)]}
def shape(split,i):
 a,b,c,d,qa,qb,h=SPECS[split][i]
 return dict(family=f'{split}-r66-{i}',anchor=[qa,qb],amp=[[a,b],[c,d],[.73+.16*i,-.64-.19*i]],freq=[1,2,5-i],hold=h,duration=4-h,
         blend=dict(amp=[[-4.3,3.04],[3.22 if i==0 else 2.40,-1.80 if i==0 else -1.60],[.47,-.39]],freq=[1,3-i,4+i],hold=h,duration=4-h))
def cases(split):
 g=np.random.default_rng(dict(train=661478,val=662708,test=663847)[split]);out=[]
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
      b=g.uniform(.01,.17);a=b+g.uniform(.16,.33)
     else:
      a=0. if i and p=='bothDown' else g.uniform(.025,.16);b=a+g.uniform(.17,.35)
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
      out.append(dict(z,id=f'r66-{tier}-{z["pair"]}',tier=tier,motion=tier,event_step=k))
 return sorted(out,key=lambda q:(q['tier']=='moving',q['id']))
def freeze():
 old=json.loads((S/'lock.json').read_text()); assets=old['sha'].copy()
 for j in ('r65','r66'):
  pth=P.parent/j
  for f in ([pth/'run'/'lock.json'] if j=='r65' else [P/'r66.py',P/'PROTOCOL.md']):
   assets[str(f.relative_to(P.parent))]=r49.sha(f)
 # R65 saved all five candidates; arbitration uses ONLY the smallest-ID R55 checkpoint.
 ch={str(ID):old['checkpoints'][str(ID)]}
 assert all(r49.sha(P.parent/p)==v for p,v in assets.items())
 x={s:cases(s) for s in ('train','val','test')};assert list(map(len,x.values()))==[256,32,64]
 assert all(0<=c['before']<=.55 and 0<=c['after']<=.55 for rows in x.values() for c in rows)
 return dict(splits=x,sha=assets,checkpoints=ch,seeds=SEEDS,budgets=CHECK,setup=SET,fixed=FC,lim=LIM.tolist(),cap=CAP.tolist(),
   architecture='22 observed features, 64x64 actor/critic, alpha range [0,1]')
class Task(r65.Task):
 observation_space=r65.r60.Task.observation_space.__class__(-10.,10.,shape=(22,),dtype=np.float32)
 def __init__(self,records,fits,expert,seed=None,capture=False):
  super().__init__(records,fits,seed,capture);self.expert=expert
 def obs(self):
  o=super().obs()
  p=self.s.physical(); x=self.ys[self.k]; self.innovation=r65.missing(self.ys,self.us,p); self.ud=float(np.clip(self.expert(o,None)[0],-1.,1.))*.60
  M=r65.model_terms(x[:2],x[2:],p)[0]; desired=np.linalg.solve(M,[0.,self.ud])
  self.dob_req=r65.GAIN*self.innovation; self.rl_req=M[:,1]*desired[1]
  self.anchor,sc,_,_=r57.asymmetric(self.raw,self.dob_req); self.dob=sc*self.dob_req
  anchor,sr,_,_=r57.asymmetric(self.raw,self.rl_req); self.rl=sr*self.rl_req
  return np.clip(np.r_[o,self.innovation/CAP,self.dob_req/CAP,self.dob/CAP,self.rl_req/CAP,self.rl/CAP],-10,10).astype(np.float32)
 def step(self,action):
  c=self.c;e=self.e;k=self.k;s=self.s;alpha=.5*(float(np.clip(action[0],-1.,1.))+1.)
  correction=(1.-alpha)*self.dob+alpha*self.rl; raw=self.anchor+correction
  y=self.ys[k];z=e.state.copy()
  if k==c['event_step']:
   p=e.plant;bf=c['fr_after'];rr=self.ref.at(e.time_s)
   self.ev=dict(k=k,t=e.time_s,z=z.tolist(),ref_qdot=rr[1].tolist(),ref_qddot=rr[2].tolist(),before=p.mp,
      after=c['after'],friction_before=[p.b1,p.b2],friction_after=bf)
   e.plant=replace(p,mp=c['after'],b1=bf[0],b2=bf[1]);e._physical_info=asdict(e.plant)
  _,_,term,trunc,inf=e.step(raw/LIM)
  self.last=float(inf['torque_nm'][1]);self.us.append(inf['torque_nm'].copy());self.ys.append(e.state+self.n[k+1]);pre=self.integral
  applied=inf['torque_nm']-self.anchor;aw=applied[1]
  if not ((raw[1]>=LIM[1] or aw>=.60-1e-10) and self.ep>0 or (raw[1]<=-LIM[1] or aw<=-.60+1e-10) and self.ep<0):
   self.integral=float(np.clip(pre+r55.DT*self.ep,-.20,.20))
  s.push(self.us[k],self.ys[k+1]);self.k+=1
  if self.capture:
   self.trace.append(dict(r49.row(k,raw,s,term,trunc,inf),base=self.raw.tolist(),alpha=alpha,integral_before=pre,integral_after=self.integral,measured_error2=self.ep,
     actual=applied.tolist(),q_meas=y[:2].tolist(),z_pre=z.tolist(),obs_i=k,est_i=k,est_u=self.us[k].tolist(),raw_sample=y.tolist(),pred=y.tolist(),
     observed_missing=self.innovation.tolist(),dob_req=self.dob_req.tolist(),dob=self.dob.tolist(),rl_req=self.rl_req.tolist(),rl=self.rl.tolist(),actor_elbow=self.ud))
  hook_error=inf['q_error_rad']/.06
  reward=-(hook_error[1]**2+.40*hook_error[0]**2+.015*np.sum((inf['torque_nm']/LIM)**2)+.012*np.sum((applied/CAP)**2)+50*term)
  return self.obs(),float(reward),term,trunc,{}
def const(a):return lambda o,t:(2*a-1.,)
def result(e,c,pi):
 m=r60.score(e,c,pi); t=np.array([v['t'] for v in e.trace])-c['event_step']*.02;aa=np.array([v['alpha'] for v in e.trace])
 p=np.abs(np.rad2deg([v['q'] for v in e.trace]));early=(t>1e-9)&(t<=.5+1e-9); late=(t>1+1e-9)&(t<=2.4+1e-9)
 m.update(early_error_peak=np.max(p[early],axis=0).tolist() if early.any() else None,
          alpha_mean=float(aa.mean()),alpha_std=float(aa.std()),alpha_lower=float(np.mean(aa<=.05)),alpha_upper=float(np.mean(aa>=.95)),
          alpha_late=float(aa[late].mean()) if late.any() else None)
 return m
def objective(rows):
 return float(np.mean([(z['score']['late'] or [20.,20.])[1]+.35*(z['score']['late'] or [20.,20.])[0]+.5*(not z['score']['sustained'])
       +.25*(not z['score']['finish_band'])+.005*np.sum(z['score']['effort']/LIM**2)+40*(not z['score']['complete']) for z in rows if not z['case']['plant'].startswith('sham')]))
def eval(e,pi):
 return [dict(case=c,score=result(e,c,pi)) for c in e.records]
def prepare_fits(L):
 for sp,records in L['splits'].items():
  cache={};fits={}
  for c in records:
   if c['pair'] not in cache:cache[c['pair']]=r55.calibrate([c])[c['id']]
   fits[c['id']]=cache[c['pair']]
  r49.save(D/f'{sp}-fits.json',fits);print('FITS',sp,len(records),flush=True)
def fixture(ex,L):
 prior=json.loads((S/'lock.json').read_text());x=[next(c for c in prior['cases'] if c['tier']==t and c['plant']==p and c['noise']=='stress') for t,p in (('rest','viscUp'),('moving','bothDown'))]
 fits=json.loads((S/'fits.json').read_text());e=Task(x,fits,ex,capture=True);b=r65.Task(x,fits,capture=True)
 count=0
 for c in x:
  for a,m,pi in ((0.,'dob',r55.zero),(1.,'asym',ex)):
   b.mode=m;s=r60.score(e,c,const(a)); rr=r60.score(b,c,pi)
   assert s==rr and e.ev==b.ev and np.array_equal(e.x,b.x) and len(e.trace)==len(b.trace)==200
   common=('u','raw','z','q','post','integral_before','integral_after','base','actual','q_meas','z_pre','obs_i','est_i','est_u')
   assert all(all(aa[k]==bb[k] for k in common) for aa,bb in zip(e.trace,b.trace))
   count+=len(e.trace)
 return dict(exact_R65_R57_endpoint_steps=count,expert_seed=ID,split_counts={k:len(v) for k,v in L['splits'].items()})
class Eval(BaseCallback):
 def __init__(self,env,d):
  super().__init__();self.env=env;self.d=d;self.out=[]
 def _on_step(self):
  if self.num_timesteps in CHECK:
   t=self.num_timesteps; p=self.d/f'{t}.zip'; self.model.save(p)
   s=eval(self.env,lambda o,e:self.model.predict(o,deterministic=True)[0])
   self.out.append(dict(steps=t,objective=objective(s),sha=r49.sha(p),scores=s))
   r49.save(self.d/'validation.json',self.out)
   print(t,self.out[-1]['objective'],flush=True)
  return True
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
 def env(s,seed=None,capture=True):return Task(L['splits'][s],json.loads((D/f'{s}-fits.json').read_text()),ex,seed,capture)
 ev=env('val')
 if a.stage=='train':
  assert a.seed in SEEDS;d=D/str(a.seed);d.mkdir(); cb=Eval(ev,d)
  model=DDPG('MlpPolicy',env('train',a.seed,False),seed=a.seed,action_noise=NormalActionNoise(np.zeros(1),.18*np.ones(1)),**SET)
  print('START',a.seed,flush=True);model.learn(total_timesteps=CHECK[-1],callback=cb)
  best=min(cb.out,key=lambda z:(z['objective'],z['steps']));r49.save(d/'selected.json',best); print('FINISHED',a.seed,best['steps'],flush=True)
 else:
  base=[dict(alpha=a,objective=objective(v),scores=v) for a in FC if (v:=eval(ev,const(a)))]
  best=min(base,key=lambda v:(v['objective'],v['alpha']));r49.save(D/'fixed-val.json',base)
  te=env('test');methods=dict(dob=const(0.),frozen=const(1.),fixed=const(best['alpha']))
  for seed in SEEDS:
   fd=D/str(seed);sel=json.loads((fd/'selected.json').read_text());m=fd/f"{sel['steps']}.zip";assert r49.sha(m)==sel['sha']
   methods[str(seed)]=(lambda model:lambda o,e:model.predict(o,deterministic=True)[0])(DDPG.load(m,device='cpu'))
  out=[]
  with gzip.open(D/'traces.jsonl.gz','wt',compresslevel=3) as f:
   for idx,c in enumerate(te.records,1):
    for name,pi in methods.items():
     score=result(te,c,pi);out.append(dict(case=c,arm=name,score=score,cal=te.fits[c['id']]))
     f.write(json.dumps(dict(id=c['id'],arm=name,x=te.x.tolist(),ev=te.ev,tr=te.trace),allow_nan=False,separators=(',',':'))+'\n')
    if idx%8==0:print('settings',idx,'/',len(te.records),c['tier'],flush=True)
  r49.save(D/'scores.json',out);print('TEST',len(out),'fixed_alpha',best['alpha'],flush=True)
if __name__=='__main__':main()
