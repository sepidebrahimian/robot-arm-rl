import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import argparse,gzip,json,sys
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
from stable_baselines3 import DDPG
import r49,r50,r54,r55
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.controllers import load_controller
from robot_arm_rl.dynamics import model_terms
P=Path(__file__).resolve().parent
D=P/'run'
A=P.parent/'r55'/'run'
LIM=r49.LIMIT; LIMIT=.60; MODES=('raw','half','map'); SEEDS=r55.SEEDS
SHAPES=(
 dict(family='offset-harmonic',amp=[[9.6,-7.2],[7.2,-6.7],[-.96,1.21]],freq=[1,2,4],hold=1.27,duration=2.73,anchor=[-46.8,66.1]),
 dict(family='gated-sine',amp=[[12.7,-9.6],[-4.8,2.1],[.62,-.80]],freq=[1,2,3],hold=1.18,duration=2.82,anchor=[-52.6,60.9]),
 dict(family='gated-sine',amp=[[-10.6,8.4],[2.0,-3.3],[-.77,.68]],freq=[1,2,4],hold=1.30,duration=2.70,anchor=[-47.4,64.9]))
PLANTS=('sham0','shamL','upN','upW','dnN','dnW')
class FreshRef(r49.Ref):
 def __init__(self,s):
  self.a=np.deg2rad(s['amp']);self.anchor=np.deg2rad(s['anchor']);self.f=np.array(s['freq']).reshape(-1,1)*2*np.pi
  self.hold=s['hold']; self.duration=s['duration'];self.cal=False;self.family=s['family']
 def at(self,t):
  if self.family=='offset-harmonic':return super().at(t)
  v=(t-self.hold)/self.duration
  if not 0<v<1:return self.anchor.copy(),np.zeros(2),np.zeros(2)
  h=v**3*(10+v*(-15+6*v));h1=30*v*v*(1-v)**2/self.duration;h2=60*v*(1-v)*(1-2*v)/self.duration**2
  p=2*np.pi; w=1-np.cos(p*h);w1=p*np.sin(p*h);w2=p*p*np.cos(p*h)
  ph=self.f*h ;f=np.sin(ph);f1=self.f*np.cos(ph);f2=-self.f*self.f*np.sin(ph)
  return self.anchor+np.sum(self.a*w*f,axis=0),np.sum(self.a*(w1*f+w*f1)*h1,axis=0),np.sum(self.a*((w2*f+2*w1*f1+w*f2)*h1*h1+(w1*f+w*f1)*h2),axis=0)
def cases():
 rng=np.random.default_rng(568811);out=[]
 for p in PLANTS:
  for j,route in enumerate(SHAPES):
   for n in r49.SENSOR:
    if p=='sham0':b=a=0.
    elif p=='shamL':b=a=rng.uniform(.14,.43)
    elif p[:2]=='up':
     b=rng.uniform(0.,.17);a=b+rng.uniform(*((.08,.17) if p.endswith('N') else (.23,.34)))
    else:
     a=0. if j==2 and p.endswith('W') else rng.uniform(.03,.16)
     b=a+rng.uniform(*((.085,.18) if p.endswith('N') else (.245,.34)))
    out.append(dict(id=f'r56-{p}-{j}-{n}',plant=p,nuisance=[rng.uniform(.91,1.12),rng.uniform(.90,1.12),rng.uniform(.041,.063),rng.uniform(.040,.064)],
       before=b,after=a,noise=n,event_step=(37,44,58)[j],route=route,start_offset=rng.uniform(-1.25,1.25,2).tolist(),
       cal_seed=int(rng.integers(10**8,2*10**9)),test_seed=int(rng.integers(10**8,2*10**9))))
 return out
def freeze():
 old=json.loads((A/'lock.json').read_text())
 assets={str((P.parent/p).relative_to(P.parent)):h for p,h in old['sha'].items()}
 assets.update({str(f.relative_to(P.parent)):r49.sha(f) for f in (P/'PROTOCOL.md',P/'r56.py',A/'lock.json')})
 sels={}
 for s in SEEDS:
  d=A/str(s); z=json.loads((d/'selected.json').read_text()); f=d/f"{z['steps']}.zip"
  assert r49.sha(f)==z['sha']; assets[str(f.relative_to(P.parent))]=z['sha'];assets[str((d/'selected.json').relative_to(P.parent))]=r49.sha(d/'selected.json')
  sels[str(s)]=dict(file=str(f.relative_to(P.parent)),sha=z['sha'],step=z['steps'])
 assert all(r49.sha(P.parent/p)==v for p,v in assets.items())
 return dict(cases=cases(),sha=assets,checkpoints=sels,limits=LIM.tolist(),trim=LIMIT,attenuation=.5,integral_gain=24)
def headroom(base,v):
 clipped=np.clip(base,-LIM,LIM);ab=abs(v);allowed=np.where(v>=0,LIM-clipped,LIM+clipped)
 axis=np.divide(LIMIT,ab,out=np.ones(2),where=ab>0)
 room=np.divide(allowed,ab,out=np.ones(2),where=ab>0)
 return clipped,min(1.,*axis,*room),min(1.,*axis),min(1.,*room)
class Task(r55.Task):
 def reset(self,seed=None,options=None):
  _=super().reset(seed=seed,options=options)
  if not isinstance(self.c['route'],dict) or 'family' not in self.c['route']:return _
  c=self.c;self.ref=FreshRef(c['route']);self.x=r54.start(c,self.ref)
  self.e.reset(options=dict(physical_params=r49.phys(c),reference=self.ref,state=self.x,case_id=c['id']))
  h=r49.Memory(self.e.state+self.n[0]);h.latest[:2]=self.fits[c['id']]['fit']
  self.s=r50.Scalar(h);self.ctl=load_controller(r49.CFG,self.e.nominal)
  return self.obs(),{}
 def step(self,action):
  c=self.c;e=self.e;k=self.k;s=self.s
  delta=float(np.clip(action[0],-1.,1.))*LIMIT
  est=s.physical(); y=e.state+self.n[k]; Mh=model_terms(y[:2],y[2:],est)[0]
  intended=np.linalg.solve(Mh,[0.,delta]); m=Mh[:,1]*intended[1]
  scale=axis=room=1.
  if self.mode in ('zero','integral','raw'):
   raw=self.raw.copy();raw[1]+=delta; req=np.array([0.,delta])
  else:
   req=m if self.mode=='map' else np.array([0.,.5*delta])
   anchor,scale,axis,room=headroom(self.raw,req);raw=anchor+scale*req
  if k==c['event_step']:
   self.ev=dict(k=k,t=e.time_s,z=e.state.tolist(),ref_qdot=self.ref.at(e.time_s)[1].tolist(),
                ref_qddot=self.ref.at(e.time_s)[2].tolist(),before=e.plant.mp,after=c['after'])
   e.plant=replace(e.plant,mp=c['after']);e._physical_info=asdict(e.plant)
  # Truth used here only for designated audit; never feeds a control or estimator feature.
  z=e.state.copy();true_M=model_terms(z[:2],z[2:],e.plant)[0]
  _,_,term,trunc,inf=e.step(raw/LIM)
  self.last=float(inf['torque_nm'][1])
  pre=self.integral
  applied=inf['torque_nm']-np.clip(self.raw,-LIM,LIM)
  aw=delta if self.mode in ('zero','integral','raw') else applied[1]
  if not ((raw[1]>=LIM[1] or aw>=LIMIT-1e-10) and self.ep>0 or (raw[1]<=-LIM[1] or aw<=-LIMIT+1e-10) and self.ep<0):
   self.integral=float(np.clip(pre+r55.DT*self.ep,-.20,.20))
  s.push(inf['torque_nm'],e.state+self.n[k+1]);self.k+=1
  if self.capture:
   self.trace.append(dict(r49.row(k,raw,s,term,trunc,inf),base=self.raw.tolist(),delta=delta,integral_before=pre,integral_after=self.integral,measured_error2=self.ep,
     request=req.tolist(),scale=scale,res_limit_scaling=axis,headroom_scaling=room,actual=applied.tolist(),q_meas=y[:2].tolist(),z_pre=z.tolist(),
     inertia_hat=Mh.tolist(),a_original_hat=intended.tolist(),a_delta_hat=np.linalg.solve(Mh,applied).tolist(),a_delta_true=np.linalg.solve(true_M,applied).tolist()))
  return self.obs(),0.,term,trunc,{}
def policy(s,L):
 return (lambda m:lambda obs,e:m.predict(obs,deterministic=True)[0])(DDPG.load(P.parent/L['checkpoints'][str(s)]['file'],device='cpu'))
def native_subset(row):
 return {k:v for k,v in row.items() if k not in ('request','scale','res_limit_scaling','headroom_scaling','actual','q_meas','z_pre','inertia_hat','a_original_hat','a_delta_hat','a_delta_true')}
def fixture(L,ps):
 old=json.loads((A/'lock.json').read_text())
 cs=old['splits']['test']; selected=[cs[i] for i in (0,10,22)];fits=json.loads((A/'test-fits.json').read_text())
 env=Task(selected,fits,capture=True);ref=r55.Task(selected,fits,capture=True);env.mode='raw'
 for c in selected:
  for p in ps.values():
   s=r55.roll(env,c,p); rr=r55.roll(ref,c,p)
   assert s==rr and env.ev==ref.ev and np.array_equal(env.x,ref.x)
   for a,b in zip(env.trace,ref.trace):assert native_subset(a)==b
   assert len(env.trace)==len(ref.trace)==200
 assert all(np.array_equal(FreshRef(c['route']).at(c['event_step']*.02)[1],np.zeros(2)) for c in L['cases'])
 assert all(np.array_equal(FreshRef(c['route']).at(c['event_step']*.02)[2],np.zeros(2)) for c in L['cases'])
 return dict(exact_r55_raw_episodes=15,exact_r55_raw_native_steps=3000,fresh_event_at_rest=36)
def main():
 t=argparse.ArgumentParser();t.add_argument('stage',choices=['freeze','run']);a=t.parse_args();D.mkdir(exist_ok=True)
 p=D/'lock.json'
 if a.stage=='freeze':
  assert not p.exists()
  r49.save(p,freeze());print('FROZEN',r49.sha(p),flush=True);return
 L=json.loads(p.read_text());assert L==json.loads(json.dumps(freeze())); ps={s:policy(s,L) for s in SEEDS}
 pre=fixture(L,ps);r49.save(D/'preflight.json',pre);print('PREFLIGHT',pre,flush=True)
 x=L['cases'];fits=r55.calibrate(x);r49.save(D/'fits.json',fits)
 out=[]
 e=Task(x,fits,capture=True)
 with gzip.open(D/'traces.jsonl.gz','wt') as f:
  for i,c in enumerate(x,1):
   for mode,p,s in [('zero',r55.zero,None),('integral',r55.gain(24),None)]+[(m,ps[s],s) for m in MODES for s in SEEDS]:
    e.mode=mode; z=r55.roll(e,c,p);assert e.ev is not None
    trace=e.trace; a=np.array([v['a_delta_hat'] for v in trace]); b=np.array([v['a_delta_true'] for v in trace]);orig=np.array([v['a_original_hat'] for v in trace]);alpha=np.array([v['scale'] for v in trace])
    n=max(1,np.count_nonzero(abs(orig[:,1])>1e-8));scale=float(np.sum(alpha[abs(orig[:,1])>1e-8])/n)
    diag=dict(model_shoulder_rms=float(np.sqrt(np.mean(a[:,0]**2))),true_shoulder_rms=float(np.sqrt(np.mean(b[:,0]**2))),
      model_elbow_ratio=float(np.linalg.norm(a[:,1])/max(1e-9,np.linalg.norm(orig[:,1]))),
      per_axis_clamped=float(np.mean([v['res_limit_scaling']<1-1e-10 for v in trace])),headroom_clamped=float(np.mean([v['headroom_scaling']<1-1e-10 for v in trace])),
      below_95perc=float(np.mean([v<.95 for v in alpha])),mean_active_gain=scale)
    out.append(dict(case=c,arm=mode,seed=s,score=z,cal=fits[c['id']],diag=diag))
    f.write(json.dumps(dict(id=c['id'],arm=mode,seed=s,x=e.x.tolist(),ev=e.ev,tr=trace),allow_nan=False,separators=(',',':'))+'\n')
   if i%6==0:print('settings',i,'/',len(x),flush=True)
 r49.save(D/'scores.json',out);print('FINISHED',len(out),flush=True)
if __name__=='__main__':main()
