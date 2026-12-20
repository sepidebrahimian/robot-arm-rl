import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import argparse,gzip,json
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
import r49,r50,r54,r55,r56,r57
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.controllers import load_controller
from robot_arm_rl.dynamics import model_terms
P=Path(__file__).resolve().parent
D=P/'run'; S=P.parent/'r57'/'run'; SEEDS=r55.SEEDS; LIM=r56.LIM
STRESS={'rep':(0,'rest'),'delay':(2,'rest'),'moving':(0,'moderate'),'combined':(2,'moderate'),'harsh':(4,'fast')}
SHAPES=(
 dict(family='blend-a',amp=[[7.85,-6.8],[5.41,-4.72],[.96,-.73]],freq=[1,2,5],hold=.49,duration=3.51,
      anchor=[-43.7,66.8],blend=dict(amp=[[-4.8,3.8],[3.6,-2.4],[.46,-.50]],freq=[1,3,4],hold=.49,duration=3.51)),
 dict(family='blend-b',amp=[[5.8,-7.2],[-3.4,6.17],[.91,-.74]],freq=[1,2,4],hold=.49,duration=3.51,
      anchor=[-54.3,55.4],blend=dict(amp=[[-4.27,2.73],[2.59,-1.47],[.455,-.301]],freq=[1,2,5],hold=.49,duration=3.51)))
TYPES=('sham0','shamL','upN','upW','dnN','dnW')
class Blend:
 def __init__(self,z):
  self.a=r56.FreshRef(dict(z,family='offset-harmonic'));self.b=r56.FreshRef(dict(z['blend'],family='gated-sine',anchor=z['anchor']))
 def at(self,t):
  a,b=self.a.at(t),self.b.at(t)
  return a[0]+(b[0]-self.b.anchor),a[1]+b[1],a[2]+b[2]
def ref_of(z):
 if isinstance(z,str):return r54.Ref(r54.DOWN[z])
 return Blend(z) if 'blend' in z else r56.FreshRef(z)
def events(z):
 r=ref_of(z)
 speed=lambda k:float(np.linalg.norm(r.at(k*.02)[1]))
 cand=list(range(55,80));md=[k for k in cand if speed(k)>=.20]
 assert md and len(md)>3
 med=min(md,key=lambda k:abs(speed(k)-.31))
 harsh=max((k for k in cand if k>med),key=speed)
 assert speed(harsh)>speed(med)+.08
 return {'rest':17+int(z['family'].endswith('b'))*3,'moderate':med,'fast':harsh}
def cases():
 rng=np.random.default_rng(586163);out=[]
 for j,p in enumerate(TYPES):
  for i,route in enumerate(SHAPES):
   evt=events(route)
   for noise in r49.SENSOR:
    if p=='sham0':b=a=0.
    elif p=='shamL':b=a=rng.uniform(.18,.37)
    elif p[:2]=='up':
     b=rng.uniform(0.,.16);a=b+rng.uniform(*((.087,.19) if p.endswith('N') else (.23,.35)))
    else:
     a=0. if i and p.endswith('W') else rng.uniform(.03,.13)
     b=a+rng.uniform(*((.12,.23) if p.endswith('N') else (.32,.415)))
    pair=f'{p}-{i}-{noise}'
    z=dict(pair=pair,plant=p,route=route,noise=noise,nuisance=[rng.uniform(.90,1.14),rng.uniform(.89,1.13),rng.uniform(.040,.064),rng.uniform(.040,.064)],
       before=b,after=a,start_offset=rng.uniform(-1.3,1.3,2).tolist(),cal_seed=int(rng.integers(10**8,2*10**9)),test_seed=int(rng.integers(10**8,2*10**9)))
    for tier,(delay,motion) in STRESS.items():
     if tier!='rep' and i!=j%2:continue
     out.append(dict(z,id=f'r58-{tier}-{pair}',tier=tier,delay_steps=delay,motion=motion,event_step=evt[motion]))
 return sorted(out,key=lambda q:(tuple(STRESS).index(q['tier']),q['id']))
def freeze():
 old=json.loads((S/'lock.json').read_text()); r56_L=P.parent/'r56/run/lock.json'
 assets=old['sha'].copy()
 assets.update({str(f.relative_to(P.parent)):r49.sha(f) for f in (S/'lock.json',r56_L,P/'r58.py',P/'PROTOCOL.md')})
 assert all(r49.sha(P.parent/p)==v for p,v in assets.items())
 x=cases(); assert len(x)==72 and all(0<=c['before']<=.55 and 0<=c['after']<=.55 for c in x)
 return dict(cases=x,sha=assets,checkpoints=old['checkpoints'],limits=LIM.tolist(),sym=[.60,.60],asym=[1.20,.60],integral_gain=24,stress=STRESS)
class Task(r57.Task):
 def reset(self,seed=None,options=None):
  # Controller cannot see the event, case, or truth; only plant simulator reset uses these values.
  if seed is not None:self.rng=np.random.default_rng(seed)
  c=self.c=(options or {}).get('case') or self.records[int(self.rng.integers(len(self.records)))]
  self.e=DirectTorqueEnv(r49.CFG);self.ref=ref_of(c['route'])
  self.x=r54.start(c,self.ref); self.n=r49.tape(c['test_seed'],c['noise'])
  self.e.reset(options=dict(physical_params=r49.phys(c),reference=self.ref,state=self.x,case_id=c['id']))
  self.ys=[self.e.state+self.n[0]];self.us=[];self.delay=c.get('delay_steps',0)
  h=r49.Memory(self.ys[0]);h.latest[:2]=self.fits[c['id']]['fit']
  self.s=r50.Scalar(h);self.ctl=load_controller(r49.CFG,self.e.nominal)
  self.k=0;self.integral=0.;self.last=0.;self.trace=[];self.ev=None
  return self.obs(),{}
 def obs(self):
  self.ctl.nominal=self.s.physical();y=self.ys[max(0,self.k-self.delay)];r=self.ref.at(self.e.time_s)
  self.raw,_=self.ctl.command(y,r);ep=r[0]-y[:2];self.ep=float(ep[1])
  return np.clip(np.r_[ep/.12,(r[1]-y[2:])/.8,r[1]/1.8,r[2]/10.,self.s.latest[4]/.55,self.raw[1]/LIM[1],self.last/LIM[1],self.integral/.20],-10,10).astype(np.float32)
 def step(self,action):
  c=self.c;e=self.e;k=self.k;s=self.s;delta=float(np.clip(action[0],-1.,1.))*.60
  obs_i=max(0,k-self.delay); y=self.ys[obs_i]; z=e.state.copy()
  Mh=model_terms(y[:2],y[2:],s.physical())[0]; intended=np.linalg.solve(Mh,[0.,delta]);m=Mh[:,1]*intended[1]
  scale=axis=room=1.
  if self.mode not in ('sym','asym'):
   req=np.array([0.,delta]);raw=self.raw.copy();raw[1]+=delta
  else:
   req=m
   fn=r56.headroom if self.mode=='sym' else r57.asymmetric
   anchor,scale,axis,room=fn(self.raw,req);raw=anchor+scale*req
  if k==c['event_step']:
   self.ev=dict(k=k,t=e.time_s,z=z.tolist(),ref_qdot=self.ref.at(e.time_s)[1].tolist(),
                ref_qddot=self.ref.at(e.time_s)[2].tolist(),before=e.plant.mp,after=c['after'])
   e.plant=replace(e.plant,mp=c['after']);e._physical_info=asdict(e.plant)
  true_M=model_terms(z[:2],z[2:],e.plant)[0]
  _,_,term,trunc,inf=e.step(raw/LIM)
  self.last=float(inf['torque_nm'][1]);self.us.append(inf['torque_nm'].copy());self.ys.append(e.state+self.n[k+1]);pre=self.integral
  applied=inf['torque_nm']-np.clip(self.raw,-LIM,LIM)
  aw=applied[1] if self.mode in ('sym','asym') else delta
  if not ((raw[1]>=LIM[1] or aw>=.60-1e-10) and self.ep>0 or (raw[1]<=-LIM[1] or aw<=-.60+1e-10) and self.ep<0):
   self.integral=float(np.clip(pre+r55.DT*self.ep,-.20,.20))
  receipt=k-self.delay
  if receipt>=0:s.push(self.us[receipt],self.ys[receipt+1])
  self.k+=1
  if self.capture:
   self.trace.append(dict(r49.row(k,raw,s,term,trunc,inf),base=self.raw.tolist(),delta=delta,integral_before=pre,integral_after=self.integral,measured_error2=self.ep,
     request=req.tolist(),scale=scale,res_limit_scaling=axis,headroom_scaling=room,actual=applied.tolist(),q_meas=y[:2].tolist(),z_pre=z.tolist(),
     inertia_hat=Mh.tolist(),a_original_hat=intended.tolist(),a_delta_hat=np.linalg.solve(Mh,applied).tolist(),a_delta_true=np.linalg.solve(true_M,applied).tolist(),
     obs_i=obs_i,est_i=receipt,est_u=self.us[receipt].tolist() if receipt>=0 else None))
  return self.obs(),0.,term,trunc,{}
def score(env,c,pi):
 m=r55.roll(env,c,pi); t=np.array([v['t'] for v in env.trace]);q=np.rad2deg([v['q'] for v in env.trace]); u=np.array([v['u'] for v in env.trace]); z=np.array([v['z'] for v in env.trace])
 idx=t>=3.80-1e-10
 m.update(finish_band=bool(idx.sum()==11 and np.max(abs(q[idx]))<=.75+1e-12),finish_rms_speed=np.sqrt(np.mean(z[idx,2:]**2,axis=0)).tolist() if idx.any() else None,
          finish_rmse=np.sqrt(np.mean(q[idx]**2,axis=0)).tolist() if idx.any() else None,torque_rms=np.sqrt(np.mean(u**2,axis=0)).tolist(),
          event_ref_speed=float(np.linalg.norm(env.ev['ref_qdot'])) if env.ev else None,event_actual_speed=float(np.linalg.norm(env.ev['z'][2:])) if env.ev else None)
 return m
def fixture(L,ps):
 old=json.loads((S/'lock.json').read_text());x=old['cases']
 x=[next(c for c in x if c['plant']=='dnW' and c['noise']=='stress' and c['route']['family']==f) for f in ('offset-harmonic','gated-sine')]
 fits=json.loads((S/'fits.json').read_text()); e=Task(x,fits,capture=True);ref=r57.Task(x,fits,capture=True)
 count=0
 for c in x:
  for mode in ('raw','sym','asym'):
   e.mode=ref.mode=mode
   s=r55.roll(e,c,ps[55202]);rr=r55.roll(ref,c,ps[55202])
   assert s==rr and e.ev==ref.ev and np.array_equal(e.x,ref.x)
   for a,b in zip(e.trace,ref.trace):
    assert {k:v for k,v in a.items() if k not in ('obs_i','est_i','est_u')}==b
   assert len(e.trace)==len(ref.trace)==200;count+=len(e.trace)
 c=next(c for c in L['cases'] if c['tier']=='harsh')
 ft=r55.calibrate([c]);ne=Task([c],ft,capture=True);ne.mode='zero'
 s=score(ne,c,r55.zero)
 for k,r in enumerate(ne.trace):
  assert r['obs_i']==max(0,k-4); assert r['est_i']==k-4
  if k<4:assert r['est_u'] is None and r['post']==[*ft[c['id']]['fit'],.05,.05,0.]
  else:assert r['est_u']==ne.trace[k-4]['u']
 for c in L['cases']:
  v=np.linalg.norm(ref_of(c['route']).at(c['event_step']*.02)[1])
  assert v==0. if c['motion']=='rest' else v>=.20
 return dict(exact_r57_episodes=6,exact_r57_steps=count,aligned_delay_fixture_steps=len(ne.trace),validated_event_cases=len(L['cases']))
def main():
 t=argparse.ArgumentParser();t.add_argument('stage',choices=['freeze','run']);a=t.parse_args();D.mkdir(exist_ok=True)
 p=D/'lock.json'
 if a.stage=='freeze':
  assert not p.exists()
  r49.save(p,freeze());print('FROZEN',r49.sha(p),flush=True);return
 L=json.loads(p.read_text());assert L==json.loads(json.dumps(freeze())); ps={s:r56.policy(s,L) for s in SEEDS}
 pre=fixture(L,ps);r49.save(D/'preflight.json',pre);print('PREFLIGHT',pre,flush=True)
 x=L['cases']; base={};fits={}
 for c in x:
  pair=c['pair']
  if pair not in base:base[pair]=r55.calibrate([c])[c['id']]
  fits[c['id']]=base[pair]
 r49.save(D/'fits.json',fits)
 out=[]
 e=Task(x,fits,capture=True)
 with gzip.open(D/'traces.jsonl.gz','wt') as f:
  for i,c in enumerate(x,1):
   for mode,p,s in [('zero',r55.zero,None),('integral',r55.gain(24),None)]+[(m,ps[s],s) for m in r57.MODES for s in SEEDS]:
    e.mode=mode; z=score(e,c,p)
    trace=e.trace; a=np.array([v['a_delta_hat'] for v in trace]); b=np.array([v['a_delta_true'] for v in trace]);orig=np.array([v['a_original_hat'] for v in trace]);alpha=np.array([v['scale'] for v in trace])
    n=max(1,np.count_nonzero(abs(orig[:,1])>1e-8));scale=float(np.sum(alpha[abs(orig[:,1])>1e-8])/n)
    diag=dict(model_shoulder_rms=float(np.sqrt(np.mean(a[:,0]**2))),true_shoulder_rms=float(np.sqrt(np.mean(b[:,0]**2))),
      model_elbow_ratio=float(np.linalg.norm(a[:,1])/max(1e-9,np.linalg.norm(orig[:,1]))),
      per_axis_clamped=float(np.mean([v['res_limit_scaling']<1-1e-10 for v in trace])),headroom_clamped=float(np.mean([v['headroom_scaling']<1-1e-10 for v in trace])),
      below_95perc=float(np.mean([v<.95 for v in alpha])),mean_active_gain=scale)
    out.append(dict(case=c,arm=mode,seed=s,score=z,cal=fits[c['id']],diag=diag))
    f.write(json.dumps(dict(id=c['id'],arm=mode,seed=s,x=e.x.tolist(),ev=e.ev,tr=trace),allow_nan=False,separators=(',',':'))+'\n')
   if i%6==0:print('settings',i,'/',len(x),c['tier'],flush=True)
 r49.save(D/'scores.json',out);print('FINISHED',len(out),flush=True)
if __name__=='__main__':main()
