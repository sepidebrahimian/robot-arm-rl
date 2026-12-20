import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import argparse,gzip,json
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
import r49,r50,r54,r55,r56,r57,r58,r59
from r58 import ref_of
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.controllers import load_controller
from robot_arm_rl.dynamics import model_terms
P=Path(__file__).resolve().parent
D=P/'run'; S=P.parent/'r57'/'run'; SEEDS=r55.SEEDS; LIM=r56.LIM
INTERFACES=('guard','stale','cv')
SHAPES=(
 dict(family='blend-e',amp=[[8.51,-5.7],[5.87,-4.11],[.88,-1.02]],freq=[1,2,5],hold=.47,duration=3.53,
      anchor=[-46.4,64.7],blend=dict(amp=[[-4.7,2.88],[2.76,-1.64],[.47,-.42]],freq=[1,3,4],hold=.47,duration=3.53)),
 dict(family='blend-f',amp=[[6.78,-7.21],[-3.13,5.63],[.95,-.66]],freq=[1,2,4],hold=.46,duration=3.54,
      anchor=[-53.6,58.8],blend=dict(amp=[[-4.52,2.48],[2.69,-1.51],[.44,-.31]],freq=[1,2,5],hold=.46,duration=3.54)))
TYPES=('sham0','shamL','upN','upW','dnN','dnW')
def cases():
 rng=np.random.default_rng(600623);out=[]
 for p in TYPES:
  for i,route in enumerate(SHAPES):
   ref=ref_of(route); speeds={k:float(np.linalg.norm(ref.at(k*.02)[1])) for k in range(52,80)}
   moved=min((k for k in speeds if speeds[k]>=.2),key=lambda k:abs(speeds[k]-.32))
   for noise in r49.SENSOR:
    if p=='sham0':b=a=0.
    elif p=='shamL':b=a=rng.uniform(.16,.39)
    elif p.startswith('up'):
     b=rng.uniform(.02,.17);a=b+rng.uniform(*((.087,.19) if p.endswith('N') else (.23,.35)))
    else:
     a=0. if i and p.endswith('W') else rng.uniform(.03,.13);b=a+rng.uniform(*((.11,.22) if p.endswith('N') else (.31,.415)))
    pair=f'{p}-{i}-{noise}'
    z=dict(pair=pair,plant=p,route=route,noise=noise,nuisance=[rng.uniform(.90,1.14),rng.uniform(.89,1.13),rng.uniform(.040,.064),rng.uniform(.040,.064)],
       before=b,after=a,start_offset=rng.uniform(-1.3,1.3,2).tolist(),cal_seed=int(rng.integers(10**8,2*10**9)),test_seed=int(rng.integers(10**8,2*10**9)))
    for tier,k in (('rest',17+3*i),('moving',moved)):
     out.append(dict(z,id=f'r60-{tier}-{pair}',tier=tier,motion=tier,event_step=k))
 return sorted(out,key=lambda q:(q['tier']=='moving',q['id']))
def freeze():
 old=json.loads((S/'lock.json').read_text()); assets=old['sha'].copy()
 for j in ('r58','r59'):
  old_dir=P.parent/j
  d=json.loads((old_dir/'run/lock.json').read_text())
  assets.update(d['sha']); assets[str((old_dir/'run/lock.json').relative_to(P.parent))]=r49.sha(old_dir/'run/lock.json')
 assets.update({str(f.relative_to(P.parent)):r49.sha(f) for f in (S/'lock.json',P/'r60.py',P/'PROTOCOL.md')})
 assert all(r49.sha(P.parent/p)==v for p,v in assets.items())
 x=cases(); assert len(x)==48 and all(0<=c['before']<=.55 and 0<=c['after']<=.55 for c in x)
 return dict(cases=x,sha=assets,checkpoints=old['checkpoints'],limits=LIM.tolist(),sym=[.60,.60],asym=[1.20,.60],integral_gain=24,interfaces=INTERFACES)
class Task(r57.Task):
 def reset(self,seed=None,options=None):
  # Controller cannot see the event, case, or truth; only plant simulator reset uses these values.
  if seed is not None:self.rng=np.random.default_rng(seed)
  c=self.c=(options or {}).get('case') or self.records[int(self.rng.integers(len(self.records)))]
  self.e=DirectTorqueEnv(r49.CFG);self.ref=ref_of(c['route'])
  self.x=r54.start(c,self.ref); self.n=r49.tape(c['test_seed'],c['noise'])
  self.e.reset(options=dict(physical_params=r49.phys(c),reference=self.ref,state=self.x,case_id=c['id']))
  self.ys=[self.e.state+self.n[0]];self.us=[];self.delay=0 if self.interface=='guard' else 2
  h=r49.Memory(self.ys[0]);h.latest[:2]=self.fits[c['id']]['fit']
  self.s=r50.Scalar(h);self.ctl=load_controller(r49.CFG,self.e.nominal)
  self.k=0;self.integral=0.;self.last=0.;self.trace=[];self.ev=None
  return self.obs(),{}
 def source(self,k):
  j=max(0,k-self.delay); y=self.ys[j]
  return j,y,r59.predict(y,self.us,k,j,'Velocity' if self.interface=='cv' else 'Stale',self.s.physical())
 def obs(self):
  self.ctl.nominal=self.s.physical();_,_,y=self.source(self.k);r=self.ref.at(self.e.time_s)
  self.raw,_=self.ctl.command(y,r);ep=r[0]-y[:2];self.ep=float(ep[1])
  return np.clip(np.r_[ep/.12,(r[1]-y[2:])/.8,r[1]/1.8,r[2]/10.,self.s.latest[4]/.55,self.raw[1]/LIM[1],self.last/LIM[1],self.integral/.20],-10,10).astype(np.float32)
 def step(self,action):
  c=self.c;e=self.e;k=self.k;s=self.s;delta=float(np.clip(action[0],-1.,1.))*.60
  obs_i,raw_sample,y=self.source(k); z=e.state.copy()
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
     obs_i=obs_i,est_i=receipt,est_u=self.us[receipt].tolist() if receipt>=0 else None,raw_sample=raw_sample.tolist(),pred=y.tolist()))
  return self.obs(),0.,term,trunc,{}
def score(env,c,pi):
 m=r55.roll(env,c,pi); t=np.array([v['t'] for v in env.trace]);q=np.rad2deg([v['q'] for v in env.trace]); u=np.array([v['u'] for v in env.trace]); z=np.array([v['z'] for v in env.trace])
 idx=t>=3.80-1e-10
 m.update(finish_band=bool(idx.sum()==11 and np.max(abs(q[idx]))<=.75+1e-12),finish_rms_speed=np.sqrt(np.mean(z[idx,2:]**2,axis=0)).tolist() if idx.any() else None,
          finish_rmse=np.sqrt(np.mean(q[idx]**2,axis=0)).tolist() if idx.any() else None,torque_rms=np.sqrt(np.mean(u**2,axis=0)).tolist(),
          event_ref_speed=float(np.linalg.norm(env.ev['ref_qdot'])) if env.ev else None,event_actual_speed=float(np.linalg.norm(env.ev['z'][2:])) if env.ev else None)
 return m
def fixture(L,ps):
 O=P.parent/'r58'/'run'; old=json.loads((O/'lock.json').read_text());fs=json.loads((O/'fits.json').read_text());count={}
 for it,tier in (('guard','rep'),('stale','combined')):
  x=[next(c for c in old['cases'] if c['tier']==tier and c['plant']=='dnW' and c['noise']=='stress')]
  c=x[0]; a=Task(x,fs,capture=True);b=r58.Task(x,fs,capture=True);a.interface=it
  for mode,pi in (('zero',r55.zero),('integral',r55.gain(24)),('asym',ps[55202])):
   a.mode=b.mode=mode; v=score(a,c,pi);w=r58.score(b,c,pi)
   assert v==w and a.ev==b.ev and np.array_equal(a.x,b.x)
   for va,vb in zip(a.trace,b.trace):
    assert {k:v for k,v in va.items() if k not in ('raw_sample','pred')}==vb
   count[it]=count.get(it,0)+len(a.trace)
 old2=json.loads((P.parent/'r59/run/lock.json').read_text())
 for m in ('rest','moderate'):
  c=next(c for c in old2['cases'] if c['motion']==m and c['plant']=='upW' and c['noise']=='stress')
  f=r55.calibrate([c]);tr,ev,x=r59.roll(c,f[c['id']]['fit'],'Velocity')
  a=Task([c],f,capture=True);a.interface='cv';a.mode='zero';v=score(a,c,r55.zero)
  assert len(tr)==len(a.trace)==200 and ev==a.ev and np.array_equal(x,a.x)
  assert [{k:z[k] for k in tr[0] if k!='pred_phys'} for z in tr]==[{k:z[k] for k in tr[0] if k!='pred_phys'} for z in a.trace]
  count['native_cv']=count.get('native_cv',0)+len(tr)
  for k in range(2):
   yy=np.array([.56,-.11,.19,-.30]);assert np.array_equal(r59.predict(yy,[],k,k,'Velocity',None),yy)
 for c in L['cases']:
  v=np.linalg.norm(ref_of(c['route']).at(c['event_step']*.02)[1])
  assert v==0. if c['motion']=='rest' else v>=.2
 return dict(exact_trace_steps=count,motion_cases_checked=len(L['cases']),zero_age_CV_equals_identity=True)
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
   for it in INTERFACES:
    e.interface=it
    for mode,p,s in [('zero',r55.zero,None),('integral',r55.gain(24),None)]+[('asym',ps[s],s) for s in SEEDS]:
     e.mode=mode; z=score(e,c,p)
     trace=e.trace;t=np.array([v['t'] for v in trace])-c['event_step']*.02;e_deg=np.abs(np.rad2deg([v['q'] for v in trace])); early=(t>1e-9)&(t<=.5+1e-9)
     z['early_error_peak']=np.max(e_deg[early],axis=0).tolist() if early.any() else None
     z['prediction_q_rmse']=np.sqrt(np.mean(np.rad2deg(np.array([v['pred'][:2] for v in trace])-np.array([v['z_pre'][:2] for v in trace]))**2,axis=0)).tolist()
     out.append(dict(case=c,interface=it,arm=mode,seed=s,score=z,cal=fits[c['id']]))
     f.write(json.dumps(dict(id=c['id'],interface=it,arm=mode,seed=s,x=e.x.tolist(),ev=e.ev,tr=trace),allow_nan=False,separators=(',',':'))+'\n')
   if i%6==0:print('settings',i,'/',len(x),c['tier'],flush=True)
 r49.save(D/'scores.json',out);print('FINISHED',len(out),flush=True)
if __name__=='__main__':main()
