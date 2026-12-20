"""Causal estimator memory under a plant-only simulated tip payload step."""
import argparse,copy,gzip,hashlib,json
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.dynamics import PhysicalParams
from robot_arm_rl.controllers import load_controller
import active,r44

P=Path(__file__).resolve().parent
CFG=P.parent/'r42/pinned/configs/study.json'
LIMIT=np.array([20.,8.])
METHODS=('Frozen','Full','Forget')
FORGET=.88
# Base masses/friction; before and after tip load. All values SI.
PLANTS={
 'none_zero':([1.10,.91,.042,.062],0.,0.),
 'none_tip':([.96,1.05,.060,.042],.318,.318),
 'up_zero':([1.04,.97,.046,.054],0.,.333),
 'up_tip':([.92,1.11,.056,.039],.16,.452),
 'down_tip':([1.08,.96,.039,.061],.477,.178),
 'down_zero':([1.03,.96,.058,.040],.327,0.)}
SENSOR={'mild':[.0005,.0005,.005,.005],'stress':[.002,.002,.025,.025]}
EVENT_STEPS=(35,43,51)
ANCHOR=[-48.7,62.4]
SHAPES=[dict(amp=[[-5.3,4.2],[15.,-12.],[1.7,-1.3]],freq=[1,2,3],hold=1.10,duration=2.90),
        dict(amp=[[8.4,-5.7],[10.5,-8.4],[-1.95,1.24]],freq=[1,2,3],hold=1.2,duration=2.8)]

class Ref:
 def __init__(self,calibration=False):
  s=SHAPES[0 if calibration else 1]
  self.a=np.deg2rad(s['amp']);self.anchor=np.deg2rad(ANCHOR)
  self.f=np.array(s['freq']).reshape(-1,1)*2*np.pi
  self.hold=s['hold']; self.duration=s['duration'];self.cal=calibration
 def at(self,t):
  t0=t if self.cal else t-self.hold
  if t0<=0 or t0>=self.duration:
   return self.anchor.copy(),np.zeros(2),np.zeros(2)
  u=t0/self.duration
  # Quintic phase produces exact zero first and second derivative at both ends.
  p=u**3*(10+u*(-15+6*u)); dp=30*u*u*(1-u)**2/self.duration
  ddp=60*u*(1-u)*(1-2*u)/self.duration**2
  ang=self.f*p
  q=self.anchor+np.sum(self.a*(1-np.cos(ang)),axis=0)
  v=np.sum(self.a*self.f*np.sin(ang)*dp,axis=0)
  a=np.sum(self.a*(self.f**2*np.cos(ang)*dp**2+self.f*np.sin(ang)*ddp),axis=0)
  return q,v,a

class Memory(active.Active):
 def __init__(self,z):
  super().__init__(z,'P5_active');self.forgetting=1.
 def push(self,u,z):
  if self.forgetting!=1. and (len(self.torques)+1)%self.w==0:
   self.gram*=self.forgetting;self.rhs*=self.forgetting
  return super().push(u,z)

def cases():
 rng=np.random.default_rng(490057)
 out=[]
 for p,(n,b,a) in PLANTS.items():
  for index,step in enumerate(EVENT_STEPS):
   offset=rng.uniform(-1.3,1.3,2).tolist()
   for noise in SENSOR:
    seeds=rng.integers(10**8,2*10**9,2).tolist()
    out.append(dict(id=f'{p}-{index}-{noise}',plant=p,nuisance=n,before=b,after=a,noise=noise,
        event_step=step,start_offset=offset,cal_seed=seeds[0],test_seed=seeds[1]))
 return out
def tape(seed,no):return np.random.default_rng(seed).normal(size=(201,4))*SENSOR[no]
def phys(c):return PhysicalParams(.5,.5,*c['nuisance'],9.81,c['before'])
def save(f,x):f.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()

def calibration(c):
 e=DirectTorqueEnv(CFG);ref=Ref(True);n=tape(c['cal_seed'],c['noise'])
 e.reset(options=dict(physical_params=phys(c),reference=ref,start_offset_deg=c['start_offset'],case_id=c['id']+'-cal'))
 est=Memory(e.state+n[0]);ctl=load_controller(CFG,e.nominal);rr=[]
 for k in range(200):
  ctl.nominal=est.physical();raw,_=ctl.command(e.state+n[k],ref.at(e.time_s))
  _,_,term,trunc,inf=e.step(raw/LIMIT);est.push(inf['torque_nm'],e.state+n[k+1]);rr.append(row(k,raw,est,term,trunc,inf))
  if term or trunc:break
 return est,e.state.copy(),rr

def row(k,raw,est,term,trunc,inf):
 return dict(k=k+1,t=inf['time_s'],dt=inf['time_s']-inf['time_before_s'],u=inf['torque_nm'].tolist(),raw=raw.tolist(),
  q=inf['q_error_rad'].tolist(),z=inf['state_after'].tolist(),post=est.latest.tolist(),term=term,trunc=trunc,end=inf['end_reason'])

def rollout(c,method,cal,state):
 env=DirectTorqueEnv(CFG);ref=Ref();n=tape(c['test_seed'],c['noise'])
 env.reset(options=dict(physical_params=phys(c),reference=ref,state=state,case_id=c['id']))
 est=copy.deepcopy(cal);est.forgetting=FORGET if method=='Forget' else 1.
 ctl=load_controller(CFG,env.nominal);tr=[];event=None
 for k in range(200):
  ctl.nominal=est.physical()
  raw,_=ctl.command(env.state+n[k],ref.at(env.time_s))
  if k==c['event_step']:
   event=dict(t=env.time_s,state=env.state.tolist(),ref_qdot=ref.at(env.time_s)[1].tolist(),
             ref_qddot=ref.at(env.time_s)[2].tolist(),load_before=env.plant.mp,load_after=c['after'],
             estimate_before=est.latest.tolist())
   # Only this simulator operation sees the event or true mass. No state/reset/order change.
   env.plant=replace(env.plant,mp=c['after']);env._physical_info=asdict(env.plant)
  _,_,term,trunc,inf=env.step(raw/LIMIT)
  if method!='Frozen':est.push(inf['torque_nm'],env.state+n[k+1])
  tr.append(row(k,raw,est,term,trunc,inf))
  if term or trunc:break
 return tr,event

def measure(tr,t0):
 e=np.rad2deg(np.array([r['q'] for r in tr]));u=np.array([r['u'] for r in tr]);dt=np.array([r['dt'] for r in tr])
 t=np.array([r['t'] for r in tr])-t0
 def rm(mask):
  return np.sqrt(np.mean(e[mask]**2,axis=0)).tolist() if np.any(mask) else None
 ok=(np.max(abs(e),axis=1)<=.75+1e-12)
 recovery=None
 for i in np.flatnonzero((t>=.25)&(t<=2.4)):
  j=np.searchsorted(t,t[i]+.2-1e-12)
  if j<len(t) and t[j]<=2.4+1e-12 and ok[i:j+1].all():
   recovery=float(t[i]);break
 return dict(complete=len(tr)==200 and tr[-1]['trunc'] and not tr[-1]['term'],steps=len(tr),end=tr[-1]['end'],
  early=rm((t>1e-9)&(t<=.5+1e-9)),late=rm((t>1.+1e-9)&(t<=2.4+1e-9)),pre=rm(t<=1e-9),
  rmse=rm(np.ones(len(t),dtype=bool)),effort=(dt@(u**2)).tolist(),near=np.mean(abs(u)>=.99*LIMIT,axis=0).tolist(),
  peak=np.max(abs(u),axis=0).tolist(),recovery=recovery,recovery_censored=recovery is None,
  last_tip=tr[-1]['post'][-1])

def preflight():
 c=cases()[0];est,initial,history=calibration(c);assert len(history)==200
 r,event=rollout(c,'Frozen',est,initial);assert len(r)==200 and c['before']==c['after']
 e=DirectTorqueEnv(CFG);rf=Ref();e.reset(options=dict(physical_params=phys(c),reference=rf,state=initial,case_id=c['id']))
 ctl=load_controller(CFG,est.physical());n=tape(c['test_seed'],c['noise'])
 fixture=[]
 for i in range(200):
  raw,_=ctl.command(e.state+n[i],rf.at(e.time_s));_,_,term,trunc,inf=e.step(raw/LIMIT);fixture.append(row(i,raw,est,term,trunc,inf))
 assert fixture==r and np.array_equal(event['state'],r[c['event_step']-1]['z'])
 assert all(np.array_equal(Ref().at(i*.02)[1],np.zeros(2)) for i in EVENT_STEPS)
 assert all(np.array_equal(Ref().at(i*.02)[2],np.zeros(2)) for i in EVENT_STEPS)
 unchanged=Memory(initial);oned=Memory(initial)
 for i in range(20):
  u=np.array([.3,-.08])*i;z=initial+np.float64(i)*np.array([.01,-.02,.04,-.05])
  orig=unchanged.push(u,z);new=oned.push(u,z);assert np.array_equal(orig,new)
 return dict(noop_switch_unchanged_native_steps=200,original_active_estimator_used=True,
    zero_reference_rates_and_acceleration_at_all_switch_times=True,
    initial_reference_handoff_velocity=r44.np.zeros(2).tolist())

def freeze():
 deps=[P/'r49.py',P/'PROTOCOL.md',Path(active.__file__),Path(r44.__file__),Path(r44.__file__).parent/'identifier_source.py',CFG]
 deps+=sorted((CFG.parent.parent/'src/robot_arm_rl').glob('*.py'))
 return dict(sha={str(f.relative_to(P.parent)):sha(f) for f in deps},cases=cases(),shapes=SHAPES,anchor=ANCHOR,
             arms=METHODS,noise=SENSOR,forgetting=FORGET)

def main():
 a=argparse.ArgumentParser();a.add_argument('stage',choices=['freeze','run']);stage=a.parse_args().stage
 d=P/'run';d.mkdir(exist_ok=True);lock=d/'lock.json'
 if stage=='freeze':
  assert not lock.exists();save(lock,freeze());print('FROZEN',sha(lock),flush=True);return
 data=json.loads(lock.read_text());assert data==json.loads(json.dumps(freeze()))
 pf=preflight();save(d/'preflight.json',pf);print('PREFLIGHT',pf,flush=True)
 cc=[];tt=[]
 with gzip.open(d/'traces.jsonl.gz','wt') as f:
  for i,c in enumerate(data['cases'],1):
   est,x,h=calibration(c)
   cr=dict(kind='calibration',case_id=c['id'],estimate=est.latest.tolist(),state=x.tolist(),metrics=measure(h,0.))
   assert cr['metrics']['complete'],c['id']
   cc.append(cr);f.write(json.dumps({**cr,'trace':h},allow_nan=False,separators=(',',':'))+'\n')
   for m in METHODS:
    tr,ev=rollout(c,m,est,x)
    rec=dict(kind='test',case_id=c['id'],method=m,event=ev,cal_estimate=est.latest.tolist(),
      cal_state=x.tolist(),metrics=measure(tr,c['event_step']*.02))
    tt.append(rec);f.write(json.dumps({**rec,'trace':tr},allow_nan=False,separators=(',',':'))+'\n')
   if i%6==0:print('settings',i,'/',len(data['cases']),flush=True)
 save(d/'tests.json',tt);save(d/'calibration.json',cc);print('FINISHED',len(tt),len(cc),flush=True)
if __name__=='__main__':main()
