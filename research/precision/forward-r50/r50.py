"""One-channel causal tip estimator comparison on freshly frozen episode families."""
import argparse,copy,gzip,hashlib,json
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.controllers import load_controller
import r49,r44,active

P=Path(__file__).resolve().parent
CFG=r49.CFG;LIMIT=r49.LIMIT;FORGET=r49.FORGET
ARMS=('Frozen','Forget','TipOnly')
PLANTS={
 'none_zero':([.96,1.10,.062,.047],0.,0.),
 'none_tip':([1.13,.91,.042,.058],.263,.263),
 'up_zero':([.97,1.03,.047,.061],0.,.287),
 'up_tip':([1.12,.93,.056,.043],.189,.417),
 'down_tip':([.95,1.12,.051,.041],.483,.193),
 'down_zero':([1.06,1.01,.039,.061],.366,0.)}
EVENT_STEPS=(32,42,52)
ANCHOR=[-52.6,66.1]
SHAPES=[dict(amp=[[-3.4,2.9],[13.2,-11.2],[1.35,-1.62]],freq=[1,2,3],hold=1.16,duration=2.84),
        dict(amp=[[10.1,-7.3],[8.8,-7.1],[-1.42,.97]],freq=[1,2,3],hold=1.24,duration=2.76)]

class Ref(r49.Ref):
 def __init__(self,calibration=False):
  s=SHAPES[0 if calibration else 1]
  self.a=np.deg2rad(s['amp']);self.anchor=np.deg2rad(ANCHOR)
  self.f=np.array(s['freq']).reshape(-1,1)*2*np.pi
  self.hold=s['hold']; self.duration=s['duration'];self.cal=calibration

def case_list():
 rng=np.random.default_rng(500781)
 out=[]
 for p,(n,b,a) in PLANTS.items():
  for index,step in enumerate(EVENT_STEPS):
   offset=rng.uniform(-1.25,1.25,2).tolist()
   for noise in r49.SENSOR:
    seeds=rng.integers(10**8,2*10**9,2).tolist()
    out.append(dict(id=f'{p}-{index}-{noise}',plant=p,nuisance=n,before=b,after=a,noise=noise,
        event_step=step,start_offset=offset,cal_seed=seeds[0],test_seed=seeds[1]))
 return out

def tip_given_nuisance(gram,rhs,nom,scale,ridge,locked,lo,hi):
 """Condition the same scaled 5-column objective on calibrated nuisance values."""
 x_n=(locked-nom[:4])/scale[:4]
 den=gram[4,4]+ridge[4]
 assert den>0
 b=rhs[4]-gram[4,:4]@x_n
 return np.r_[locked,np.clip(nom[4]+scale[4]*b/den,lo[4],hi[4])]

class Scalar:
 def __init__(self,cal):
  self.est=copy.deepcopy(cal)
  self.locked=cal.latest[:4].copy()
  self.latest=cal.latest.copy()
 def physical(self):
  return r49.PhysicalParams(.5,.5,*self.latest[:4],9.81,self.latest[4])
 def push(self,u,z):
  a=self.est
  a.states.append(z.copy());a.torques.append(u.copy())
  if len(a.torques)%a.w:return self.latest
  rows=np.array([r44.coeff5(s[:2],s[2:]) for s in a.states[-a.w-1:]])
  Y=rows[-1,0]-rows[0,0]+.02*(rows[1:-1,1].sum(axis=0)+.5*(rows[0,1]+rows[-1,1]))
  U=.02*np.array(a.torques[-a.w:]).sum(axis=0)
  X=Y*a.scale;a.gram=FORGET*a.gram+X.T@X;a.rhs=FORGET*a.rhs+X.T@(U-Y@a.nom)
  self.latest=tip_given_nuisance(a.gram,a.rhs,a.nom,a.scale,a.ridge,self.locked,a.lo,a.hi)
  return self.latest

def test(c,method,cal,state):
 env=DirectTorqueEnv(CFG);ref=Ref();n=r49.tape(c['test_seed'],c['noise'])
 env.reset(options=dict(physical_params=r49.phys(c),reference=ref,state=state,case_id=c['id']))
 if method=='TipOnly':est=Scalar(cal)
 else:
  est=copy.deepcopy(cal);est.forgetting=FORGET if method=='Forget' else 1.
 ctl=load_controller(CFG,env.nominal);tr=[];event=None
 for k in range(200):
  ctl.nominal=est.physical();raw,_=ctl.command(env.state+n[k],ref.at(env.time_s))
  if k==c['event_step']:
   event=dict(t=env.time_s,state=env.state.tolist(),ref_qdot=ref.at(env.time_s)[1].tolist(),
             ref_qddot=ref.at(env.time_s)[2].tolist(),load_before=env.plant.mp,load_after=c['after'],
             estimate_before=est.latest.tolist())
   env.plant=replace(env.plant,mp=c['after']);env._physical_info=asdict(env.plant)
  _,_,term,trunc,inf=env.step(raw/LIMIT)
  if method!='Frozen':est.push(inf['torque_nm'],env.state+n[k+1])
  tr.append(r49.row(k,raw,est,term,trunc,inf))
  if term or trunc:break
 return tr,event

def fixture():
 rng=np.random.default_rng(501038); n=np.r_[r44.NOM,0.];s=np.r_[r44.SCALE,.30];lo=np.r_[r44.LO,0.];hi=np.r_[r44.HIW,1.]
 ridge=np.r_[r44.RIDGE4,.0002]
 for j in range(100):
  X=rng.normal(size=(6,5)); y=rng.normal(size=6);g=X.T@X;b=X.T@y
  locked=rng.uniform(lo[:4],hi[:4]);ans=tip_given_nuisance(g,b,n,s,ridge,locked,lo,hi)
  xx=(ans-n)/s;grad=((g+np.diag(ridge))@xx-b)[4]
  assert np.array_equal(ans[:4],locked)
  if ans[4]==lo[4]: assert grad>=-1e-10
  elif ans[4]==hi[4]:assert grad<=1e-10
  else:assert abs(grad)<1e-10
 c=case_list()[0];r49.Ref=Ref;est,x,h=r49.calibration(c);assert len(h)==200
 for m in ['Frozen','Forget']:
  a=test(c,m,est,x);z=r49.rollout(c,m,est,x);assert a==z
 assert all(np.array_equal(Ref().at(i*.02)[1],np.zeros(2)) and np.array_equal(Ref().at(i*.02)[2],np.zeros(2)) for i in EVENT_STEPS)
 return dict(scalar_conditional_KKT_fixtures=100,exact_R49_controller_fixture_steps=400,
             zero_ref_velocity_and_acceleration_fixture_times=[i*.02 for i in EVENT_STEPS])

def freeze():
 deps=[P/'r50.py',P/'PROTOCOL.md',Path(r49.__file__),Path(active.__file__),Path(r44.__file__),
       Path(r44.__file__).parent/'identifier_source.py',CFG]
 deps+=sorted((CFG.parent.parent/'src/robot_arm_rl').glob('*.py'))
 return dict(sha={str(f.relative_to(P.parent)):r49.sha(f) for f in deps},cases=case_list(),shapes=SHAPES,anchor=ANCHOR,
             arms=ARMS,noise=r49.SENSOR,forgetting=FORGET)

def main():
 a=argparse.ArgumentParser();a.add_argument('stage',choices=['freeze','run']);stage=a.parse_args().stage
 d=P/'run';d.mkdir(exist_ok=True);lock=d/'lock.json'
 if stage=='freeze':
  assert not lock.exists();r49.save(lock,freeze());print('FROZEN',r49.sha(lock),flush=True);return
 data=json.loads(lock.read_text());assert data==json.loads(json.dumps(freeze()))
 pf=fixture();r49.save(d/'preflight.json',pf);print('PREFLIGHT',pf,flush=True)
 cc=[];tt=[]
 with gzip.open(d/'traces.jsonl.gz','wt') as f:
  for i,c in enumerate(data['cases'],1):
   est,x,h=r49.calibration(c)
   cr=dict(kind='calibration',case_id=c['id'],estimate=est.latest.tolist(),state=x.tolist(),metrics=r49.measure(h,0.))
   assert cr['metrics']['complete'],c['id']
   cc.append(cr);f.write(json.dumps({**cr,'trace':h},allow_nan=False,separators=(',',':'))+'\n')
   for m in ARMS:
    tr,ev=test(c,m,est,x)
    rr=dict(kind='test',case_id=c['id'],method=m,event=ev,cal_estimate=est.latest.tolist(),cal_state=x.tolist(),
            metrics=r49.measure(tr,c['event_step']*.02))
    tt.append(rr);f.write(json.dumps({**rr,'trace':tr},allow_nan=False,separators=(',',':'))+'\n')
   if i%6==0:print('settings',i,'/',len(data['cases']),flush=True)
 r49.save(d/'tests.json',tt);r49.save(d/'calibration.json',cc);print('FINISHED',len(tt),len(cc),flush=True)
if __name__=='__main__':main()
