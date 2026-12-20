"""R52: matched common-prefix 2R tip-step diagnostic with explicitly privileged forks."""
import argparse,copy,gzip,hashlib,json
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.controllers import load_controller
import r49,r44,active

P=Path(__file__).resolve().parent
CFG=r49.CFG;LIMIT=r49.LIMIT;DT=.02
ARMS=('Causal','CausalTrueTip','Frozen','FrozenTrueTip','TrueFull')
DELAY=30
EVENTS=(33,44,53)
PLANTS={
 'sham_zero':([.91,1.08,.044,.063],0.,0.),
 'sham_tip':([1.09,.94,.062,.041],.244,.244),
 'up_zero':([1.06,1.02,.051,.056],0.,.338),
 'up_tip':([.95,1.12,.041,.054],.127,.454),
 'down_tip':([1.11,.96,.058,.042],.517,.169),
 'down_zero':([.94,1.03,.057,.046],.389,0.)}
CAL=dict(amp=[[-4.8,3.8],[14.5,-11.8],[1.44,-1.23]],freq=[1,2,3],hold=1.18,duration=2.82)
REFS={'A':dict(amp=[[8.14,-5.17],[9.75,-8.07],[-1.60,1.31]],freq=[1,2,3],hold=1.18,duration=2.82),
      'B':dict(amp=[[7.85,-5.86],[10.45,-8.76],[-1.27,1.22]],freq=[1,2,4],hold=1.22,duration=2.78)}
ANCHOR=[-50.24,64.75]
def case_list():
 rng=np.random.default_rng(520141)
 cases=[]
 for g,(nu,b,a) in PLANTS.items():
  for i,k in enumerate(EVENTS):
   off=rng.uniform(-1.28,1.28,2).tolist()
   for noise in r49.SENSOR:
    seeds=rng.integers(10**8,2*10**9,2).tolist()
    cases.append(dict(id=f'{g}-{i}-{noise}',plant=g,nuisance=nu,before=b,after=a,noise=noise,
          event_step=k,fork_step=k+DELAY,start_offset=off,cal_seed=seeds[0],test_seed=seeds[1],route='AB'[i%2]))
 return cases
class Ref(r49.Ref):
 def __init__(self,calibration=False,key='A'):
  s=CAL if calibration else REFS[key]
  self.a=np.deg2rad(s['amp']);self.anchor=np.deg2rad(ANCHOR)
  self.f=np.array(s['freq']).reshape(-1,1)*2*np.pi
  self.hold=s['hold']; self.duration=s['duration'];self.cal=calibration

def est_digest(e):
 sha=hashlib.sha256()
 for a in ('gram','rhs','states','torques','latest','scale','ridge','nom','lo','hi'):
  x=np.ascontiguousarray(getattr(e,a),dtype='<f8')
  sha.update(a.encode());sha.update(repr(x.shape).encode());sha.update(x.tobytes())
 sha.update(repr((e.w,e.forgetting)).encode())
 return sha.hexdigest()

def select(est,locked,c,m):
 if m in ('Causal','CausalTrueTip'): used=est.latest.copy()
 elif m in ('Frozen','FrozenTrueTip'):used=locked.copy()
 else: used=np.r_[c['nuisance'],c['after']]
 if m in ('CausalTrueTip','FrozenTrueTip'):used[4]=c['after']
 return used

def action(env,est,ctl,ref,n,k,used,learn):
 ctl.nominal=r49.PhysicalParams(.5,.5,*used[:4],9.81,used[4])
 raw,_=ctl.command(env.state+n[k],ref.at(env.time_s))
 _,_,term,trunc,inf=env.step(raw/LIMIT)
 if learn:est.push(inf['torque_nm'],env.state+n[k+1])
 row=r49.row(k,raw,est,term,trunc,inf)
 return dict(**row,used=used.tolist())

def prefix(c,cal,x):
 ref=Ref(key=c['route']);n=r49.tape(c['test_seed'],c['noise'])
 env=DirectTorqueEnv(CFG)
 env.reset(options=dict(physical_params=r49.phys(c),reference=ref,state=x,case_id=c['id']))
 est=copy.deepcopy(cal);est.forgetting=r49.FORGET
 ctl=load_controller(CFG,env.nominal)
 pre=[];ev=None
 for k in range(c['fork_step']):
  if k==c['event_step']:
   ev=dict(k=k,t=env.time_s,z=env.state.tolist(),ref_qdot=ref.at(env.time_s)[1].tolist(),
           ref_qddot=ref.at(env.time_s)[2].tolist(),before=env.plant.mp,after=c['after'])
   env.plant=replace(env.plant,mp=c['after']);env._physical_info=asdict(env.plant)
  a=action(env,est,ctl,ref,n,k,est.latest.copy(),True)
  assert not(a['term'] or a['trunc']),c['id']
  pre.append(a)
 f=dict(k=c['fork_step'],t=env.time_s,z=env.state.tolist(),pre_est=est.latest.tolist(),
        history_sha256=est_digest(est))
 return env,est,n,pre,ev,f

def branch(c,env0,est0,n,m):
 env=copy.deepcopy(env0);est=copy.deepcopy(est0)
 lock=est.latest.copy();h=est_digest(est)
 ref=env.reference;ctl=load_controller(CFG,env.nominal)
 trace=[]
 for k in range(c['fork_step'],200):
  used=select(est,lock,c,m)
  row=action(env,est,ctl,ref,n,k,used,m in ('Causal','CausalTrueTip'))
  trace.append(row)
  if row['term'] or row['trunc']:break
 return trace,h

def metrics(tr,c):
 t=np.array([v['t'] for v in tr]);q=np.rad2deg([v['q'] for v in tr]);u=np.array([v['u'] for v in tr]);dt=np.array([v['dt'] for v in tr])
 elapsed=t-DT*c['fork_step'];te=t-DT*c['event_step']
 window=(elapsed>1e-10)&(elapsed<=1.8+1e-10)
 ok=np.max(abs(q),axis=1)<=.75+1e-12
 rec=None
 for start in np.flatnonzero((te>=.25)&(te<=2.4+1e-12)):
  end=np.searchsorted(te,te[start]+.2-1e-12)
  if end<len(t) and te[end]<=2.4+1e-12 and ok[start:end+1].all():
   rec=float(te[start]);break
 return dict(complete=(tr[-1]['k']==200 and tr[-1]['trunc'] and not tr[-1]['term']),
             reason=tr[-1]['end'],count=len(tr),window_count=int(window.sum()),
             rmse=np.sqrt(np.mean(q[window]**2,axis=0)).tolist(),
             effort=(dt[window]@(u[window]**2)).tolist(),
             peak=np.max(abs(u),axis=0).tolist(),near=np.mean(abs(u)>=.99*LIMIT,axis=0).tolist(),
             recovery_after_event=rec)

def fixture():
 fixtures=[]
 # Separate initial check: causal fork reproduces native R49 with route override.
 c=case_list()[0];r49.Ref=Ref;cal,x,caltrace=r49.calibration(c)
 args=prefix(c,cal,x);tr,h=branch(c,*args[:3],'Causal')
 orig,ev=r49.rollout(c,'Forget',cal,x)
 crop=lambda a:[{k:v for k,v in x.items() if k!='used'} for x in a]
 assert crop(args[3]+tr)==orig
 assert args[5]['history_sha256']==h
 assert len(caltrace)==len(orig)==200
 assert all(np.array_equal(Ref(key=r).at(k*DT)[1],np.zeros(2)) and
            np.array_equal(Ref(key=r).at(k*DT)[2],np.zeros(2)) for r in REFS for k in EVENTS)
 # Force parameter equality, checking that selecting the full state at an anchor does not alter action.
 env,est,n,_,_,_=args
 cc=dict(c,after=est.latest[4],nuisance=est.latest[:4].copy())
 for m in ARMS:
  z=select(est,est.latest,cc,m)
  assert np.array_equal(z,est.latest)
  ct=load_controller(CFG,env.nominal)
  e=copy.deepcopy(env);a=copy.deepcopy(est)
  fixtures.append(action(e,a,ct,e.reference,n,c['fork_step'],z,False)['raw'])
 assert all(x==fixtures[0] for x in fixtures)
 return dict(native_R49_causal_bit_exact=200,identical_when_parameters_coincide=5,zero_ref_rates_at_events=True)

def freeze():
 deps=[P/'r52.py',P/'PROTOCOL.md',Path(r49.__file__),Path(active.__file__),Path(r44.__file__),
       Path(r44.__file__).parent/'identifier_source.py',CFG]
 deps+=sorted((CFG.parent.parent/'src/robot_arm_rl').glob('*.py'))
 return dict(sha={str(f.relative_to(P.parent)):r49.sha(f) for f in deps},cases=case_list(),
             routes=REFS,cal=CAL,anchor=ANCHOR,arms=ARMS,forgetting=r49.FORGET,noise=r49.SENSOR)
def main():
 t=argparse.ArgumentParser()
 t.add_argument('stage',choices=['freeze','run']);stage=t.parse_args().stage
 d=P/'run';d.mkdir(exist_ok=True);p=d/'lock.json'
 if stage=='freeze':
  assert not p.exists()
  r49.save(p,freeze());print('FROZEN',r49.sha(p),flush=True);return
 data=json.loads(p.read_text());assert data==json.loads(json.dumps(freeze()))
 pf=fixture();r49.save(d/'preflight.json',pf);print('PREFLIGHT',pf,flush=True)
 cases=[]
 with gzip.open(d/'traces.jsonl.gz','wt') as f:
  for i,c in enumerate(data['cases'],1):
   cal,x,cr=r49.calibration(c)
   assert len(cr)==200 and cr[-1]['trunc'] and not cr[-1]['term']
   env,est,noise,pre,ev,fork=prefix(c,cal,x)
   assert ev is not None
   row=dict(case=c,event=ev,fork=fork,methods={})
   f.write(json.dumps(dict(role='common',case=c,event=ev,fork=fork,cal=cr,prefix=pre),allow_nan=False,separators=(',',':'))+'\n')
   for m in ARMS:
    tr,h=branch(c,env,est,noise,m)
    assert h==fork['history_sha256']
    row['methods'][m]=metrics(tr,c)
    f.write(json.dumps(dict(role='branch',case_id=c['id'],method=m,history_sha256=h,trace=tr),allow_nan=False,separators=(',',':'))+'\n')
   cases.append(row)
   if i%6==0:print('settings',i,'/',len(data['cases']),flush=True)
 r49.save(d/'cases.json',cases);print('FINISHED',len(cases),len(cases)*len(ARMS),flush=True)
if __name__=='__main__':main()

