"""R53: two-factor diagnostic injection of true nuisance groups after the same-state fork."""
import argparse,copy,gzip,json
from pathlib import Path
import numpy as np
from robot_arm_rl.controllers import load_controller
import r49,r52,r44,active

P=Path(__file__).resolve().parent
CFG=r52.CFG
ARMS=('E_E','T_E','E_T','T_T')
PLANTS={
 'sham_zero':([.93,1.14,.043,.059],0.,0.),
 'sham_tip':([1.13,.92,.061,.041],.296,.296),
 'up_zero':([1.02,1.08,.044,.058],0.,.367),
 'up_tip':([.94,1.14,.052,.045],.164,.482),
 'down_tip':([1.11,.88,.059,.041],.498,.159),
 'down_zero':([.94,1.06,.051,.056],.379,0.)}
EVENTS=(34,50)
ANCHOR=[-51.2,63.8]
CAL=dict(amp=[[-4.7,3.55],[13.84,-11.20],[1.24,-1.19]],freq=[1,2,3],hold=1.16,duration=2.84)
REFS={'A':dict(amp=[[8.33,-5.27],[9.27,-8.71],[-1.42,1.05]],freq=[1,2,3],hold=1.16,duration=2.84),
      'B':dict(amp=[[7.35,-5.96],[10.28,-8.12],[-1.44,.95]],freq=[1,2,4],hold=1.20,duration=2.80)}
class Ref(r49.Ref):
 def __init__(self,calibration=False,key='A'):
  s=CAL if calibration else REFS[key]
  self.a=np.deg2rad(s['amp']);self.anchor=np.deg2rad(ANCHOR)
  self.f=np.array(s['freq']).reshape(-1,1)*2*np.pi
  self.hold=s['hold']; self.duration=s['duration'];self.cal=calibration

def cases():
 rng=np.random.default_rng(530445);rr=[]
 for g,(nu,b,a) in PLANTS.items():
  for j,k in enumerate(EVENTS):
   off=rng.uniform(-1.3,1.3,2).tolist()
   for n in r49.SENSOR:
    seeds=rng.integers(10**8,2*10**9,2).tolist()
    rr.append(dict(id=f'{g}-{j}-{n}',plant=g,nuisance=nu,before=b,after=a,noise=n,
        event_step=k,fork_step=k+r52.DELAY,route='AB'[j],start_offset=off,cal_seed=seeds[0],test_seed=seeds[1]))
 return rr
def physical(c,locked,arm):
 p=locked.copy();p[4]=c['after']
 if arm[0]=='T':p[:2]=c['nuisance'][:2]
 if arm[2]=='T':p[2:4]=c['nuisance'][2:4]
 return p
def branch(c,env0,est0,tape,arm):
 e=copy.deepcopy(env0);h=copy.deepcopy(est0);seal=r52.est_digest(h)
 q=physical(c,h.latest,arm);ctl=load_controller(CFG,e.nominal);tr=[]
 for k in range(c['fork_step'],200):
  row=r52.action(e,h,ctl,e.reference,tape,k,q,False)
  tr.append(row)
  if row['term'] or row['trunc']:break
 assert r52.est_digest(h)==seal
 return tr,seal
def metrics(tr,c):
 r=r52.metrics(tr,c)
 t=np.array([v['t'] for v in tr]);q=np.rad2deg(np.array([v['q'] for v in tr]))
 ok=(np.max(np.abs(q),axis=1)<=.75+1e-12)
 elapsed=t-r52.DT*c['fork_step']
 tail=(elapsed>1.2+1e-10)&(elapsed<=1.8+1e-10)
 # Sustained final means both joints within tolerance on the entire final .20s inclusive
 # of both sampled endpoints, no extrapolation and no truncated tail success.
 last=(elapsed>=1.6-1e-10)&(elapsed<=1.8+1e-10)
 assert not last.any() or last.sum()<=11
 return dict(**r,tail_occupancy=float(ok[tail].mean()) if tail.any() else None,
             tail_rmse=np.sqrt(np.mean(q[tail]**2,axis=0)).tolist() if tail.any() else None,
             sustained_final=bool(last.sum()==11 and ok[last].all()))
def fixture():
 r49.Ref=r52.Ref
 c=r52.case_list()[0];cal,x,caltrace=r49.calibration(c)
 args=r52.prefix(c,cal,x);total=0
 for a,m in [('E_E','FrozenTrueTip'),('T_T','TrueFull')]:
  s=branch(c,*args[:3],a);v=r52.branch(c,*args[:3],m)
  assert s==v
  total+=len(s[0])
 # Check both mixed corners independently use each group once, regardless of condition identity.
 e=np.array([1.2,1.1,.033,.039,.2])
 c=dict(nuisance=[.8,.9,.09,.11],after=.42)
 assert np.array_equal(physical(c,e,'T_E'),[.8,.9,.033,.039,.42])
 assert np.array_equal(physical(c,e,'E_T'),[1.2,1.1,.09,.11,.42])
 assert all(np.array_equal(Ref(key=r).at(k*.02)[1],np.zeros(2)) and
            np.array_equal(Ref(key=r).at(k*.02)[2],np.zeros(2)) for r in REFS for k in EVENTS)
 return dict(bit_exact_R52_endpoint_branches_steps=total,matched_mixed_corner_parameter_checks=2,
             zero_ref_rates_at_events=True)
def freeze():
 deps=[P/'r53.py',P/'PROTOCOL.md',Path(r52.__file__),Path(r49.__file__),Path(active.__file__),Path(r44.__file__),
       Path(r44.__file__).parent/'identifier_source.py',CFG]
 deps+=sorted((CFG.parent.parent/'src/robot_arm_rl').glob('*.py'))
 return dict(sha={str(f.relative_to(P.parent)):r49.sha(f) for f in deps},cases=cases(),
             routes=REFS,cal=CAL,anchor=ANCHOR,arms=ARMS,forgetting=r49.FORGET,noise=r49.SENSOR)

def main():
 t=argparse.ArgumentParser();t.add_argument('stage',choices=['freeze','run']);stage=t.parse_args().stage
 d=P/'run';d.mkdir(exist_ok=True);p=d/'lock.json'
 if stage=='freeze':
  assert not p.exists()
  r49.save(p,freeze());print('FROZEN',r49.sha(p),flush=True);return
 data=json.loads(p.read_text());assert data==json.loads(json.dumps(freeze()))
 pf=fixture();r49.save(d/'preflight.json',pf);print('PREFLIGHT',pf,flush=True)
 r49.Ref=r52.Ref=Ref
 out=[]
 with gzip.open(d/'traces.jsonl.gz','wt') as f:
  for i,c in enumerate(data['cases'],1):
   cal,x,cr=r49.calibration(c);assert len(cr)==200 and cr[-1]['trunc'] and not cr[-1]['term']
   env,est,noise,pre,ev,fork=r52.prefix(c,cal,x);assert ev is not None
   row=dict(case=c,event=ev,fork=fork,methods={})
   f.write(json.dumps(dict(role='common',case=c,event=ev,fork=fork,cal=cr,prefix=pre),allow_nan=False,separators=(',',':'))+'\n')
   for m in ARMS:
    tr,seal=branch(c,env,est,noise,m);assert seal==fork['history_sha256']
    row['methods'][m]=metrics(tr,c)
    f.write(json.dumps(dict(role='branch',case_id=c['id'],method=m,history_sha256=seal,trace=tr),allow_nan=False,separators=(',',':'))+'\n')
   out.append(row)
   if i%6==0:print('settings',i,'/',len(data['cases']),flush=True)
 r49.save(d/'cases.json',out);print('FINISHED',len(out),len(out)*len(ARMS),flush=True)
if __name__=='__main__':main()

