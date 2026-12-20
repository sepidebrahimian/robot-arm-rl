"""R54: equal-sample calibration intervention, held-out torque prediction, variable-load carryover."""
import argparse,copy,gzip,json
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.controllers import load_controller
import r49,r44,active,r50

P=Path(__file__).resolve().parent
CFG=r49.CFG;DT=.02
ARMS=('Standard','Rich')
ANCHOR=[-49.93,63.41]
CALS={'Standard':dict(amp=[[17.5,-13.6],[1.75,-1.15]],freq=[1,2],hold=0,duration=4),
      'Rich':dict(amp=[[15.2,-11.6],[4.12,-4.75],[-1.42,1.93],[.74,-.98]],freq=[1,2,3,4],hold=0,duration=4)}
PROBE=dict(amp=[[-4.75,3.54],[13.2,-11.6],[1.28,-1.05]],freq=[1,2,3],hold=0,duration=4)
DOWN={'X':dict(amp=[[7.71,-5.27],[9.40,-8.32],[-1.48,1.19]],freq=[1,2,3],hold=1.20,duration=2.80),
      'Y':dict(amp=[[8.17,-6.02],[10.37,-8.52],[-1.31,.86]],freq=[1,2,4],hold=1.24,duration=2.76)}
PLANTS={
 'sham_zero':([.91,1.14,.043,.059],0.,0.),
 'sham_tip':([1.13,.91,.059,.044],.276,.276),
 'up_zero':([.96,1.09,.043,.058],0.,.327),
 'up_tip':([1.07,.91,.058,.042],.172,.456),
 'down_tip':([1.13,.91,.057,.044],.507,.176),
 'down_zero':([.92,1.08,.044,.058],.396,0.)}
EVENTS=(36,52)
SCORE_RANGE=(1.0,2.4)
class Ref(r49.Ref):
 def __init__(self,s):
  self.a=np.deg2rad(s['amp']);self.anchor=np.deg2rad(ANCHOR)
  self.f=np.array(s['freq']).reshape(-1,1)*2*np.pi
  self.hold=s['hold']; self.duration=s['duration'];self.cal=s['hold']==0
def cases():
 rng=np.random.default_rng(540892);rr=[]
 for g,(nu,b,a) in PLANTS.items():
  for j,k in enumerate(EVENTS):
   off=rng.uniform(-1.3,1.3,2).tolist()
   for n in r49.SENSOR:
    seeds=rng.integers(10**8,2*10**9,3).tolist()
    rr.append(dict(id=f'{g}-{j}-{n}',plant=g,nuisance=nu,before=b,after=a,noise=n,
        event_step=k,route='XY'[j],start_offset=off,cal_seed=seeds[0],probe_seed=seeds[1],test_seed=seeds[2]))
 return rr
def start(c,ref):
 return np.r_[ref.at(0)[0]+np.deg2rad(c['start_offset']),0.,0.]

def windows(trace,x,n):
 z=np.append(np.array([x]),[r['z'] for r in trace],axis=0)+n[:len(trace)+1]
 ts=np.array([r['u'] for r in trace])
 rr=[]
 for i in range(0,len(trace)-4,5):
  co=np.array([r44.coeff5(w[:2],w[2:]) for w in z[i:i+6]])
  y=co[-1,0]-co[0,0]+DT*(co[1:-1,1].sum(axis=0)+.5*(co[0,1]+co[-1,1]))
  uu=DT*ts[i:i+5].sum(axis=0)
  rr.append((y,uu))
 return rr
def conditioning(w,scale):
 y=np.array([a for a,_ in w]).reshape(-1,5)
 x=y*scale
 s=np.linalg.svd(x,compute_uv=False)
 # Nuisance includes tip and two frictions. Project out their subspace to describe link-only sensitivity.
 Q=np.linalg.qr(x[:,2:],mode='reduced')[0]
 conditional=x[:,:2]-Q@(Q.T@x[:,:2])
 cs=np.linalg.svd(conditional,compute_uv=False)
 return dict(scaled_smin=float(s[-1]),scaled_condition=float(s[0]/s[-1]),
             link_conditional_smin=float(cs[-1]),link_conditional_condition=float(cs[0]/cs[-1]))
def calibrate(c,shape,seed):
 e=DirectTorqueEnv(CFG);ref=Ref(shape);x=start(c,ref);n=r49.tape(seed,c['noise'])
 e.reset(options=dict(physical_params=r49.phys(c),reference=ref,state=x,case_id=c['id']))
 est=r49.Memory(e.state+n[0]);ctl=load_controller(CFG,e.nominal);tr=[]
 for k in range(200):
  ctl.nominal=est.physical();raw,_=ctl.command(e.state+n[k],ref.at(e.time_s))
  _,_,term,trunc,inf=e.step(raw/r49.LIMIT)
  est.push(inf['torque_nm'],e.state+n[k+1]);tr.append(r49.row(k,raw,est,term,trunc,inf))
  if term or trunc:break
 return est.latest.copy(),tr,x,n,est.scale.copy()

def prediction(w,p):
 # Each window returns impulse divided by .10s = held-out mean torque residual.
 z=np.array([(A@p-u)/.10 for A,u in w])
 return np.sqrt(np.mean(z**2,axis=0)).tolist()
def test(c,links):
 e=DirectTorqueEnv(CFG);ref=Ref(DOWN[c['route']]);x=start(c,ref);n=r49.tape(c['test_seed'],c['noise'])
 e.reset(options=dict(physical_params=r49.phys(c),reference=ref,state=x,case_id=c['id']))
 h=r49.Memory(e.state+n[0]);h.latest[:2]=links
 scale=h.scale;gram_at_start=np.linalg.norm(h.gram);rhs_at_start=np.linalg.norm(h.rhs)
 assert gram_at_start==rhs_at_start==0 and len(h.torques)==0
 s=r50.Scalar(h)
 assert np.array_equal(s.latest,[links[0],links[1],.05,.05,0.]) and np.array_equal(s.latest,s.est.latest)
 ctl=load_controller(CFG,e.nominal);tr=[];ev=None
 for k in range(200):
  ctl.nominal=s.physical();raw,_=ctl.command(e.state+n[k],ref.at(e.time_s))
  if k==c['event_step']:
   ev=dict(k=k,t=e.time_s,z=e.state.tolist(),ref_qdot=ref.at(e.time_s)[1].tolist(),
             ref_qddot=ref.at(e.time_s)[2].tolist(),before=e.plant.mp,after=c['after'])
   e.plant=replace(e.plant,mp=c['after']);e._physical_info=asdict(e.plant)
  _,_,term,trunc,inf=e.step(raw/r49.LIMIT)
  s.push(inf['torque_nm'],e.state+n[k+1]);tr.append(r49.row(k,raw,s,term,trunc,inf))
  if term or trunc:break
 return tr,ev,x
def score(tr,c):
 r=r49.measure(tr,c['event_step']*DT)
 a=np.array([z['t'] for z in tr])-c['event_step']*DT;e=np.rad2deg([z['q'] for z in tr])
 both=np.max(abs(e),axis=1)<=.75+1e-12
 mask=(a>1.0+1e-10)&(a<=2.4+1e-10)
 tail=(a>1.8+1e-10)&(a<=2.4+1e-10);final=(a>=2.2-1e-10)&(a<=2.4+1e-10)
 return dict(**r,tail_occupancy=float(both[tail].mean()) if tail.any() else None,
             tail_rmse=np.sqrt(np.mean(e[tail]**2,axis=0)).tolist() if tail.any() else None,
             sustained=bool(final.sum()==11 and both[final].all()))
def fixture():
 for rr in [*CALS.values(),PROBE,*DOWN.values()]:
  r=Ref(rr)
  for t in (0.,4.):assert np.array_equal(r.at(t)[1],np.zeros(2)) and np.array_equal(r.at(t)[2],np.zeros(2))
 assert all(np.array_equal(Ref(q).at(.02*k)[1],np.zeros(2)) for q in DOWN.values() for k in EVENTS)
 c=cases()[0]
 a,e,x=test(c,[1.11,.94])
 assert len(a)==200 and np.array_equal(a[0]['post'],[1.11,.94,.05,.05,0.])
 assert all(v['post'][:4]==[1.11,.94,.05,.05] for v in a)
 return dict(reset_transfers_only_two_link_masses_steps=len(a),native_reference_holds_checked=True,
             equal_calibration_and_common_probe_sample_budget=200)
def freeze():
 deps=[P/'r54.py',P/'PROTOCOL.md',Path(r50.__file__),Path(r49.__file__),Path(active.__file__),Path(r44.__file__),
       Path(r44.__file__).parent/'identifier_source.py',CFG]
 # r50's import graph does not require R52 and R53; those are not used in the runtime path.
 deps+=sorted((CFG.parent.parent/'src/robot_arm_rl').glob('*.py'))
 return dict(sha={str(f.relative_to(P.parent)):r49.sha(f) for f in deps},cases=cases(),
       cal=CALS,probe=PROBE,down=DOWN,anchor=ANCHOR,arms=ARMS,forgetting=r49.FORGET,noise=r49.SENSOR)
def main():
 t=argparse.ArgumentParser();t.add_argument('stage',choices=['freeze','run']);stage=t.parse_args().stage
 d=P/'run';d.mkdir(exist_ok=True);p=d/'lock.json'
 if stage=='freeze':
  assert not p.exists()
  r49.save(p,freeze());print('FROZEN',r49.sha(p),flush=True);return
 data=json.loads(p.read_text());assert data==json.loads(json.dumps(freeze()))
 pf=fixture();r49.save(d/'preflight.json',pf);print('PREFLIGHT',pf,flush=True)
 out=[]
 with gzip.open(d/'traces.jsonl.gz','wt') as f:
  for i,c in enumerate(data['cases'],1):
   _,pr,xt,n,_=calibrate(c,PROBE,c['probe_seed'])
   w=windows(pr,xt,n)
   f.write(json.dumps(dict(role='probe',case=c,state=xt.tolist(),trace=pr),allow_nan=False,separators=(',',':'))+'\n')
   row=dict(case=c,arms={})
   for a in ARMS:
    pe,tr,xt,n,scale=calibrate(c,CALS[a],c['cal_seed'])
    fr=conditioning(windows(tr,xt,n),scale);ct=len(tr)==200 and tr[-1]['trunc'] and not tr[-1]['term']
    test_trace,ev,initial=test(c,pe[:2]);result=score(test_trace,c)
    assert ev is not None
    nu=np.r_[c['nuisance'],c['before']]
    a1=dict(final=pe.tolist(),err=np.abs(pe-nu).tolist(),condition=fr,
            prediction=prediction(w,pe),complete=ct,probe_complete=len(pr)==200 and pr[-1]['trunc'] and not pr[-1]['term'],
            metrics=r49.measure(tr,0.))
    row['arms'][a]=dict(cal=a1,test=result)
    f.write(json.dumps(dict(role='test_cal',case_id=c['id'],arm=a,cal_state=xt.tolist(),test_state=initial.tolist(),
                            event=ev,cal_trace=tr,test_trace=test_trace),allow_nan=False,separators=(',',':'))+'\n')
   out.append(row)
   if i%6==0:print('settings',i,'/',len(data['cases']),flush=True)
 r49.save(d/'cases.json',out);print('FINISHED',len(out),len(out)*len(ARMS),flush=True)
if __name__=='__main__':main()

