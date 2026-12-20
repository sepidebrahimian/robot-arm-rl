"""R63: fixed causal five-sample velocity regression with a 40ms sensor age."""
import argparse,gzip,json
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.controllers import load_controller
import r49,r50,r54,r55,r56,r57,r58,r59

P=Path(__file__).resolve().parent
CFG=r59.CFG;H=.02;LIM=r59.LIM
NWIN=5;PRIMARY_DELAY=2
MODES=('Reference','Velocity','SlopeFeedback','SlopeCV')
ROUTES=(
 dict(family='blend-e',amp=[[7.37,-6.11],[5.72,-4.18],[.88,-.71]],freq=[1,2,5],hold=.55,duration=3.45,
      anchor=[-48.4,64.6],blend=dict(amp=[[-4.23,3.55],[3.77,-2.14],[.37,-.31]],freq=[1,3,4],hold=.55,duration=3.45)),
 dict(family='blend-f',amp=[[6.78,-7.11],[-3.63,5.63],[.84,-.59]],freq=[1,2,4],hold=.53,duration=3.47,
      anchor=[-51.5,59.7],blend=dict(amp=[[-4.05,2.77],[2.46,-1.27],[.43,-.33]],freq=[1,2,5],hold=.53,duration=3.47)))
PLANTS={
 'sham0':([.95,1.10,.046,.057],0.,0.),
 'shamL':([1.12,.93,.060,.047],.273,.273),
 'upN':([1.03,.96,.045,.054],.085,.269),
 'upW':([.92,1.12,.053,.043],.108,.447),
 'dnN':([1.10,.94,.059,.043],.391,.182),
 'dnW':([.92,1.09,.044,.058],.472,.036)}
def cases():
 rng=np.random.default_rng(632196);rr=[]
 for j,(g,(nu,b,a)) in enumerate(PLANTS.items()):
  for n in r49.SENSOR:
   cal_seed,test_seed=rng.integers(10**8,2*10**9,2).tolist()
   offset=rng.uniform(-1.25,1.25,2).tolist()
   for l,m in enumerate(('rest','moderate')):
    r=ROUTES[(j+l)%2]
    ref=r58.ref_of(r);speed=lambda k:float(np.linalg.norm(ref.at(k*H)[1]))
    ev=(18+3*((j+l)%2)) if m=='rest' else min((k for k in range(55,80) if speed(k)>=.20),key=lambda k:abs(speed(k)-.31))
    rr.append(dict(id=f'r63-{g}-{n}-{m}',plant=g,nuisance=nu,before=b,after=a,noise=n,route=r,
                   motion=m,event_step=ev,start_offset=offset,cal_seed=cal_seed,test_seed=test_seed))
 return rr
def predict(y,k,j,method):
 last=y[j]
 if method=='Reference':return last.copy(),False
 slope=method in ('SlopeFeedback','SlopeCV') and j>=NWIN-1
 if slope:
  # Latest raw position retained; OLS estimates rate only from five distinct past timestamps.
  ts=H*np.arange(j-NWIN+1,j+1);t=ts-ts.mean()
  samples=np.array(y[j-NWIN+1:j+1])[:,:2]
  rate=(t@samples)/(t@t)
 else: rate=last[2:].copy()
 pq=last[:2]+(k-j)*H*(last[2:] if method=='SlopeFeedback' else rate)
 return np.r_[pq,rate],slope
def roll(c,fit,method):
 e=DirectTorqueEnv(CFG);ref=r58.ref_of(c['route'])
 z0=r54.start(c,ref);n=r49.tape(c['test_seed'],c['noise'])
 e.reset(options=dict(physical_params=r49.phys(c),reference=ref,state=z0,case_id=c['id']))
 y=[e.state+n[0]];u=[]
 h=r49.Memory(y[0]);h.latest[:2]=fit;s=r50.Scalar(h)
 ctl=load_controller(CFG,e.nominal);trace=[];ev=None
 delay=0 if method=='Reference' else PRIMARY_DELAY
 for k in range(200):
  j=max(0,k-delay);raw_sample=y[j]
  p=s.physical();z=e.state.copy()
  phat,slope=predict(y,k,j,method)
  ctl.nominal=p;raw,_=ctl.command(phat,ref.at(e.time_s))
  if k==c['event_step']:
   ev=dict(k=k,t=e.time_s,z=z.tolist(),ref_qdot=ref.at(e.time_s)[1].tolist(),
                ref_qddot=ref.at(e.time_s)[2].tolist(),before=e.plant.mp,after=c['after'])
   e.plant=replace(e.plant,mp=c['after']);e._physical_info=asdict(e.plant)
  _,_,term,trunc,inf=e.step(raw/LIM)
  u.append(inf['torque_nm'].copy());y.append(e.state+n[k+1]);recv=k-delay
  if recv>=0:s.push(u[recv],y[recv+1])
  trace.append(dict(r49.row(k,raw,s,term,trunc,inf),obs_i=j,est_i=recv,est_u=u[recv].tolist() if recv>=0 else None,
     z_pre=z.tolist(),raw_sample=raw_sample.tolist(),pred=phat.tolist(),pred_phys=[p.m1,p.m2,p.b1,p.b2,p.mp],slope=slope))
  if term or trunc:break
 return trace,ev,z0
def metrics(tr,c):
 r=r59.metrics(tr,c)
 e=np.array([v['pred'] for v in tr])-np.array([v['z_pre'] for v in tr])
 common=np.arange(len(e))>=PRIMARY_DELAY+NWIN-1
 ev=np.array([v['t']-.02 for v in tr])-.02*c['event_step']
 early=(ev>=-1e-10)&(ev<.5-1e-10)&common
 def out(m):
  if not np.any(m):return None
  z=np.sqrt(np.mean(e[m]**2,axis=0))
  return np.r_[np.rad2deg(z[:2]),z[2:]].tolist()
 return dict(**r,full_window_state_error=out(common),event_early_state_error=out(early),
             slope_steps=sum(x['slope'] for x in tr))
def fixture():
 old=r59.cases()
 proof=[]
 for motion,m in [('rest','Reference'),('moderate','Velocity')]:
  c=next(x for x in old if x['motion']==motion and x['plant']=='dnW' and x['noise']=='stress')
  f=r55.calibrate([c])[c['id']]['fit']
  a,e,s=roll(c,f,m);b,v,x=r59.roll(c,f,m)
  assert len(a)==len(b)==200 and e==v and np.array_equal(s,x)
  assert [{k:z[k] for k in b[0]} for z in a]==b
  proof.append(len(a))
 # Synthetic exact slopes on representable linear trajectory and fallback while only four samples.
 yy=[np.array([.3+i*.02*.8,-.4-i*.02*1.1,.12,-.15]) for i in range(10)]
 for j in range(4):
  assert predict(yy,j+2,j,'SlopeCV')[0].tolist()==predict(yy,j+2,j,'Velocity')[0].tolist()
 for j in range(4,10):
  q,v=predict(yy,j+2,j,'SlopeCV')
  assert v and np.allclose(q,[.3+(j+2)*.02*.8,-.4-(j+2)*.02*1.1,.8,-1.1],atol=1e-12,rtol=0)
 for c in cases():
  speed=np.linalg.norm(r58.ref_of(c['route']).at(c['event_step']*H)[1])
  assert speed==0 if c['motion']=='rest' else speed>=.20
 return dict(R59_exact_native_reference_steps=proof[0],R59_exact_measured_CV_steps=proof[1],distinct_timestamp_fallback_fixtures=4,
             exact_linear_rate_fixtures=6,event_motion_conditions_checked=24)
def freeze():
 deps=[P/'r63.py',P/'PROTOCOL.md',Path(r59.__file__),Path(r58.__file__),Path(r57.__file__),Path(r56.__file__),Path(r55.__file__),
       Path(r54.__file__),Path(r50.__file__),Path(r49.__file__),Path(r49.active.__file__),
       Path(r49.r44.__file__),Path(r49.r44.__file__).parent/'identifier_source.py',CFG]
 deps+=sorted((CFG.parent.parent/'src/robot_arm_rl').glob('*.py'))
 return dict(sha={str(f.relative_to(P.parent)):r49.sha(f) for f in deps},cases=cases(),
       routes=ROUTES,arms=MODES,delay_steps=PRIMARY_DELAY,noise=r49.SENSOR,window=NWIN)
def main():
 t=argparse.ArgumentParser();t.add_argument('stage',choices=['freeze','run']);stage=t.parse_args().stage
 d=P/'run';d.mkdir(exist_ok=True);p=d/'lock.json'
 if stage=='freeze':
  assert not p.exists();r49.save(p,freeze());print('FROZEN',r49.sha(p),flush=True);return
 data=json.loads(p.read_text());assert data==json.loads(json.dumps(freeze()))
 pf=fixture();r49.save(d/'preflight.json',pf);print('PREFLIGHT',pf,flush=True)
 out=[]
 with gzip.open(d/'traces.jsonl.gz','wt') as f:
  for i,c in enumerate(data['cases'],1):
   estimate,cal,z,n,_=r54.calibrate(c,r54.CALS['Standard'],c['cal_seed'])
   cc=bool(len(cal)==200 and cal[-1]['trunc'] and not cal[-1]['term'])
   f.write(json.dumps(dict(role='common',case=c,cal=cal,fit=estimate[:2].tolist(),cal_state=z.tolist()),allow_nan=False,separators=(',',':'))+'\n')
   row=dict(case=c,fit=estimate[:2].tolist(),cal_complete=cc,arms={})
   for m in MODES:
    tr,ev,x=roll(c,estimate[:2],m)
    row['arms'][m]=metrics(tr,c)
    f.write(json.dumps(dict(role='branch',case_id=c['id'],method=m,trace=tr,event=ev,state=x.tolist()),allow_nan=False,separators=(',',':'))+'\n')
   out.append(row)
   if i%6==0:print('settings',i,'/',len(data['cases']),flush=True)
 r49.save(d/'cases.json',out);print('FINISHED',len(out),flush=True)
if __name__=='__main__':main()

