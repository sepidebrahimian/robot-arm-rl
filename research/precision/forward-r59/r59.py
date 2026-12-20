"""R59: fixed 40-ms timestamp-aware state predictions under student thesis 2R disturbances."""
import argparse,gzip,json
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.controllers import load_controller
from robot_arm_rl.dynamics import rk4_step
import r49,r50,r54,r55,r56,r57,r58
P=Path(__file__).resolve().parent
CFG=r49.CFG
H=.02;T=.002
LIM=np.array([20.,8.])
PRIMARY_DELAY=2
MODES=('Reference','Stale','Velocity','Dynamics')
ROUTES=(
 dict(family='blend-c',amp=[[7.17,-6.29],[5.58,-4.43],[.81,-.78]],freq=[1,2,5],hold=.54,duration=3.46,
      anchor=[-47.6,64.9],blend=dict(amp=[[-4.17,3.54],[3.61,-2.16],[.31,-.27]],freq=[1,3,4],hold=.54,duration=3.46)),
 dict(family='blend-d',amp=[[6.51,-7.33],[-3.73,5.71],[.82,-.60]],freq=[1,2,4],hold=.52,duration=3.48,
      anchor=[-52.6,58.4],blend=dict(amp=[[-4.11,2.60],[2.28,-1.34],[.39,-.29]],freq=[1,2,5],hold=.52,duration=3.48)))
PLANTS={
 'sham0':([.96,1.08,.044,.057],0.,0.),
 'shamL':([1.13,.91,.059,.046],.284,.284),
 'upN':([1.05,.96,.043,.056],.094,.263),
 'upW':([.93,1.12,.052,.044],.113,.437),
 'dnN':([1.10,.93,.060,.043],.384,.181),
 'dnW':([.92,1.08,.045,.059],.455,.032)}
def cases():
 rng=np.random.default_rng(591946);rr=[]
 for j,(g,(nu,b,a)) in enumerate(PLANTS.items()):
  for n in r49.SENSOR:
   cal_seed,test_seed=rng.integers(10**8,2*10**9,2).tolist()
   offset=rng.uniform(-1.25,1.25,2).tolist()
   for l,m in enumerate(('rest','moderate')):
    r=ROUTES[(j+l)%2]
    ref=r58.ref_of(r);speed=lambda k:float(np.linalg.norm(ref.at(k*H)[1]))
    ev=(17+3*((j+l)%2)) if m=='rest' else min((k for k in range(55,80) if speed(k)>=.20),key=lambda k:abs(speed(k)-.31))
    rr.append(dict(id=f'r59-{g}-{n}-{m}',plant=g,nuisance=nu,before=b,after=a,noise=n,route=r,
                   motion=m,event_step=ev,start_offset=offset,cal_seed=cal_seed,test_seed=test_seed))
 return rr
def predict(y,previous,k,j,method,p):
 if method in ('Reference','Stale') or k==j:return y.copy()
 if method=='Velocity':return np.r_[y[:2]+(k-j)*H*y[2:],y[2:]]
 if method!='Dynamics':raise ValueError(method)
 x=y.copy()
 for a in previous[j:k]:
  for _ in range(10):x=rk4_step(x,a,p,T)
 return x
def roll(c,fit,method,forced_delay=None):
 e=DirectTorqueEnv(CFG);ref=r58.ref_of(c['route'])
 z0=r54.start(c,ref);n=r49.tape(c['test_seed'],c['noise'])
 e.reset(options=dict(physical_params=r49.phys(c),reference=ref,state=z0,case_id=c['id']))
 y=[e.state+n[0]];u=[]
 h=r49.Memory(y[0]);h.latest[:2]=fit;s=r50.Scalar(h)
 ctl=load_controller(CFG,e.nominal);trace=[];ev=None
 delay=0 if method=='Reference' else PRIMARY_DELAY
 if forced_delay is not None:delay=forced_delay
 for k in range(200):
  j=max(0,k-delay);raw_sample=y[j]
  p=s.physical();z=e.state.copy()
  phat=predict(raw_sample,u,k,j,method,p)
  ctl.nominal=p;raw,_=ctl.command(phat,ref.at(e.time_s))
  if k==c['event_step']:
   ev=dict(k=k,t=e.time_s,z=z.tolist(),ref_qdot=ref.at(e.time_s)[1].tolist(),
                ref_qddot=ref.at(e.time_s)[2].tolist(),before=e.plant.mp,after=c['after'])
   e.plant=replace(e.plant,mp=c['after']);e._physical_info=asdict(e.plant)
  _,_,term,trunc,inf=e.step(raw/LIM)
  u.append(inf['torque_nm'].copy());y.append(e.state+n[k+1]);recv=k-delay
  if recv>=0:s.push(u[recv],y[recv+1])
  trace.append(dict(r49.row(k,raw,s,term,trunc,inf),obs_i=j,est_i=recv,est_u=u[recv].tolist() if recv>=0 else None,
     z_pre=z.tolist(),raw_sample=raw_sample.tolist(),pred=phat.tolist(),pred_phys=[p.m1,p.m2,p.b1,p.b2,p.mp]))
  if term or trunc:break
 return trace,ev,z0
def metrics(tr,c):
 r=r54.score(tr,c)
 t=np.array([e['t'] for e in tr]);q=np.rad2deg([e['q'] for e in tr]);e=np.array([e['pred'] for e in tr])-np.array([e['z_pre'] for e in tr])
 obs_window=np.arange(len(t))>=PRIMARY_DELAY
 f=t>=3.80-1e-10
 return dict(**r,finish_band=bool(f.sum()==11 and np.max(abs(q[f]))<=.75+1e-12),
              prediction_rmse_q_deg=np.sqrt(np.mean(np.rad2deg(e[obs_window,:2])**2,axis=0)).tolist(),
              prediction_rmse_v=np.sqrt(np.mean(e[obs_window,2:]**2,axis=0)).tolist())
def freeze():
 from pathlib import Path
 deps=[P/'r59.py',P/'PROTOCOL.md',Path(r58.__file__),Path(r57.__file__),Path(r56.__file__),Path(r55.__file__),
       Path(r54.__file__),Path(r50.__file__),Path(r49.__file__),Path(r49.active.__file__),
       Path(r49.r44.__file__),Path(r49.r44.__file__).parent/'identifier_source.py',CFG]
 deps+=sorted((CFG.parent.parent/'src/robot_arm_rl').glob('*.py'))
 return dict(sha={str(f.relative_to(P.parent)):r49.sha(f) for f in deps},cases=cases(),
       routes=ROUTES,arms=MODES,delay_steps=PRIMARY_DELAY,noise=r49.SENSOR)
def fixture():
 old=r58.cases()
 proof=[]
 for tier,m in (('rep','Reference'),('combined','Stale')):
  c=next(x for x in old if x['tier']==tier and x['plant']=='dnW' and x['noise']=='stress')
  f=r55.calibrate([c]);e=r58.Task([c],f,capture=True);e.mode='zero'
  r58.score(e,c,r55.zero)
  tr,ev,x=roll(c,f[c['id']]['fit'],m)
  assert len(tr)==len(e.trace)==200 and ev==e.ev and np.array_equal(x,e.x)
  assert [{k:z[k] for k in ('u','raw','z','q','post','obs_i','est_i','est_u')} for z in tr]==[{k:z[k] for k in ('u','raw','z','q','post','obs_i','est_i','est_u')} for z in e.trace]
  proof.append(len(tr))
  if m=='Reference':
   for alt in ('Stale','Velocity','Dynamics'):
    r=roll(c,f[c['id']]['fit'],alt,forced_delay=0)
    assert r[0]==tr and r[1]==ev,alt
 for c in cases():
  speed=np.linalg.norm(r58.ref_of(c['route']).at(c['event_step']*H)[1])
  assert speed==0 if c['motion']=='rest' else speed>=.20
 return dict(bit_exact_zero_delay_R58_steps=proof[0],bit_exact_stale_R58_steps=proof[1],
             zero_age_three_predictor_alias_exact_steps=600,event_motion_conditions_checked=24)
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
 r49.save(d/'cases.json',out);print('FINISHED',len(out),len(out)*len(MODES),flush=True)
if __name__=='__main__':main()

