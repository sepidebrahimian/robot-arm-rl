"""Fixed-estimate paired tip compensation; native plant and controller gains."""
import gzip, hashlib, json
from pathlib import Path
from dataclasses import replace
import argparse
import numpy as np
from robot_arm_rl.dynamics import PhysicalParams, model_terms
from robot_arm_rl.controllers import load_controller
from robot_arm_rl.env import DirectTorqueEnv
import active, r44

P=Path(__file__).resolve().parent
CFG=P.parent/'r42/pinned/configs/study.json'
LIMIT=np.array([20.,8.])
NOM=np.array([1.,1.,.05,.05,0.])
ARMS={'G0D0':(False,False),'G1D0':(True,False),'G0D1':(False,True),'G1D1':(True,True)}
PLANTS={
 'zero_nominal':[1.,1.,.05,.05,0.],
 'zero_mass':[1.11,.89,.05,.05,0.],
 'zero_friction':[1.,1.,.038,.066,0.],
 'tip_moderate':[1.,1.,.05,.05,.241],
 'tip_heavy':[1.,1.,.045,.061,.469],
 'tip_mixed':[.94,1.08,.063,.041,.378]}
ROUTES={
 'calibration':dict(origin=[-54.,69.],amp=[[20.,-13.4],[-1.85,2.1],[-.65,-.48]],cycles=[[1.,1.],[2.25,2.75],[4.0,3.55]],phase=[[0.,0.],[0.,0.],[0.,0.]]),
 'slow':dict(origin=[-53.4,68.8],amp=[[17.4,-12.1],[1.24,-1.13]],cycles=[[1.,1.],[1.55,1.75]],phase=[[0.,0.],[0.,0.]]),
 'fast':dict(origin=[-53.4,68.8],amp=[[16.1,-11.2],[2.78,-2.62],[.47,-.53]],cycles=[[1.,1.],[3.6,3.85],[4.85,4.55]],phase=[[0.,0.],[0.,0.],[0.,0.]])}
SENSOR={'mild':[.0005,.0005,.005,.005],'stress':[.002,.002,.025,.025]}

def save(f,x): f.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
def physical(vec): return PhysicalParams(.5,.5,*vec[:4],9.81,vec[4])
def tape(seed,noise):return np.random.default_rng(seed).normal(size=(201,4))*SENSOR[noise]
def cases():
 rng=np.random.default_rng(480037)
 out=[]
 for label,par in PLANTS.items():
  for start in range(2):
   for noise in SENSOR:
    seeds=rng.integers(10**8,2*10**9,3).tolist()
    offset=rng.uniform(-1.3,1.3,2).tolist()
    out.append(dict(id=f'{label}-{start}-{noise}',plant=label,truth=par,offset=offset,noise=noise,
              calibration_seed=seeds[0],slow_seed=seeds[1],fast_seed=seeds[2]))
 return out

def reset(e,c,ref,variant):
 return e.reset(options=dict(physical_params=physical(c['truth']),reference=ref,start_offset_deg=c['offset'],case_id=c['id']+'-'+variant))

def issue(combo,z,target,g_on,d_on):
 q,v=z[:2],z[2:]; qr,vr,a=target
 p0=replace(combo.nominal,mp=0.)
 M0,C0,G0,B=model_terms(q,v,p0)
 acc=a+combo.kp*(qr-q)+combo.kd*(vr-v)
 raw=M0@acc+C0+G0+B
 if combo.nominal.mp==0 or not(g_on or d_on):return raw
 M1,C1,G1,_=model_terms(q,v,combo.nominal)
 if d_on:raw+=(M1-M0)@acc+(C1-C0)
 if g_on:raw+=G1-G0
 return raw

def frame(i,nxt,raw,term,trunc,inf):
 return dict(k=i+1,t=inf['time_s'],dt=inf['time_s']-inf['time_before_s'],u=inf['torque_nm'].tolist(),raw=raw.tolist(),q=inf['q_error_rad'].tolist(),z=nxt.tolist(),term=term,trunc=trunc,end=inf['end_reason'])

def calibrate(c,ref):
 e=DirectTorqueEnv(CFG);reset(e,c,ref,'calibration');n=tape(c['calibration_seed'],c['noise'])
 est=active.Active(e.state+n[0],'P5_active');ctl=load_controller(CFG,e.nominal);rows=[]
 for i in range(200):
  ctl.nominal=est.physical();raw,_=ctl.command(e.state+n[i],ref.at(e.time_s))
  _,_,term,trunc,inf=e.step(raw/LIMIT);nxt=e.state.copy()
  est.push(inf['torque_nm'],nxt+n[i+1])
  rows.append(dict(**frame(i,nxt,raw,term,trunc,inf),post=est.latest.tolist()))
  if term or trunc:break
 return est.latest.tolist(),rows

def rollout(c,ref,route,est,flags):
 e=DirectTorqueEnv(CFG);reset(e,c,ref,route);n=tape(c[route+'_seed'],c['noise'])
 ctl=load_controller(CFG,physical(est));rows=[]
 for i in range(200):
  raw=issue(ctl,e.state+n[i],ref.at(e.time_s),*flags)
  _,_,term,trunc,inf=e.step(raw/LIMIT)
  rows.append(frame(i,e.state.copy(),raw,term,trunc,inf))
  if term or trunc:break
 return rows

def metrics(tr):
 q=np.rad2deg(np.array([r['q'] for r in tr]));u=np.array([r['u'] for r in tr]);dt=np.array([r['dt'] for r in tr])
 return dict(complete=len(tr)==200 and tr[-1]['trunc'] and not tr[-1]['term'],steps=len(tr),
  end=tr[-1]['end'],rmse=np.sqrt(np.mean(q**2,axis=0)).tolist(),effort=(dt@(u**2)).tolist(),
  peak=np.max(np.abs(u),axis=0).tolist(),near=np.mean(np.abs(u)>=.99*LIMIT,axis=0).tolist())

def check():
 rng=np.random.default_rng(4812);max_full=0.;max_add=0.
 for _ in range(100):
  z=rng.uniform([-2,-2,-3,-3],[2,2,3,3]);target=rng.uniform(-2,2,(3,2))
  p=[*rng.uniform([.7,.7,.01,.01],[1.3,1.3,.09,.09]),rng.uniform(0,.7)]
  full=load_controller(CFG,physical(p));none=load_controller(CFG,physical(p[:4]+[0.]))
  vals={k:issue(full,z,target,*v) for k,v in ARMS.items()}
  assert np.array_equal(vals['G0D0'],none.command(z,target)[0])
  raw=full.command(z,target)[0]; max_full=max(max_full,float(np.max(abs(raw-vals['G1D1']))))
  np.testing.assert_allclose(raw,vals['G1D1'],atol=5e-13,rtol=0.)
  static_g=model_terms(z[:2],z[2:],full.nominal)[2]-model_terms(z[:2],z[2:],none.nominal)[2]
  np.testing.assert_allclose(vals['G1D0']-vals['G0D0'],static_g,atol=5e-13,rtol=0.)
  max_add=max(max_add,float(np.max(abs(vals['G1D1']-vals['G0D1']-vals['G1D0']+vals['G0D0']))))
  for f in ARMS.values():assert np.array_equal(issue(none,z,target,*f),none.command(z,target)[0])
 c=cases()[0];ref=r44.Route(ROUTES['slow'])
 test={k:rollout(c,ref,'slow',NOM,f) for k,f in ARMS.items()}
 assert all(t==test['G0D0'] for t in test.values())
 return dict(random_command_fixtures=100,zero_estimate_4way_closed_loop_exact_steps=len(test['G0D0']),
   combined_to_native_max_difference=max_full,additivity_max_difference=max_add,
   initial_rates={k:r44.Route(d).at(0)[1].tolist() for k,d in ROUTES.items()},
   reference_peak_abs_accel_rad_s2={k:np.max(abs(np.array([r44.Route(d).at(float(t))[2] for t in np.linspace(0,4,2001)])),axis=0).tolist() for k,d in ROUTES.items()})

def freeze():
 deps=[P/'r48.py',P/'PROTOCOL.md',Path(active.__file__),Path(r44.__file__),Path(r44.__file__).parent/'identifier_source.py',CFG]
 deps+=sorted((CFG.parent.parent/'src/robot_arm_rl').glob('*.py'))
 return dict(sha={str(f.relative_to(P.parent)):sha(f) for f in deps},cases=cases(),routes=ROUTES,arms=ARMS,noise=SENSOR)

def main():
 a=argparse.ArgumentParser();a.add_argument('stage',choices=['freeze','run']);stage=a.parse_args().stage
 d=P/'run';d.mkdir(exist_ok=True); lock=d/'lock.json'
 if stage=='freeze':
  assert not lock.exists();save(lock,freeze());print('FROZEN',sha(lock),flush=True);return
 data=json.loads(lock.read_text());assert data==json.loads(json.dumps(freeze()))
 pf=check();save(d/'preflight.json',pf);print('PREFLIGHT',pf,flush=True)
 sets={k:r44.Route(v) for k,v in ROUTES.items()}
 rr=[];cc=[]
 with gzip.open(d/'traces.jsonl.gz','wt') as out:
  for i,c in enumerate(data['cases'],1):
   est,cal=calibrate(c,sets['calibration']);assert len(cal)==200 and cal[-1]['trunc'] and not cal[-1]['term'],c['id']
   cr=dict(kind='calibration',case_id=c['id'],estimate=est,metrics=metrics(cal))
   cc.append(cr);out.write(json.dumps({**cr,'trace':cal},allow_nan=False,separators=(',',':'))+'\n')
   for route in ['slow','fast']:
    for arm,flags in ARMS.items():
     tr=rollout(c,sets[route],route,est,flags)
     r=dict(kind='test',case_id=c['id'],route=route,arm=arm,estimate=est,metrics=metrics(tr))
     rr.append(r);out.write(json.dumps({**r,'trace':tr},allow_nan=False,separators=(',',':'))+'\n')
   if i%4==0:print('settings',i,'/',len(data['cases']),flush=True)
 save(d/'test.json',rr);save(d/'calibration.json',cc)
 print('FINISHED',len(rr),len(cc),flush=True)
if __name__=='__main__':main()
