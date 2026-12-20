"""Fresh payload × friction map for immutable S09 policies and R14 adaptive baseline."""
import argparse,gzip,json,sys,hashlib
from pathlib import Path
from dataclasses import replace
import numpy as np
from stable_baselines3 import DDPG
import torch
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.controllers import load_controller
from robot_arm_rl.reference import PeriodicReference
from robot_arm_rl.evaluate import run_episode
from robot_arm_rl.scenarios import Scenario
from identifier_source import History,params
P=Path(__file__).resolve().parent
SRC=P/'pinned'
CFG=SRC/'configs/study.json'
LEVELS=(0.,.07,.17,.31,.49)
F=((.05,.05),(.039,.063))
LIMIT=np.array([20.,8.])
NOISE=np.array([.0005,.0005,.005,.005])
ROUTES={
 'X':dict(origin=[-53.6,66.1],amplitude=[[18.7,-13.6],[2.25,1.9]],cycles=[[1,1],[2,3]]),
 'Y':dict(origin=[-60.2,73.4],amplitude=[[21.1,-15.0],[-2.2,-1.7]],cycles=[[1,1],[3,2]])}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,z):Path(p).write_text(json.dumps(z,indent=2,allow_nan=False)+'\n')
def models():
 p=SRC/'reports/models';d={}
 for g in ('nominal','randomized'):
  for f in sorted((p/g).glob('*.zip')):
   d[g+f.name.split('-')[1]]=f
 assert set(d)=={g+s for g in ('nominal','randomized') for s in ('11','22','33')}
 return d
def locked(p):
 arr=[P/'run_map.py',P/'PROTOCOL.md',P/'identifier_source.py',CFG,*sorted((SRC/'src/robot_arm_rl').glob('*.py')),*models().values(),p/'cases.json',p/'routes.json']
 return {str(x.relative_to(P)):sha(x) for x in arr}
class Route:
 def __init__(self,z):
  self.origin=np.deg2rad(z['origin']);self.amp=np.deg2rad(z['amplitude']);self.w=np.pi/2*np.array(z['cycles'])
 def at(self,t):
  u=t*self.w
  return (self.origin+np.sum(self.amp*(1-np.cos(u)),axis=0),np.sum(self.amp*self.w*np.sin(u),axis=0),np.sum(self.amp*self.w**2*np.cos(u),axis=0))
def freeze(p):
 p.mkdir(exist_ok=False)
 rng=np.random.default_rng(420119)
 off={r:rng.uniform(-1.6,1.6,(3,2)).tolist() for r in ROUTES}
 a=[]
 for i,mp in enumerate(LEVELS):
  for j,(b1,b2) in enumerate(F):
   for k,r in enumerate(ROUTES):
    for n,z in enumerate(off[r],1):
     a.append(dict(case=f'P{i}F{j}{r}{n}',payload=mp,friction=j,route=r,start=n,offset=z,values=[1.,1.,b1,b2,mp],noise_seed=[420517,k,n]))
 save(p/'cases.json',a);save(p/'routes.json',ROUTES);save(p/'freeze.json',locked(p))
def obs(meas,goal):
 q,v=np.split(meas,2);r,d,a=goal
 return np.r_[q/np.pi,v/8,(r-q)/np.pi,(d-v)/10,a/2].astype(np.float32)
def rollout(e,c,ref,tape,m,net=None):
 v=c['values'];phy=replace(e.nominal,**dict(zip(('m1','m2','b1','b2','mp'),v)))
 e.reset(options=dict(physical_params=phy,reference=ref,start_offset_deg=c['offset'],case_id=c['case']))
 hist=History(e.state+tape[0]);ctl=load_controller(CFG,e.nominal);z=[]
 for k in range(200):
  measure=e.state+tape[k];target=ref.at(e.time_s)
  if net is not None:
   a=net.predict(obs(measure,target),deterministic=True)[0]
  else:
   if m=='adaptive':ctl.nominal=params(hist.latest)
   raw,clipped=ctl.command(measure,target);a=raw/LIMIT
  _,_,term,trunc,inf=e.step(a)
  if m=='adaptive':hist.push(inf['torque_nm'],inf['state_after']+tape[k+1])
  z.append(dict(k=k+1,t=inf['time_s'],dt=inf['time_s']-inf['time_before_s'],u=inf['torque_nm'].tolist(),q=inf['q_error_rad'].tolist(),action=inf['action_applied'].tolist(),z=inf['state_after'].tolist(),n=tape[k].tolist(),t_end=term,h_end=trunc,reason=inf['end_reason']))
  if term or trunc:break
 return z
def metrics(z):
 u=np.array([x['u'] for x in z]);q=np.array([x['q'] for x in z]);dt=np.array([x['dt'] for x in z])
 assert np.all(np.abs(u)<=LIMIT) and z[-1]['reason'] is not None
 return dict(complete=len(z)==200 and z[-1]['h_end'] and not z[-1]['t_end'],rmse=np.sqrt(np.mean(np.rad2deg(q)**2,axis=0)).tolist(),
             effort=(dt@(u*u)).tolist(),near=np.mean(np.abs(u)>=.99*LIMIT,axis=0).tolist(),steps=len(z),reason=z[-1]['reason'])
def preflight(p):
 assert locked(p)==json.loads((p/'freeze.json').read_text())
 e=DirectTorqueEnv(CFG);s=Scenario('fixture','primary',1,(1.,1.,.05,.05,0.),(.67,-.88));ref=PeriodicReference([-55,70],[-15,40],4)
 ctl=load_controller(CFG,e.nominal);rows=[]
 def cap(a,b,c,d,ee,info):rows.append((info['state_after'].tolist(),info['torque_nm'].tolist()))
 run_episode(e,CFG,s,lambda o,e:ctl.command(e.state,e.reference.at(e.time_s))[0]/e.limits_nm,on_step=cap)
 tr=rollout(e,dict(values=s.values,offset=s.offsets_deg,case='fixture'),ref,np.zeros((201,4)),'ct')
 assert [(r['z'],r['u']) for r in tr]==rows and len(tr)==200
 o,_=e.reset(options=dict(reference=ref,start_offset_deg=(0.,0.)))
 assert np.array_equal(o,obs(e.state,ref.at(0.)))
 save(p/'preflight.json',dict(nominal_ct_bit_exact=200,actor_original_observation_equal=True))
def summarize(rows,methods):
 cells={}
 for mp in LEVELS:
  for f in (0,1):
   rs=[x for x in rows if x['payload']==mp and x['friction']==f];assert len(rs)==6
   by={}
   for m in methods:
    a=[x['arms'][m] for x in rs];ok=[x for x in a if x['complete']]
    by[m]=dict(completed=len(ok),attempted=6,rmse=np.mean([v['rmse'] for v in ok],axis=0).tolist() if ok else None,
      reasons={r:sum(z['reason']==r for z in a) for r in sorted({z['reason'] for z in a})})
    if m in ('ct','adaptive'):continue
    for b in ('ct','adaptive'):
     paired=[(r['arms'][m],r['arms'][b]) for r in rs if r['arms'][m]['complete'] and r['arms'][b]['complete']]
     num=len(paired);k='vs_'+b
     if not num:by[m][k]=dict(paired=0,advantage=False);continue
     x,y=(np.mean([z[i]['rmse'] for z in paired],axis=0) for i in (0,1))
     u,v=(np.mean([z[i]['effort'] for z in paired],axis=0) for i in (0,1))
     by[m][k]=dict(paired=num,mean_RMSE_actor=float(x.mean()),mean_RMSE_anchor=float(y.mean()),mean_joint_delta=(x-y).tolist(),
       relative_improvement=float(1-x.mean()/y.mean()),effort_ratio=(u/v).tolist(),wins=sum(np.mean(a['rmse'])<np.mean(b['rmse']) for a,b in paired),
       advantage=bool(num==6 and x.mean()<=.95*y.mean() and np.all(x<=y) and np.all(u<=1.01*v)))
   cells[f'{mp:g}-F{f}']=by
 return dict(cells=cells,rollouts=sum(len(r['arms']) for r in rows),completed=sum(m['complete'] for r in rows for m in r['arms'].values()),steps=sum(m['steps'] for r in rows for m in r['arms'].values()))
def screen(p):
 assert locked(p)==json.loads((p/'freeze.json').read_text()) and (p/'preflight.json').exists()
 bot={k:DDPG.load(m,device='cpu') for k,m in models().items()}
 torch.set_num_threads(1)
 cases=json.loads((p/'cases.json').read_text());rr=json.loads((p/'routes.json').read_text());modes=('ct','adaptive',*bot)
 rows=[];e=DirectTorqueEnv(CFG)
 with gzip.open(p/'traces.jsonl.gz','xt') as raw:
  for c in cases:
   tape=np.random.default_rng(np.random.SeedSequence(c['noise_seed'])).normal(size=(201,4))*NOISE
   ref=Route(rr[c['route']]);arms={}
   for m in modes:
    tr=rollout(e,c,ref,tape,m,bot.get(m)); arms[m]=metrics(tr)
    raw.write(json.dumps(dict(case=c['case'],arm=m,steps=tr),allow_nan=False)+'\n')
   rows.append(c|dict(arms=arms))
   if len(rows)%6==0:print(len(rows),flush=True)
 save(p/'episodes.json',rows);save(p/'summary.json',summarize(rows,modes))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('stage',choices=('freeze','preflight','screen'));a.add_argument('--out',required=True,type=Path)
 z=a.parse_args();globals()[z.stage](z.out.resolve())
