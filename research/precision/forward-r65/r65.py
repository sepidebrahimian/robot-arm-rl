"""R65: same-authority deterministic disturbance observer against frozen R57 on 2R uncertainty."""
import argparse,copy,gzip,json,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
from robot_arm_rl.dynamics import PhysicalParams, model_terms
import r44,r49,r50,r54,r55,r56,r57,r58,r59,r60

P=Path(__file__).resolve().parent
D=P/'run'; S=P.parent/'r57'/'run'; SEEDS=r55.SEEDS; LIM=r56.LIM
WG=5;GAIN=.60;DT=.02
SHAPES=(
 dict(family='blend-i',amp=[[7.35,-6.14],[5.61,-4.78],[.82,-.63]],freq=[1,2,5],hold=.50,duration=3.50,
      anchor=[-47.4,64.7],blend=dict(amp=[[-4.53,3.54],[3.22,-2.16],[.52,-.30]],freq=[1,3,4],hold=.50,duration=3.50)),
 dict(family='blend-j',amp=[[6.64,-7.16],[-3.34,5.51],[.84,-.71]],freq=[1,2,4],hold=.51,duration=3.49,
      anchor=[-52.9,58.4],blend=dict(amp=[[-4.16,2.77],[2.43,-1.62],[.41,-.26]],freq=[1,2,5],hold=.51,duration=3.49)))
# Shared once across four contexts, no per-case tuning. True m1/m2 never jump.
PLANTS={
 'sham0':([.96,1.08,.044,.058],0.,0.,[.044,.058]),
 'shamL':([1.13,.91,.059,.046],.284,.284,[.059,.046]),
 'tipUp':([1.05,.96,.043,.056],.094,.343,[.043,.056]),
 'tipDown':([1.09,.92,.058,.044],.432,.158,[.058,.044]),
 'viscUp':([.94,1.13,.032,.039],.261,.261,[.086,.092]),
 'viscDown':([1.10,.93,.079,.084],.239,.239,[.031,.034]),
 'bothUp':([.93,1.12,.039,.042],.113,.437,[.083,.089]),
 'bothDown':([.92,1.08,.082,.083],.455,.032,[.033,.036])}
def cases():
 rng=np.random.default_rng(657722);out=[]
 for i,(p,(nu,b,a,fr)) in enumerate(PLANTS.items()):
  for n in r49.SENSOR:
   cal_seed,test_seed=rng.integers(10**8,2*10**9,2).tolist()
   start=rng.uniform(-1.3,1.3,2).tolist()
   pair=f'{p}-{n}'
   for j,tier in enumerate(('rest','moving')):
    route=SHAPES[(i+j)%2];ref=r58.ref_of(route)
    speeds={k:float(np.linalg.norm(ref.at(k*.02)[1])) for k in range(52,80)}
    moved=min((k for k in speeds if speeds[k]>=.2),key=lambda k:abs(speeds[k]-.32))
    out.append(dict(id=f'r65-{tier}-{pair}',pair=pair,plant=p,route=route,noise=n,nuisance=nu,
       before=b,after=a,fr_after=fr,start_offset=start,cal_seed=cal_seed,test_seed=test_seed,
       tier=tier,motion=tier,event_step=17+3*(i%2) if tier=='rest' else moved))
 return sorted(out,key=lambda q:(q['tier']=='moving',q['id']))

def missing(y,u,p):
 """Five fully arrived intervals ending at newest sample; subtract model impulse from measured input."""
 if len(u)<WG:return np.zeros(2)
 assert len(y)==len(u)+1
 z=y[-WG-1:]
 co=np.array([r44.coeff5(x[:2],x[2:]) for x in z])
 Y=co[-1,0]-co[0,0]+DT*(.5*(co[0,1]+co[-1,1])+co[1:-1,1].sum(axis=0))
 theta=np.array([p.m1,p.m2,p.b1,p.b2,p.mp])
 U=DT*np.sum(u[-WG:],axis=0)
 return (U-Y@theta)/(DT*WG)

class Task(r60.Task):
 def reset(self,seed=None,options=None):
  self.interface='guard'
  return super().reset(seed=seed,options=options)
 def step(self,action):
  c=self.c;e=self.e;k=self.k;s=self.s
  onset=k==c['event_step']
  if onset:
   bt=[e.plant.b1,e.plant.b2];bf=c.get('fr_after',c['nuisance'][2:])
   e.plant=replace(e.plant,b1=bf[0],b2=bf[1])
  if self.mode!='dob':
   out=super().step(action)
   if onset:self.ev.update(friction_before=bt,friction_after=bf)
   return out
  # The residual calculation uses only this observable history; not the altered plant.
  model=s.physical();res=missing(self.ys,self.us,model);request=GAIN*res
  anchor,scale,axis,room=r57.asymmetric(self.raw,request);raw=anchor+scale*request
  obs_i,raw_sample,y=self.source(k);z=e.state.copy()
  if onset:
   rr=self.ref.at(e.time_s)
   self.ev=dict(k=k,t=e.time_s,z=z.tolist(),ref_qdot=rr[1].tolist(),ref_qddot=rr[2].tolist(),
                before=e.plant.mp,after=c['after'],friction_before=bt,friction_after=bf)
   e.plant=replace(e.plant,mp=c['after']);e._physical_info=asdict(e.plant)
  _,_,term,trunc,inf=e.step(raw/LIM)
  self.last=float(inf['torque_nm'][1]);self.us.append(inf['torque_nm'].copy());self.ys.append(e.state+self.n[k+1]);pre=self.integral
  applied=inf['torque_nm']-anchor;aw=applied[1]
  if not ((raw[1]>=LIM[1] or aw>=.60-1e-10) and self.ep>0 or (raw[1]<=-LIM[1] or aw<=-.60+1e-10) and self.ep<0):
   self.integral=float(np.clip(pre+r55.DT*self.ep,-.20,.20))
  s.push(self.us[k],self.ys[k+1]);self.k+=1
  if self.capture:
   self.trace.append(dict(r49.row(k,raw,s,term,trunc,inf),base=self.raw.tolist(),delta=None,integral_before=pre,integral_after=self.integral,measured_error2=self.ep,
     request=request.tolist(),scale=scale,res_limit_scaling=axis,headroom_scaling=room,actual=applied.tolist(),q_meas=y[:2].tolist(),z_pre=z.tolist(),
     obs_i=obs_i,est_i=k,est_u=self.us[k].tolist(),raw_sample=raw_sample.tolist(),pred=y.tolist(),observed_missing=res.tolist()))
  return self.obs(),0.,term,trunc,{}

def freeze():
 old=json.loads((S/'lock.json').read_text())
 deps=[P/'r65.py',P/'PROTOCOL.md',Path(r60.__file__),Path(r59.__file__),Path(r58.__file__),
       Path(r57.__file__),Path(r56.__file__),Path(r55.__file__),Path(r54.__file__),Path(r50.__file__),
       Path(r49.__file__),Path(r49.active.__file__),Path(r44.__file__),Path(r44.__file__).parent/'identifier_source.py',r49.CFG,S/'lock.json']
 deps+=sorted((r49.CFG.parent.parent/'src/robot_arm_rl').glob('*.py'))
 assets={str(f.relative_to(P.parent)):r49.sha(f) for f in deps}
 assets.update({v['file']:v['sha'] for v in old['checkpoints'].values()})
 assert all(r49.sha(P.parent/p)==v for p,v in assets.items())
 x=cases(); assert len(x)==32 and all(0<=c['before']<=.55 and 0<=c['after']<=.55 for c in x)
 return dict(cases=x,sha=assets,checkpoints=old['checkpoints'],limits=LIM.tolist(),asym=[1.20,.60],integral_gain=24,age=0,window=WG,gain=GAIN)
def fixture(ps):
 examples=[next(c for c in r60.cases() if c['tier']==g and c['plant']=='shamL' and c['noise']=='stress') for g in ('rest','moving')]
 count=0
 for c in examples:
  fs=r55.calibrate([c]);test=Task([c],fs,capture=True);parent=r60.Task([c],fs,capture=True);parent.interface='guard'
  for a,p in (('zero',r55.zero),('integral',r55.gain(24)),('asym',ps[55202])):
   test.mode=parent.mode=a
   v=r60.score(test,c,p);w=r60.score(parent,c,p)
   assert v==w and test.trace==parent.trace and {k:v for k,v in test.ev.items() if not k.startswith('friction_')}==parent.ev
   assert len(test.trace)==200;count+=len(test.trace)
 for true_tip in (.1,.4):
  z=np.array([-.31,.74,0,0])
  th=PhysicalParams(.5,.5,1.,1.,.05,.05,9.81,.20)
  actual=replace(th,mp=true_tip)
  m,c,g,b=model_terms(z[:2],z[2:],actual)
  expected=g-model_terms(z[:2],z[2:],th)[2]
  val=missing([z.copy() for _ in range(6)],[g.copy() for _ in range(5)],th)
  np.testing.assert_allclose(val,expected,rtol=0,atol=1e-12)
  assert np.all(np.sign(val)==np.sign(true_tip-.2))
  assert np.array_equal(missing([z]*5,[g]*4,th),np.zeros(2))
 # Native simulator viscosity step changes only B*dq; no hidden Coulomb/stiction/inertial term.
 for q,dq in [(np.array([.22,-.58]),np.array([.31,-.77])),
              (np.array([-.57,.27]),np.array([0.,0.])),
              (np.array([.7,.3]),np.array([-.8,.9]))]:
  m0=PhysicalParams(.5,.5,1.08,.94,.06,.03,9.81,.27)
  m1=replace(m0,b1=.025,b2=.085)
  a=model_terms(q,dq,m0);b=model_terms(q,dq,m1)
  assert all(np.array_equal(a[j],b[j]) for j in range(3))
  np.testing.assert_allclose(b[3]-a[3],np.array([m1.b1-m0.b1,m1.b2-m0.b2])*dq,atol=2e-16,rtol=0.)
 for c in cases():
  speed=np.linalg.norm(r58.ref_of(c['route']).at(c['event_step']*.02)[1])
  assert speed==0 if c['motion']=='rest' else speed>=.20
 return dict(R60_friction_sham_reference_exact_steps=count,withheld_positive_negative_model_torque_exact_fixtures=2,no_future_samples_fixture=True,
             event_motion_fixture=32,pure_viscous_native_fixture_states=3)
def go(c):
 e=Task([c],G_FITS,capture=True);raw=[];out=[]
 for mode,p,s in [('zero',r55.zero,None),('integral',r55.gain(24),None),('dob',r55.zero,None)]+[( 'asym',G_PS[s],s) for s in SEEDS]:
  e.mode=mode; z=r60.score(e,c,p)
  tr=e.trace;t=np.array([v['t'] for v in tr])-c['event_step']*.02;q=np.abs(np.rad2deg([v['q'] for v in tr])); early=(t>1e-9)&(t<=.5+1e-9)
  z['early_error_peak']=np.max(q[early],axis=0).tolist() if early.any() else None
  z['prediction_q_rmse']=np.sqrt(np.mean(np.rad2deg(np.array([v['pred'][:2] for v in tr])-np.array([v['z_pre'][:2] for v in tr]))**2,axis=0)).tolist()
  out.append(dict(case=c,age=0,arm=mode,seed=s,score=z,cal=G_FITS[c['id']]))
  raw.append(json.dumps(dict(id=c['id'],age=0,arm=mode,seed=s,x=e.x.tolist(),ev=e.ev,tr=tr),allow_nan=False,separators=(',',':'))+'\n')
 return out,raw
def main():
 t=argparse.ArgumentParser();t.add_argument('stage',choices=['freeze','run']);a=t.parse_args();D.mkdir(exist_ok=True)
 p=D/'lock.json'
 if a.stage=='freeze':
  assert not p.exists()
  r49.save(p,freeze());print('FROZEN',r49.sha(p),flush=True);return
 L=json.loads(p.read_text());assert L==json.loads(json.dumps(freeze()))
 global G_PS,G_FITS
 import torch
 torch.set_num_threads(1)
 G_PS={s:r56.policy(s,L) for s in SEEDS}
 x=L['cases']; base={};G_FITS={}
 with gzip.open(D/'calibrations.jsonl.gz','wt') as f:
  for c in x:
   pair=c['pair']
   if pair not in base:
    p,tr,initial,_,_=r54.calibrate(c,r54.CALS['Standard'],c['cal_seed'])
    base[pair]=dict(fit=p[:2].tolist(),complete=len(tr)==200 and tr[-1]['trunc'] and not tr[-1]['term'])
    f.write(json.dumps(dict(pair=pair,id=c['id'],fit=base[pair],initial=initial.tolist(),trace=tr),allow_nan=False,separators=(',',':'))+'\n')
   G_FITS[c['id']]=base[pair]
 r49.save(D/'fits.json',G_FITS)
 pre=fixture(G_PS);r49.save(D/'preflight.json',pre);print('PREFLIGHT',pre,flush=True)
 out=[]
 from contextlib import ExitStack
 with ExitStack() as st:
  files={k:st.enter_context(gzip.open(D/f'traces-{k}.jsonl.gz','wt',compresslevel=3)) for k in ('rest','moving')}
  with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork')) as pool:
   for i,(scores,traces) in enumerate(pool.map(go,x),1):
    out.extend(scores);files[scores[0]['case']['tier']].writelines(traces)
    if i%4==0:print('settings',i,'/',len(x),scores[0]['case']['tier'],flush=True)
 r49.save(D/'scores.json',out);print('FINISHED',len(out),flush=True)
if __name__=='__main__':main()

