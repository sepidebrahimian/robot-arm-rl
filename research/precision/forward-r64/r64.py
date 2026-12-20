"""R64: locked sensor-age transports; exact R60 CV architecture and frozen R57 policies."""
import argparse,gzip,json,multiprocessing,os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import r49,r50,r54,r55,r56,r57,r58,r59,r60

P=Path(__file__).resolve().parent
D=P/'run'; S=P.parent/'r57'/'run'; SEEDS=r55.SEEDS; LIM=r56.LIM
AGES=(0,1,2)
SHAPES=(
 dict(family='blend-g',amp=[[7.67,-6.18],[5.01,-4.41],[.79,-.67]],freq=[1,2,5],hold=.50,duration=3.50,
      anchor=[-47.6,64.9],blend=dict(amp=[[-4.37,3.8],[3.17,-2.14],[.52,-.30]],freq=[1,3,4],hold=.50,duration=3.50)),
 dict(family='blend-h',amp=[[6.16,-7.53],[-3.29,5.36],[.81,-.83]],freq=[1,2,4],hold=.51,duration=3.49,
      anchor=[-52.6,58.4],blend=dict(amp=[[-4.16,2.77],[2.43,-1.62],[.41,-.26]],freq=[1,2,5],hold=.51,duration=3.49)))
TYPES=('sham0','shamL','upN','upW','dnN','dnW')
def cases():
 rng=np.random.default_rng(647702);out=[]
 for p in TYPES:
  for i,route in enumerate(SHAPES):
   ref=r58.ref_of(route); speeds={k:float(np.linalg.norm(ref.at(k*.02)[1])) for k in range(52,80)}
   moved=min((k for k in speeds if speeds[k]>=.2),key=lambda k:abs(speeds[k]-.32))
   for noise in r49.SENSOR:
    if p=='sham0':b=a=0.
    elif p=='shamL':b=a=rng.uniform(.16,.39)
    elif p.startswith('up'):
     b=rng.uniform(.02,.17);a=b+rng.uniform(*((.087,.19) if p.endswith('N') else (.23,.35)))
    else:
     a=0. if i and p.endswith('W') else rng.uniform(.03,.13);b=a+rng.uniform(*((.11,.22) if p.endswith('N') else (.31,.415)))
    pair=f'{p}-{i}-{noise}'
    z=dict(pair=pair,plant=p,route=route,noise=noise,nuisance=[rng.uniform(.90,1.14),rng.uniform(.89,1.13),rng.uniform(.040,.064),rng.uniform(.040,.064)],
       before=b,after=a,start_offset=rng.uniform(-1.3,1.3,2).tolist(),cal_seed=int(rng.integers(10**8,2*10**9)),test_seed=int(rng.integers(10**8,2*10**9)))
    for tier,k in (('rest',17+3*i),('moving',moved)):
     out.append(dict(z,id=f'r64-{tier}-{pair}',tier=tier,motion=tier,event_step=k))
 return sorted(out,key=lambda q:(q['tier']=='moving',q['id']))

class Task(r60.Task):
 def reset(self,seed=None,options=None):
  # R60 reset state, raw sensor, calibration and zero-reward path unchanged.
  self.interface='cv'
  _,info=super().reset(seed=seed,options=options)
  self.delay=self.age
  return self.obs(),info

def freeze():
 old=json.loads((S/'lock.json').read_text())
 deps=[P/'r64.py',P/'PROTOCOL.md',Path(r60.__file__),Path(r59.__file__),Path(r58.__file__),
       Path(r57.__file__),Path(r56.__file__),Path(r55.__file__),Path(r54.__file__),Path(r50.__file__),
       Path(r49.__file__),Path(r49.active.__file__),Path(r49.r44.__file__),Path(r49.r44.__file__).parent/'identifier_source.py',
       r49.CFG,S/'lock.json']
 deps+=sorted((r49.CFG.parent.parent/'src/robot_arm_rl').glob('*.py'))
 assets={str(f.relative_to(P.parent)):r49.sha(f) for f in deps}
 assets.update({v['file']:v['sha'] for v in old['checkpoints'].values()})
 assert all(r49.sha(P.parent/p)==v for p,v in assets.items())
 x=cases(); assert len(x)==48 and all(0<=c['before']<=.55 and 0<=c['after']<=.55 for c in x)
 return dict(cases=x,sha=assets,checkpoints=old['checkpoints'],limits=LIM.tolist(),asym=[1.20,.60],integral_gain=24,ages=AGES)
def fixture(fits,ps):
 cs=[c for c in cases() if c['plant']=='dnW' and c['noise']=='stress'][:2]
 count={}
 for age,interface in ((0,'guard'),(2,'cv')):
  for c in cs:
   z=Task([c],fits,capture=True);native=r60.Task([c],fits,capture=True);z.age=age;native.interface=interface
   for mode,pi in (('zero',r55.zero),('integral',r55.gain(24)),('asym',ps[55202])):
    z.mode=native.mode=mode
    a=r60.score(z,c,pi);b=r60.score(native,c,pi)
    assert a==b and z.trace==native.trace and z.ev==native.ev and np.array_equal(z.x,native.x)
    count[age]=count.get(age,0)+len(z.trace)
 c=cs[0];z=Task([c],fits,capture=True);z.age=1;z.mode='zero'
 r60.score(z,c,r55.zero)
 y,ev,x=r59.roll(c,fits[c['id']]['fit'],'Velocity',forced_delay=1)
 assert z.ev==ev and np.array_equal(z.x,x) and len(z.trace)==len(y)==200
 assert [{k:a[k] for k in y[0] if k!='pred_phys'} for a in z.trace]==[{k:a[k] for k in y[0] if k!='pred_phys'} for a in y]
 assert z.trace[0]['est_i']==-1 and z.trace[0]['est_u'] is None
 for k,row in enumerate(z.trace[1:],1):
  assert row['obs_i']==row['est_i']==k-1 and row['est_u']==z.trace[k-1]['u']
 for c in cases():
  speed=np.linalg.norm(r58.ref_of(c['route']).at(c['event_step']*.02)[1])
  assert speed==0 if c['motion']=='rest' else speed>=.20
 return dict(R60_exact_steps=count,R59_independent_20ms_steps=200,raw_aligned_one_age_steps=200,test_case_motion_fixture=48)
def go(arg):
 # Forked workers inherit the exact read-only checkpoints and fits.
 c=arg;trace={};scores=[]
 e=Task([c],G_FITS,capture=True)
 for age in AGES:
  e.age=age;trace[age]=[]
  for mode,p,s in [('zero',r55.zero,None),('integral',r55.gain(24),None)]+[('asym',G_PS[s],s) for s in SEEDS]:
   e.mode=mode; z=r60.score(e,c,p)
   tr=e.trace;t=np.array([v['t'] for v in tr])-c['event_step']*.02;q=np.abs(np.rad2deg([v['q'] for v in tr])); early=(t>1e-9)&(t<=.5+1e-9)
   z['early_error_peak']=np.max(q[early],axis=0).tolist() if early.any() else None
   z['prediction_q_rmse']=np.sqrt(np.mean(np.rad2deg(np.array([v['pred'][:2] for v in tr])-np.array([v['z_pre'][:2] for v in tr]))**2,axis=0)).tolist()
   scores.append(dict(case=c,age=age,arm=mode,seed=s,score=z,cal=G_FITS[c['id']]))
   trace[age].append(json.dumps(dict(id=c['id'],age=age,arm=mode,seed=s,x=e.x.tolist(),ev=e.ev,tr=tr),allow_nan=False,separators=(',',':'))+'\n')
 return scores,trace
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
 pre=fixture(G_FITS,G_PS);r49.save(D/'preflight.json',pre);print('PREFLIGHT',pre,flush=True)
 out=[]
 from contextlib import ExitStack
 with ExitStack() as st:
  files={(k,a):st.enter_context(gzip.open(D/f'traces-{k}-{a*20:02d}ms.jsonl.gz','wt',compresslevel=3)) for k in ('rest','moving') for a in AGES}
  with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork')) as pool:
   for i,(scores,traces) in enumerate(pool.map(go,x),1):
    out.extend(scores)
    for age,t in traces.items():
     files[scores[0]['case']['tier'],age].writelines(t)
    if i%6==0:print('settings',i,'/',len(x),scores[0]['case']['tier'],flush=True)
 r49.save(D/'scores.json',out);print('FINISHED',len(out),flush=True)
if __name__=='__main__':main()

