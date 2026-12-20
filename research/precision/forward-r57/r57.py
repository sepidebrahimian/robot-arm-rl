import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import argparse,gzip,json
from pathlib import Path
import numpy as np
import r49,r55,r56
P=Path(__file__).resolve().parent
D=P/'run'; S=P.parent/'r56'/'run'
SEEDS=r55.SEEDS;LIM=r56.LIM;BUDGET=np.array([1.20,.60])
MODES=('raw','sym','asym')
SHAPES=(
 dict(family='offset-harmonic',amp=[[9.07,-5.7],[8.65,-7.77],[1.04,-.96]],freq=[1,2,5],hold=1.30,duration=2.70,anchor=[-48.4,64.7]),
 dict(family='offset-harmonic',amp=[[8.7,-6.27],[-7.44,6.51],[1.30,-1.03]],freq=[1,2,3],hold=1.22,duration=2.78,anchor=[-52.1,62.2]),
 dict(family='gated-sine',amp=[[-9.13,8.35],[3.57,-1.57],[.90,-.73]],freq=[1,2,4],hold=1.38,duration=2.62,anchor=[-47.4,64.3]),
 dict(family='gated-sine',amp=[[10.3,-9.6],[-3.72,2.38],[-.87,.96]],freq=[1,2,3],hold=1.29,duration=2.71,anchor=[-50.2,62.8]))
TYPES=('sham0','shamL','upN','upW','dnN','dnW')
def cases():
 rng=np.random.default_rng(576618);out=[]
 for p in TYPES:
  for j,route in enumerate(SHAPES):
   for n in r49.SENSOR:
    if p=='sham0':b=a=0.
    elif p=='shamL':b=a=rng.uniform(.16,.47)
    elif p[:2]=='up':
     b=rng.uniform(0.,.16);a=b+rng.uniform(*((.087,.19) if p.endswith('N') else (.23,.35)))
    else:
     a=0. if j in (1,3) and p.endswith('W') else rng.uniform(.03,.13)
     b=a+rng.uniform(*((.12,.23) if p.endswith('N') else (.32,.415)))
    out.append(dict(id=f'r57-{p}-{j}-{n}',plant=p,nuisance=[rng.uniform(.90,1.14),rng.uniform(.89,1.13),rng.uniform(.040,.064),rng.uniform(.040,.064)],
       before=b,after=a,noise=n,event_step=(41,36,55,59)[j],route=route,start_offset=rng.uniform(-1.3,1.3,2).tolist(),
       cal_seed=int(rng.integers(10**8,2*10**9)),test_seed=int(rng.integers(10**8,2*10**9))))
 return out
_native_headroom=r56.headroom
def asymmetric(base,v):
 clipped=np.clip(base,-LIM,LIM);ab=abs(v);allowed=np.where(v>=0,LIM-clipped,LIM+clipped)
 axis=np.divide(BUDGET,ab,out=np.ones(2),where=ab>0)
 room=np.divide(allowed,ab,out=np.ones(2),where=ab>0)
 return clipped,min(1.,*axis,*room),min(1.,*axis),min(1.,*room)
class Task(r56.Task):
 def step(self,action):
  mode=self.mode
  if mode not in ('sym','asym'):return super().step(action)
  self.mode='map'
  if mode=='asym':r56.headroom=asymmetric
  try:return super().step(action)
  finally:self.mode=mode;r56.headroom=_native_headroom
def freeze():
 old=json.loads((S/'lock.json').read_text())
 assets=old['sha'].copy()
 assets.update({str(f.relative_to(P.parent)):r49.sha(f) for f in (S/'lock.json',P/'r57.py',P/'PROTOCOL.md')})
 assert all(r49.sha(P.parent/p)==v for p,v in assets.items())
 x=cases(); assert all(0<=c['before']<=.55 and 0<=c['after']<=.55 for c in x)
 return dict(cases=x,sha=assets,checkpoints=old['checkpoints'],limits=LIM.tolist(),sym=[.60,.60],asym=BUDGET.tolist(),integral_gain=24)
def fixtures(L,ps):
 old=json.loads((S/'lock.json').read_text()); allx=old['cases']
 x=[next(c for c in allx if c['plant']=='dnW' and c['noise']=='stress' and c['route']['family']==f) for f in ('offset-harmonic','gated-sine')]
 fits=json.loads((S/'fits.json').read_text()); e=Task(x,fits,capture=True);ref=r56.Task(x,fits,capture=True)
 e.mode='sym';ref.mode='map'; count=0
 for c in x:
  for p in ps.values():
   s=r55.roll(e,c,p);rr=r55.roll(ref,c,p)
   assert s==rr and e.trace==ref.trace and e.ev==ref.ev and np.array_equal(e.x,ref.x)
   count+=len(e.trace)
 # Validation is strictly algebra, not model/budget selection. It challenges mixed signs and exhausted physical headroom.
 v=np.random.default_rng(578101); n=512
 for _ in range(n):
  b=v.uniform([-22,-9],[22,9]);req=v.uniform([-3,-1.5],[3,1.5])
  anchor,s,a,h=_native_headroom(b,req);actual,t,k,r=asymmetric(b,req)
  assert np.array_equal(anchor,actual) and s<=t+1e-14 and a<=k+1e-14 and r==h and 0<=t<=1.
  assert np.all(abs(t*req)<=BUDGET+1e-13) and np.all(abs(anchor+t*req)<=LIM+1e-13)
 assert all(np.array_equal(r56.FreshRef(c['route']).at(c['event_step']*.02)[k],np.zeros(2)) for c in L['cases'] for k in (1,2))
 return dict(exact_r56_sym_episodes=10,exact_r56_sym_steps=count,algebra_cases=n,fresh_event_at_rest=48)
def main():
 t=argparse.ArgumentParser();t.add_argument('stage',choices=['freeze','run']);a=t.parse_args();D.mkdir(exist_ok=True)
 p=D/'lock.json'
 if a.stage=='freeze':
  assert not p.exists()
  r49.save(p,freeze());print('FROZEN',r49.sha(p),flush=True);return
 L=json.loads(p.read_text());assert L==json.loads(json.dumps(freeze())); ps={s:r56.policy(s,L) for s in SEEDS}
 pre=fixtures(L,ps);r49.save(D/'preflight.json',pre);print('PREFLIGHT',pre,flush=True)
 x=L['cases'];fits=r55.calibrate(x);r49.save(D/'fits.json',fits)
 out=[]
 e=Task(x,fits,capture=True)
 with gzip.open(D/'traces.jsonl.gz','wt') as f:
  for i,c in enumerate(x,1):
   for mode,p,s in [('zero',r55.zero,None),('integral',r55.gain(24),None)]+[(m,ps[s],s) for m in MODES for s in SEEDS]:
    e.mode=mode; z=r55.roll(e,c,p);assert e.ev is not None
    trace=e.trace; a=np.array([v['a_delta_hat'] for v in trace]); b=np.array([v['a_delta_true'] for v in trace]);orig=np.array([v['a_original_hat'] for v in trace]);alpha=np.array([v['scale'] for v in trace])
    n=max(1,np.count_nonzero(abs(orig[:,1])>1e-8));scale=float(np.sum(alpha[abs(orig[:,1])>1e-8])/n)
    diag=dict(model_shoulder_rms=float(np.sqrt(np.mean(a[:,0]**2))),true_shoulder_rms=float(np.sqrt(np.mean(b[:,0]**2))),
      model_elbow_ratio=float(np.linalg.norm(a[:,1])/max(1e-9,np.linalg.norm(orig[:,1]))),
      per_axis_clamped=float(np.mean([v['res_limit_scaling']<1-1e-10 for v in trace])),headroom_clamped=float(np.mean([v['headroom_scaling']<1-1e-10 for v in trace])),
      below_95perc=float(np.mean([v<.95 for v in alpha])),mean_active_gain=scale)
    out.append(dict(case=c,arm=mode,seed=s,score=z,cal=fits[c['id']],diag=diag))
    f.write(json.dumps(dict(id=c['id'],arm=mode,seed=s,x=e.x.tolist(),ev=e.ev,tr=trace),allow_nan=False,separators=(',',':'))+'\n')
   if i%6==0:print('settings',i,'/',len(x),flush=True)
 r49.save(D/'scores.json',out);print('FINISHED',len(out),flush=True)
if __name__=='__main__':main()
