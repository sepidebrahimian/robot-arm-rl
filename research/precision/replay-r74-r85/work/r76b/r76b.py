import argparse, inspect, json, pathlib, sys, textwrap
P=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'r76a'))
import r76a as m
from r76a import np
D=P/'run'
A=P.parent/'r76a'/'run'
m.D=D
SEEDS=(76601,76602,76603,76604,76605)
EPS=.2
def soften(a,L,H):
 s=H if a>=0. else -L
 if abs(a)>=EPS:return a*s
 c=min(H,-L)
 return a*s+(c-s)*a*(1-abs(a)/EPS)**2
# Single-line substitution in the verified parent entry point; all safety,
# projected-comparator logic and state updates remain original.
old='a*(H if a>=0. else -L) if p is None else float(np.clip(p[1],L,H))'
src=textwrap.dedent(inspect.getsource(m.b.Task.step))
assert src.count(old)==1
ns={**vars(m.b),'soften':soften}
exec(src.replace(old,'soften(a,L,H) if p is None else float(np.clip(p[1],L,H))'),ns)
class Smooth(m.Env):
 step=ns['step']
def environment(split,arm='linear',seed=None,capture=True):
 cs=m.load(D/(split+'-cases.json')); fit=m.load(D/(split+'-fits.json'))
 return (Smooth if arm=='smooth' else m.Env)(cs,fit,None,seed,capture,seen=False)
def freeze_cases():
 src=inspect.getsource(m.freeze)
 subs={'7610881':'7680881','7620879':'7680879','7630621':'7680621','763650':'7683650',
       'r76a-':'r76b-',"'r76a'":"'r76b'",
       '[.21,-.19]':'[.37,-.35]','[-.28,.25]':'[-.46,.41]','[.34,-.31]':'[.58,-.52]'}
 for x,y in subs.items():
  if x==y:continue
  assert src.count(x)==1,x
  src=src.replace(x,y)
 n=dict(vars(m));exec(src,n);n['freeze']()
 def features(path):
  cs=m.load(path)
  return ({c[k] for c in cs for k in ('cal_seed','test_seed')},
          {json.dumps({k:v for k,v in c['route'].items() if k!='family'},sort_keys=True) for c in cs})
 paths=[p/(k+'-cases.json') for p in (A,D) for k in ('train','val','test')]
 sets=[features(p) for p in paths]
 assert all(not (x[0]&y[0]) and not (x[1]&y[1]) for i,x in enumerate(sets) for y in sets[:i])
 m.save(D/'split-audit.json',{'counts':[len(m.load(p)) for p in paths[3:]],'sensor_tape_disjoint':True,'numeric_route_disjoint':True,'prior_study':'R76a'})
def preflight():
 import torch
 e0=environment('train');e1=environment('train','smooth')
 p0=m.model(e0,SEEDS[0]);p1=m.model(e1,SEEDS[0])
 assert all(torch.equal(x,y) for x,y in zip(p0.policy.state_dict().values(),p1.policy.state_dict().values()))
 r=np.random.default_rng(763021)
 for i in range(500):
  L,H=-r.uniform(0,30),r.uniform(0,30)
  if i%13==0:L=0.
  if i%17==0:H=0.
  x=np.linspace(-1,1,1001); v=np.array([soften(a,L,H) for a in x])
  assert v[0]==L and v[500]==0 and v[-1]==H and np.all(np.diff(v)>=0)
  c=min(H,-L);h=1e-8
  for a,s in ((-EPS,-L),(0,c),(EPS,H)):
   assert abs((soften(a+h,L,H)-soften(a-h,L,H))/(2*h)-s)<1e-5
 trial_exact=changed=check=0
 cases=m.load(D/'train-cases.json')
 fits=m.load(D/'train-fits.json')
 selected={}
 for row in cases:
  k=(row['plant'],row['noise'],row['tier'])
  selected.setdefault(k,row)
 # Whole traces for a matched command that remains zero or outside the modified region.
 for row in selected.values():
  x=m.Env([row],fits,None,17,True,seen=False)
  y=Smooth([row],fits,None,17,True,seen=False)
  a,_=x.reset(seed=17);b,_=y.reset(seed=17)
  assert np.array_equal(a,b) and not a[-2:].any()
  for k in range(200):
   u=[[0.],[.2],[-.2],[1.],[-1.],[.7],[-.7]][k%7];xx=x.step(u);yy=y.step(u)
   assert np.array_equal(xx[0],yy[0]) and xx[1:]==yy[1:] and x.trace[-1]==y.trace[-1]
   trial_exact+=1
   if xx[2] or xx[3]:break
  y.reset(seed=17)
  for k in range(200):
   u=[(.1 if k%2==0 else -.1)]
   L,H=y.bl,y.bh
   o=y.step(u);t=y.trace[-1]; p=t['beta']
   assert L-1e-10<=p<=H+1e-10 and p==soften(u[0],L,H)
   assert np.all(np.asarray(t['chosen']) >= np.asarray(t['low'])-1e-10) and np.all(np.asarray(t['chosen']) <= np.asarray(t['high'])+1e-10)
   changed+=int(p != u[0]*(H if u[0]>=0 else -L))
   check+=1
   if o[2] or o[3]:break
 for row in selected.values():
  x=m.Env([row],fits,None,17,True,seen=False); y=Smooth([row],fits,None,17,True,seen=False)
  x.reset(seed=17);y.reset(seed=17)
  for k in range(200):
   xx=x.step([0.]); yy=y.step([0.])
   assert x.trace[-1]==y.trace[-1] and np.array_equal(xx[0],yy[0]) and xx[1:]==yy[1:]
   if xx[2] or xx[3]:break
 assert check>0 and changed>0
 v=dict(exact_exterior_mixed_steps=trial_exact,valid_interior_steps=check,changed_interior_steps=changed,synthetic_points=500500,identical_weights=True,zero_traces=len(selected))
 m.save(D/'preflight.json',v);print(v,flush=True)
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('stage',choices=['freeze','prepare','train','lock','test'])
 ap.add_argument('--seed',type=int);ap.add_argument('--arm',choices=['linear','smooth'])
 a=ap.parse_args()
 if a.stage=='freeze':freeze_cases()
 elif a.stage=='prepare':
  assert not (D/'test-fits.json').exists()
  for sp in ('train','val'):m.fits(sp)
  preflight()
  m.save(D/'val-DOB.json',m.groups(m.batch(environment('val'),lambda o,e:[0.])))
 elif a.stage=='train':
  assert a.seed in SEEDS and a.arm and (D/'preflight.json').exists()
  d=D/f'{a.seed}-{a.arm}';d.mkdir()
  cb=m.Callback(environment('val',a.arm),d,m.load(D/'val-DOB.json'))
  model=m.model(environment('train',a.arm,a.seed,False),a.seed)
  print('START',a.seed,a.arm,flush=True);model.learn(total_timesteps=m.CHECK[-1],callback=cb)
  h=min(cb.rows,key=lambda z:(z['criterion'],z['t']))
  m.save(d/'selected.json',{k:h[k] for k in ('t','sha','criterion')})
 elif a.stage=='lock':
  rows={f'{s}-{a}':m.load(D/f'{s}-{a}'/'selected.json') for s in SEEDS for a in ('linear','smooth')}
  for k,x in rows.items():assert m.b.r49.sha(D/k/f"{x['t']}.zip")==x['sha']
  m.save(D/'selected-all.json',rows)
 else:
  locked=m.load(D/'selected-all.json'); assert len(locked)==10 and not (D/'scores.json').exists()
  for name,k in locked.items():assert m.b.r49.sha(D/name/f"{k['t']}.zip")==k['sha']
  original=m.b.freeze();m.fits('test'); ref=environment('test')
  out={'dob':m.batch(ref,lambda o,e:[0.])}
  for name,k in locked.items():
   f=D/name/f"{k['t']}.zip";model=m.DDPG.load(f,device='cpu')
   out[name]=m.batch(environment('test',name.split('-')[1]),lambda o,e:model.predict(o,deterministic=True)[0])
  for seed,q in original['prior'].items():
   model=m.DDPG.load(P.parent/q['file'],device='cpu')
   out['projected-'+seed]=m.batch(ref,lambda o,e:e.projected(o[:22],lambda v,z:model.predict(v,deterministic=True)[0]))
  m.save(D/'scores.json',out)
if __name__=='__main__':main()
