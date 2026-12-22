import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import sys,json,argparse,hashlib,gzip
from pathlib import Path
P=Path(__file__).resolve().parent
for d in ('r42/pinned/src','r44a-restored','r49','r50','r54','r55','r56','r57','r58','r59','r60','r65','r66','r67','r68','r70','r71'):
 sys.path.insert(0,str(P.parent/d))
import r71 as b
from r71 import np,gym,DDPG,NormalActionNoise,BaseCallback
D=P/'run'; SEEDS=(76101,76202,76303,76404,76505); CHECK=b.CHECK
def load(p):return json.loads(Path(p).read_text())
def save(p,x):b.r49.save(p,x)
def freeze():
 import inspect
 g=dict(vars(b))
 src=inspect.getsource(b.cases)
 assert all(str(z) in src for z in [711881,712879,713621])
 exec(src.replace('711881','7610881').replace('712879','7620879').replace('713621','7630621'),g)
 sp={k:g['cases'](k) for k in ('train','val','test')}
 rng=np.random.default_rng(763650)
 deltas={'train':[.21,-.19],'val':[-.28,.25],'test':[.34,-.31]}
 for split,cases in sp.items():
  memo={}
  for c in cases:
   p=c['pair'];c['id']=c['id'].replace('r71','r76a')
   if p not in memo:memo[p]=tuple(map(int,rng.integers(10**8,2*10**9,2)))
   c['cal_seed'],c['test_seed']=memo[p]
   rt=c['route']; i=int(rt['family'][-1]); dx=deltas[split][i]
   c['route']=dict(rt,family='r76a-'+split+'-'+str(i),anchor=[rt['anchor'][0]+dx,rt['anchor'][1]-.7*dx])
 ss=[{c[k] for c in cs for k in ('cal_seed','test_seed')} for cs in sp.values()]
 assert not any(ss[i]&ss[j] for i in range(3) for j in range(i))
 assert list(map(len,sp.values()))==[256,32,64]
 for n,cs in sp.items():save(D/(n+'-cases.json'),cs)
class Env(b.Task):
 observation_space=gym.spaces.Box(np.r_[np.full(22,-10.),[-np.inf,0.]].astype(np.float32),np.r_[np.full(22,10.),[0.,np.inf]].astype(np.float32))
 def __init__(self,*args,seen=False,**kw):self.seen=seen;super().__init__(*args,**kw)
 def reset(self,*,seed=None,options=None):
  gym.Env.reset(self,seed=seed)
  return super().reset(seed=seed,options=options)
 def obs(self):
  o=super().obs();return np.r_[o,[self.bl/10.,self.bh/10.] if self.seen else [0.,0.]].astype(np.float32)
def model(e,seed):
 m=DDPG('MlpPolicy',e,seed=seed,action_noise=NormalActionNoise(np.zeros(1),.18*np.ones(1)),**b.SET)
 import torch
 l=[x for x in m.actor.mu.modules() if isinstance(x,torch.nn.Linear)][-1]
 with torch.no_grad():l.weight.zero_();l.bias.zero_()
 m.actor_target.load_state_dict(m.actor.state_dict())
 return m
def fits(sp):
 rows=load(D/(sp+'-cases.json')); memo={}; out={}
 for c in rows:
  p=c['pair']
  if p not in memo:memo[p]=b.r55.calibrate([c])[c['id']]
  out[c['id']]=memo[p]
 save(D/(sp+'-fits.json'),out)
def env(sp,arm,seed=None,capture=True):return Env(load(D/(sp+'-cases.json')),load(D/(sp+'-fits.json')),None,seed,capture,seen=arm=='bounds')
def batch(e,pi):
 rows=[]
 for c in e.records:
  s=b.metrics(e,c,pi)
  u=np.array([r['u'] for r in e.trace],dtype=float)
  s['near_motor']=np.mean(abs(u)>=.99*b.LIM,axis=0).tolist()
  rows.append(dict(case=c,score=s))
 return rows
def stats(rows):
 s=[r['score'] for r in rows]
 return dict(n=len(s),late=np.mean([v['late'] or [20,20] for v in s],axis=0).tolist(),
  sustained=float(np.mean([v['sustained'] for v in s])),finish=float(np.mean([v['finish_band'] for v in s])),
  effort=float(np.mean([np.sum(v['effort']) for v in s])),fail=sum(not v['complete'] for v in s))
def groups(rows):
 g={}
 for key in ('sham0','shamL','rest','moving','changed'):
  g[key]=stats([v for v in rows if (v['case']['plant']==key if key.startswith('sham') else not v['case']['plant'].startswith('sham') and (key=='changed' or v['case']['tier']==key))])
 return g
def criteria(s,d):
 v=[max(0,s[k]['late'][j]-d[k]['late'][j]-.10)/.10 for k in ('sham0','shamL') for j in (0,1)]
 for k in ('rest','moving'):
  v.extend([max(0,s[k]['late'][0]-d[k]['late'][0]-.10)/.10,max(0,s[k]['effort']/d[k]['effort']-1.05)/.05,
            max(0,.75-s[k]['sustained'])/.25,max(0,.75-s[k]['finish'])/.25])
 return [sum(s[k]['fail'] for k in ('rest','moving','sham0','shamL')),int(any(v)),sum(v),s['changed']['late'][1]]
def preflight():
 import torch
 e0=env('train','mask',SEEDS[0]);e1=env('train','bounds',SEEDS[0])
 m0=model(e0,SEEDS[0]);m1=model(e1,SEEDS[0])
 for x,y in zip(m0.policy.state_dict().values(),m1.policy.state_dict().values()):assert torch.equal(x,y)
 from gymnasium.utils.env_checker import check_env
 check_env(e1,skip_render_check=True)
 cats={}; n=0
 for sp in ('train','val'):
  rows=load(D/(sp+'-cases.json'));FF=load(D/(sp+'-fits.json'))
  for c in rows:
   if sp=='train' and len(cats.get(c['plant'],[]))>=800:continue
   old=b.Task([c],FF,None,SEEDS[0],True); m=Env([c],FF,None,SEEDS[0],True); f=Env([c],FF,None,SEEDS[0],True,seen=True)
   a,_=old.reset(seed=SEEDS[0]);x,_=m.reset(seed=SEEDS[0]);z,_=f.reset(seed=SEEDS[0])
   for k in range(200):
    assert np.array_equal(a,x[:22]) and np.array_equal(a,z[:22]) and not np.any(x[-2:])
    np.testing.assert_array_equal(z[-2:],np.asarray([f.bl/10,f.bh/10],np.float32))
    cats.setdefault(c['plant'],[]).append(z[-2:].tolist())
    ac=[0. if k%4==0 else .7 if k%2 else -.7]; aa,xx,zz=(p.step(ac) for p in (old,m,f))
    assert aa[1:]==xx[1:]==zz[1:] and old.trace[-1]==m.trace[-1]==f.trace[-1]
    a,x,z=aa[0],xx[0],zz[0];n+=1
    if aa[2] or aa[3]:break
 prior=load(b.S/'lock.json'); xx=[next(c for c in prior['cases'] if c['tier']==t and c['plant']==p and c['noise']=='stress') for t,p in (('rest','viscUp'),('moving','bothDown'))]
 F=load(b.S/'fits.json'); base=b.r65.Task(xx,F,capture=True); f=Env(xx,F,None,None,True,seen=True)
 for c in xx:
  base.mode='dob';assert b.r60.score(base,c,b.r55.zero)==b.r60.score(f,c,lambda o,e:[0.])
  for x,y in zip(base.trace,f.trace):
   for k in ('u','raw','z','q','post','actual','q_meas'):assert x[k]==y[k]
 out=dict(transitions=n,exact_DOB=400,identical_weights=True,range={p:np.ptp(v,axis=0).tolist() for p,v in cats.items()})
 assert all(max(v)>0 for v in out['range'].values())
 save(D/'preflight.json',out);print(out,flush=True)
class Callback(BaseCallback):
 def __init__(self,e,p,base):
  super().__init__();self.e=e;self.p=p;self.base=base;self.rows=[]
 def _on_step(self):
  t=self.num_timesteps
  if t in CHECK:
   f=self.p/f'{t}.zip';self.model.save(f);self.model.save_replay_buffer(self.p/f'{t}-replay.pkl')
   r=batch(self.e,lambda o,e:self.model.predict(o,deterministic=True)[0]); s=groups(r)
   self.rows.append(dict(t=t,sha=b.r49.sha(f),rows=r,stats=s,criterion=criteria(s,self.base)));save(self.p/'validation.json',self.rows)
   print('CHECK',t,self.rows[-1]['criterion'],flush=True)
  return True
def main():
 ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['freeze','prepare','train','lock','test']);ap.add_argument('--seed',type=int);ap.add_argument('--arm',choices=['mask','bounds']);a=ap.parse_args()
 D.mkdir(exist_ok=True)
 if a.stage=='freeze':freeze()
 elif a.stage=='prepare':
  for sp in ('train','val'):fits(sp)
  preflight()
  save(D/'val-DOB.json',groups(batch(env('val','mask'),lambda o,e:[0.])))
 elif a.stage=='train':
  assert a.seed in SEEDS and (D/'preflight.json').exists()
  d=D/f'{a.seed}-{a.arm}';d.mkdir()
  cb=Callback(env('val',a.arm),d,load(D/'val-DOB.json'));m=model(env('train',a.arm,a.seed,False),a.seed)
  print('START',a.seed,a.arm,flush=True);m.learn(total_timesteps=CHECK[-1],callback=cb)
  h=min(cb.rows,key=lambda z:(z['criterion'],z['t']))
  save(d/'selected.json',{k:h[k] for k in ('t','sha','criterion')})
 elif a.stage=='lock':
  save(D/'selected-all.json',{f'{s}-{a}':load(D/f'{s}-{a}'/'selected.json') for s in SEEDS for a in ('mask','bounds')})
 else:
  locked=load(D/'selected-all.json'); assert len(locked)==10 and not (D/'scores.json').exists()
  fs=b.freeze(); fits('test'); ref=env('test','mask'); out={'dob':batch(ref,lambda o,e:[0.])}
  for name,k in locked.items():
   f=D/name/f"{k['t']}.zip";assert b.r49.sha(f)==k['sha']
   m=DDPG.load(f,device='cpu');out[name]=batch(env('test',name.split('-')[1]),lambda o,e:m.predict(o,deterministic=True)[0])
  for seed,q in fs['prior'].items():
   m=DDPG.load(P.parent/q['file'],device='cpu');out['projected-'+seed]=batch(ref,lambda o,e:e.projected(o[:22],lambda v,z:m.predict(v,deterministic=True)[0]))
  save(D/'scores.json',out)
if __name__=='__main__':main()
