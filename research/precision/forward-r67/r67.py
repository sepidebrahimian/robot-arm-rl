from pathlib import Path
import gzip,json,sys
import numpy as np
from stable_baselines3 import DDPG
import r49,r55,r56,r60,r65,r66
P=Path(__file__).resolve().parent; D=P/'run'; ROOT=P.parent
CAP=r66.CAP; LIM=r66.LIM
SCALAR=[(i/8,i/8) for i in range(9)]
AXIS=[(i/2,j/2) for i in range(3) for j in range(3)]
def js(p):return json.loads(Path(p).read_text())
import r58
TYPES=r66.TYPES
SPECS={
 'val':[(8.38,-6.77,5.24,-4.18,-46.4,63.4,.47),(7.31,-7.58,-4.46,5.73,-51.8,58.4,.44)],
 'test':[(8.63,-6.36,5.19,-4.84,-49.2,64.5,.45),(7.25,-7.11,-4.17,5.82,-50.1,56.7,.47)]}
def shape(split,i):
 a,b,c,d,qa,qb,h=SPECS[split][i]
 return dict(family=f'{split}-r67-{i}',anchor=[qa,qb],amp=[[a,b],[c,d],[.73+.16*i,-.64-.19*i]],freq=[1,2,5-i],hold=h,duration=4-h,
         blend=dict(amp=[[-4.3,3.04],[3.22 if i==0 else 2.40,-1.80 if i==0 else -1.60],[.47,-.39]],freq=[1,3-i,4+i],hold=h,duration=4-h))
def cases(split):
 g=np.random.default_rng(dict(val=671231,test=672629)[split]);out=[]
 for j,p in enumerate(TYPES):
  for i in range(2):
   rt=shape(split,i);ref=r58.ref_of(rt)
   v={k:float(np.linalg.norm(ref.at(.02*k)[1])) for k in range(52,80)}
   moved=min((k for k in v if v[k]>=.2),key=lambda k:abs(v[k]-.32))
   for n in r49.SENSOR:
    for m in range(1):
     if p=='sham0':b=a=0.
     elif p=='shamL' or p.startswith('visc'):b=a=g.uniform(.13,.37)
     elif p.endswith('Up'):
      b=g.uniform(.01,.17);a=b+g.uniform(.16,.33)
     else:
      a=0. if i and p=='bothDown' else g.uniform(.025,.16);b=a+g.uniform(.17,.35)
     if p.startswith(('visc','both')):
      if p.endswith('Up'):
       fr=g.uniform(.028,.047,2);fa=fr+g.uniform(.034,.064,2)
      else:
       fr=g.uniform(.068,.095,2);fa=fr-g.uniform(.027,.047,2)
     else:fr=fa=g.uniform(.039,.065,2)
     z=dict(pair=f'{split}-{p}-{i}-{n}-{m}',plant=p,route=rt,noise=n,nuisance=[float(g.uniform(.90,1.13)),float(g.uniform(.90,1.12)),*fr.tolist()],
       before=b,after=a,fr_after=fa.tolist(),start_offset=g.uniform(-1.25,1.25,2).tolist(),cal_seed=int(g.integers(10**8,2*10**9)),test_seed=int(g.integers(10**8,2*10**9)))
     for tier,k in (('rest',17+3*i),('moving',moved)):
      out.append(dict(z,id=f'r67-{tier}-{z["pair"]}',tier=tier,motion=tier,event_step=k))
 return sorted(out,key=lambda q:(q['tier']=='moving',q['id']))
def freeze():
 prev=ROOT/'r66'/'run';old=js(prev/'lock.json');sha=old['sha'].copy()
 for j in ('r60','r65','r66'):
  p=ROOT/j/'run'/'lock.json';sha[str(p.relative_to(ROOT))]=r49.sha(p)
 models=[]
 for k in old['seeds']:
  p=prev/str(k)/'selected.json';v=js(p); sha[str(p.relative_to(ROOT))]=r49.sha(p)
  models.append((v['objective'],k,v['steps'],v['sha']))
 score,seed,steps,h=min(models); p=prev/str(seed)/f'{steps}.zip'; mod=str(p.relative_to(ROOT));sha[mod]=h
 for f in ('r67.py','PROTOCOL.md'):sha['r67/'+f]=r49.sha(P/f)
 assert all(r49.sha(ROOT/f)==v for f,v in sha.items())
 groups={s:cases(s) for s in ('val','test')};used={c['test_seed'] for a in old['splits'].values() for c in a}
 for g in ('r60','r65'):used|={c['test_seed'] for c in js(ROOT/g/'run'/'lock.json')['cases']}
 for x in groups.values():
  assert len(x)==64 and len({c['id'] for c in x})==64
  u={c['test_seed'] for c in x};assert len(u)==32 and not u&used;used|=u
  assert all(0<=c['before']<=.55 and 0<=c['after']<=.55 and min(c['fr_after'])>=0 for c in x)
 return dict(splits=groups,sha=sha,learned=dict(seed=seed,steps=steps,path=mod,sha=h,objective=score),checkpoints=old['checkpoints'],scalar=SCALAR,axis=AXIS,cap=CAP.tolist(),limits=LIM.tolist())
class Task(r66.Task):
 def step(self,action):
  a=.5*(np.clip(np.asarray(action),-1.,1.)+1.)
  if len(a)==1:a=np.repeat(a,2)
  dv,rv=self.dob.copy(),self.rl.copy();mix=(1.-a)*dv+a*rv
  assert np.all(abs(mix)<=CAP+1e-10) and np.all(abs(self.anchor+mix)<=LIM+1e-10)
  self.dob=mix;out=super().step([-1.])
  if self.capture:self.trace[-1].update(alpha=a.tolist(),dob=dv.tolist(),rl=rv.tolist())
  return out
def metric(e,c,pi):
 m=r60.score(e,c,pi); t=np.array([v['t'] for v in e.trace])-c['event_step']*.02
 a=np.array([v['alpha'] for v in e.trace]); q=np.abs(np.rad2deg([v['q'] for v in e.trace]));early=(t>1e-9)&(t<=.5+1e-9)
 m.update(early_error_peak=np.max(q[early],axis=0).tolist() if early.any() else None,alpha_mean=a.mean(axis=0).tolist())
 return m
def const(a):return lambda o,t:2.*np.asarray(a)-1.
def subset(rows,t,g):
 return [r['score'] for r in rows if r['case']['tier']==t and (g=='change' and not r['case']['plant'].startswith('sham') or g=='sham' and r['case']['plant'].startswith('sham') or g==r['case']['plant']+'-'+r['case']['noise'])]
def mean(rows,k):
 return np.mean(np.asarray([s[k] if s[k] is not None else (40.,40.) for s in rows]),axis=0)
def selection(rows,dob):
 costs=[];floors=[];breach=miss=end=0
 for t in ('rest','moving'):
  a,b,s,h=[subset(x,t,g) for x,g in ((rows,'change'),(dob,'change'),(rows,'sham'),(dob,'sham'))]
  n=sum(q['sustained'] for q in a); floors.append(max(0,18-n));miss+=24-n;end+=24-sum(q['finish_band'] for q in a)
  ma=mean(a,'late');mb=mean(b,'late');ta=mean(a,'effort');tb=mean(b,'effort')
  breach+=int(ma[0]>mb[0]+.10)+int(np.any(ta>1.05*tb))+int(np.any(mean(s,'late')>mean(h,'late')+.15))+int(np.any(mean(s,'effort')>1.05*mean(h,'effort')))
  for p in TYPES[2:]:
   for w in r49.SENSOR:breach+=int(np.any(mean(subset(rows,t,p+'-'+w),'late')>mean(subset(dob,t,p+'-'+w),'late')+.10))
  costs.append(float(ma[1]+.35*ma[0]+.005*np.sum(ta/LIM**2)))
 return [sum(not r['score']['complete'] for r in rows),max(floors),breach,miss,end,max(costs)]
def fits(rows,name):
 f={};known={}
 for c in rows:
  if c['pair'] not in known:known[c['pair']]=r55.calibrate([c])[c['id']]
  f[c['id']]=known[c['pair']]
 r49.save(D/f'{name}-fits.json',f);return f
def oldfixtures(ex,lock):
 a=r66.fixture(ex,js(ROOT/'r66/run/lock.json')); x=js(ROOT/'r65/run/lock.json')['cases'][:2];f=js(ROOT/'r65/run/fits.json')
 b=Task(x,f,ex,capture=True);c=r66.Task(x,f,ex,capture=True);n=0
 for q in x:
  for i in (0.,.375,1.):
   assert r60.score(b,q,const((i,i)))==r60.score(c,q,r66.const(i))
   assert len(b.trace)==len(c.trace)==200
   for u,v in zip(b.trace,c.trace):
    assert all(u[k]==v[k] for k in v if k!='alpha') and u['alpha']==[v['alpha']]*2
   n+=200
 a['exact_R66_diagonal_steps']=n;return a
def rollout(rows,fs,ex,methods,raw=None):
 e=Task(rows,fs,ex,capture=True);out=[]
 for n,c in enumerate(rows):
  for tag,pi in methods.items():
   m=metric(e,c,pi);out.append(dict(case=c,arm=tag,score=m,cal=fs[c['id']]))
   if raw:raw.write(json.dumps(dict(id=c['id'],arm=tag,x=e.x.tolist(),ev=e.ev,tr=e.trace),allow_nan=False,separators=(',',':'))+'\n')
  if raw and n%8==7:print('HOLDOUT',n+1,len(rows),flush=True)
 return out
def main():
 D.mkdir(exist_ok=True); p=D/'lock.json';stage=sys.argv[1]
 if stage=='freeze':
  assert not p.exists();r49.save(p,freeze());print('FROZEN',r49.sha(p),flush=True);return
 L=js(p);assert L==json.loads(json.dumps(freeze())); ex=r56.policy(55101,L)
 if stage=='val':
  r49.save(D/'preflight.json',oldfixtures(ex,L));print('FIXTURES',js(D/'preflight.json'),flush=True)
  val=L['splits']['val'];f=fits(val,'val');out={}
  for a in sorted(set(SCALAR+AXIS)):
   k=f'{a[0]}-{a[1]}';out[k]=rollout(val,f,ex,{k:const(a)});print('VALIDATION',k,flush=True)
  s={k:selection(v,out['0.0-0.0']) for k,v in out.items()}
  winner=lambda a:min(a,key=lambda z:(s[f'{z[0]}-{z[1]}'],z))
  r49.save(D/'validation.json',out);r49.save(D/'selection.json',dict(scalar=winner(SCALAR),axis=winner(AXIS),cv=s,validation_sha=r49.sha(D/'validation.json'),lock_sha=r49.sha(p)))
  print('SEALED',r49.sha(D/'selection.json'),js(D/'selection.json')['scalar'],js(D/'selection.json')['axis'],flush=True)
 elif stage=='test':
  a=js(D/'selection.json'); assert a['validation_sha']==r49.sha(D/'validation.json') and a['lock_sha']==r49.sha(p)
  te=L['splits']['test'];fc=fits(te,'test');nn=DDPG.load(ROOT/L['learned']['path'],device='cpu')
  methods=dict(dob=const((0.,0.)),frozen=const((1.,1.)),scalar=const(a['scalar']),axis=const(a['axis']),learned=lambda o,t:nn.predict(o,deterministic=True)[0])
  for tier in ('rest','moving'):
   with gzip.open(D/f'{tier}.jsonl.gz','wt',compresslevel=3) as raw:
    x=rollout([c for c in te if c['tier']==tier],fc,ex,methods,raw)
   r49.save(D/f'{tier}-scores.json',x)
 else:raise ValueError(stage)
if __name__=='__main__':main()
