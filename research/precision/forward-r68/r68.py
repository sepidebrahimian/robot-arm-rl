from pathlib import Path
import gzip,json,sys
import numpy as np
from robot_arm_rl.dynamics import model_terms,rk4_step
import r49,r55,r56,r57,r58,r60,r65,r66,r67
P=Path(__file__).resolve().parent; D=P/'run'; ROOT=P.parent
CAP=r66.CAP; LIM=r66.LIM; TYPES=r66.TYPES
A=np.arange(5,dtype=float)*.25; H=4; DT=.02; INIT=.125
def js(p):return json.loads(Path(p).read_text())
SPECS={
 'test':[(8.44,-6.56,5.83,-4.66,-47.6,65.1,.46),(7.02,-7.27,-4.29,5.94,-49.7,59.1,.48)]}
def shape(split,i):
 a,b,c,d,qa,qb,h=SPECS[split][i]
 return dict(family=f'{split}-r68-{i}',anchor=[qa,qb],amp=[[a,b],[c,d],[.73+.16*i,-.64-.19*i]],freq=[1,2,5-i],hold=h,duration=4-h,
         blend=dict(amp=[[-4.3,3.04],[3.22 if i==0 else 2.40,-1.80 if i==0 else -1.60],[.47,-.39]],freq=[1,3-i,4+i],hold=h,duration=4-h))
def cases(split):
 g=np.random.default_rng(dict(test=681927)[split]);out=[]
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
      out.append(dict(z,id=f'r68-{tier}-{z["pair"]}',tier=tier,motion=tier,event_step=k))
 return sorted(out,key=lambda q:(q['tier']=='moving',q['id']))
def freeze():
 old=js(ROOT/'r67/run/lock.json'); ss=old['sha'].copy()
 del ss[old['learned']['path']]
 for file in ('r67/run/lock.json','r67/run/selection.json','r68/r68.py','r68/PROTOCOL.md'):
  ss[file]=r49.sha(ROOT/file)
 assert all(r49.sha(ROOT/f)==v for f,v in ss.items())
 sel=js(ROOT/'r67/run/selection.json'); assert sel['scalar']==[INIT,INIT]
 base=cases('test'); assert len(base)==64 and len({c['id'] for c in base})==64
 used={c['test_seed'] for a in old['splits'].values() for c in a};old66=js(ROOT/'r66/run/lock.json')
 used|={c['test_seed'] for a in old66['splits'].values() for c in a}
 for g in ('r60','r65'): used|={c['test_seed'] for c in js(ROOT/g/'run/lock.json')['cases']}
 assert len({c['test_seed'] for c in base})==32 and not {c['test_seed'] for c in base}&used
 assert all(0<=c['before']<=.55 and 0<=c['after']<=.55 and min(c['fr_after'])>=0 for c in base)
 return dict(cases=base,sha=ss,checkpoints=old['checkpoints'],choices=A.tolist(),horizon=H,dt=DT,initial_alpha=INIT,cap=CAP.tolist(),limits=LIM.tolist())
def terms(z,p):
 q1,q2,v1,v2=z.T; a2=p.m2*p.L2*.5+p.mp*p.L2; h=p.L1*a2*np.sin(q2); k=p.L1*a2*np.cos(q2)
 j=p.m2*p.L2**2/3+p.mp*p.L2**2; g2=p.g*a2*np.cos(q1+q2)
 m=p.m1*p.L1**2/3+(p.m2+p.mp)*p.L1**2+j+2*k; b=j+k
 n1=-h*(2*v1*v2+v2*v2)+g2+p.g*(p.m1*p.L1*.5+(p.m2+p.mp)*p.L1)*np.cos(q1)+p.b1*v1
 n2=h*v1*v1+g2+p.b2*v2
 return m,b,j,np.stack((n1,n2),axis=1)
def deriv(z,u,p):
 a,b,c,n=terms(z,p);y=u-n; det=a*c-b*b
 return np.c_[z[:,2:],(c*y[:,0]-b*y[:,1])/det,(a*y[:,1]-b*y[:,0])/det]
def pred_step(z,u,p):
 a=deriv(z,u,p);b=deriv(z+DT*.5*a,u,p);c=deriv(z+DT*.5*b,u,p);d=deriv(z+DT*c,u,p)
 return z+DT/6*(a+2*b+2*c+d)
def reproject(base,c):
 anchor=np.clip(base,-LIM,LIM); bound=np.minimum(CAP,np.where(c>=0,LIM-anchor,LIM+anchor));ab=np.abs(c)
 fac=np.minimum(1,np.min(np.divide(bound,ab,out=np.ones_like(ab),where=ab>0),axis=1))
 return anchor,c*fac[:,None]
def predict(y,p,refs,anchor,dob,rl,prev):
 z=np.repeat(y[None,:],len(A),axis=0); d=(1.-A[:,None])*dob+A[:,None]*rl
 costs=.001*(A-prev)**2
 for h in range(H):
  (q,v,a),(q1,v1,_)=refs[h:h+2]
  if h:
   m,b,j,n=terms(z,p); cmd=a+64*(q-z[:,:2])+16*(v-z[:,2:])
   base=np.c_[m*cmd[:,0]+b*cmd[:,1],b*cmd[:,0]+j*cmd[:,1]]+n
   anc,res=reproject(base,d)
  else:anc=anchor;res=d
  u=anc+res;z=pred_step(z,u,p);e=(q1-z[:,:2])/.06
  costs+=(e[:,1]**2+.40*e[:,0]**2+.02*np.sum(((v1-z[:,2:])/.8)**2,axis=1)+.015*np.sum((u/LIM)**2,axis=1)+.012*np.sum((res/CAP)**2,axis=1))/H
 assert np.isfinite(costs).all()
 i=min(range(len(A)),key=lambda i:(costs[i],abs(A[i]-prev),A[i]));return i,costs
class Task(r67.Task):
 def reset(self,*a,**kw):
  self.prev=INIT; self.pc=None
  return super().reset(*a,**kw)
 def select(self):
  i,c=predict(self.ys[self.k],self.s.physical(),self.preview[self.k],self.anchor,self.dob,self.rl,self.prev)
  self.pc=(self.prev,c.tolist());self.prev=A[i]
  return r67.const((A[i],A[i]))(None,None)
 def step(self,a):
  pc=self.pc;self.pc=None
  result=super().step(np.asarray(a,dtype=float))
  if self.capture:
   self.trace[-1]['prediction']=pc
  return result
def shadow(ex):
 old=js(ROOT/'r65/run/lock.json')['cases']; fs=js(ROOT/'r65/run/fits.json'); cs=old[:2]; a=Task(cs,fs,ex,capture=True);b=r66.Task(cs,fs,ex,capture=True);n=0
 for c in cs:
  for w in (0.,INIT,1.):
   assert r60.score(a,c,r67.const((w,w)))==r60.score(b,c,r66.const(w))
   for q,v in zip(a.trace,b.trace):
    assert q['alpha']==[v['alpha']]*2 and q['prediction'] is None and all(q[k]==v[k] for k in v if k!='alpha')
    n+=1
 from robot_arm_rl.dynamics import load_nominal
 p=load_nominal(ROOT/'r42/pinned/configs/study.json'); y=np.array([.3,-.6,.25,-.11]); ref=r58.ref_of(cs[0]['route']); refs=[ref.at(j*DT) for j in range(H+1)]
 u=np.clip(np.array([23.,-9.]),-LIM,LIM)
 np.testing.assert_allclose(pred_step(y[None,:],u[None,:],p)[0],rk4_step(y,u,p,DT),rtol=0,atol=2e-14)
 i,z=predict(y,p,refs,u,np.zeros(2),np.zeros(2),.5)
 assert A[i]==.5 and z[2]<=z.min()+1e-14
 return dict(R66_fixed_steps=n,zero_residual_holds_previous=True,native_model_probe=True)
def rollout(cs,fs,ex,raw):
 e=Task(cs,fs,ex,capture=True);out=[];cmd={k:r67.const((w,w)) for k,w in (('dob',0.),('frozen',1.),('scalar',INIT))};cmd['predictive']=lambda o,e:e.select()
 for i,c in enumerate(cs,1):
  ref=r58.ref_of(c['route']); reps=[ref.at(j*DT) for j in range(200+H+1)];e.preview=[reps[j:j+H+1] for j in range(201)]
  for name,pi in cmd.items():
   m=r67.metric(e,c,pi);out.append(dict(case=c,arm=name,score=m,cal=fs[c['id']]))
   raw.write(json.dumps(dict(id=c['id'],arm=name,x=e.x.tolist(),ev=e.ev,tr=e.trace),allow_nan=False,separators=(',',':'))+'\n')
  if i%4==0:print('HOLDOUT',c['tier'],i,len(cs),flush=True)
 return out
def main():
 D.mkdir(exist_ok=True); p=D/'lock.json'; stage=sys.argv[1]
 if stage=='freeze':
  assert not p.exists();r49.save(p,freeze());print('FROZEN',r49.sha(p),flush=True);return
 L=js(p);assert L==json.loads(json.dumps(freeze())); ex=r56.policy(55101,L)
 if stage=='preflight':
  r49.save(D/'preflight.json',shadow(ex));print('PREFLIGHT',js(D/'preflight.json'),flush=True);return
 assert stage=='test' and js(D/'preflight.json')['R66_fixed_steps']==1200
 cs=L["cases"];fc={};known={}
 for c in cs:
  if c['pair'] not in known:known[c['pair']]=r55.calibrate([c])[c['id']]
  fc[c['id']]=known[c['pair']]
 r49.save(D/'test-fits.json',fc)
 for t in ('rest','moving'):
  with gzip.open(D/f'{t}.jsonl.gz','wt',compresslevel=3) as raw:
   x=rollout([c for c in cs if c['tier']==t],fc,ex,raw)
  r49.save(D/f'{t}-scores.json',x)
if __name__=='__main__':main()
