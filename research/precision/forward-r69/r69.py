from pathlib import Path
from dataclasses import replace
import gzip,json,sys
import numpy as np
from robot_arm_rl.dynamics import model_terms,rk4_step
import r49,r55,r56,r57,r58,r60,r65,r66,r67,r68
P=Path(__file__).resolve().parent; D=P/'run'; ROOT=P.parent
CAP=r68.CAP; LIM=r68.LIM; TYPES=r66.TYPES; A=r68.A; H=r68.H;DT=r68.DT;INIT=r68.INIT
OFFSET=.10; RATE=.25; FACT={'nominal':(False,False),'rate':(False,True),'robust':(True,False),'robust_rate':(True,True)}
def js(p):return json.loads(Path(p).read_text())
SPECS={
 'test':[(8.53,-6.83,5.32,-4.59,-47.3,62.9,.45),(7.19,-7.05,-4.38,5.63,-51.1,57.5,.47)]}
def shape(split,i):
 a,b,c,d,qa,qb,h=SPECS[split][i]
 return dict(family=f'{split}-r69-{i}',anchor=[qa,qb],amp=[[a,b],[c,d],[.73+.16*i,-.64-.19*i]],freq=[1,2,5-i],hold=h,duration=4-h,
         blend=dict(amp=[[-4.3,3.04],[3.22 if i==0 else 2.40,-1.80 if i==0 else -1.60],[.47,-.39]],freq=[1,3-i,4+i],hold=h,duration=4-h))
def cases(split):
 g=np.random.default_rng(dict(test=693813)[split]);out=[]
 for j,p in enumerate(TYPES):
  for i in (j%2,):
   rt=shape(split,i);ref=r58.ref_of(rt)
   v={k:float(np.linalg.norm(ref.at(.02*k)[1])) for k in range(52,80)}
   moved=min((k for k in v if v[k]>=.2),key=lambda k:abs(v[k]-.32))
   for n in r49.SENSOR:
    for m in range(1):
     if p=='sham0':b=a=0.
     elif p=='shamL' or p.startswith('visc'):b=a=g.uniform(.13,.37)
     elif p.endswith('Up'):
      b=g.uniform(.01,.17);a=b+g.uniform(.14,.27)
     else:
      a=g.uniform(.015,.13);b=a+g.uniform(.14,.28)
     if p.startswith(('visc','both')):
      if p.endswith('Up'):
       fr=g.uniform(.028,.047,2);fa=fr+g.uniform(.034,.064,2)
      else:
       fr=g.uniform(.068,.095,2);fa=fr-g.uniform(.027,.047,2)
     else:fr=fa=g.uniform(.039,.065,2)
     z=dict(pair=f'{split}-{p}-{i}-{n}-{m}',plant=p,route=rt,noise=n,nuisance=[float(g.uniform(.90,1.13)),float(g.uniform(.90,1.12)),*fr.tolist()],
       before=b,after=a,fr_after=fa.tolist(),start_offset=g.uniform(-1.25,1.25,2).tolist(),cal_seed=int(g.integers(10**8,2*10**9)),test_seed=int(g.integers(10**8,2*10**9)))
     for tier,k in (('rest',17+3*i),('moving',moved)):
      out.append(dict(z,id=f'r69-{tier}-{z["pair"]}',tier=tier,motion=tier,event_step=k))
 return sorted(out,key=lambda q:(q['tier']=='moving',q['id']))
def freeze():
 old=js(ROOT/'r68/run/lock.json'); ss=old['sha'].copy()
 for file in ('r68/run/lock.json','r69/r69.py','r69/PROTOCOL.md'):
  ss[file]=r49.sha(ROOT/file)
 assert all(r49.sha(ROOT/f)==v for f,v in ss.items())
 base=cases('test'); assert len(base)==32 and len({c['id'] for c in base})==32
 assert set(c['plant'] for c in base)==set(TYPES)
 used={c['test_seed'] for c in old['cases']}
 for g in ('r66','r67'):used|={c['test_seed'] for arr in js(ROOT/g/'run/lock.json')['splits'].values() for c in arr}
 for g in ('r60','r65'):used|={c['test_seed'] for c in js(ROOT/g/'run/lock.json')['cases']}
 assert len({c['test_seed'] for c in base})==16 and not {c['test_seed'] for c in base}&used
 assert all(0<=c['before']<=.55 and 0<=c['after']<=.55 and min(c['fr_after'])>=0 for c in base)
 return dict(cases=base,sha=ss,checkpoints=old['checkpoints'],choices=A.tolist(),horizon=H,dt=DT,offset=OFFSET,tip_bounds=[0,.55],rate=RATE,initial_alpha=INIT,cap=CAP.tolist(),limits=LIM.tolist())
def points(p,offset=OFFSET):
 # Row zero uses identical nominal object (keep numerical ties of R68).
 return (p,replace(p,mp=float(np.clip(p.mp-offset,0.,.55))),replace(p,mp=float(np.clip(p.mp+offset,0.,.55))))
def pick(rows,prev,robust,rate):
 q=rows.max(axis=0) if robust else rows[0]
 valid=np.flatnonzero(abs(A-prev)<=RATE+1e-14) if rate else range(len(A))
 return min(valid,key=lambda i:(q[i],abs(A[i]-prev),A[i]))
class Task(r68.Task):
 mode2='nominal'
 def select69(self):
  p=self.s.physical(); args=(self.preview[self.k],self.anchor,self.dob,self.rl,self.prev)
  rows=np.stack([r68.predict(self.ys[self.k],pp,*args)[1] for pp in points(p)])
  i=pick(rows,self.prev,*FACT[self.mode2]);self.pc=(self.prev,rows.tolist());self.prev=A[i]
  return r67.const((A[i],A[i]))(None,None)
def shadow(ex):
 old=js(ROOT/'r65/run/lock.json')['cases'];fs=js(ROOT/'r65/run/fits.json'); cs=old[:1]
 a=Task(cs,fs,ex,capture=True);b=r68.Task(cs,fs,ex,capture=True);n=0
 for c in cs:
  ref=r58.ref_of(c['route']); reps=[ref.at(j*DT) for j in range(205)]
  a.preview=b.preview=[reps[j:j+H+1] for j in range(201)]
  assert r60.score(a,c,lambda o,e:e.select69())==r60.score(b,c,lambda o,e:e.select())
  for q,v in zip(a.trace,b.trace):
   assert all(q[k]==v[k] for k in v if k!='prediction')
   assert q['prediction'][0]==v['prediction'][0] and q['prediction'][1][0]==v['prediction'][1]
   n+=1
 from robot_arm_rl.dynamics import load_nominal
 p=load_nominal(ROOT/'r42/pinned/configs/study.json');points0=points(p,0)
 assert points0[0]==points0[1]==points0[2]
 assert [pp.mp for pp in points(replace(p,mp=.0))]==[0,0,.1]
 rows=np.array([[0,1,2,3,4],[20,3,4,5,6],[1,1,1,1,1.]])
 assert (pick(rows,1.,False,False),pick(rows,1.,False,True),pick(rows,1.,True,False),pick(rows,1.,True,True))==(0,3,1,3)
 return dict(R68_nominal_exact_steps=n,zero_offset_exact=True,tip_bounds=True,factorial_pick_fixture=True)
def rollout(cs,fs,ex,raw):
 e=Task(cs,fs,ex,capture=True);out=[];cmd={k:r67.const((w,w)) for k,w in (('dob',0.),('frozen',1.),('scalar',INIT))};cmd.update({k:lambda o,e:e.select69() for k in FACT})
 for i,c in enumerate(cs,1):
  ref=r58.ref_of(c['route']); reps=[ref.at(j*DT) for j in range(200+H+1)];e.preview=[reps[j:j+H+1] for j in range(201)]
  for name,pi in cmd.items():
   e.mode2=name;m=r67.metric(e,c,pi);out.append(dict(case=c,arm=name,score=m,cal=fs[c['id']]))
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
 assert stage=='test' and js(D/'preflight.json')['R68_nominal_exact_steps']==200
 cs=L['cases'];fc={};known={}
 for c in cs:
  if c['pair'] not in known:known[c['pair']]=r55.calibrate([c])[c['id']]
  fc[c['id']]=known[c['pair']]
 r49.save(D/'test-fits.json',fc)
 for t in ('rest','moving'):
  with gzip.open(D/f'{t}.jsonl.gz','wt',compresslevel=3) as raw:
   x=rollout([c for c in cs if c['tier']==t],fc,ex,raw)
  r49.save(D/f'{t}-scores.json',x)
if __name__=='__main__':main()
