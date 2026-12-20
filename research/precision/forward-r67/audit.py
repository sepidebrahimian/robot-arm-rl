"""Recompute R67 coordinate limits and control independently from native states and applied-torque traces."""
from pathlib import Path
import gzip,json
import numpy as np
from stable_baselines3 import DDPG
from robot_arm_rl.dynamics import PhysicalParams,model_terms,rk4_step
import r49,r50,r54,r55,r56,r58,r67 as exp
P=Path(__file__).parent;D=P/'run'
def js(p):return json.loads(Path(p).read_text())
L=js(D/'lock.json');limit=np.array([20.,8.]);cap=np.array([1.2,.60])
def eq(a,b,t=1e-10):np.testing.assert_allclose(a,b,rtol=0,atol=t)
assert all(r49.sha(P.parent/f)==v for f,v in L['sha'].items())
assert js(D/'preflight.json')['exact_R66_diagonal_steps']==1200
a=js(D/'selection.json');val=js(D/'validation.json')
assert a['validation_sha']==r49.sha(D/'validation.json') and a['lock_sha']==r49.sha(D/'lock.json')
assert all({r['case']['id'] for r in v}=={q['id'] for q in L['splits']['val']} for v in val.values())
assert not ({c['test_seed'] for c in L['splits']['val']}&{c['test_seed'] for c in L['splits']['test']})
def obj(rows,ref):
 from collections import defaultdict
 d=defaultdict(list);b=defaultdict(list)
 for bank,out in ((rows,d),(ref,b)):
  for r in bank:
   c=r['case'];t=c['tier'];p=c['plant'];m=r['score']
   out[t,'s' if p.startswith('sham') else 'c'].append(m)
   out[t,p,c['noise']].append(m)
 def av(q,k):
  return np.stack([m[k] if m[k] is not None else [40,40] for m in q]).mean(0)
 f=[];g=miss=finish=0;z=[]
 for t in ('rest','moving'):
  rt,r0,st,s0=d[t,'c'],b[t,'c'],d[t,'s'],b[t,'s']
  n=sum(m['sustained'] for m in rt); f.append(max(0,18-n));miss+=24-n;finish+=24-sum(m['finish_band'] for m in rt)
  dr=av(rt,'late')-av(r0,'late')
  g+=int(dr[0]>.10)+int(any(av(rt,'effort')>1.05*av(r0,'effort')))+int(any(av(st,'late')>av(s0,'late')+.15))+int(any(av(st,'effort')>1.05*av(s0,'effort')))
  for k in d:
   if len(k)==3 and k[0]==t and not k[1].startswith('sham'):g+=int(any(av(d[k],'late')>av(b[k],'late')+.10))
  z.append(float(av(rt,'late')@[.35,1.]+.005*(av(rt,'effort')@(1./limit**2))))
 return (sum(not r['score']['complete'] for r in rows),max(f),g,miss,finish,max(z))
for k,v in val.items():eq(obj(v,val['0.0-0.0']),a['cv'][k],1e-14)
for name in ('scalar','axis'):
 assert a[name]==min(L[name],key=lambda v:(a['cv'][f'{v[0]}-{v[1]}'],v))
models={'learned':DDPG.load(P.parent/L['learned']['path'],device='cpu')}
ex=DDPG.load(P.parent/L['checkpoints']['55101']['file'],device='cpu')
def feasible(base,req):
 available=np.where(req>=0,limit-base,limit+base);ab=abs(req)
 return min(1.,*np.divide(np.minimum(cap,available),ab,out=np.ones(2),where=ab>0))*req
def innovation(y,u,p):
 if len(u)<5:return np.zeros(2)
 q=[];v=[]
 f=p.L1*(p.m2*p.L2*.5+p.mp*p.L2);A=np.array([[2.,1.],[1.,0.]])
 for x in y[-6:]:
  mm,cc,gg,bb=model_terms(x[:2],x[2:],p);Dmat=-f*np.sin(x[1])*x[3]*A
  q.append(mm@x[2:]);v.append(cc+gg+bb-Dmat@x[2:])
 return (.02*np.sum(u[-5:],axis=0)-(q[-1]-q[0]+.02*(.5*v[0]+np.sum(v[1:-1],axis=0)+.5*v[-1])))/.10
def actions(net,observed,target,sc,shift,threshold=3e-7):
 arr=np.asarray(observed);target=np.asarray(target)
 bat=np.clip(net.predict(arr,deterministic=True)[0].ravel(),-1,1)*sc+shift
 err=abs(bat-target);m=err.max()
 for i in np.flatnonzero(err>threshold):
  out=float(np.clip(net.predict(arr[i],deterministic=True)[0][0],-1,1))*sc+shift
  eq(out,target[i],1.2e-6)
 return m
import itertools
R=js(D/'rest-scores.json')+js(D/'moving-scores.json'); idx={(r['case']['id'],r['arm']):r for r in R};assert len(idx)==len(R)==320
sel=a; fits=js(D/'test-fits.json'); n=f=matched=0;seen=set();max_ex=max_ar=0.
for line in itertools.chain.from_iterable(gzip.open(D/f'{t}.jsonl.gz','rt') for t in ('rest','moving')):
 j=json.loads(line); key=(j['id'],j['arm']); assert key not in seen;seen.add(key)
 row=idx[key];c=row['case'];m=row['score'];tr=j['tr'];ref=r58.ref_of(c['route'])
 init=r54.start(c,ref);eq(j['x'],init)
 h=r49.Memory(init+r49.tape(c['test_seed'],c['noise'])[0]);h.latest[:2]=fits[c['id']]['fit'];s=r50.Scalar(h)
 tape=r49.tape(c['test_seed'],c['noise']); u=[];yy=[init+tape[0]];z=init;prev_int=0.
 obs12=[];obs22=[];de=[];al=[];eall=[];tall=[];dt=[]
 for k,r in enumerate(tr):
  n+=1; q,dq,ddq=ref.at(k*.02); p=s.physical(); y=yy[-1]; M,C,G,B=model_terms(y[:2],y[2:],p)
  assert r['k']==k+1 and r['obs_i']==r['est_i']==k
  eq(y,r['raw_sample']);eq(z,r['z_pre']);eq(y,r['pred']);eq(r['integral_before'],prev_int);eq(q[1]-y[1],r['measured_error2'])
  base=M@(ddq+64*(q-y[:2])+16*(dq-y[2:]))+C+G+B; eq(base,r['base'])
  core=np.clip(np.r_[(q-y[:2])/.12,(dq-y[2:])/.8,dq/1.8,ddq/10.,s.latest[4]/.55,base[1]/8.,(u[-1][1] if u else 0.)/8.,prev_int/.20],-10,10).astype(np.float32)
  miss=innovation(yy,u,p);eq(miss,r['observed_missing'])
  dab=.60*miss;rab=M[:,1]*np.linalg.solve(M,[0.,r['actor_elbow']])[1]; anchor=np.clip(base,-limit,limit)
  dv,rv=feasible(anchor,dab),feasible(anchor,rab);eq(dab,r['dob_req']);eq(rab,r['rl_req']);eq(dv,r['dob']);eq(rv,r['rl'])
  obs12.append(core);obs22.append(np.clip(np.r_[core,miss/cap,dab/cap,dv/cap,rab/cap,rv/cap],-10,10).astype(np.float32));de.append(r['actor_elbow']);al.append(r['alpha'])
  a=np.asarray(r['alpha']);assert np.all((0.<=a)&(a<=1.))
  if key[1] in ('dob','frozen','scalar','axis'):eq(a,dict(dob=[0.,0.],frozen=[1.,1.],scalar=sel['scalar'],axis=sel['axis'])[key[1]])
  else:eq(a[0],a[1])
  v=(1-a)*dv+a*rv; raw=anchor+v;ap=np.clip(raw/limit,-1.,1.)*limit; actual=ap-anchor
  assert np.all(abs(actual)<=cap+1e-10) and np.all(abs(ap)<=limit+1e-10)
  eq(raw,r['raw']);eq(ap,r['u']);eq(actual,r['actual']);eq(ap,r['est_u'])
  aw=actual[1];ep=q[1]-y[1]
  if not ((raw[1]>=8 or aw>=.60-1e-10) and ep>0 or (raw[1]<=-8 or aw<=-.60+1e-10) and ep<0):
   prev_int=float(np.clip(prev_int+.02*ep,-.20,.20))
  eq(prev_int,r['integral_after']); z_next=np.asarray(r['z'])
  if True:
   post=k>=c['event_step']; true=PhysicalParams(.5,.5,*c['nuisance'][:2],*(c['fr_after'] if post else c['nuisance'][2:]),9.81,c['after'] if post else c['before'])
   zz=z
   for _ in range(round(r['dt']/.002)):zz=rk4_step(zz,ap,true,.002)
   eq(zz,z_next);matched+=1
  if k==c['event_step']:
   assert j['ev']['before']==c['before'] and j['ev']['after']==c['after'] and j['ev']['friction_before']==c['nuisance'][2:] and j['ev']['friction_after']==c['fr_after']
   eq(j['ev']['z'],z);eq(j['ev']['ref_qdot'],dq)
  if k+1==len(tr):assert bool(j['ev'])==(c['event_step']<len(tr))
  z=z_next;u.append(ap);yy.append(z+tape[k+1]);s.push(u[-1],yy[-1]);eq(s.latest,r['post'])
  qe=ref.at(r['t'])[0]-z[:2];eq(qe,r['q']);eall.append(np.rad2deg(qe));tall.append(r['t']);dt.append(r['dt'])
 max_ex=max(max_ex,actions(ex,obs12,de,.60,0.))
 if key[1] in models:max_ar=max(max_ar,actions(models[key[1]],obs22,np.asarray(al)[:,0],.50,.50))
 eall=np.array(eall);tall=np.array(tall); a=tall-c['event_step']*.02; late=(a>1+1e-9)&(a<=2.4+1e-9)
 if late.any():eq(np.sqrt(np.mean(eall[late]**2,axis=0)),m['late'])
 early=(a>1e-9)&(a<=.5+1e-9);ok=np.max(abs(eall),axis=1)<=.75+1e-12
 if early.any():eq(np.max(abs(eall[early]),axis=0),m['early_error_peak'])
 ss=(a>=2.2-1e-10)&(a<=2.4+1e-10); fs=tall>=3.80-1e-10
 assert m['sustained']==(ss.sum()==11 and all(ok[ss])) and m['finish_band']==(fs.sum()==11 and all(ok[fs]))
 eq(np.sum(np.array(dt)[:,None]*np.array(u)**2,axis=0),m['effort'])
 assert m['complete']==(len(tr)==200 and tr[-1]['trunc'] and not tr[-1]['term']);f+=m['complete']
 eq(np.mean(al,axis=0),m['alpha_mean'])
assert seen==set(idx)
print('AUDITED',len(seen),'attempts',f,'complete',n,'decisions',matched,'native RK4 commands; both fixed-grid selections independently verified; max floating batch expert/arb',max_ex,max_ar)
