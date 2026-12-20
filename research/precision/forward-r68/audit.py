"""Recompute R68 predicted costs and raw native physics independently from native states and applied-torque traces."""
from pathlib import Path
import gzip,json
import numpy as np
from stable_baselines3 import DDPG
from robot_arm_rl.dynamics import PhysicalParams,model_terms,rk4_step
import r49,r50,r54,r55,r56,r58,r68 as exp
P=Path(__file__).parent;D=P/'run'
def js(p):return json.loads(Path(p).read_text())
L=js(D/'lock.json');limit=np.array([20.,8.]);cap=np.array([1.2,.60])
def eq(a,b,t=1e-10):np.testing.assert_allclose(a,b,rtol=0,atol=t)
assert all(r49.sha(P.parent/f)==v for f,v in L['sha'].items())
assert js(D/'preflight.json')=={'R66_fixed_steps':1200,'zero_residual_holds_previous':True,'native_model_probe':True}
assert len({c['id'] for c in L['cases']})==64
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
def native_cost(y,p,refs,anchor,dv,rv,prev):
 aa=(0.,.25,.5,.75,1.); out=[]
 for a in aa:
  charge=.001*(a-prev)**2; z=np.array(y); hold=(1.-a)*dv+a*rv
  for j in range(4):
   if j==0:b=anchor;v=hold
   else:
    q,x,dd=refs[j];m,cc,gg,bb=model_terms(z[:2],z[2:],p);tmp=m@(dd+64*(q-z[:2])+16*(x-z[2:]))+cc+gg+bb
    b=np.clip(tmp,-limit,limit);v=feasible(b,hold)
   u=b+v;z=rk4_step(z,u,p,.02); q,dq,_=refs[j+1]
   a0=((q-z[:2])/.06)**2;a1=((dq-z[2:])/.8)**2
   charge+=(a0@[.40,1.]+.02*a1.sum()+.015*np.sum((u/limit)**2)+.012*np.sum((v/cap)**2))/4
  out.append(float(charge))
 return np.array(out)
import itertools
R=js(D/'rest-scores.json')+js(D/'moving-scores.json'); idx={(r['case']['id'],r['arm']):r for r in R};assert len(idx)==len(R)==256
fits=js(D/'test-fits.json'); n=f=matched=predicted=knees=0; knee_delta=0.; max_torque=np.zeros(2);max_resid=np.zeros(2);seen=set();max_ex=prediction_delta=0.
for line in itertools.chain.from_iterable(gzip.open(D/f'{t}.jsonl.gz','rt') for t in ('rest','moving')):
 j=json.loads(line); key=(j['id'],j['arm']); assert key not in seen;seen.add(key)
 row=idx[key];c=row['case'];m=row['score'];tr=j['tr'];ref=r58.ref_of(c['route'])
 init=r54.start(c,ref);eq(j['x'],init)
 h=r49.Memory(init+r49.tape(c['test_seed'],c['noise'])[0]);h.latest[:2]=fits[c['id']]['fit'];s=r50.Scalar(h)
 tape=r49.tape(c['test_seed'],c['noise']); u=[];yy=[init+tape[0]];z=init;prev_int=0.
 obs12=[];de=[];al=[];eall=[];tall=[];dt=[]; prev=.125; refs=[ref.at(j*.02) for j in range(205)]
 for k,r in enumerate(tr):
  n+=1; q,dq,ddq=ref.at(k*.02); p=s.physical(); y=yy[-1]; M,C,G,B=model_terms(y[:2],y[2:],p)
  assert r['k']==k+1 and r['obs_i']==r['est_i']==k
  eq(y,r['raw_sample']);eq(z,r['z_pre']);eq(y,r['pred']);eq(r['integral_before'],prev_int);eq(q[1]-y[1],r['measured_error2'])
  base=M@(ddq+64*(q-y[:2])+16*(dq-y[2:]))+C+G+B; eq(base,r['base'])
  core=np.clip(np.r_[(q-y[:2])/.12,(dq-y[2:])/.8,dq/1.8,ddq/10.,s.latest[4]/.55,base[1]/8.,(u[-1][1] if u else 0.)/8.,prev_int/.20],-10,10).astype(np.float32)
  miss=innovation(yy,u,p);eq(miss,r['observed_missing'])
  dab=.60*miss;rab=M[:,1]*np.linalg.solve(M,[0.,r['actor_elbow']])[1]; anchor=np.clip(base,-limit,limit)
  dv,rv=feasible(anchor,dab),feasible(anchor,rab);eq(dab,r['dob_req']);eq(rab,r['rl_req']);eq(dv,r['dob']);eq(rv,r['rl'])
  obs12.append(core);de.append(r['actor_elbow']);al.append(r['alpha'])
  a=float(r['alpha'][0]);eq(a,r['alpha'][1])
  if key[1]!='predictive':
   eq(a,dict(dob=0.,frozen=1.,scalar=.125)[key[1]]);assert r['prediction'] is None
  else:
   p0,cost=r['prediction'];eq(p0,prev)
   nc=native_cost(y,p,refs[k:k+5],anchor,dv,rv,prev)
   prediction_delta=max(prediction_delta,float(np.max(abs(nc-cost))))
   eq(nc,cost,1e-10)
   vals=(0.,.25,.5,.75,1.);a0=min(range(5),key=lambda j:(nc[j],abs(vals[j]-prev),vals[j]))
   eq(a,vals[a0]);prev=a;predicted+=1
  v=(1-a)*dv+a*rv; raw=anchor+v;ap=np.clip(raw/limit,-1.,1.)*limit; actual=ap-anchor
  assert np.all(abs(actual)<=cap+1e-10) and np.all(abs(ap)<=limit+1e-10)
  eq(raw,r['raw']);eq(ap,r['u']);eq(actual,r['actual']);eq(ap,r['est_u'])
  recorded_u=np.array(r['u']); recorded_delta=np.array(r['actual']);assert np.all(abs(recorded_u)<=limit+1e-10) and np.all(abs(recorded_delta)<=cap+1e-10)
  max_torque=np.maximum(max_torque,abs(recorded_u));max_resid=np.maximum(max_resid,abs(recorded_delta))
  aw=actual[1];ep=q[1]-y[1]
  # Exact saturating comparison is discontinuous at +/-8. Reconstructed
  # raw and receipt were checked numerically above; use those exact stored
  # inputs for this branch only, after independently evaluating predicted torque.
  strict=float(r['raw'][1]); received=float(r['actual'][1]); measured=float(r['measured_error2'])
  nat=not ((raw[1]>=8 or aw>=.60-1e-10) and ep>0 or (raw[1]<=-8 or aw<=-.60+1e-10) and ep<0)
  log=not ((strict>=8 or received>=.60-1e-10) and measured>0 or (strict<=-8 or received<=-.60+1e-10) and measured<0)
  if nat!=log:
   assert abs(abs(strict)-8)<1e-10 or abs(abs(received)-(.60-1e-10))<1e-10 or abs(measured)<1e-10
   knees+=1; knee_delta=max(knee_delta,abs(strict-raw[1]),abs(received-aw),abs(measured-ep))
  if log:prev_int=float(np.clip(prev_int+.02*measured,-.20,.20))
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
print('AUDITED',len(seen),'attempts',f,'complete',n,'applied decisions',matched,'native RK4 commands;',predicted,'independent five-way preview decisions; max preview cost delta',prediction_delta,'and max frozen actor batch delta',max_ex,'strict binary knees',knees,'largest boundary discrepancy',knee_delta,'max actual torque/residual',max_torque.tolist(),max_resid.tolist())
