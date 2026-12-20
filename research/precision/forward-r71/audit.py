"""Recompute R71 control/arbitration independently from native states and applied-torque traces."""
from pathlib import Path
import gzip,json
import numpy as np
from stable_baselines3 import DDPG
from robot_arm_rl.dynamics import PhysicalParams,model_terms,rk4_step
import r49,r50,r54,r55,r56,r58,r68,r71 as exp
P=Path(__file__).parent;D=P/'run'
def js(p):return json.loads(Path(p).read_text())
L=js(D/'lock.json');limit=np.array([20.,8.]);cap=np.array([1.2,.60])
def eq(a,b,t=1e-10):np.testing.assert_allclose(a,b,rtol=0,atol=t)
assert all(r49.sha(P.parent/f)==v for f,v in L['sha'].items())
assert js(D/'preflight.json')=={'exact_DOB_steps':400,'algebra_endpoints':1536,'expert_seed':55101,'split_counts':{'train':256,'val':32,'test':64}}
x=[{c['test_seed'] for c in L['splits'][s]} for s in ('train','val','test')]
assert not any(x[i]&x[j] for i,j in ((0,1),(0,2),(1,2)))
prior=set()
for j in ('r65','r66','r67','r68','r70'):
 b=js(P.parent/j/'run/lock.json')
 prior|={c['test_seed'] for z in (b['splits'].values() if 'splits' in b else [b['cases']]) for c in z}
assert not any(y&prior for y in x)
def objective(rows):
 assert {t['case']['id'] for t in rows}=={t['id'] for t in L['splits']['val']}
 a=[]
 for z in rows:
  if z['case']['plant'].startswith('sham'):continue
  t=z['score']; m=t['late'] or [20.,20.]
  a.append(m[1]+.35*m[0]+.5*(not t['sustained'])+.25*(not t['finish_band'])+.005*np.sum(np.asarray(t['effort'])/limit**2)+40*(not t['complete']))
 return float(np.mean(a))
models={}
for s in L['seeds']:
 q=D/str(s); vv=js(q/'validation.json')
 assert [z['steps'] for z in vv]==L['budgets']
 for z in vv:
  assert r49.sha(q/f"{z['steps']}.zip")==z['sha'];eq(objective(z['scores']),z['objective'],1e-14)
 v=js(q/'selected.json');assert v==min(vv,key=lambda z:(z['objective'],z['steps']))
 models[str(s)]=DDPG.load(q/f"{v['steps']}.zip",device='cpu')
expert_model=DDPG.load(P.parent/L['checkpoints']['55101']['file'],device='cpu')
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

prior_models={s:DDPG.load(P.parent/info['file'],device='cpu') for s,info in L['prior'].items()}
R=js(D/'scores.json'); idx={(r['case']['id'],r['arm']):r for r in R};assert len(idx)==len(R)==1216
fits=js(D/'test-fits.json')
def verify(line):
 n=f=matched=0;max_ex=max_ar=0.
 j=json.loads(line); key=(j['id'],j['arm']); 
 row=idx[key];c=row['case'];m=row['score'];tr=j['tr'];ref=r58.ref_of(c['route'])
 init=r54.start(c,ref);eq(j['x'],init)
 h=r49.Memory(init+r49.tape(c['test_seed'],c['noise'])[0]);h.latest[:2]=fits[c['id']]['fit'];s=r50.Scalar(h)
 tape=r49.tape(c['test_seed'],c['noise']); u=[];yy=[init+tape[0]];z=init;prev_int=0.
 obs12=[];obs22=[];de=[];acts=[];eall=[];tall=[];dt=[];prevw=.125
 refs=[ref.at(j*.02) for j in range(201+r68.H)] if key[1]=='predictive' else None
 learned=key[1] in models; direct=key[1].startswith('direct-'); projected=key[1].startswith('projected-'); recorded_true_acc=[]
 for k,r in enumerate(tr):
  n+=1; q,dq,ddq=ref.at(k*.02); p=s.physical(); y=yy[-1]; M,C,G,B=model_terms(y[:2],y[2:],p)
  assert r['k']==k+1 and r['obs_i']==r['est_i']==k
  eq(y,r['raw_sample']);eq(z,r['z_pre']);eq(y,r['pred']);eq(r['integral_before'],prev_int);eq(q[1]-y[1],r['measured_error2'])
  base=M@(ddq+64*(q-y[:2])+16*(dq-y[2:]))+C+G+B; eq(base,r['base'])
  core=np.clip(np.r_[(q-y[:2])/.12,(dq-y[2:])/.8,dq/1.8,ddq/10.,s.latest[4]/.55,base[1]/8.,(u[-1][1] if u else 0.)/8.,prev_int/.20],-10,10).astype(np.float32)
  miss=innovation(yy,u,p);eq(miss,r['observed_missing'])
  dab=.60*miss;anchor=np.clip(base,-limit,limit);dv=feasible(anchor,dab);eq(dab,r['dob_req']);eq(dv,r['dob'])
  if learned or direct or projected:
   lo=np.maximum(-cap,-limit-anchor);hi=np.minimum(cap,limit-anchor);eq(r['low'],lo);eq(r['high'],hi)
   o=np.clip(np.r_[core,miss/cap,dv/cap,(dv-lo)/cap,(hi-dv)/cap,(np.asarray([p.m1,p.m2])-1.)/.30],-10,10).astype(np.float32)
   if direct:
    ac=np.asarray(r['a']);assert np.all(abs(ac)<=1.)
    chose=dv+np.maximum(0.,ac)*(hi-dv)+np.minimum(0.,ac)*(dv-lo);eq(chose,r['chosen'])
    obs22.append(o);acts.append(ac)
   else:
    w=M[:,1];eq(w,r['inertia_ray'])
    have=w!=0.; zlo=(lo[have]-dv[have])/w[have];zhi=(hi[have]-dv[have])/w[have]
    bl=min(0.,float(np.max(np.minimum(zlo,zhi))));bh=max(0.,float(np.min(np.maximum(zlo,zhi))))
    eq(bl,r['beta_low']);eq(bh,r['beta_high'])
    if projected:
     ac=np.asarray(r['projected_input'][0]);assert np.all(abs(ac)<=1.)
     xd=np.maximum(0.,ac)*(hi-dv)+np.minimum(0.,ac)*(dv-lo)
     req=float(np.linalg.solve(M,xd)[1]);eq(req,r['projected_input'][1]);beta=np.clip(req,bl,bh)
     obs22.append(o);acts.append(ac)
    else:
     aa=r['a'][0];assert abs(aa)<=1. and r['projected_input'] is None
     beta=aa*(bh if aa>=0 else -bl);obs22.append(o);acts.append([aa])
    eq(beta,r['beta']);chose=dv+beta*w;eq(chose,r['chosen']);eq(np.linalg.solve(M,chose-dv),[0.,beta])
   eq(chose-dv,r['increment'])
  else:
   rab=M[:,1]*np.linalg.solve(M,[0.,r['actor_elbow']])[1]; rv=feasible(anchor,rab);eq(rab,r['rl_req']);eq(rv,r['rl'])
   obs12.append(core);de.append(r['actor_elbow'])
   if key[1]=='predictive':
    ix,cost=r68.predict(y,p,refs[k:k+r68.H+1],anchor,dv,rv,prevw)
    eq(r['prediction'][0],prevw);eq(r['prediction'][1],cost);w=float(r68.A[ix]);prevw=w
   else:w={'dob':0.,'frozen':1.,'scalar':.125}[key[1]]
   eq(r['alpha'],[w,w]); chose=(1-w)*dv+w*rv
  raw=anchor+chose;ap=np.clip(raw/limit,-1.,1.)*limit; actual=ap-anchor
  assert np.all(abs(actual)<=cap+1e-10) and np.all(abs(ap)<=limit+1e-10)
  eq(raw,r['raw']);eq(ap,r['u']);eq(actual,r['actual']);eq(ap,r['est_u'])
  aw=actual[1];ep=q[1]-y[1]
  if not ((raw[1]>=8 or aw>=.60-1e-10) and ep>0 or (raw[1]<=-8 or aw<=-.60+1e-10) and ep<0):
   prev_int=float(np.clip(prev_int+.02*ep,-.20,.20))
  eq(prev_int,r['integral_after']); z_next=np.asarray(r['z'])
  if learned or direct or projected:
   post=k>=c['event_step'];tp=PhysicalParams(.5,.5,*c['nuisance'][:2],*(c['fr_after'] if post else c['nuisance'][2:]),9.81,c['after'] if post else c['before'])
   tm=model_terms(z[:2],z[2:],tp)[0];recorded_true_acc.append(np.linalg.solve(tm,chose-dv))
  if k in (0,1,20,50,100,150,199,c['event_step']-1,c['event_step'],c['event_step']+1) or r['term']:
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
 if learned or direct or projected:
  model=models[key[1]] if learned else prior_models[key[1].split('-')[1]];x=np.asarray(obs22); y=np.asarray(acts); yhat=model.predict(x,deterministic=True)[0]
  dif=np.max(abs(yhat-y),axis=1);max_ar=max(max_ar,float(dif.max()))
  for step in np.flatnonzero(dif>3e-7):eq(model.predict(x[step],deterministic=True)[0],y[step],2e-6)
  v=np.asarray([r['increment'] for r in tr]); eq(m['increment_rms'],np.sqrt(np.mean(v**2,axis=0)));eq(m['true_increment_acc_rms'],np.sqrt(np.mean(np.asarray(recorded_true_acc)**2,axis=0)))
 else:max_ex=max(max_ex,actions(expert_model,obs12,de,.60,0.))
 eall=np.array(eall);tall=np.array(tall); a=tall-c['event_step']*.02; late=(a>1+1e-9)&(a<=2.4+1e-9)
 if late.any():eq(np.sqrt(np.mean(eall[late]**2,axis=0)),m['late'])
 early=(a>1e-9)&(a<=.5+1e-9);ok=np.max(abs(eall),axis=1)<=.75+1e-12
 if early.any():eq(np.max(abs(eall[early]),axis=0),m['early_error_peak'])
 ss=(a>=2.2-1e-10)&(a<=2.4+1e-10); fs=tall>=3.80-1e-10
 assert m['sustained']==(ss.sum()==11 and all(ok[ss])) and m['finish_band']==(fs.sum()==11 and all(ok[fs]))
 eq(np.sum(np.array(dt)[:,None]*np.array(u)**2,axis=0),m['effort'])
 assert m['complete']==(len(tr)==200 and tr[-1]['trunc'] and not tr[-1]['term']);f+=m['complete']

 return key,n,f,matched,max_ex,max_ar
if __name__=='__main__':
 import multiprocessing,itertools,torch
 from concurrent.futures import ProcessPoolExecutor
 torch.set_num_threads(1);seen=set();n=f=matched=0;ex=ar=0.
 with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork')) as pool, gzip.open(D/'traces.jsonl.gz','rt') as raw:
  while batch:=list(itertools.islice(raw,38)):
   for key,dec,co,mk,exm,arm in pool.map(verify,batch):
    assert key not in seen;seen.add(key);n+=dec;f+=co;matched+=mk;ex=max(ex,exm);ar=max(ar,arm)
   if len(seen)%152==0:print('AUDIT_PROGRESS',len(seen),flush=True)
 assert seen==set(idx)
 print('AUDITED',len(seen),'attempts',f,'complete',n,'decisions',matched,'native RK4 checkpoints; 20 saved weights and selections; max floating batch expert/learner',ex,ar)
