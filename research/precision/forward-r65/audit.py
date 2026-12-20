"""R65: independent observer integral, budget, state, frozen actor and metric replay."""
import argparse,gzip,importlib.util,json,sys
from pathlib import Path
import numpy as np
from stable_baselines3 import DDPG
from robot_arm_rl.dynamics import PhysicalParams, model_terms, rk4_step
import r49,r50,r54,r55,r58,r65 as exp
P=Path(__file__).resolve().parent
D=P/'run'
A=(0,)
K=exp.SEEDS
LIM=np.array([20.,8.])
spec=importlib.util.spec_from_file_location('r54_verified_audit',Path(r54.__file__).parent/'audit.py')
cal_audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(cal_audit)
def near(a,b,t=1e-10):np.testing.assert_allclose(a,b,rtol=0,atol=t)
def check(g,w):
 assert g.keys()==w.keys()
 for k,a in g.items():
  if isinstance(a,(float,list,np.float64)):near(a,w[k])
  else:assert a==w[k],(k,a,w[k])
def score(tr,c,event):
 ev=c['event_step']*.02;t=np.array([v['t'] for v in tr]);a=t-ev;q=np.rad2deg([v['q'] for v in tr]);u=np.array([v['u'] for v in tr]);dt=np.array([v['dt'] for v in tr])
 ok=np.all(abs(q)<=.75+1e-12,axis=1)
 r=None
 for i in range(len(t)-10):
  if a[i]>=.25 and a[i+10]<=2.4+1e-12 and ok[i:i+11].all():r=float(a[i]);break
 tail=(a>1.8+1e-10)&(a<=2.4+1e-10);final=(a>=2.2-1e-10)&(a<=2.4+1e-10);finish=t>=3.80-1e-10
 err=np.array([v['pred'] for v in tr])-np.array([v['z_pre'] for v in tr])
 early=(a>1e-9)&(a<=.5+1e-9)
 def rm(mask):return np.sqrt(np.mean(q[mask]**2,axis=0)).tolist() if mask.any() else None
 return dict(complete=bool(tr[-1]['k']==200 and tr[-1]['trunc'] and not tr[-1]['term']),
  steps=len(tr),end=tr[-1]['end'],recovery=r,recovery_censored=r is None,
  early=rm(early),late=rm((a>1.+1e-9)&(a<=2.4+1e-9)),pre=rm(a<=1e-9),
  rmse=np.sqrt(np.mean(q**2,axis=0)).tolist(),effort=np.sum(dt[:,None]*u**2,axis=0).tolist(),
  near=np.mean(abs(u)>=.99*LIM,axis=0).tolist(),peak=np.max(abs(u),axis=0).tolist(),
  last_tip=tr[-1]['post'][-1],tail_occupancy=np.mean(ok[tail]) if np.any(tail) else None,
  tail_rmse=rm(tail),sustained=bool(final.sum()==11 and ok[final].all()),
  finish_band=bool(finish.sum()==11 and ok[finish].all()),
  finish_rms_speed=np.sqrt(np.mean(np.asarray([v['z'][2:] for v in tr])[finish]**2,axis=0)).tolist() if finish.any() else None,
  finish_rmse=rm(finish),torque_rms=np.sqrt(np.mean(u**2,axis=0)).tolist(),
  event_ref_speed=float(np.linalg.norm(event['ref_qdot'])) if event else None,
  event_actual_speed=float(np.linalg.norm(event['z'][2:])) if event else None,
  early_error_peak=np.max(np.abs(q[early]),axis=0).tolist() if early.any() else None,
  prediction_q_rmse=np.sqrt(np.mean(np.rad2deg(err[:,:2])**2,axis=0)).tolist())

def verify(c,v,r,fit,model,full):
 tr=v['tr'];age=v['age'];arm=v['arm'];ref=r58.ref_of(c['route'])
 start=r54.start(c,ref);near(start,v['x']);n=r49.tape(c['test_seed'],c['noise'])
 prev=np.array(v['x']);y=[prev+n[0]];u=[]
 h=r49.Memory(y[0]);h.latest[:2]=fit;s=r50.Scalar(h)
 obs=[];delta=[];count=0
 integ=0.
 sample={0,1,2,20,50,100,150,199,c['event_step']-1,c['event_step'],c['event_step']+1}
 for k,row in enumerate(tr):
  j=max(0,k-age);receipt=k-age
  assert row['obs_i']==j and row['est_i']==receipt and row['k']==k+1
  near(prev,row['z_pre']);near(y[j],row['raw_sample'])
  phat=y[j].copy();phat[:2]+=(k-j)*.02*phat[2:]
  near(phat,row['pred'])
  q,dq,ddq=ref.at(k*.02)
  M,C,G,B=model_terms(phat[:2],phat[2:],s.physical())
  if arm!='dob':near(M,row['inertia_hat'])
  base=M@(ddq+64*(q-phat[:2])+16*(dq-phat[2:]))+C+G+B;near(base,row['base'])
  ep=q-phat[:2];last=u[-1][1] if u else 0.
  x=np.clip(np.r_[ep/.12,(dq-phat[2:])/.8,dq/1.8,ddq/10.,s.latest[4]/.55,base[1]/8,last/8,integ/.20],-10,10).astype(np.float32)
  rr=row['delta']; near(integ,row['integral_before']);near(ep[1],row['measured_error2'])
  if arm=='zero':assert rr==0.
  elif arm=='integral':near(rr,np.clip(24*integ,-.60,.60))
  elif arm=='asym':obs.append(x);delta.append(rr)
  else:assert rr is None
  if arm in ('asym','dob'):
   if arm=='asym':request=M[:,1]*np.linalg.solve(M,[0,rr])[1]
   else:
    # Independent momentum/convective integral from native model terms, without calling r44.coeff5.
    missing=np.zeros(2)
    if k>=5:
     p=s.physical()
     momentum=[];offset=[]
     f=p.L1*(p.m2*p.L2*.5+p.mp*p.L2)
     A=np.array([[2.,1.],[1.,0.]])
     for obsx in y[k-5:k+1]:
      qx=obsx[:2];vx=obsx[2:]
      mm,cc,gg,bb=model_terms(qx,vx,p)
      dM= -f*np.sin(qx[1])*vx[1]*A
      momentum.append(mm@vx);offset.append(cc+gg+bb-dM@vx)
     yhat=(momentum[-1]-momentum[0])+.02*(.5*offset[0]+sum(offset[1:-1])+.5*offset[-1])
     missing=(.02*sum(u[k-5:k])-yhat)/.10
    near(missing,row['observed_missing'])
    request=.60*missing
   anchor=np.clip(base,-LIM,LIM);ab=abs(request);allowed=np.where(request>=0,LIM-anchor,LIM+anchor)
   axis=min(1.,*np.divide([1.2,.60],ab,out=np.ones(2),where=ab>0))
   room=min(1.,*np.divide(allowed,ab,out=np.ones(2),where=ab>0))
   raw=anchor+min(axis,room)*request
   near(axis,row['res_limit_scaling']);near(room,row['headroom_scaling'])
  else:request=np.array([0.,rr]);raw=base+request
  near(request,row['request']);near(raw,row['raw'])
  applied=np.clip(np.asarray(row['raw'])/LIM,-1,1)*LIM
  near(applied,row['u'],2e-15)
  actual=applied-np.clip(base,-LIM,LIM);near(actual,row['actual'])
  if arm in ('asym','dob'):assert np.all(abs(actual)<=np.array([1.2,.60])+1e-10)
  aw=actual[1] if arm in ('asym','dob') else rr
  if not ((raw[1]>=8 or aw>=.60-1e-10) and ep[1]>0 or (raw[1]<=-8 or aw<=-.60+1e-10) and ep[1]<0):
   integ=float(np.clip(integ+.02*ep[1],-.20,.20))
  near(integ,row['integral_after'])
  if k==c['event_step']:
   assert v['ev'] is not None;near(prev,v['ev']['z']);near(dq,v['ev']['ref_qdot'])
   near(v['ev']['friction_before'],c['nuisance'][2:]);near(v['ev']['friction_after'],c['fr_after'])
  if full or k in sample or row['term']:
   ptrue=PhysicalParams(.5,.5,*c['nuisance'][:2],*(c['fr_after'] if k>=c['event_step'] else c['nuisance'][2:]),9.81,c['after'] if k>=c['event_step'] else c['before'])
   zz=prev
   for sub in range(10 if not row['term'] else round(row['dt']/.002)):zz=rk4_step(zz,applied,ptrue,.002)
   near(zz,row['z']);count+=1
  near(ref.at(row['t'])[0]-np.asarray(row['z'][:2]),row['q'])
  u.append(applied);prev=np.asarray(row['z']);y.append(prev+n[k+1])
  if receipt>=0:
   near(u[receipt],row['est_u']);s.push(u[receipt],y[receipt+1])
  else:assert row['est_u'] is None
  near(s.latest,row['post'])
 if arm=='asym':
  calc=model.predict(np.asarray(obs),deterministic=True)[0].ravel()
  # Batch GEMM can differ from singleton action by the precision of float32 ops.
  near(np.clip(calc,-1,1)*.60,delta,2e-6)
 check(score(tr,c,v['ev']),r['score'])
 return count,len(tr),r['score']['complete']
def audit(full=False):
 import torch
 torch.set_num_threads(1)
 d=json.loads((D/'lock.json').read_text()); assert d==json.loads(json.dumps(exp.freeze()))
 rep={(v['case']['id'],v['age'],v['arm'],v['seed']):v for v in json.loads((D/'scores.json').read_text())};assert len(rep)==256
 cs={c['id']:c for c in d['cases']}
 fits=json.loads((D/'fits.json').read_text())
 cal={}
 with gzip.open(D/'calibrations.jsonl.gz','rt') as f:
  for line in f:
   v=json.loads(line);case=cs[v['id']];r=v['trace']
   assert v['pair']==case['pair'] and v['fit']==fits[v['id']]
   near(r[-1]['post'][:2],fits[v['id']]['fit'])
   assert (len(r)==200 and r[-1]['trunc'] and not r[-1]['term'])==fits[v['id']]['complete']
   cal_audit.replay(case,r,r54.CALS['Standard'],v['initial'],r49.tape(case['cal_seed'],case['noise']))
   cal[v['pair']]=(v['id'],len(r))
 assert len(cal)==16
 models={s:DDPG.load(P.parent/d['checkpoints'][str(s)]['file'],device='cpu') for s in K}
 seen=set();count=steps=finish=0
 for n,path in enumerate(sorted(D.glob('traces-rest.jsonl.gz'))+sorted(D.glob('traces-moving.jsonl.gz')),1):
  with gzip.open(path,'rt') as f:
   for line in f:
    v=json.loads(line)
    key=(v['id'],v['age'],v['arm'],v['seed']);assert key not in seen;seen.add(key)
    c=cs[v['id']];r=rep[key];assert c==r['case'] and r['cal']==fits[c['id']] and r['cal']==fits[cal[c['pair']][0]]
    a,b,w=verify(c,v,r,r['cal']['fit'],models.get(v['seed']),full);count+=a;steps+=b;finish+=w
  print('audited raw part',n,len(seen),flush=True)
 assert len(seen)==256
 r49.save(D/'verification.json',dict(lock_sha256=r49.sha(D/'lock.json'),branch_rollouts=len(seen),completed=finish,
        test_commands=steps,cal_commands=sum(x[1] for x in cal.values()),verified_native_integration_steps=count,
        independent_output_metrics_all_raw=True,independent_branch_command_replay=True,
        frozen_actor_vectorized_replay=True,exact_receipt_alignment_verified=True,full_RK4=full,independent_DOB_native_momentum_replay_and_common_residual_budget=True))
 return list(rep.values())

if __name__=='__main__':
 t=argparse.ArgumentParser();t.add_argument('--full',action='store_true');audit(t.parse_args().full)

