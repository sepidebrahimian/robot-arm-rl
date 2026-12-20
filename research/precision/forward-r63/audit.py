"""R63 independent timestamped slope, alignment and dynamics audit."""
import csv,gzip,json
from pathlib import Path
import numpy as np
from robot_arm_rl.dynamics import PhysicalParams, model_terms, rk4_step
import r49,r50,r54,r58,r63 as exp
P=Path(__file__).resolve().parent
O=P/'run'
A=exp.MODES
LIM=np.array([20.,8.])
def eq(a,b,t=1e-10):np.testing.assert_allclose(a,b,rtol=0,atol=t)
def replay(c,tr,fit,z0,m):
 delay=0 if m=='Reference' else 2
 ref=r58.ref_of(c['route'])
 n=r49.tape(c['test_seed'],c['noise'])
 h=r49.Memory(z0+n[0]);h.latest[:2]=fit;s=r50.Scalar(h)
 prev=z0.copy()
 tape=[z0+n[0]]
 u=[]
 ev=None
 for k,row in enumerate(tr):
  j=max(0,k-delay);rec=k-delay
  assert row['obs_i']==j and row['est_i']==rec and row['k']==k+1
  eq(prev,row['z_pre'])
  eq(tape[j],row['raw_sample'])
  theta=s.latest
  eq(theta,row['pred_phys'])
  p=PhysicalParams(.5,.5,*theta[:4],9.81,theta[4])
  slope=m in ('SlopeCV','SlopeFeedback') and j>=4
  assert row['slope']==slope
  if m=='Reference':x=tape[j].copy()
  else:
   x=tape[j].copy()
   if slope:
    # Independent least-squares parameterization and unit scaling.
    v=np.linalg.lstsq(np.c_[np.ones(5),np.arange(5)],np.array(tape[j-4:j+1])[:,:2],rcond=None)[0][1]/.02
   else:v=x[2:].copy()
   x[:2]+=(k-j)*.02*(x[2:] if m=='SlopeFeedback' else v)
   x[2:]=v
  eq(x,row['pred'])
  q,dq,ddq=ref.at(k*.02)
  M,C,G,B=model_terms(x[:2],x[2:],p)
  raw=M@(ddq+64*(q-x[:2])+16*(dq-x[2:]))+C+G+B
  eq(raw,row['raw'])
  app=np.clip(np.asarray(row['raw'])/LIM,-1,1)*LIM
  eq(app,row['u'],2e-15)
  ptrue=PhysicalParams(.5,.5,*c['nuisance'],9.81,c['after'] if k>=c['event_step'] else c['before'])
  z=prev
  if k==c['event_step']:ev=z.copy()
  for sub in range(10 if not row['term'] else round(row['dt']/.002)):z=rk4_step(z,app,ptrue,.002)
  eq(z,row['z']);eq(ref.at(row['t'])[0]-np.asarray(row['z'][:2]),row['q'])
  u.append(app);prev=np.asarray(row['z']);tape.append(prev+n[k+1])
  if rec>=0:
   eq(u[rec],row['est_u'])
   s.push(u[rec],tape[rec+1])
  else:assert row['est_u'] is None
  eq(s.latest,row['post'])
 return ev
def replay_cal(c,tr,z0,n):
 p=PhysicalParams(.5,.5,*c['nuisance'],9.81,c['before'])
 e=np.asarray(z0);h=r49.Memory(e+n[0]);f=r54.Ref(r54.CALS['Standard'])
 for k,v in enumerate(tr):
  q,dq,ddq=f.at(k*.02);y=e+n[k]
  M,C,G,B=model_terms(y[:2],y[2:],h.physical())
  raw=M@(ddq+64*(q-y[:2])+16*(dq-y[2:]))+C+G+B
  eq(raw,v['raw']);u=np.clip(np.asarray(v['raw'])/LIM,-1,1)*LIM
  eq(u,v['u'],2e-15)
  for _ in range(10 if not v['term'] else round(v['dt']/.002)):e=rk4_step(e,u,p,.002)
  eq(e,v['z']);eq(f.at(v['t'])[0]-np.asarray(v['z'][:2]),v['q'])
  e=np.array(v['z']);h.push(u,e+n[k+1]);eq(h.latest,v['post'])
 return h
def score(tr,c):
 ev=c['event_step']*.02
 t=np.array([v['t'] for v in tr]);a=t-ev;q=np.rad2deg([v['q'] for v in tr]);u=np.array([v['u'] for v in tr]);dt=np.array([v['dt'] for v in tr])
 ok=np.all(abs(q)<=.75+1e-12,axis=1)
 r=None
 for i in range(len(t)-10):
  if a[i]>=.25 and a[i+10]<=2.4+1e-12 and ok[i:i+11].all():r=float(a[i]);break
 tail=(a>1.8+1e-10)&(a<=2.4+1e-10);final=(a>=2.2-1e-10)&(a<=2.4+1e-10);finish=t>=3.80-1e-10
 err=np.array([v['pred'] for v in tr])-np.array([v['z_pre'] for v in tr]);used=np.arange(len(t)); start=used>=6
 at=t-.02-ev
 def rm(mask):return np.sqrt(np.mean(q[mask]**2,axis=0)).tolist() if mask.any() else None
 def pred(mask):
  if not mask.any():return None
  z=np.sqrt(np.mean(err[mask]**2,axis=0))
  return np.r_[np.rad2deg(z[:2]),z[2:]].tolist()
 st=pred(used>=2)
 return dict(complete=bool(tr[-1]['k']==200 and tr[-1]['trunc'] and not tr[-1]['term']),
  steps=len(tr),end=tr[-1]['end'],recovery=r,recovery_censored=r is None,
  early=rm((a>1e-9)&(a<=.5+1e-9)),late=rm((a>1.+1e-9)&(a<=2.4+1e-9)),pre=rm(a<=1e-9),
  rmse=np.sqrt(np.mean(q**2,axis=0)).tolist(),effort=np.sum(dt[:,None]*u**2,axis=0).tolist(),
  near=np.mean(abs(u)>=.99*LIM,axis=0).tolist(),peak=np.max(abs(u),axis=0).tolist(),
  last_tip=tr[-1]['post'][-1],tail_occupancy=np.mean(ok[tail]) if np.any(tail) else None,
  tail_rmse=rm(tail),sustained=bool(final.sum()==11 and ok[final].all()),
  finish_band=bool(finish.sum()==11 and ok[finish].all()),
  prediction_rmse_q_deg=st[:2],prediction_rmse_v=st[2:],
  full_window_state_error=pred(start),event_early_state_error=pred(start&(at>=-1e-10)&(at<.5-1e-10)),
  slope_steps=sum(v['slope'] for v in tr))
def check(g,w):
 assert g.keys()==w.keys()
 for k,a in g.items():
  if isinstance(a,(float,list,np.float64)):eq(a,w[k])
  else:assert a==w[k],(k,a,w[k])
def audit():
 d=json.loads((O/'lock.json').read_text()); assert d==json.loads(json.dumps(exp.freeze()))
 rep={v['case']['id']:v for v in json.loads((O/'cases.json').read_text())};assert len(rep)==24
 assert set(rep)=={c['id'] for c in d['cases']}
 seen=set();count=dict(cal=0,test=0);finish=dict(cal=0,test=0)
 with gzip.open(O/'traces.jsonl.gz','rt') as f:
  for line in f:
   v=json.loads(line)
   if v['role']=='common':
    c=v['case'];assert c==rep[c['id']]['case']
    tr=v['cal'];n=r49.tape(c['cal_seed'],c['noise'])
    h=replay_cal(c,tr,v['cal_state'],n)
    eq(h.latest[:2],v['fit']);eq(h.latest[:2],rep[c['id']]['fit'])
    comp=len(tr)==200 and tr[-1]['trunc'] and not tr[-1]['term']
    assert comp==rep[c['id']]['cal_complete'];fit=v['fit']
    finish['cal']+=comp;count['cal']+=len(tr)
   else:
    arm=v['method']; tr=v['trace']
    key=c['id'],arm;assert key not in seen;seen.add(key)
    assert c['id']==v['case_id'];eq(v['state'],r54.start(c,r58.ref_of(c['route'])))
    ev=replay(c,tr,fit,np.array(v['state']),arm)
    if v['event'] is None:assert ev is None
    else:eq(ev,v['event']['z'])
    want=rep[c['id']]['arms'][arm]
    check(score(tr,c),want)
    if v['event'] is not None:
     rep[c['id']].setdefault('actual_speed',{})[arm]=float(np.linalg.norm(ev[2:]))
    rep[c['id']].setdefault('reference_speed',float(np.linalg.norm(r58.ref_of(c['route']).at(c['event_step']*.02)[1])))
    finish['test']+=want['complete'];count['test']+=len(tr)
 assert len(seen)==96
 r49.save(O/'verification.json',dict(lock_sha256=r49.sha(O/'lock.json'),branch_rollouts=len(seen),completed=finish,raw_commands=count,
                         independent_closed_loop_state_replay=True,independent_branch_command_replay=True,
                         exact_receipt_alignment_verified=True,truth_only_for_offline_prediction_error=True,
                         five_distinct_timestamps_and_four_sample_fallback_replayed=True))
 return list(rep.values())

def summarize(rows):
 groups={'all':rows,'changed':[x for x in rows if x['case']['before']!=x['case']['after']],
         'sham':[x for x in rows if x['case']['before']==x['case']['after']]}
 for n in r49.SENSOR:
  for g,relation in [('up',lambda a,b:a<b),('down',lambda a,b:a>b)]:
   groups[f'{g}/{n}']=[x for x in groups['changed'] if x['case']['noise']==n and relation(x['case']['before'],x['case']['after'])]
 for m in ['rest','moderate']:
  groups[m]=[x for x in groups['changed'] if x['case']['motion']==m]
 def avg(ok,k):return np.mean([v[k] for v in ok],axis=0).tolist() if ok else None
 def agg(items,a):
  ok=[x['arms'][a] for x in items if x['arms'][a]['complete'] and x['cal_complete']]
  e=avg(ok,'late')
  return dict(n=len(items),complete=len(ok),late=e,mean_late=float(np.mean(e)) if e else None,
              early=avg(ok,'early'),rmse=avg(ok,'rmse'),efforts=avg(ok,'effort'),
              recovered=sum(v['recovery'] is not None for v in ok),
              sustained=sum(v['sustained'] for v in ok),
              finish=sum(v['finish_band'] for v in ok),tail_occupancy=avg(ok,'tail_occupancy'),
              state_q=avg(ok,'prediction_rmse_q_deg'),state_v=avg(ok,'prediction_rmse_v'),
              state_full=avg(ok,'full_window_state_error'),state_event=avg(ok,'event_early_state_error'),
              near=avg(ok,'near'),peak=np.max([v['peak'] for v in ok],axis=0).tolist() if ok else None,
              actual_speed=np.mean([x['actual_speed'][a] for x in items if a in x.get('actual_speed',{})]).tolist(),
              reference_speed=np.mean([x['reference_speed'] for x in items]).tolist(),
              failure_reasons={k:sum(not x['arms'][a]['complete'] and x['arms'][a]['end']==k for x in items)
                               for k in ('angle_limit','speed_limit')})
 ag={g:{a:agg(xx,a) for a in A} for g,xx in groups.items()}
 comparisons={}
 for m in ('SlopeFeedback','SlopeCV'):
  comparisons[m]={}
  for g,xx in groups.items():
   left=[x['arms'][m] for x in xx if x['cal_complete'] and x['arms'][m]['complete'] and x['arms']['Velocity']['complete']]
   right=[x['arms']['Velocity'] for x in xx if x['cal_complete'] and x['arms'][m]['complete'] and x['arms']['Velocity']['complete']]
   good=len(left)==len(xx)
   a,b=(np.asarray(avg(z,'late')) for z in (left,right))
   ea,eb=(np.asarray(avg(z,'effort')) for z in (left,right))
   r=dict(n=len(left),n_attempted=len(xx),joints=(a-b).tolist() if left else None,effort=(ea/eb).tolist() if left else None,
        elbow_improvement_deg=float(b[1]-a[1]) if left else None,elbow_improvement_rel=float(1-a[1]/b[1]) if left else None,
        sustained_delta=sum(x['sustained'] for x in left)-sum(x['sustained'] for x in right),
        finish_delta=sum(x['finish_band'] for x in left)-sum(x['finish_band'] for x in right))
   if g=='changed':
    r['passes']=bool(good and r['elbow_improvement_deg']>=.10 and r['elbow_improvement_rel']>=.10 and a[0]<=b[0]+.10 and np.all(ea<=1.05*eb) and r['sustained_delta']>=0 and r['finish_delta']>=0 and sum(x['sustained'] for x in left)>=12 and sum(x['finish_band'] for x in left)>=12)
   elif g=='sham':r['passes']=bool(good and np.all(a<=b+.15) and np.all(ea<=1.05*eb))
   elif g!='all':r['passes']=bool(good and a[0]<=b[0]+.10 and a[1]<=b[1])
   comparisons[m][g]=r
 gate={m:all(v['passes'] for v in c.values() if 'passes' in v) for m,c in comparisons.items()}
 r49.save(O/'summary.json',dict(groups=ag,comparisons=comparisons,gates=gate))
 with (P/'R63-figure-data.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['cases','method','n','complete','late J1 deg','late J2 deg','briefly recovered','final sustained','episode finish','tail occupancy','est q1 RMSE deg','est q2 RMSE deg','est v1 RMSE','est v2 RMSE','joint 1 effort','joint 2 effort'])
  for g,d in ag.items():
   for a,v in d.items():w.writerow([g,a,v['n'],v['complete'],*(v['late'] or [None]*2),v['recovered'],v['sustained'],v['finish'],v['tail_occupancy'],*(v['state_q'] or [None]*2),*(v['state_v'] or [None]*2),*(v['efforts'] or [None]*2)])
 return ag,gate
def figure(g,gate):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 v=g['changed'];labels=[n+'\n'+str(v[a]['complete'])+'/16 complete' for n,a in zip(['No delay','Raw-rate CV','Slope feedback','Slope CV'],A)];x=np.arange(4)
 fig,axs=plt.subplots(1,3,layout='constrained',figsize=(11.8,4.35))
 for k,(m,l) in enumerate([('state_full','Current rate RMSE (rad/s)'),('late','Late tracking RMSE (deg)')]):
  for j,b in enumerate(['1','2']):
   axs[k].bar(x+(j-.5)*.32,[v[a][m][j+2 if m=='state_full' else j] if v[a][m] else np.nan for a in A],width=.30,
             label='Joint '+b,color=['#3862b5','#ee8954'][j])
  axs[k].set_ylabel(l)
 axs[2].bar(x-.17,[v[a]['sustained'] for a in A],width=.34,color='#b97047',label='Sustained')
 axs[2].bar(x+.17,[v[a]['finish'] for a in A],width=.34,color='#2e8071',label='Episode finish')
 axs[2].set_ylabel('Within both-joint band (of 16)');axs[2].set_ylim(0,17)
 for a in axs:
  a.legend(frameon=False);a.set_xticks(x,labels,rotation=30,ha='right');a.grid(axis='y',alpha=.2);a.set_axisbelow(True)
 fig.suptitle('R63 | Velocity regression on five arrived timestamps')
 for ext in ('png','svg','pdf'):fig.savefig(P/f'R63-prediction.{ext}',dpi=180)
 print('VERIFIED',g['changed'],gate,flush=True)
if __name__=='__main__':figure(*summarize(audit()))

