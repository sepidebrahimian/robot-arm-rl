"""R54 independent command/estimator/integration checks and held-out comparisons."""
import csv,gzip,json
from pathlib import Path
import numpy as np
from robot_arm_rl.dynamics import PhysicalParams, model_terms, rk4_step
import r44,r49,r50,r54 as exp
P=Path(__file__).resolve().parent
O=P/'run'
A=exp.ARMS
DT=.02
LIMIT=np.array([20,8])

def eq(a,b,t=1e-10):np.testing.assert_allclose(a,b,rtol=0,atol=t)
def model(v):
 return PhysicalParams(.5,.5,*v[:4],9.81,v[4])
def replay(c,tr,shape,x,n,links=None):
 p=np.r_[c['nuisance'],c['before']]
 h=r49.Memory(np.asarray(x)+n[0]);e=np.asarray(x)
 if links is not None:
  h.latest[:2]=links; h=r50.Scalar(h)
  assert len(h.est.torques)==0 and not h.est.gram.any() and not h.est.rhs.any()
 ref=exp.Ref(shape)
 for k,v in enumerate(tr):
  assert v['k']==k+1 and abs(v['t']-.02*(k+1))<2e-15
  q,dq,ddq=ref.at(k*.02)
  y=e+n[k];theta= h.latest.copy()
  if links is not None:eq(theta[:4],[*links,.05,.05])
  mat,C,G,B=model_terms(y[:2],y[2:],model(theta))
  u=mat@(ddq+64*(q-y[:2])+16*(dq-y[2:]))+C+G+B
  eq(u,v['raw'])
  applied=np.clip(np.asarray(v['raw'])/LIMIT,-1,1)*LIMIT
  eq(applied,v['u'],2e-15)
  if links is not None and k==c['event_step']:p[4]=c['after']
  phy=model(p)
  for j in range(10 if not v['term'] else round(v['dt']/.002)):
   e=rk4_step(e,applied,phy,.002)
  eq(e,v['z'])
  eq(ref.at(v['t'])[0]-np.asarray(v['z'][:2]),v['q'])
  e=np.array(v['z'])
  h.push(applied,e+n[k+1]);eq(h.latest,v['post'])
 return h
def independent_windows(tr,x,tape):
 Z=np.concatenate((np.asarray(x).reshape(1,4),np.asarray([v['z'] for v in tr])))+tape[:len(tr)+1]
 coeffs=[r44.coeff5(q[:2],q[2:]) for q in Z]
 data=[]
 for i in range(0,len(tr)-4,5):
  j=i+5
  Y=coeffs[j][0]-coeffs[i][0]+DT*(.5*coeffs[i][1]+sum(c[1] for c in coeffs[i+1:j])+.5*coeffs[j][1])
  y=sum(np.array(v['u'])*DT for v in tr[i:j])
  data.append((Y,y))
 return data
def score(tr,c,event):
 q=np.rad2deg([v['q'] for v in tr]);t=np.array([v['t'] for v in tr])-event
 u=np.array([v['u'] for v in tr]);dt=np.array([v['dt'] for v in tr])
 ok=np.max(abs(q),axis=1)<=.75+1e-12
 rec=None
 for i in range(len(t)-10):
  if t[i]>=.25 and t[i+10]<=2.4+1e-12 and np.all(ok[i:i+11]):rec=float(t[i]);break
 tail=(t>1.8+1e-10)&(t<=2.4+1e-10)
 final=(t>=2.2-1e-10)&(t<=2.4+1e-10)
 def rm(mask):
  return np.sqrt(np.mean(q[mask]**2,axis=0)).tolist() if np.any(mask) else None
 return dict(complete=bool(tr[-1]['k']==200 and tr[-1]['trunc'] and not tr[-1]['term']),
  steps=len(tr),end=tr[-1]['end'],recovery=rec,recovery_censored=rec is None,
  early=rm((t>1e-9)&(t<=.5+1e-9)),late=rm((t>1.+1e-9)&(t<=2.4+1e-9)),pre=rm(t<=1e-9),
  rmse=np.sqrt(np.mean(q**2,axis=0)).tolist(),effort=np.sum(dt[:,None]*u**2,axis=0).tolist(),
  near=np.mean(abs(u)>=.99*LIMIT,axis=0).tolist(),peak=np.max(abs(u),axis=0).tolist(),
  last_tip=tr[-1]['post'][-1],tail_occupancy=np.mean(ok[tail]) if np.any(tail) else None,tail_rmse=rm(tail),
  sustained=bool(final.sum()==11 and np.all(ok[final])))
def check(g,w):
 assert g.keys()==w.keys()
 for k,a in g.items():
  if isinstance(a,(float,list,np.float64)):eq(a,w[k])
  else:assert a==w[k],(k,a,w[k])
def audit():
 d=json.loads((O/'lock.json').read_text()); assert d==json.loads(json.dumps(exp.freeze()))
 rep={v['case']['id']:v for v in json.loads((O/'cases.json').read_text())};assert len(rep)==24
 assert set(rep)=={c['id'] for c in d['cases']}
 seen=set();count=dict(cal=0,probe=0,test=0);finish=dict(cal=0,probe=0,test=0)
 with gzip.open(O/'traces.jsonl.gz','rt') as f:
  for line in f:
   v=json.loads(line)
   if v['role']=='probe':
    c=v['case'];assert c==rep[c['id']]['case']
    tr=v['trace'];n=r49.tape(c['probe_seed'],c['noise'])
    replay(c,tr,exp.PROBE,v['state'],n)
    w=independent_windows(tr,v['state'],n)
    comp=len(tr)==200 and tr[-1]['trunc'] and not tr[-1]['term']
    finish['probe']+=comp;count['probe']+=len(tr)
   else:
    arm=v['arm'];a=v['cal_trace'];b=v['test_trace']
    key=c['id'],arm;assert key not in seen;seen.add(key)
    assert c['id']==v['case_id']
    want=rep[c['id']]['arms'][arm];eq(v['event']['z'],b[c['event_step']-1]['z'])
    n=r49.tape(c['cal_seed'],c['noise']);n2=r49.tape(c['test_seed'],c['noise'])
    h=replay(c,a,exp.CALS[arm],v['cal_state'],n)
    # Test state and all past measurement data are independent of calibration branch.
    eq(v['test_state'],exp.start(c,exp.Ref(exp.DOWN[c['route']])))
    replay(c,b,exp.DOWN[c['route']],v['test_state'],n2,h.latest[:2])
    wcal=independent_windows(a,v['cal_state'],n)
    x=np.array([z for z,_ in wcal]).reshape(-1,5)*h.scale
    s=np.linalg.svd(x,compute_uv=False)
    proj=x[:,:2]-x[:,2:]@np.linalg.lstsq(x[:,2:],x[:,:2],rcond=None)[0]
    sp=np.linalg.svd(proj,compute_uv=False)
    cc=dict(scaled_smin=s[-1],scaled_condition=s[0]/s[-1],link_conditional_smin=sp[-1],link_conditional_condition=sp[0]/sp[-1])
    check(cc,want['cal']['condition'])
    d=np.array([Y@h.latest-y for Y,y in w])/.10
    eq(np.sqrt(np.mean(d**2,axis=0)),want['cal']['prediction'])
    eq(h.latest,want['cal']['final']);eq(np.abs(h.latest-np.r_[c['nuisance'],c['before']]),want['cal']['err'])
    check({k:v for k,v in score(a,c,0.).items() if k in want['cal']['metrics']},want['cal']['metrics'])
    check(score(b,c,c['event_step']*DT),want['test'])
    fcal=len(a)==200 and a[-1]['trunc'] and not a[-1]['term'];assert fcal==want['cal']['complete'] and comp==want['cal']['probe_complete']
    finish['cal']+=fcal;finish['test']+=want['test']['complete']
    count['cal']+=len(a);count['test']+=len(b)
 assert len(seen)==48
 r49.save(O/'verification.json',dict(lock_sha256=r49.sha(O/'lock.json'),branch_rollouts=len(seen),completed=finish,raw_commands=count,
                         independent_closed_loop_state_replay=True,independent_branch_command_replay=True,
                         fresh_estimator_and_only_two_mass_carryover_verified=True,probe_torque_and_condition_rebuilt=True))
 return list(rep.values())

def summarize(rows):
 groups={'all':rows,'changed':[x for x in rows if x['case']['before']!=x['case']['after']],
         'sham':[x for x in rows if x['case']['before']==x['case']['after']]}
 for n in r49.SENSOR:
  groups[n]=[x for x in rows if x['case']['noise']==n]
  for g,relation in [('up',lambda a,b:a<b),('down',lambda a,b:a>b)]:
   groups[f'{g}/{n}']=[x for x in groups['changed'] if x['case']['noise']==n and relation(x['case']['before'],x['case']['after'])]
 def agg(items,a):
  ok=[x['arms'][a] for x in items if all(x['arms'][b]['cal']['complete'] and x['arms'][b]['test']['complete'] and x['arms'][b]['cal']['probe_complete'] for b in A)]
  e=np.mean([v['test']['late'] for v in ok],axis=0)
  return dict(n=len(items),complete=len(ok),late=e.tolist(),mean_late=float(np.mean(e)),
              early=np.mean([v['test']['early'] for v in ok],axis=0).tolist(),
              rmse=np.mean([v['test']['rmse'] for v in ok],axis=0).tolist(),
              efforts=np.mean([v['test']['effort'] for v in ok],axis=0).tolist(),
              first_estimate=np.mean([v['cal']['final'] for v in ok],axis=0).tolist(),
              mass_err=np.mean([v['cal']['err'][:2] for v in ok],axis=0).tolist(),
              prediction=np.mean([v['cal']['prediction'] for v in ok],axis=0).tolist(),
              recovered=sum(v['test']['recovery'] is not None for v in ok),
              sustained=sum(v['test']['sustained'] for v in ok),
              tail_occupancy=float(np.mean([v['test']['tail_occupancy'] for v in ok])),
              tail_rmse=np.mean([v['test']['tail_rmse'] for v in ok],axis=0).tolist(),
              condition={k:float(np.median([v['cal']['condition'][k] for v in ok])) for k in ok[0]['cal']['condition']},
              cal_efforts=np.mean([v['cal']['metrics']['effort'] for v in ok],axis=0).tolist(),
              cal_near=np.mean([v['cal']['metrics']['near'] for v in ok],axis=0).tolist(),
              cal_peak=np.max([v['cal']['metrics']['peak'] for v in ok],axis=0).tolist(),
              near=np.mean([v['test']['near'] for v in ok],axis=0).tolist())
 ag={g:{a:agg(xx,a) for a in A} for g,xx in groups.items()}
 comparisons={}
 for g,v in ag.items():
  r,s=(v[a] for a in ('Rich','Standard'));n=r['complete'];nall=r['n']
  a,b=np.array(r['late']),np.array(s['late'])
  me=np.array(r['mass_err'])-s['mass_err']
  pr,ps=np.array(r['prediction']),np.array(s['prediction'])
  ef=np.array(r['efforts'])/s['efforts']
  pp=float(1-pr.mean()/ps.mean()); lp=float(1-a.mean()/b.mean())
  out=dict(paired=n,paired_attempted=nall,late_joint_delta=(a-b).tolist(),late_improvement=lp,
     effort_ratio=ef.tolist(),mass_error_delta=me.tolist(),mean_mass_error_delta=float(np.mean(me)),
     torque_error_delta=(pr-ps).tolist(),mean_torque_error_improvement=pp,
     recovery_delta=r['recovered']-s['recovered'],sustained_delta=r['sustained']-s['sustained'])
  if g=='changed':
   out['passes']=bool(n==nall and lp>=.10 and np.all(a<=b) and np.all(ef<=1.05) and out['recovery_delta']>=0 and out['sustained_delta']>=0)
  elif g=='sham':out['passes']=bool(n==nall and a.mean()-b.mean()<=.15 and np.all(ef<=1.05))
  elif '/' in g:out['passes']=bool(n==nall and a.mean()<=b.mean())
  comparisons[g]=out
 cal=all(a['complete']==a['n'] for a in ag['all'].values()) and comparisons['all']['mean_mass_error_delta']<=-.015 and all(x<=0 for x in comparisons['all']['mass_error_delta']) and all(comparisons[n]['mean_mass_error_delta']<0 for n in r49.SENSOR)
 p=comparisons['all'];probe=(p['paired']==p['paired_attempted'] and p['mean_torque_error_improvement']>=.10 and all(x<=0 for x in p['torque_error_delta']))
 test=all(x['passes'] for x in comparisons.values() if 'passes' in x)
 traj={}
 for k,s in {**exp.CALS,'Probe':exp.PROBE}.items():
  z=np.asarray([exp.Ref(s).at(float(t)) for t in np.arange(0,4.0001,.02)])
  traj[k]=dict(max_reference_speed_rad_s=np.max(abs(z[:,1,:]),axis=0).tolist(),
               max_reference_accel_rad_s2=np.max(abs(z[:,2,:]),axis=0).tolist())
 gates=dict(calibration=cal,prediction=probe,downstream=test)
 r49.save(O/'summary.json',dict(groups=ag,comparisons=comparisons,gates=gates,references=traj))
 with (P/'R54-figure-data.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['cases','method','n','paired complete','m1 MAE kg','m2 MAE kg','probe J1 RMS Nm','probe J2 RMS Nm','late J1 RMSE deg','late J2 RMSE deg','mean late RMSE deg','briefly recovered','final sustained','tail occupancy','tail J1 RMSE','tail J2 RMSE','joint 1 effort','joint 2 effort'])
  for g,d in ag.items():
   for a,v in d.items():w.writerow([g,a,v['n'],v['complete'],*v['mass_err'],*v['prediction'],*v['late'],v['mean_late'],v['recovered'],v['sustained'],v['tail_occupancy'],*v['tail_rmse'],*v['efforts']])
 return ag,traj,gates
def figure(g,traj,gate):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 v=g['all'];w=g['changed'];labels=['Standard cal','Richer cal'];x=np.arange(2)
 fig,axs=plt.subplots(1,3,layout='constrained',figsize=(11.8,4.25))
 for k,(z,m,l) in enumerate([(v,'mass_err','Link mass MAE (kg)'),(v,'prediction','Held-out torque residual (N·m)'),(w,'late','Changed-load late RMSE (deg)')]):
  for j,b in enumerate(['1','2']):
   axs[k].bar(x+(j-.5)*.32,[z[a][m][j] for a in A],width=.30,
             label=('Link ' if k==0 else 'Joint ')+b,color=['#3862b5','#ee8954'][j])
  axs[k].set_ylabel(l);axs[k].legend(frameon=False)
  axs[k].set_xticks(x,labels);axs[k].grid(axis='y',alpha=.2);axs[k].set_axisbelow(True)
 fig.suptitle('R54 | Same sample budget; only learned link masses transferred')
 for ext in ('png','svg','pdf'):fig.savefig(P/f'R54-calibration.{ext}',dpi=180)
 print('VERIFIED',g['all'],g['changed'],gate,traj,flush=True)
if __name__=='__main__':figure(*summarize(audit()))

