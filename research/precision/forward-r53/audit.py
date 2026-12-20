"""Independent raw state/command, anchor SHA and paired factorial aggregation audit."""
import csv,gzip,importlib.util,json
from pathlib import Path
import numpy as np
from robot_arm_rl.dynamics import PhysicalParams, model_terms
import r49,r52,r53 as exp
P=Path(__file__).resolve().parent
O=P/'run'
A=exp.ARMS
spec=importlib.util.spec_from_file_location('r52_verified_audit',Path(r52.__file__).parent/'audit.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
def audit():
 d=json.loads((O/'lock.json').read_text()); assert d==json.loads(json.dumps(exp.freeze()))
 rep={v['case']['id']:v for v in json.loads((O/'cases.json').read_text())};assert len(rep)==24
 r52.Ref=r49.Ref=exp.Ref
 seen=set();counts=dict(cal=0,prefix=0,fork=0);finished=0
 with gzip.open(O/'traces.jsonl.gz','rt') as f:
  for line in f:
   v=json.loads(line)
   if v['role']=='common':
    common=v;c=common['case']; row=rep[c['id']]
    assert c==row['case'] and common['event']==row['event'] and common['fork']==row['fork']
    x0=np.r_[exp.Ref(True).at(0)[0]+np.deg2rad(c['start_offset']),0.,0.]
    xc=base.replay_commands(x0,common['cal'],c,exp.Ref(True),None,c['before'])
    yp=base.replay_commands(xc,common['prefix'],c,exp.Ref(key=c['route']),None,c['before'],c['event_step'])
    base.assertnum(yp,common['fork']['z'])
    base.assertnum(common['prefix'][c['event_step']-1]['z'],common['event']['z'])
    mem=base.est0(common)
    counts['cal']+=len(common['cal']);counts['prefix']+=len(common['prefix'])
   else:
    arm=v['method']; tr=v['trace'];n=r49.tape(c['test_seed'],c['noise'])
    key=c['id'],arm;assert key not in seen;seen.add(key)
    assert v['case_id']==c['id'] and v['history_sha256']==common['fork']['history_sha256']
    before=common['fork']['z']
    mm=np.asarray(mem.latest)
    nu=np.asarray(c['nuisance'])
    u=np.r_[np.where(arm[0]=='T',nu[:2],mm[:2]),np.where(arm[2]=='T',nu[2:],mm[2:4]),c['after']]
    pp=PhysicalParams(.5,.5,*u[:4],9.81,u[4])
    ref=exp.Ref(key=c['route'])
    for k,x in enumerate(tr,c['fork_step']):
     assert x['k']==k+1
     base.assertnum(u,x['used']);base.assertnum(mm,x['post'])
     z=np.array(before)+n[k];q,dq,ddq=ref.at(k*.02)
     M,C,G,B=model_terms(z[:2],z[2:],pp)
     cmd=M@(ddq+64*(q-z[:2])+16*(dq-z[2:]))+C+G+B
     base.assertnum(cmd,x['raw']);before=x['z']
    base.replay_commands(common['fork']['z'],tr,c,ref,None,c['after'])
    got=base.calc(tr,c); want=row['methods'][arm]
    t=np.asarray([z['t'] for z in tr])-c['fork_step']*.02
    e=np.rad2deg([z['q'] for z in tr]);both=np.max(abs(e),axis=1)<=.75+1e-12
    k=(t>1.2+1e-10)&(t<=1.8+1e-10);l=(t>=1.6-1e-10)&(t<=1.8+1e-10)
    got['tail_occupancy']=np.mean(both[k]) if np.any(k) else None
    got['tail_rmse']=np.sqrt(np.mean(e[k]**2,axis=0)).tolist() if np.any(k) else None
    got['sustained_final']=bool(l.sum()==11 and np.all(both[l]))
    for k,g in got.items():
     if isinstance(g,(float,list,np.float64)):base.assertnum(g,want[k])
     else:assert g==want[k],(v['case_id'],arm,k,g,want[k])
    counts['fork']+=len(tr);finished+=got['complete']
 assert len(seen)==96
 r49.save(O/'verification.json',dict(lock_sha256=r49.sha(O/'lock.json'),branch_rollouts=len(seen),completed=finished,
        raw_commands=counts,independent_closed_loop_state_replay=True,independent_branch_command_replay=True,
        complete_common_estimator_history_rebuilt_sha256=True,tail_and_final_metrics_rebuilt=True))
 return list(rep.values())

def summarize(rows):
 groups={'changed':[x for x in rows if x['case']['before']!=x['case']['after']],
         'sham':[x for x in rows if x['case']['before']==x['case']['after']]}
 for n in r49.SENSOR:
  for g,relation in [('up',lambda a,b:a<b),('down',lambda a,b:a>b)]:
   groups[f'{g}/{n}']=[x for x in groups['changed'] if x['case']['noise']==n and relation(x['case']['before'],x['case']['after'])]
 def agg(items,a):
  ok=[x['methods'][a] for x in items if x['methods'][a]['complete']]
  e=np.mean([v['rmse'] for v in ok],axis=0)
  return dict(n=len(items),complete=len(ok),rmse=e.tolist(),mean_rmse=float(np.mean(e)),
              efforts=np.mean([v['effort'] for v in ok],axis=0).tolist(),
              recovered=sum(v['recovery_after_event'] is not None for v in ok),
              sustained=sum(v['sustained_final'] for v in ok),
              tail_occupancy=float(np.mean([v['tail_occupancy'] for v in ok])),
              tail_rmse=np.mean([v['tail_rmse'] for v in ok],axis=0).tolist(),
              near=np.mean([v['near'] for v in ok],axis=0).tolist())
 ag={g:{a:agg(xx,a) for a in A} for g,xx in groups.items()}
 comp={}; gate={}; effs={}
 defs={'mass':[-.5,.5,-.5,.5],'friction':[-.5,-.5,.5,.5],'interaction':[1,-1,-1,1]}
 for scope,rr in groups.items():
  complete=[x for x in rr if all(x['methods'][a]['complete'] for a in A)]
  effs[scope]=dict(n=len(complete))
  for k,w in defs.items():
   r={}
   for m in ['rmse','effort','tail_occupancy','tail_rmse','sustained_final','brief_recovered']:
    def value(x,a):
     v=x['methods'][a]
     return float(v['recovery_after_event'] is not None) if m=='brief_recovered' else v[m]
    z=np.array([[value(x,a) for a in A] for x in complete])
    e=np.mean(np.tensordot(z,w,axes=((1,),(0,))),axis=0)
    r[m]=e.tolist()
    if m=='rmse':r['mean_RMSE']=float(e.mean())
   effs[scope][k]=r
 for a in A[1:]:
  comp[a]={}
  for g,rr in groups.items():
   z=[x for x in rr if x['methods'][a]['complete'] and x['methods']['E_E']['complete']]
   l,r=(np.mean([x['methods'][b]['rmse'] for x in z],axis=0) for b in (a,'E_E'))
   le,re=(np.mean([x['methods'][b]['effort'] for x in z],axis=0) for b in (a,'E_E'))
   delta=sum(x['methods'][a]['recovery_after_event'] is not None for x in z)-sum(x['methods']['E_E']['recovery_after_event'] is not None for x in z)
   c=dict(n=len(z),joint_delta=(l-r).tolist(),mean_improvement=float(1-l.mean()/r.mean()),effort_ratio=(le/re).tolist(),recovery_delta=delta)
   if g=='changed':
    c['passes']=bool(len(z)==len(rr) and c['mean_improvement']>=.2 and np.all(l<=r) and np.all(le<=1.05*re) and delta>=0)
   elif g=='sham':c['passes']=bool(len(z)==len(rr) and l.mean()-r.mean()<=.15 and np.all(le<=1.05*re))
   else:c['passes']=bool(len(z)==len(rr) and l.mean()<=r.mean())
   comp[a][g]=c
  gate[a]=all(x['passes'] for x in comp[a].values())
 r49.save(O/'summary.json',dict(groups=ag,contrasts=comp,gates=gate,factorial_effects=effs))
 with (P/'R53-figure-data.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['cases','method','n','complete','joint 1 RMSE deg','joint 2 RMSE deg','mean RMSE deg','briefly recovered','final sustained','tail occupancy','tail J1 RMSE','tail J2 RMSE','joint 1 effort','joint 2 effort'])
  for g,d in ag.items():
   for a,v in d.items():w.writerow([g,a,v['n'],v['complete'],*v['rmse'],v['mean_rmse'],v['recovered'],v['sustained'],v['tail_occupancy'],*v['tail_rmse'],*v['efforts']])
 with (P/'R53-factorial.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['cases','contrast','paired n','mean RMSE delta deg','RMSE delta joint 1','RMSE delta joint 2','effort delta joint 1','effort delta joint 2','tail occupancy delta','sustained final rate delta','brief recovery rate delta'])
  for g,d in effs.items():
   for k in defs:
    v=d[k];w.writerow([g,k,d['n'],v['mean_RMSE'],*v['rmse'],*v['effort'],v['tail_occupancy'],v['sustained_final'],v['brief_recovered']])
 return ag,effs,gate

def figure(g,eff,gate):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 v=g['changed'];labels=['Estimated both','True link mass','True friction','True both'];x=np.arange(4)
 colors=['#263459','#21829c','#715346','#3b7c4a']
 fig,axs=plt.subplots(1,2,layout='constrained',figsize=(10.6,4.7))
 for j,b in enumerate(['J1','J2']):
  axs[0].bar(x+(j-.5)*.32,[v[a]['rmse'][j] for a in A],width=.30,
             label=b,color=['#3862b5','#ee8954'][j])
 axs[1].bar(x-.17,[v[a]['recovered'] for a in A],width=.34,color='#b97047',label='Brief recovery')
 axs[1].bar(x+.17,[v[a]['sustained'] for a in A],width=.34,color='#2e8071',label='Final sustained')
 axs[0].set_ylabel('Post-fork RMSE (deg)');axs[1].set_ylabel('Recovered among 16 changes')
 axs[1].set_ylim(0,17);axs[1].set_yticks(range(0,17,4))
 for a in axs:
  a.legend(frameon=False);a.set_xticks(x,labels,rotation=30,ha='right');a.grid(axis='y',alpha=.2);a.set_axisbelow(True)
 fig.suptitle('R53 | Link masses × viscous friction (true tip fixed in all arms)')
 for ext in ('png','svg','pdf'):fig.savefig(P/f'R53-nuisance-factorial.{ext}',dpi=180)
 print('VERIFIED',g['changed'],eff['changed'],gate,flush=True)
if __name__=='__main__':figure(*summarize(audit()))

