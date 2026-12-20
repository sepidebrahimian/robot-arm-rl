"""R52 independent raw consistency, dynamic replay, provenance, and paired comparisons."""
import csv,gzip,json
from pathlib import Path
import numpy as np
from robot_arm_rl.dynamics import PhysicalParams, model_terms, rk4_step
import r52 as exp
import r49
P=Path(__file__).resolve().parent
O=P/'run'
A=exp.ARMS
def assertnum(x,y,t=1e-10):np.testing.assert_allclose(x,y,rtol=0,atol=t)
def est0(common):
 c=common['case'];tape=r49.tape(c['cal_seed'],c['noise'])
 r=exp.Ref(True)
 x=np.r_[r.at(0)[0]+np.deg2rad(c['start_offset']),0.,0.]
 e=r49.Memory(x+tape[0])
 for i,v in enumerate(common['cal']):
  e.push(np.asarray(v['u']),np.asarray(v['z'])+tape[i+1])
  assertnum(e.latest,v['post'])
 e.forgetting=r49.FORGET
 n=r49.tape(c['test_seed'],c['noise'])
 for i,v in enumerate(common['prefix']):
  assertnum(e.latest,v['used'])
  e.push(np.asarray(v['u']),np.asarray(v['z'])+n[i+1])
  assertnum(e.latest,v['post'])
 assert exp.est_digest(e)==common['fork']['history_sha256']
 return e
def replay_commands(z0,tr,c,ref,n,load,event=None,memory=None,g=None):
 # independently reconstruct every command and 10 physical solver substeps.
 lt=np.array([20.,8.])
 prev=np.asarray(z0)
 for v in tr:
  k=v['k']-1
  assert abs(v['t']-.02*(k+1))<2e-15
  if memory is not None:
   # Branch the existing independently rebuilt history. Known-tip arms change output law only.
   expect=memory.latest.copy()
   if g in ('CausalTrueTip','FrozenTrueTip'):expect[4]=c['after']
   if g=='TrueFull':expect=np.r_[c['nuisance'],c['after']]
   assertnum(expect,v['used'])
   p=PhysicalParams(.5,.5,*expect[:4],9.81,expect[4])
   t=k*.02;q,dq,ddq=ref.at(t)
   y=prev+n[k]
   mat,C,G,B=model_terms(y[:2],y[2:],p)
   u=mat@(ddq+64*(q-y[:2])+16*(dq-y[2:]))+C+G+B
   assertnum(u,v['raw'])
  applied=np.clip(np.asarray(v['raw'])/lt,-1,1)*lt
  assertnum(applied,v['u'],2e-15)
  phy=PhysicalParams(.5,.5,*c['nuisance'],9.81,c['after'] if event is not None and k>=event else load)
  z=prev
  sub=10
  # The only terminal runs in this protocol should be time-truncations, but report other outcomes.
  # Native simulator can stop part-way through a 20 ms command on a physical failure.
  if v['term']:sub=int(round(v['dt']/.002))
  for j in range(sub):z=rk4_step(z,applied,phy,.002)
  assertnum(z,v['z'])
  assertnum(ref.at(v['t'])[0]-np.asarray(v['z'][:2]),v['q'])
  if memory is not None and g in ('Causal','CausalTrueTip'):
   memory.push(applied,np.asarray(v['z'])+n[k+1]);assertnum(memory.latest,v['post'])
  elif memory is not None:assertnum(memory.latest,v['post'])
  prev=np.array(v['z'])
 return prev
def calc(tr,c):
 arr=np.asarray([[v['t'],v['dt'],*v['q'],*v['u']] for v in tr])
 q=np.degrees(arr[:,2:4]);u=arr[:,4:];t=arr[:,0]
 fork=c['fork_step']*.02;event=c['event_step']*.02
 ws=(t>fork+1e-10)&(t<=fork+1.8+1e-10)
 theta=q[ws]
 rec=None
 for i in range(len(t)-10):
  if t[i]>=event+.25 and t[i+10]<=event+2.4+1e-12 and np.all(abs(q[i:i+11])<=.75+1e-12):
   rec=float(t[i]-event);break
 return dict(complete=bool(tr[-1]['k']==200 and tr[-1]['trunc'] and not tr[-1]['term']),
             reason=tr[-1]['end'],count=len(tr),window_count=int(ws.sum()),
             rmse=np.sqrt(np.mean(theta**2,axis=0)).tolist(),
             effort=np.sum(arr[ws,1:2]*u[ws]**2,axis=0).tolist(),
             peak=np.max(abs(u),axis=0).tolist(),near=np.mean(abs(u)>=.99*np.array([20,8]),axis=0).tolist(),
             recovery_after_event=rec)
def audit():
 d=json.loads((O/'lock.json').read_text())
 assert d==json.loads(json.dumps(exp.freeze()))
 rep={v['case']['id']:v for v in json.loads((O/'cases.json').read_text())}
 assert len(rep)==36
 c0=None;checks=0;sham=0;seen=set();count=dict(cal=0,prefix=0,fork=0)
 with gzip.open(O/'traces.jsonl.gz','rt') as f:
  for line in f:
   v=json.loads(line)
   if v['role']=='common':
    c=v['case'];c0=v
    assert c==rep[c['id']]['case'] and v['fork']==rep[c['id']]['fork'] and v['event']==rep[c['id']]['event']
    x0=np.r_[exp.Ref(True).at(0)[0]+np.deg2rad(c['start_offset']),0.,0.]
    xc=replay_commands(x0,v['cal'],c,exp.Ref(True),None,c['before'])
    yp=replay_commands(xc,v['prefix'],c,exp.Ref(key=c['route']),None,c['before'],c['event_step'])
    assertnum(yp,v['fork']['z'])
    assertnum(v['prefix'][c['event_step']-1]['z'],v['event']['z'])
    count['cal']+=len(v['cal']);count['prefix']+=len(v['prefix'])
    mem=est0(v)
   else:
    c=c0['case'];m=v['method'];tr=v['trace'];n=r49.tape(c['test_seed'],c['noise'])
    key=c['id'],m;assert key not in seen;seen.add(key)
    assert v['case_id']==c['id'] and v['history_sha256']==c0['fork']['history_sha256']
    import copy
    replay_commands(c0['fork']['z'],tr,c,exp.Ref(key=c['route']),n,c['after'],memory=copy.deepcopy(mem),g=m)
    got=calc(tr,c); want=rep[c['id']]['methods'][m]
    for k in got:
     if k in ('rmse','effort','near','peak'): assertnum(got[k],want[k])
     else:assert got[k]==want[k],(c['id'],m,k,got[k],want[k])
    count['fork']+=len(tr);checks+=got['complete'];sham+=int(c['before']==c['after'])
 assert len(seen)==180 and sham==60
 r49.save(O/'verification.json',dict(lock_sha256=r49.sha(O/'lock.json'),branch_rollouts=len(seen),completed=checks,raw_commands=count,
                         independent_closed_loop_state_replay=True,independent_branch_command_replay=True,
                         complete_common_estimator_history_rebuilt_sha256=True))
 return list(rep.values())

def summarize(rows):
 groups={'changed':[x for x in rows if x['case']['before']!=x['case']['after']],
         'sham':[x for x in rows if x['case']['before']==x['case']['after']]}
 for n in r49.SENSOR:
  for g,relation in [('up',lambda a,b:a<b),('down',lambda a,b:a>b)]:
   groups[f'{g}/{n}']=[x for x in groups['changed'] if x['case']['noise']==n and relation(x['case']['before'],x['case']['after'])]
 def agg(items,a):
  ok=[x['methods'][a] for x in items if x['methods'][a]['complete']]
  e=np.mean([v['rmse'] for v in ok],axis=0) if ok else None
  return dict(n=len(items),complete=len(ok),rmse=e.tolist() if ok else None,mean_rmse=float(np.mean(e)) if ok else None,
              efforts=np.mean([v['effort'] for v in ok],axis=0).tolist() if ok else None,
              recovered=sum(v['recovery_after_event'] is not None for v in ok),
              near=np.mean([v['near'] for v in ok],axis=0).tolist() if ok else None)
 ag={g:{a:agg(xx,a) for a in A} for g,xx in groups.items()}
 pair={}
 for L,R in [('CausalTrueTip','Causal'),('FrozenTrueTip','Frozen'),('TrueFull','FrozenTrueTip')]:
  k=L+'-'+R;pair[k]={}
  for g,xx in groups.items():
   left=[x['methods'][L] for x in xx if x['methods'][L]['complete'] and x['methods'][R]['complete']]
   right=[x['methods'][R] for x in xx if x['methods'][L]['complete'] and x['methods'][R]['complete']]
   a,b=(np.mean([z['rmse'] for z in a],axis=0) for a in (left,right))
   ea,eb=(np.mean([z['effort'] for z in a],axis=0) for a in (left,right))
   n=len(left)
   rec=sum(x['recovery_after_event'] is not None for x in left)-sum(x['recovery_after_event'] is not None for x in right)
   r=dict(n=n,joint_delta=(a-b).tolist(),mean_improvement=float(1-a.mean()/b.mean()),effort_ratio=(ea/eb).tolist(),recovery_delta=rec)
   if g=='changed':
    r['passes']=bool(n==len(xx) and r['mean_improvement']>=.20 and np.all(a<=b) and np.all(ea<=1.05*eb) and rec>=0)
   elif g=='sham':r['passes']=bool(n==len(xx) and a.mean()-b.mean()<=.15 and np.all(ea<=1.05*eb))
   else:r['passes']=bool(n==len(xx) and a.mean()<=b.mean())
   pair[k][g]=r
 gate={k:all(x['passes'] for x in v.values()) for k,v in pair.items()}
 r49.save(O/'summary.json',dict(groups=ag,contrasts=pair,gates=gate))
 with (P/'R52-figure-data.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['cases','method','n','complete','joint 1 RMSE deg','joint 2 RMSE deg','mean RMSE deg','recovered','joint 1 effort','joint 2 effort'])
  for g,d in ag.items():
   for a,v in d.items():w.writerow([g,a,v['n'],v['complete'],*v['rmse'],v['mean_rmse'],v['recovered'],*v['efforts']])
 return ag,pair,gate
def figure(g,p,ga):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 v=g['changed'];labels=['Causal','True tip + causal nuisance','Frozen','True tip + frozen nuisance','True full']
 colors=['#263459','#21829c','#715346','#ba7446','#3b7c4a']
 fig,axs=plt.subplots(1,2,layout='constrained',figsize=(11,4.6))
 x=np.arange(len(A))
 for j,b in enumerate(['J1','J2']):
  axs[0].bar(x+(j-.5)*.32,[v[a]['rmse'][j] for a in A],width=.30,
             label=b,color=['#3862b5','#ee8954'][j])
 axs[1].bar(x,[v[a]['recovered'] for a in A],color=colors)
 axs[0].legend(frameon=False)
 axs[0].set_ylabel('Post-fork RMSE (deg)');axs[1].set_ylabel('Recovered among 24 changes')
 axs[1].set_ylim(0,25);axs[1].set_yticks(range(0,25,4))
 for a in axs:a.set_xticks(x,labels,rotation=35,ha='right');a.grid(axis='y',alpha=.2);a.set_axisbelow(True)
 fig.suptitle('R52 – same-state forks (.60 s after change) | shaded truth is diagnostic only'.replace('shaded truth','Injected truth'))
 for ext in ('png','svg','pdf'):fig.savefig(P/f'R52-common-state.{ext}',dpi=180)
 print('VERIFIED',g['changed'],ga,flush=True)
if __name__=='__main__':figure(*summarize(audit()))

