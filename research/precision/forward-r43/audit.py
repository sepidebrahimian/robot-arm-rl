"""Verify retained raw data and independent factorial contrasts."""
import gzip,json
import numpy as np
from run import P,ARMS,NOISE,LIMIT,Route,save
O=P/'run'
episode=json.loads((O/'episodes.json').read_text());summary=json.loads((O/'summary.json').read_text())
case={r['case']:r for r in episode};routes={k:Route(d) for k,d in json.loads((O/'routes.json').read_text()).items()}
allrows={};raw_ct={};totalsteps=0
with gzip.open(O/'traces.jsonl.gz','rt') as f:
 for line in f:
  d=json.loads(line);c=case[d['case']];arm=d['arm'];assert (d['case'],arm) not in allrows
  tape=np.random.default_rng(np.random.SeedSequence(c['noise_seed'])).normal(size=(201,4))*NOISE
  z=d['steps'];q=np.array([r['q'] for r in z]);u=np.array([r['u'] for r in z]);rq=np.array([r['torque_requested'] for r in z]);t=np.array([r['dt'] for r in z]);cap=LIMIT*(1.5 if arm.endswith('H1') else 1)
  assert np.max(np.abs(u))<=30 and np.allclose(u,np.clip(rq,-cap,cap),rtol=0,atol=1e-12)
  assert np.array_equal([r['n'] for r in z],tape[:len(z)])
  assert np.array_equal(q,[routes[c['route']].at(r['t'])[0]-np.asarray(r['z'][:2]) for r in z])
  assert np.array_equal([r['k'] for r in z],np.arange(1,len(z)+1))
  assert np.array_equal([r['limit'] for r in z],np.broadcast_to(cap,(len(z),2)))
  comp=len(z)==200 and z[-1]['trunc'] and not any(r['term'] for r in z)
  independent_mse=np.mean(np.square(q*(180/np.pi)),axis=0)
  rr=c['arms'][arm];assert rr['complete']==comp and rr['steps']==len(z)
  np.testing.assert_allclose(np.sqrt(independent_mse),rr['rmse'],atol=1e-12,rtol=0)
  np.testing.assert_allclose(np.sum(np.square(u)*t[:,None],axis=0),rr['effort'],atol=1e-10,rtol=0)
  np.testing.assert_array_equal(np.sum(np.abs(rq)>LIMIT,axis=0),rr['morethan_original'])
  allrows[d['case'],arm]=(comp,independent_mse);totalsteps+=len(z)
  if arm in ARMS[:4]:raw_ct[d['case'],arm]=(q,u)
assert len(allrows)==summary['attempted']==224 and totalsteps==summary['steps']
for k,g in summary['loads'].items():
 c=[r for r in episode if r['payload']==float(k) and all(allrows[r['case'],a][0] for a in ARMS[:4])]
 assert len(c)==g['factorial_paired']
 if c:
  base,known,cap,both=[np.stack([allrows[r['case'],a][1] for r in c]) for a in ARMS[:4]]
  expect=dict(payload=(base-known).mean(axis=0),cap=(base-cap).mean(axis=0),interaction=(known+cap-base-both).mean(axis=0),total=(base-both).mean(axis=0))
  for k,v in expect.items():np.testing.assert_allclose(v,g['effects_deg2'][k],rtol=0,atol=1e-11)
ratio=[]
for key in case:
 for a,b in [('K0H0','K0H1'),('K1H0','K1H1')]:
  ll,hh=raw_ct[key,a],raw_ct[key,b]
  if allrows[key,a][0] and allrows[key,b][0]:
   ratio.append([float(np.max(np.abs(x-y))) for x,y in zip(ll,hh)])
max_cap_change=np.max(ratio,axis=0).tolist() if ratio else None
save(P/'verification.json',dict(full_cap_pairs=len(ratio),max_cap_change_angle_error_rad_and_torque_Nm=max_cap_change,rollouts=len(allrows),steps=totalsteps,true_arms=sum(x.startswith('K1') for _,x in allrows),original_fixture_bit_exact=400,independent_gate_and_metrics=True))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(10.5,4.35),dpi=185)
ab=axes[0];al=axes[1];keys=sorted(summary['loads'],key=float);xx=[float(x) for x in keys]
for c,n,color,style in [('K0H0','Nominal CT','#1d4ed8','o-'),('K1H0','Known payload, original caps*','#059669','o-'),('K0H1','Nominal CT, higher caps*','#0891b2','s--'),('K1H1','Known payload, higher caps*','#15803d','s--'),('adaptive','Adaptive CT','#7c3aed','^:'),('nominal11','Frozen DDPG seed 11','#b45309','^:')]:
 yy=[np.mean(summary['loads'][x]['arms'][c]['rmse']) if summary['loads'][x]['arms'][c]['completed']==8 else np.nan for x in keys]
 ab.plot(xx,yy,style,label=n,color=color)
for i,n in enumerate(keys):
 q=summary['loads'][n]['effects_deg2']
 if q:
  for j,(k,col) in enumerate([('payload','#059669'),('cap','#0891b2'),('interaction','#a16207')]):
   al.bar(i+(j-1)*.23,np.mean(q[k]),width=.2,color=col,label=k.title() if i==0 else '')
al.axhline(0,color='#334155',linewidth=.75);al.set_xticks(range(len(xx)),keys)
ab.set_yscale('log');ab.set_ylabel('Mean of joint RMSEs (deg, log scale)');al.set_ylabel('Paired tracking improvement (deg²)')
for ax in axes:ax.set_xlabel('Tip payload (kg)');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
ab.set_title('Original and hypothetical conditions');al.set_title('Factorial effects on mean squared error')
for ax in axes:ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,-.48),ncol=2,fontsize=8)
fig.suptitle('R43 · Payload knowledge versus torque headroom',fontweight='bold')
fig.text(.5,.025,'*Privileged payload or relaxed caps are diagnostic, not deployable improvements.',ha='center',color='#475569')
fig.subplots_adjust(left=.085,right=.97,top=.81,bottom=.34,wspace=.31)
fig.savefig(P/'R43-factorial.png');fig.savefig(P/'R43-factorial.svg')
fig.savefig(P/'R43-factorial.pdf')
import csv
with (P/'R43-figure-data.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['payload_kg','arm','completed','attempted','rmse1_deg','rmse2_deg','mean_joint_rmse_deg','n_above_original_cap_joint1','n_above_original_cap_joint2'])
 for k in keys:
  for a,r in summary['loads'][k]['arms'].items():
   w.writerow([k,a,r['completed'],r['attempted'],*(r['rmse'] or [None,None]),float(np.mean(r['rmse'])) if r['rmse'] else None,*r['all_requested_above_original']])
