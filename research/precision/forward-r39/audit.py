"""Recompute locked R39 reports via independent accumulators and audit schedules."""
import sys,gzip,json
import numpy as np
from r39 import P,ROUTES,NOISE,ARMS,Route,History,NOM,score_window,dump
O=P/'run'
pr={x['case_id']:(i,x) for i,x in enumerate(json.loads((O/'cases.json').read_text()))}
episode=json.loads((O/'episodes.json').read_text());ep={(v['case'],v['route'],v['noise']):v for v in episode}
stats={};prefix={};votesn=0;ns=0
with gzip.open(O/'traces.jsonl.gz','rt') as raw:
 for line in raw:
  r=json.loads(line);c,rn,n,a=[r[z] for z in ('case','route','noise','arm')];key=(c,rn,n);assert (*key,a) not in stats
  i,plant=pr[c];j=list(ROUTES).index(rn)
  tap=np.random.default_rng(np.random.SeedSequence([390707,i,j])).normal(size=(201,4))*NOISE[n]
  ref=Route(ROUTES[rn]);x0=np.r_[ref.at(0)[0]+np.deg2rad(plant['offsets_deg']),[0,0]]+tap[0]
  h=History(x0);votes=[];pre=h.latest.copy();rows=r['steps'];qerr=[];e=np.zeros(2);ns+=len(rows)
  pk=(*key,a[0]);segment=rows[:15];assert len(segment)==15
  if pk in prefix:assert prefix[pk]==segment
  else:prefix[pk]=segment
  for k,row in enumerate(rows):
   assert row['n']==tap[k].tolist() and row['est']==h.latest.tolist()
   assert row['k']==k+1 and row['q']==(ref.at(row['t'])[0]-np.asarray(row['z'][:2])).tolist()
   pu=np.array(row['u']);assert np.all(np.abs(pu)<=[20,8])
   f=(a[0]=='1') if k<15 else (a[1]=='1' and votes[-3:].count(True)<2)
   assert row['frozen']==f
   es=h.latest.tolist();assert row['p']==([1.,1.,*es[2:]] if f else es)
   h.push(pu,np.asarray(row['z'])+tap[k+1])
   if (k+1)%5==0:
    goal=score_window(h.states[-6:],h.torques[-5:],pre);assert row['vote']==goal
    votes.append(goal['pass_vote']);pre=h.latest.copy();votesn+=1
   else:assert row['vote'] is None
   qerr.append(np.asarray(row['q'])*(180/np.pi));e+=row['dt']*pu**2
  m=ep[key]['arms'][a];mse=np.mean(np.square(qerr),axis=0)
  assert len(rows)==m['count'] and np.allclose(mse,m['mse'],atol=1e-12,rtol=0) and np.allclose(e,m['effort'],atol=1e-12,rtol=0)
  stats[(*key,a)]=mse
result=json.loads((O/'summary.json').read_text())
assert len(stats)==288 and len(prefix)==144 and ns==result['steps']
for g in 'BCD':
 for n in NOISE:
  x=result['cells'][g+'-'+n]
  rows=[tuple(stats[(*key,a)] for a in ARMS) for key in ep if (key[0][3],key[2])==(g,n) and all(z['complete'] for z in ep[key]['arms'].values())]
  assert len(rows)==x['paired']
  if rows:
   A,B,C,D=np.array(rows).mean(axis=0)
   for label,v in [('prefix',B-A),('vote',C-A),('interaction',D-B-C+A),('total',D-A)]:
    assert np.allclose(v,x['contrasts'][label],atol=1e-12,rtol=0)
dump(P/'verification.json',dict(rollouts=len(stats),decisions=ns,paired_15_decision_prefixes=len(prefix),replayed_vote_checks=votesn,native_controls_bit_exact=400,independent_rmse_effort_contrasts=True))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(10,4.35),dpi=180)
ax,ay=axes
cs=['#1d4ed8','#8b5cf6','#a16207','#334155']
names=['Startup only','Later vote only','Interaction','Total']
for i,n in enumerate(('mild','stress')):
 d=result['cells']['D-'+n]
 for j,(k,color) in enumerate(zip(('prefix','vote','interaction','total'),cs)):
  ax.bar(i+(j-1.5)*.178,np.mean(d['contrasts'][k]),color=color,width=.16,label=names[j] if i==0 else None)
 for j,(arm,color,label) in enumerate(zip(ARMS,cs,['Always adaptive','Startup only','Later vote only','Full R38'])):
  v=np.mean(d['arms'][arm]['rmse']);ay.bar(i+(j-1.5)*.178,v,color=color,width=.16,label=label if i==0 else None)
for a in axes:
 a.set_xticks(range(2),['Mild','Stress']);a.axhline(0,color='#334155',linewidth=.65);a.grid(axis='y',alpha=.14);a.set_axisbelow(True)
ax.set_ylabel('Change in mean squared error (deg²)');ax.set_title('Assigned timing contrasts')
ay.set_ylabel('Mean of joint RMSEs (deg)');ay.set_title('Four closed-loop schedules')
for a in axes:a.legend(loc='lower center',bbox_to_anchor=(.5,-.32),frameon=False,ncol=2,fontsize=8)
fig.suptitle('R39 · Timing of mass adaptation under combined uncertainty',fontweight='bold',y=.99)
fig.subplots_adjust(left=.085,right=.97,top=.81,bottom=.24,wspace=.31)
fig.savefig(P/'R39-timing.png',dpi=180);fig.savefig(P/'R39-timing.svg')
