"""Recompute R42 raw metrics, gates and visualize the bounded operating map."""
import gzip,json
import numpy as np
from run_map import P,Route,NOISE,LIMIT,save
O=P/'run'
episode=json.loads((O/'episodes.json').read_text());summary=json.loads((O/'summary.json').read_text())
route={k:Route(d) for k,d in json.loads((O/'routes.json').read_text()).items()}
bycase={a['case']:a for a in episode}
stats={};steps=0
with gzip.open(O/'traces.jsonl.gz','rt') as raw:
 for line in raw:
  r=json.loads(line);ck=r['case'];arm=r['arm'];assert (ck,arm) not in stats
  c=bycase[ck];q=route[c['route']];tape=np.random.default_rng(np.random.SeedSequence(c['noise_seed'])).normal(size=(201,4))*NOISE
  z=r['steps'];e=np.zeros(2);angles=[];dc=[]
  for k,x in enumerate(z):
   assert x['k']==k+1 and x['n']==tape[k].tolist()
   np.testing.assert_array_equal(x['q'],q.at(x['t'])[0]-np.array(x['z'][:2]))
   np.testing.assert_array_equal(x['u'],np.array(x['action'])*LIMIT)
   assert np.all(np.abs(x['u'])<=LIMIT)
   angles.append(np.square(np.rad2deg(x['q'])));e+=x['dt']*np.square(x['u']);dc.append(np.abs(x['u'])>=.99*LIMIT)
  ref=c['arms'][arm];comp=len(z)==200 and z[-1]['h_end'] and not any(x['t_end'] for x in z)
  assert comp==ref['complete'] and len(z)==ref['steps'] and z[-1]['reason']==ref['reason']
  rmse=np.sqrt(sum(angles)/len(angles))
  np.testing.assert_allclose(rmse,ref['rmse'],atol=1e-12,rtol=0)
  np.testing.assert_allclose(e,ref['effort'],atol=1e-12,rtol=0)
  np.testing.assert_allclose(np.mean(dc,axis=0),ref['near'],atol=1e-12,rtol=0)
  stats[ck,arm]=(comp,rmse,e);steps+=len(z)
assert len(stats)==480 and sum(z[0] for z in stats.values())==summary['completed'] and steps==summary['steps']
for cell,d in summary['cells'].items():
 group,fr=cell.split('-F');cases=[c for c in episode if float(group)==c['payload'] and int(fr)==c['friction']]
 for m,r in d.items():
  assert r['completed']==sum(stats[c['case'],m][0] for c in cases)
  if m in ('ct','adaptive'):continue
  for b in ('ct','adaptive'):
   pairs=[(stats[c['case'],m],stats[c['case'],b]) for c in cases if stats[c['case'],m][0] and stats[c['case'],b][0]]
   if len(pairs)==6:
    a0,a1=zip(*pairs);u,v=(np.mean([z[1] for z in x],axis=0) for x in (a0,a1));eff0,eff1=(np.mean([z[2] for z in x],axis=0) for x in (a0,a1))
    independent=bool(u.mean()<=.95*v.mean() and np.all(u<=v) and np.all(eff0<=1.01*eff1))
   else:independent=False
   assert independent==r['vs_'+b]['advantage'] and len(pairs)==r['vs_'+b]['paired']
out={}
for m in ('ct','adaptive','nominal11','nominal22','nominal33','randomized11','randomized22','randomized33'):
 zz=[r for (c,a),r in stats.items() if a==m];done=[r for r in zz if r[0]]
 out[m]=dict(completed=len(done),attempted=len(zz),aggregate_mean_rmse=float(np.mean([r[1] for r in done])) if done else None)
save(P/'verification.json',dict(steps=steps,rollouts=len(stats),native_nominal_fixture_steps=200,rmse_effort_noise_and_gates_recomputed=True,overall=out))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(10.7,4.35),dpi=185,sharey=True)
colors={'ct':'#1d4ed8','adaptive':'#059669','nominal11':'#b45309','nominal22':'#b45309','nominal33':'#b45309','randomized11':'#7c3aed','randomized22':'#7c3aed','randomized33':'#7c3aed'}
for f,ax in enumerate(axes):
 cc=sorted((float(k.split('-F')[0]),v) for k,v in summary['cells'].items() if k.endswith(str(f)))
 for k,c in colors.items():
  x=[m for m,_ in cc];y=[float(np.mean(z[k]['rmse'])) if z[k]['completed']==6 else float('nan') for _,z in cc]
  label={'ct':'Nominal CT','adaptive':'Adaptive CT','nominal11':'DDPG nominal (3 seeds)','randomized11':'DDPG randomized (3 seeds)'}.get(k)
  ax.plot(x,y,'o-' if k in ('ct','adaptive') else '.--',color=c,alpha=1 if k in ('ct','adaptive') else .67,linewidth=2 if k in ('ct','adaptive') else 1,label=label)
 ax.set_title('Nominal viscous friction' if not f else 'Changed viscous friction')
 ax.set_xlabel('Tip payload (kg)');ax.set_yscale('log');ax.grid(axis='y',alpha=.15)
axes[0].set_ylabel('Mean of joint RMSEs (deg, log scale)')
fig.suptitle('R42 · Matched performance by tip payload and friction',fontweight='bold')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.075),ncol=4,frameon=False,fontsize=8)
fig.text(.5,.03,'A point is shown only when all six matched starts finished. Same sensor noise, torque caps and routes across methods.',ha='center',color='#475569')
fig.subplots_adjust(left=.085,right=.97,bottom=.22,top=.81,wspace=.16)
fig.savefig(P/'R42-map.png');fig.savefig(P/'R42-map.svg')
