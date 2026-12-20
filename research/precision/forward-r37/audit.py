"""Audit locked raw records and chart all matched parameter interventions."""
import gzip,sys,json,collections
import numpy as np
from r37 import P, ARMS, NOISE, CFG, DirectTorqueEnv, Route, run, params, History, NOM, sha
from robot_arm_rl.scenarios import Scenario
from robot_arm_rl.reference import PeriodicReference
O=P/'run'
sys.path.insert(0,str(P.parent/'r31'))
from r31 import Residual
# Independent old implementation comparator, separate off-screen fixture.
fixture=Scenario('fixture','separate',1,(.91,1.11,.056,.042,0.),(.4,-1.2))
ref=PeriodicReference([-54,66],[-17,37],4)
for mild in [False,True]:
    for k in ['adaptive','nominal']:
        old=Residual(CFG,mode=k)
        old.reset(options=dict(physical_params=fixture.plant(old.nominal),start_offset_deg=fixture.offsets_deg,
            case_id=fixture.case_id,reference=ref,noise_seed=37,mild=mild))
        new=run(DirectTorqueEnv(CFG),fixture,ref,old.errors,k)
        for t in new:
            _,_,term,trunc,inf=old.step([0,0])
            assert t['u']==inf['torque_nm'].tolist() and t['z']==inf['state_after'].tolist() and t['q']==inf['q_error_rad'].tolist()
            assert [t['term'],t['trunc']]==[term,trunc]
# Independent score via second moments from immutable raw data; exact native estimator and tape audit.
plants={r['case_id']:(i,r) for i,r in enumerate(json.loads((O/'cases.json').read_text()))}
routes=json.loads((O/'routes.json').read_text())
refpaths={name:Route(r) for name,r in routes.items()}
out={};n_steps=0;dynamicmax=0
with gzip.open(O/'traces.jsonl.gz','rt') as f:
    for line in f:
        d=json.loads(line); plant,route,noise,arm=(d[k] for k in ('plant','route','noise','arm'))
        k=(plant,route,noise,arm);assert k not in out
        i,c=plants[plant];truth=c['values'][:4];steps=d['steps'];n_steps+=len(steps);assert steps
        j=list(routes).index(route)
        tape=np.random.default_rng(np.random.SeedSequence([370105,i,j])).normal(size=(201,4))*NOISE[noise]
        q0=refpaths[route].at(0)[0]+np.deg2rad(c['offsets_deg'])
        hist=History(np.r_[q0,[0.,0.]]+tape[0])
        score=[];effort=np.zeros(2)
        for kstep,t in enumerate(steps):
            assert t['n']==tape[kstep].tolist() and t['est']==hist.latest.tolist()
            assert t['k']==kstep+1 and abs(t['dt']-t['sub']*.002)<1e-12
            calc=np.array(refpaths[route].at(t['t'])[0])-np.array(t['z'][:2]);assert t['q']==calc.tolist()
            assert all(abs(u)<=b for u,b in zip(t['u'],[20,8]))
            target=NOM.tolist() if arm=='nominal' else t['est'][:]
            if arm in ('true_mass','true_both'):target[:2]=truth[:2]
            if arm in ('true_friction','true_both'):target[2:]=truth[2:]
            assert t['p']==target
            if arm!='nominal':hist.push(np.array(t['u']),np.array(t['z'])+tape[kstep+1])
            score.append(np.square(np.rad2deg(t['q'])));effort+=t['dt']*np.square(t['u'])
        out[k]=(np.sqrt(sum(score)/len(score)),effort,len(steps))
rows=json.loads((O/'episodes.json').read_text()); assert len(rows)==72
for d in rows:
    for a,m in d['arms'].items():
        q,e,n=out[d['plant'],d['route'],d['noise'],a]
        assert n==m['count'] and np.allclose(q,m['rmse'],atol=1e-12,rtol=0) and np.allclose(e,m['effort'],atol=1e-12,rtol=0)
assert len(out)==360
s=json.loads((O/'summary.json').read_text())
assert n_steps==s['steps']
for group in 'BCD':
    for noise in NOISE:
        for a in ARMS:
            records=[x['arms'][a] for x in rows if x['plant'][3]==group and x['noise']==noise]
            q=[r['rmse'] for r in records if r['complete']]
            assert s['cells'][group+'-'+noise][a]['completed']==len(q)
            if q:assert np.allclose(np.array(q).mean(axis=0),s['cells'][group+'-'+noise][a]['rmse'],rtol=0,atol=1e-12)
def fresh_gate(n):
    z=[x for x in rows if x['plant'][3]=='D' and x['noise']==n]
    if not all(all(x['arms'][a]['complete'] for a in ARMS) for x in z):return False
    means=lambda a:sum(sum(x['arms'][a]['rmse'])/2 for x in z)/len(z)
    m,b,f=[means(k) for k in ('true_mass','adaptive','true_friction')]
    byplant=collections.defaultdict(list)
    for x in z:
        pp,bb=x['arms']['true_mass'],x['arms']['adaptive'];byplant[x['plant']].append(np.array(bb['rmse'])-pp['rmse'])
        if np.any(np.array(pp['effort'])>np.array(bb['effort'])*1.01):return False
    return (b-m>=.03 and (b-m)/b>=.15 and f-m>=.02 and sum(np.all(np.mean(v,axis=0)>0) for v in byplant.values())>=3)
assert all(fresh_gate(n)==s['primary'][n]['passed'] for n in ('mild','stress'))
(P/'verification.json').write_text(json.dumps(dict(fixture_bit_exact_decisions=800,raw_rollouts=len(out),raw_decisions=n_steps,noise_tapes_exact=True,all_causal_estimates_verified=True,score_effort_summaries_independently_recomputed=True,primary_gate_independently_recomputed=True),indent=2)+'\n')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,3,figsize=(10.4,3.8),sharey=True,dpi=180)
labels=['Nominal CT','Adaptive CT','True mass*','True friction*','Both true*']
colors=['#64748b','#1d4ed8','#16a34a','#b45309','#7c3aed']
for ax,g,title in zip(axes,'BCD',['B · Mass only','C · Friction only','D · Both change']):
    for idx,st in enumerate(NOISE):
        for h,a in enumerate(ARMS):
            v=np.mean(s['cells'][g+'-'+st][a]['rmse'])
            ax.bar(idx+(h-2)*.15,v,width=.135,color=colors[h],label=labels[h] if idx==0 else None)
    ax.set_xticks(range(3),['Clean','Mild','Stress']);ax.set_title(title);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
axes[0].set_ylabel('Mean of joint RMSEs (deg)')
fig.suptitle('R37 · Which parameter substitution changes tracking?',fontweight='bold',y=.99)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.075),ncol=5,frameon=False)
fig.text(.5,.035,'* Simulator truth: diagnostic only. Each cell equally weights four plants and two routes.',ha='center',color='#475569')
fig.subplots_adjust(left=.085,right=.98,top=.82,bottom=.24,wspace=.10)
fig.savefig(P/'R37-comparison.png',dpi=180)
fig.savefig(P/'R37-comparison.svg')
