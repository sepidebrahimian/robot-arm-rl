"""Recompute tracking, effort and constrained actuation from saved trace data."""
import csv,gzip,json
from collections import defaultdict
from robot_arm_rl.scenarios import read_scenarios
from robot_arm_rl.reference import load_reference
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent
R=P/'run'
ref=load_reference(P.parent/'r24-src/configs/study.json')
case_indices={s.case_id:i for i,s in enumerate(read_scenarios(R/'screen.csv'))}
episode=json.loads((R/'episodes.json').read_text())
summary=json.loads((R/'summary.json').read_text())
counts={}
paired_noise={}
for method,results in episode.items():
    by=defaultdict(list)
    with gzip.open(R/f'trace-{method}.csv.gz','rt') as f:
        for d in csv.DictReader(f):
            v={k:float(j) if k!='case' else j for k,j in d.items()}
            ident=(v['case'],'mild' if v['mild'] else 'clean')
            by[ident].append(v)
    counts[method]=[len(by),sum(map(len,by.values()))]
    assert len(by)==48
    for z in results:
        obs=by[z['case'],z['noise']]
        see=lambda keys:np.array([[v[k] for k in keys.split()] for v in obs])
        assert z['n']==len(obs) and obs[-1]['terminated']+obs[-1]['truncated']==1
        a,b,c,d=map(see,('anchor1 anchor2','residual1 residual2','effective1 effective2','tau1_Nm tau2_Nm'))
        assert np.all(np.abs(b)<=[.25,.125]) and np.all(np.abs(d)<=[20,8])
        assert np.allclose(d,np.clip(a+b,[-20,-8],[20,8]),rtol=0,atol=5e-15)
        assert np.allclose(d,a+c,rtol=0,atol=5e-15)
        assert np.array_equal(np.sum(see('extra_clip1 extra_clip2'),axis=0),z['extra_clip_count'])
        assert np.allclose(np.sqrt(np.mean(b*b,axis=0)),z['proposed_residual_rms_Nm'],rtol=0,atol=1e-14)
        e=see('e1deg e2deg')
        rew=-np.mean(e*e,axis=1)-.002*np.mean((b/[.25,.125])**2,axis=1)-10*see('terminated')[:,0]
        assert np.allclose(rew,see('reward')[:,0],rtol=0,atol=1e-12)
        # Reconstruct true joint angles independently from reference and saved tracking error.
        qs=np.array([ref.at(t)[0] for t in see('t_s')[:,0]])-np.deg2rad(e)
        expected=np.random.default_rng(np.random.SeedSequence([314277,2,case_indices[z['case']]])).standard_normal((201,4))[1:len(obs)+1,:2]*.0005
        if z['noise']=='clean':expected[:]=0
        assert np.allclose(see('measured_q1 measured_q2')-qs,expected,rtol=0,atol=1e-14)
        if method in ('nominal','zero'):assert np.count_nonzero(b)==0
        if not z['complete']:
            assert z['rmse_deg'] is None and z['effort_nm2_s'] is None and obs[-1]['terminated']
            continue
        e=see('e1deg e2deg')
        assert len(obs)==200 and obs[-1]['truncated']
        dt=np.diff(np.r_[0,see('t_s')[:,0]])
        assert np.allclose(np.sqrt(np.mean(e*e,axis=0)),z['rmse_deg'],rtol=0,atol=1e-12)
        assert abs(dt@np.sum(d*d,axis=1)-z['effort_nm2_s'])<1e-11
    paired_noise[method]=sorted(by)
assert all(v==paired_noise['zero'] for v in paired_noise.values())
verification=dict(traces=counts,episodes=sum(n for n,steps in counts.values()),transitions=sum(steps for n,steps in counts.values()),
                  exact_keys=True,command_cap_verification=True,error_and_effort_recomputed=True,reward_recomputed=True,angle_noise_reconstructed=True)
(P/'R31-verification.json').write_text(json.dumps(verification,indent=2)+'\n')
names=['31101','31202','31303']
fig,axes=plt.subplots(2,2,figsize=(11,6.6),layout='constrained')
fig.suptitle('R31 | Tiny residual TD3 versus its causal adaptive CT anchor',fontsize=16,fontweight='bold')
for col,n in enumerate(('clean','mild')):
    ax=axes[0,col]
    for i,k in enumerate(names):
        u=summary[k]['compares']['zero'][n]['all']
        if u['paired']:
            delta=np.array(u['pair_score_delta_deg'])
            ax.scatter(np.linspace(i-.14,i+.14,len(delta)),delta,s=13,alpha=.55,color='#8657B5')
            ax.scatter(i,np.mean(delta),marker='D',s=44,color='#4E2779',zorder=4)
    ax.axhline(0,color='#202836',lw=1,ls='--')
    ax.set_xticks(range(3),names);ax.set_title(n.title()+' | matched episode tracking')
    ax.set_ylabel('RL − zero residual (deg)');ax.set_ylim(-.12,.75)
    ax.grid(axis='y',alpha=.2)
    ax=axes[1,col]
    for i,k in enumerate(names):
        ca=summary[k]['compares']['zero'][n]
        for j,g in enumerate('BCD'):
            x=ca[g]
            if x['paired']:
                ax.bar(i+(j-1)*.24,x['score_reduction_pct'],width=.22,label=('B mass','C friction','D combined')[j] if i==0 else None,color=('#4D8EC5','#E7A740','#508F70')[j])
    ax.axhline(0,color='#202836',lw=1)
    ax.set_xticks(range(3),names);ax.set_ylabel('RMSE reduction vs anchor (%)');ax.set_title(n.title()+' | group means by seed');ax.grid(axis='y',alpha=.2)
    if col==1:ax.legend(loc='upper right',fontsize=9)
fig.supxlabel('Independent training seed • shared holdout cases • simulation only',fontsize=10,color='#555555')
for suffix in ('png','svg'):fig.savefig(P/f'R31-paired-holdout.{suffix}',dpi=150)
print(verification)
