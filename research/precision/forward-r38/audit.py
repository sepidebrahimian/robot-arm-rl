"""Audit votes from published raw records, recalculating pre-window residuals."""
import gzip,json,sys
import numpy as np
from r38 import P, Route, ARMS, NOISE, History, NOM, coeff, summarize
split=sys.argv[1] if len(sys.argv)>1 else 'screen'
O=P/'run'
old=json.loads((O/(f'episodes-{split}.json')).read_text())
obs={(x['plant'],x['route'],x['noise']):x for x in old}
routes=json.loads((O/'routes.json').read_text())[split]
rs={k:Route(v) for k,v in routes.items()}
plants={x['case_id']:(i,x) for i,x in enumerate(json.loads((O/f'{split}.json').read_text()))}
votecount=activecount=steps=0;seen=set()
with gzip.open(O/(f'traces-{split}.jsonl.gz'),'rt') as f:
    for l in f:
        d=json.loads(l)
        key=(d['plant'],d['route'],d['noise']);arm=d['arm'];assert (*key,arm) not in seen;seen.add((*key,arm))
        i,c=plants[key[0]];j=list(routes).index(key[1])
        nt=np.random.default_rng(np.random.SeedSequence([380519,split=='confirm',i,j])).normal(size=(201,4))*NOISE[key[2]]
        rt=rs[key[1]]
        measured=np.r_[rt.at(0)[0]+np.deg2rad(c['offsets_deg']),[0,0]]+nt[0]
        h=History(measured);votes=[];ce=None;rm=[];eff=[0.,0.];activity=[]
        us=[];zs=[measured];rec=d['steps'];steps+=len(rec)
        for k,r in enumerate(rec):
            assert k+1==r['k'] and r['n']==nt[k].tolist() and r['est']==h.latest.tolist()
            assert r['q']==(rt.at(r['t'])[0]-np.array(r['z'][:2])).tolist() and all(abs(u)<=b for u,b in zip(r['u'],[20,8]))
            if k%5==0:ce=np.array(r['est'])
            active=arm=='gate' and len(votes)>=3 and votes[-3:].count(True)>=2
            assert active==r['active'];activecount+=active
            activity.append(active)
            est=r['est'][:]
            should=dict(nominal=NOM.tolist(),adaptive=est,freeze_mass=[1.,1.,*est[2:]],gate=est if active else [1.,1.,*est[2:]])[arm]
            assert should==r['p']
            u=np.array(r['u']);measured=np.array(r['z'])+nt[k+1]
            zs.append(measured);us.append(u)
            if arm!='nominal':h.push(u,measured)
            if arm=='gate' and (k+1)%5==0:
                coeffs=[coeff(z[:2],z[2:]) for z in zs[-6:]]
                W=coeffs[-1][0]-coeffs[0][0]+sum(.01*(a[1]+b[1]) for a,b in zip(coeffs,coeffs[1:]))
                T=sum(us[-5:])*.02
                T1=W@ce;T0=W@np.r_[NOM[:2],ce[2:]]
                i1=float(np.linalg.norm(T-T1)**2);i0=float(np.linalg.norm(T-T0)**2)
                r0=r['vote'];actual=bool(i0>1e-14 and i1<=.8*i0)
                assert actual==r0['pass_vote'] and ce.tolist()==r0['frozen_pre_window_estimate']
                assert np.allclose([i0,i1],[r0['nominal_mass_sse'],r0['adapted_sse']],atol=1e-14,rtol=0)
                votes.append(actual);votecount+=1
            else:assert r['vote'] is None
            rm.append(np.square(np.rad2deg(r['q'])))
            eff=eff+r['dt']*u*u
        m=obs[key]['arms'][arm];assert len(rec)==m['count']
        assert np.allclose(np.sqrt(sum(rm)/len(rm)),m['rmse'],atol=1e-12,rtol=0)
        assert np.allclose(eff,m['effort'],atol=1e-12,rtol=0)
        assert np.mean(activity)==m['active_fraction']
s=json.loads((O/(f'summary-{split}.json')).read_text())
assert len(seen)==288 and steps==s['steps'] and s==summarize(old)
(P/'verification.json').write_text(json.dumps(dict(raw_rollouts=len(seen),raw_decisions=steps,causal_votes_rebuilt=votecount,active_decisions=activecount,paired_noise_exact=True,all_metrics_verified=True,confirmation_run=(O/'summary-confirm.json').exists()),indent=2)+'\n')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(10.4,4.0),gridspec_kw={'width_ratios':[1.6,1]},dpi=180)
ax,ay=axes
styles=['#64748b','#0369a1','#9a3412']
for i,(nl,color) in enumerate(zip(NOISE,styles)):
    for j,g in enumerate('BCD'):
        h=s['cells'][g+'-'+nl];v=np.mean(h['gate']['rmse'])-np.mean(h['adaptive']['rmse'])
        ax.bar(j+(i-1)*.23,v,width=.20,color=color,label=nl.title() if j==0 else None)
ax.axhline(0,color='#334155',linewidth=.75)
ax.set_xticks(range(3),['B · Mass only','C · Friction only','D · Both change'])
ax.set_ylabel('Change in mean RMSE (deg)')
ax.set_title('Gate vs unchanged adaptive CT')
ax.legend(frameon=False,loc='upper left',ncol=3,fontsize=9)
c=s['cells']['C-stress']
methods=('adaptive','nominal','freeze_mass','gate')
v=[float(np.mean(c[k]['rmse'])) for k in methods]
bars=ay.bar(range(4),v,color=['#64748b','#b45309','#475569','#0369a1'],width=.63)
ay.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
ay.set_xticks(range(4),['Adaptive','Nominal','Frozen mass','Gated'],fontsize=9)
ay.set_ylim(0,.35);ay.set_ylabel('Mean of joint RMSEs (deg)')
ay.set_title('C · Stress noise')
for ar in axes:ar.grid(axis='y',alpha=.15);ar.set_axisbelow(True)
fig.suptitle('R38 · A causal mass gate helped only in C under stress',fontweight='bold',y=.99)
fig.text(.5,.035,'Left: below zero is better. Right: simple mass freeze performed nearly the same as the gate.',ha='center',color='#475569')
fig.subplots_adjust(left=.085,right=.98,top=.81,bottom=.18,wspace=.31)
fig.savefig(P/'R38-screen.png',dpi=180);fig.savefig(P/'R38-screen.svg')
