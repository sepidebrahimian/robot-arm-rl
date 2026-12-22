"""Descriptive development and R100 independent plots, no policy selection."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent;D=P/'run';O=P.parent/'r100'/'run'
s=json.loads((D/'selection.json').read_text())
rows=[]
for k,v in s['rank'].items():
    rows.append(dict(role=k,slack=v['slack'],late=v['late'],full=v['full'],flag_zero=v['flags']['zero'],flag_t30=v['flags']['deterministic'],rate_zero=v['rate_count']['zero'],rate_t30=v['rate_count']['deterministic'],eligible_dev=v['acceptable_for_dev'],retention_late=v['retention']['late'],retention_full=v['retention']['full']))
d=pd.DataFrame(rows);d.to_csv(D/'R99-development-rank.csv',index=False)
fig,ax=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
for label,q,color in [('analytical',d[d.role.str.startswith('analytical')],'#2563eb'),('named DDPG',d[d.role.str.startswith('ddpg')],'#a855f7')]:
    parent=q[q.slack==-1].iloc[0];q=q[q.slack>=0].sort_values('slack')
    ax[0].plot(q.slack,q.rate_zero+q.rate_t30,'o-',label=label,color=color)
    ax[0].axhline(parent.rate_zero+parent.rate_t30,ls=':',color=color,alpha=.7)
    ax[1].plot(q.slack,q.late,'o-',label=label,color=color)
    ax[1].axhline(parent.late,ls=':',color=color,alpha=.7)
for w in ax:
    w.axvline(s['common_slack'],color='#dc2626',ls='--',label='locked dev slack');w.set_xlabel('Slack fraction of correction caps / 20 ms');w.grid(alpha=.25);w.legend(fontsize=8)
ax[0].set_ylabel('Rate/chatter flags vs zero + t30');ax[0].set_title('Protection-count tradeoff')
ax[1].set_ylabel('Mean primary late J2 RMSE (deg)');ax[1].set_title('Accuracy tradeoff')
fig.suptitle('R99 development — dotted lines are identity parents')
for ext in ('png','svg'):fig.savefig(D/f'R99-development-tradeoff.{ext}',dpi=180)
plt.close(fig)
if (O/'R100-summary.json').exists():
    S=json.loads((O/'R100-summary.json').read_text());names=list(S['comparison'])
    child=[S['comparison'][k]['paired']['late_J2']['candidate_mean'] for k in names];parent=[S['comparison'][k]['paired']['late_J2']['reference_mean'] for k in names]
    rateA=[sum(z[S['comparison'][k]['base']] for z in S['comparison'][k]['rate'].values()) for k in names];rateB=[sum(z[S['comparison'][k]['candidate']] for z in S['comparison'][k]['rate'].values()) for k in names]
    Z=pd.DataFrame({'policy':names,'parent_late':parent,'child_late':child,'parent_rate_flags':rateA,'child_rate_flags':rateB,'mechanism_pass':[S['comparison'][k]['mechanism_success'] for k in names],'all_guard_pass':[S['comparison'][k]['all_absolute_hard_guards'] for k in names]})
    Z.to_csv(O/'R100-role-summary.csv',index=False)
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained');x=np.arange(len(names));w=.35
    for A,B,plot in [(rateA,rateB,ax[0]),(parent,child,ax[1])]:
        plot.bar(x-w/2,A,w,label='identity parent',color='#475569')
        plot.bar(x+w/2,B,w,label='locked projection child',color='#0e7490')
        plot.set_xticks(x,names,rotation=35,ha='right');plot.legend();plot.grid(axis='y',alpha=.2)
    ax[0].set_title('Independent rate/chatter failures');ax[0].set_ylabel('Flags pooled across zero and t30')
    ax[1].set_title('Independent signed step accuracy');ax[1].set_ylabel('Mean late J2 RMSE (deg)')
    fig.suptitle('R100 — one causal total-command-aware projection')
    for ext in ('png','svg'):fig.savefig(O/f'R100-independent-comparison.{ext}',dpi=180)
    plt.close(fig)
