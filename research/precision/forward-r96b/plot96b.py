"""Descriptive plots from immutable selection and qualification output."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent;D=P/'run'
sel=json.loads((D/'selection.json').read_text())
rank=pd.DataFrame.from_dict(sel['rank'],orient='index')
rank.index.name='candidate';rank.to_csv(D/'R96b-development-rank.csv')
fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
x=rank.drop(index='deterministic');ax.scatter(x.target_loss,x['flags'],s=42,color='#64748b',alpha=.8)
for k,label,color in [(sel['risk_first'],'Risk-first (fixed)', '#2563eb'),(sel['accuracy_first'],'Accuracy-first (fixed)', '#dc2626')]:
    v=x.loc[k];ax.scatter([v.target_loss],[v['flags']],marker='D',s=90,color=color,zorder=3,label=label)
    ax.annotate(k,(v.target_loss,v['flags']),xytext=(7,5),textcoords='offset points',color=color)
ax.set(xlabel='Mean target late J2 + 0.5 × full J2 RMSE (deg)',ylabel='Inherited guard violations',title='R96b development — accuracy and protection');ax.legend();ax.grid(alpha=.2)
for ext in ('png','svg'):fig.savefig(D/f'R96b-development-tradeoff.{ext}',dpi=180)
plt.close(fig)
if (D/'R96b-summary.json').exists():
    S=json.loads((D/'R96b-summary.json').read_text())
    rows=pd.read_csv(D/'R96b-case-metrics-reader.csv')
    tar=rows.query("posture=='gravity-loaded' and delay==2 and group in ['tip-up','tip-down']")
    stats=tar.groupby('arm').agg(late=('late_J2_deg','mean'),full=('full_J2_deg','mean'))
    guards=S['guard_counts'];roles=list(stats.index)
    stats['guards_vs_zero']=[guards.get('zero/'+k,0) for k in roles]
    stats['guards_vs_t30']=[guards.get('deterministic/'+k,0) for k in roles]
    stats.to_csv(D/'R96b-target-role-summary.csv')
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    names=stats.index.to_list();colors=['#2563eb' if k.startswith('det_') else '#a855f7' if k.startswith('ddpg_') else '#64748b' for k in names]
    ax[0].barh(names,stats.late,color=colors);ax[0].set(xlabel='Late J2 RMSE (deg)',title='Independent signed payload steps, 40 ms')
    ax[1].barh(names,stats.guards_vs_zero,color=colors);ax[1].set(xlabel='Guard violations versus zero',title='All matched independent cells')
    fig.suptitle('R96b — narrow accuracy gain is not operational qualification')
    for ext in ('png','svg'):fig.savefig(D/f'R96b-independent-comparison.{ext}',dpi=180)
    plt.close(fig)
