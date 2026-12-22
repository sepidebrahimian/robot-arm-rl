"""Secondary descriptive matched-zero excess accounting and figures; no control selection."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;D=P/'run'
A=pd.read_csv(D/'R98-case-joint-accounting.csv')
base=A[A.arm=='zero'].sort_values(['case','joint']).reset_index(drop=True)
cols=[s+'_'+k+'_ms' for s in ('issued','delivered') for k in ('total','base','residual','cross')]
out=[];cell=[]
for k in sorted(set(A.arm)-{'zero'}):
    x=A[A.arm==k].sort_values(['case','joint']).reset_index(drop=True)
    assert np.array_equal(x[['case','joint']].to_numpy(),base[['case','joint']].to_numpy())
    delta=x[['posture','delay','group','joint']].copy()
    for c in cols:delta[c]=x[c]-base[c]
    for sig in ('issued','delivered'):
        assert np.max(abs(delta[sig+'_total_ms']-delta[sig+'_base_ms']-delta[sig+'_residual_ms']-delta[sig+'_cross_ms']))<1e-10
    q=delta.groupby('joint')[cols].mean().reset_index();q['arm']=k;out.append(q)
    q=delta.groupby(['posture','delay','group','joint'])[cols].mean().reset_index();q['arm']=k;cell.append(q)
O=pd.concat(out,ignore_index=True);C=pd.concat(cell,ignore_index=True)
O.to_csv(D/'R98-matched-zero-excess.csv',index=False);C.to_csv(D/'R98-matched-zero-excess-cells.csv',index=False)
B=A.groupby(['arm','joint'])[cols].mean().reset_index()
fig,ax=plt.subplots(1,2,figsize=(11.5,4.7),layout='constrained')
analytic=next(k.split('__')[0] for k in A.arm.unique() if k.endswith('__identity') and not k.startswith('ddpg_'))
child=next(k for k in A.arm.unique() if k.startswith(analytic+'__l'))
suffix=child.split('__')[1]
names=[analytic+'__identity',child];colors=['#64748b','#0e7490','#f59e0b']
for table,plot,title in [(B,ax[0],'Absolute issued torque variation'),(O,ax[1],'Excess versus matched zero')]:
    rows=table[table.arm.isin(names)].set_index(['arm','joint']).loc[[(k,j) for k in names for j in (1,2)]]
    x=np.arange(len(rows));bottom=np.zeros(len(rows))
    for k,color in zip(('base','residual','cross'),colors):
        a=rows['issued_'+k+'_ms'].to_numpy();plot.bar(x,a,bottom=bottom,color=color,label=k);bottom+=a
    plot.set_xticks(x,['Parent J1','Parent J2','Child J1','Child J2'],rotation=15);plot.set_title(title);plot.set_ylabel('Mean squared difference per hold (Nm²)');plot.legend();plot.grid(axis='y',alpha=.2)
fig.suptitle('R98 — accounting identity, not causal decomposition of plant response')
for ext in ('png','svg'):fig.savefig(D/f'R98-analytical-components.{ext}',dpi=180)
plt.close(fig)
# Persistent sham J2 signed correction
q=A.query("posture=='gravity-loaded' and delay==2 and joint==2 and group in ['sham0','shamL']").groupby(['arm','group']).signed_residual_tail.mean().unstack()
pol=[analytic,*sorted({k.split('__')[0] for k in q.index if k.startswith('ddpg_')})]
fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained')
for j,g in enumerate(['sham0','shamL']):
    x=np.arange(len(pol));ax[j].bar(x-.18,[q.loc[k+'__identity',g] for k in pol],.36,label='identity',color='#475569')
    ax[j].bar(x+.18,[q.loc[k+'__'+suffix,g] for k in pol],.36,label='locked slew',color='#0e7490')
    ax[j].axhline(0,color='black',lw=.8);ax[j].set_xticks(x,pol,rotation=35,ha='right');ax[j].set_title(g);ax[j].set_ylabel('Tail mean signed J2 residual (Nm)');ax[j].legend();ax[j].grid(axis='y',alpha=.2)
fig.suptitle('R98 — persistent signed correction is not removed by slew limiting')
for ext in ('png','svg'):fig.savefig(D/f'R98-sham-bias.{ext}',dpi=180)
plt.close(fig)
