from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent/'run'
A=pd.read_csv(P/'R96a-case-diagnostic.csv');W=pd.read_csv(P/'R96a-window-diagnostic.csv');S=pd.read_csv(P/'R96a-input-sensitivity.csv')
G=A[(A.version==95)&A.arm.str.endswith('_gated')]
R=W[(W.version==95)&(W.posture=='gravity-loaded')&(W.delay==2)]
F=R[R.arm.str.endswith('_gated')]
for n,tab,keys,metrics in [
('gate-onset',G,['posture','delay','group','arm'],['gate_zero_all','gate_zero_frac','gate_under_half']),
('target-windows',R,['group','window','arm'],['rmse_J2_deg','rmse_J1_deg','abs_J2_Nm','signed_J2_Nm','mean_abs_delta_J2_Nm','sign_flip_fraction','gate_zero_frac','gate_mean','frac_DOB_J2_gt60']),
('sensitivity-summary',S,['posture','group','window','feature','arm'],['mean_abs_slope','mean_signed_slope','mean_abs_change'])]:
    tab.groupby(keys,dropna=False)[metrics].mean().reset_index().to_csv(P/f'R96a-{n}.csv',index=False)
fig,ax=plt.subplots(1,2,figsize=(12,5.5),layout='constrained')
sel=F[F.group.isin(['tip-up','tip-down','pulse-long-down','sham0','shamL'])]
Q=sel.groupby(['group','window']).gate_zero_frac.mean().unstack().reindex(columns=['before','early','late','tail'])
Q.plot(kind='bar',ax=ax[0],legend=False,color=['#64748b','#0ea5e9','#f59e0b','#334155'])
ax[0].legend(loc='upper center',bbox_to_anchor=(.5,-.35),ncol=2);ax[0].set_ylabel('Fraction of holds with gate = 0');ax[0].set_ylim(0,1.08);ax[0].set_title('R95 archived 40 ms gravity-loaded');ax[0].tick_params(axis='x',rotation=25)
Z=S[(S.posture=='gravity-loaded')&(S.window=='late')].groupby(['group','feature']).mean_abs_slope.mean().unstack().reindex(columns=['err2','ev2','dob2','delta_dob2','signed_evidence'])
Z.plot(kind='bar',ax=ax[1],color=['#2563eb','#06b6d4','#f59e0b','#64748b','#a855f7'])
ax[1].legend(loc='upper center',bbox_to_anchor=(.5,-.35),ncol=2,fontsize=8);ax[1].set_title('Offline frozen actor input probes');ax[1].set_ylabel('Mean absolute finite-difference slope');ax[1].tick_params(axis='x',rotation=25)
fig.suptitle('R96a — diagnosis, no new plant rollout')
for ext in ('png','svg'):fig.savefig(P/f'R96a-gate-sensitivity.{ext}',dpi=160)
plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(12,5.5),layout='constrained')
K=A[(A.version==95)&A.arm.str.endswith('_always')&(A.posture=='gravity-loaded')&(A.delay==2)&A.group.isin(['sham0','shamL'])]
Q=K.groupby(['arm','group'])[['signed_J2_Nm','abs_J2_Nm']].mean().unstack()
Q.columns=[' / '.join(i) for i in Q.columns]
Q.plot.bar(ax=ax[0],color=['#60a5fa','#a78bfa','#2563eb','#7c3aed']);ax[0].set_title('Sham residual: signed vs absolute');ax[0].set_ylabel('Nm');ax[0].tick_params(axis='x',rotation=25,labelsize=8);ax[0].legend(fontsize=7,loc='upper center',bbox_to_anchor=(.5,-.35),ncol=2)
C=pd.read_csv(P/'R96a-checkpoint-guard-categories.csv'); C['step']=(C.arm.str.extract('seg(\d+)').astype(int)[0]+1)*12000
Q=C.groupby(['step','category']).flags.mean().unstack()
Q.plot.bar(stacked=True,ax=ax[1],color=['#0891b2','#2563eb','#f59e0b','#a855f7','#64748b']);ax[1].set_title('Validation hard failures: mean over five seeds');ax[1].set_ylabel('Guard flags / seed');ax[1].tick_params(axis='x',rotation=0);ax[1].legend(fontsize=7,loc='upper center',bbox_to_anchor=(.5,-.20),ncol=2)
fig.suptitle('Diagnostic outcomes are descriptive, not independent confirmation')
for ext in ('png','svg'):fig.savefig(P/f'R96a-sham-checkpoints.{ext}',dpi=160)
