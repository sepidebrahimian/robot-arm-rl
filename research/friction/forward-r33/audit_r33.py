from r33 import *
from collections import defaultdict
import pandas as pd
def dump(n,o): (H/n).write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
def main():
 integrity();check_normalization()
 physical={(x['case'],int(x['start'])):np.array([float(x[k]) for k in NAMES]) for x in rows(H/'cases.csv')}
 metrics=[]; status=[]; pair_steps=0; check_rows=0
 with gzip.open(H/'offline-estimates.csv.gz','wt',newline='') as f:
  writer=csv.writer(f);writer.writerow('route noise case start step t m1_100 m2_100 b1_100 b2_100 m1_200 m2_200 b1_200 b2_200'.split())
  for route in REFS:
   with gzip.open(H/f'raw-{route}.csv.gz','rt') as raw:
    ep=defaultdict(list)
    for row in csv.DictReader(raw):ep[row['noise'],row['case'],int(row['start'])].append(row)
   assert len(ep)==108
   cols=lambda d,k: np.array([[float(r[k0]) for k0 in k.split()] for r in d])
   innovations={}
   for (noise,case,start),rr in ep.items():
    t=cols(rr,'t')[:,0];tm=cols(rr[:-1],'end_t')[:,0];steps=cols(rr,'step')[:,0].astype(int)
    z=cols(rr,'q1 q2 v1 v2'); zm=cols(rr,'qm1 qm2 vm1 vm2'); u=cols(rr[:-1],'u1 u2')
    truth=physical[case,start];original=cols(rr,'em1 em2 eb1 eb2'); e=cols(rr[:-1],'err1 err2')
    complete=(len(t)==201 and rr[-2]['trunc']=='1')
    assert np.array_equal(steps,np.arange(len(t))) and np.array_equal(t[1:],tm)
    assert np.isfinite(np.c_[t,z,zm,original]).all() and np.all(abs(u)<=np.array([20.,8.])+1e-12)
    assert int(rr[-2]['term'])+int(rr[-2]['trunc'])==1 and not cols(rr[:-2],'term trunc').any()
    key=(case,start)
    if noise=='clean':np.testing.assert_array_equal(z,zm)
    else:
     sigma=np.array([.0005,.0005,.005,.005] if noise=='mild' else [.002,.002,.025,.025])
     n=(zm-z)/sigma
     if key in innovations:
      old=innovations[key]; k=min(len(n),len(old));np.testing.assert_allclose(old[:k],n[:k],rtol=0,atol=5e-13)
     else:innovations[key]=n
    x,*_=offline(zm,u,5); y,*_=offline(zm,u,10)
    np.testing.assert_array_equal(original,x)
    np.testing.assert_array_equal(y[:min(10,len(t))],np.tile(NOM,(min(10,len(t)),1)))
    np.testing.assert_array_equal(y[1:][steps[1:]%10!=0],y[:-1][steps[1:]%10!=0])
    np.testing.assert_allclose(e,np.rad2deg(np.array([REFS[route].at(a)[0] for a in t[1:]])-z[1:,:2]),rtol=0,atol=1e-12)
    pair_steps+=len(t)-1;check_rows+=len(x)
    base=dict(route=route,noise=noise,case=case,group=case[0],start=start)
    status.append(dict(**base,complete=complete,reason='time_limit' if rr[-2]['trunc']=='1' else 'angle_or_speed',steps=len(t)-1,end_t=t[-1],rmse=np.sqrt(np.mean(e**2,axis=0)).mean(),effort=np.sum(u*u*np.diff(t)[:,None])))
    for i,tt,a,b in zip(steps,t,x,y):writer.writerow([route,noise,case,start,i,tt,*a,*b])
    common=steps%10==0
    selections={'warm':(t<.5)&common,'mid':(t>=.5)&(t<2.)&common,'late':(t>=2.)&common,'at_100ms':steps==5,
                'dense_warm':t<.5,'dense_mid':(t>=.5)&(t<2.),'dense_late':t>=2.}
    for phase,mask in selections.items():
     if not mask.any():continue
     for name,est in [('ms100',x),('ms200',y)]:
      estim=est[mask]; a=estim-truth
      for j,p in enumerate(NAMES):
       metrics.append(dict(**base,phase=phase,method=name,param=p,truth=truth[j],n=len(a),mae=abs(a[:,j]).mean(),bias=a[:,j].mean(),rmse=np.sqrt((a[:,j]**2).mean()),bounds=np.mean((estim[:,j]==LO[j])|(estim[:,j]==HI[j]))))
 x=pd.DataFrame(metrics); out=pd.DataFrame(status)
 x.to_csv(H/'episode-metrics.csv',index=False);out.to_csv(H/'trajectory-checks.csv',index=False)
 keys=['route','group','noise','phase','param']; plant=x.groupby(keys+['method','case'],as_index=False).mean(numeric_only=True)
 plant.to_csv(H/'plant-metrics.csv',index=False)
 plant.groupby(keys+['method'],as_index=False).mean(numeric_only=True).to_csv(H/'estimator-summary.csv',index=False)
 work=[]; rng=np.random.default_rng(203334)
 for labels,z in plant.groupby(keys):
  q=z.pivot(index='case',columns='method',values='mae').dropna().sort_index()
  d=(q.ms200-q.ms100).to_numpy(); boot=rng.choice(d,size=(4000,len(d)),replace=True).mean(axis=1)
  ref=q.ms100.mean()
  work.append(dict(zip(keys,labels),n_plants=len(d),ms100=ref,ms200=q.ms200.mean(),delta=d.mean(),delta_pct=100*d.mean()/ref if ref>0 else None,lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
 f=pd.DataFrame(work);f.to_csv(H/'paired-effects.csv',index=False)
 p=f[(f.group=='C')&(f.noise=='stress')&(f.phase=='late')&(f.param.str.startswith('m'))].copy()
 gc=(f.phase=='late')&((f.param.str.startswith('b'))|(f.group.isin(['B','D'])&f.param.str.startswith('m')))
 g=f[gc].copy()
 p['pass']=(p.n_plants==6)&(p.delta_pct<=-20.)&(p.hi<0)
 g['pass']=(g.n_plants==6)&(g.delta<=.005)
 pp=int(p['pass'].sum()); gg=int(g['pass'].sum()); full=len(out)==216 and out.complete.all()
 p.to_csv(H/'primary-gate.csv',index=False);g.to_csv(H/'guardrail-gate.csv',index=False)
 dump('verification.json',dict(trajectory_count=len(out),complete=int(out.complete.sum()),action_equalities=pair_steps,offline_exact_history_publications=check_rows,planned=216,physical_plants=18,first_update_seconds={'ms100':.1,'ms200':.2},primary_passes=pp,primary_required=4,guard_passes=gg,guard_required=60,eligible=bool(full and len(p)==pp==4 and len(g)==gg==60),meaning='offline only; no closed-loop followup run'))
def charts():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 f=pd.read_csv(H/'paired-effects.csv')
 z=f[(f.group=='C')&(f.noise=='stress')&(f.phase.isin(['warm','mid','late']))]
 fig,ax=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
 for j,ps in enumerate((['m1','m2'],['b1','b2'])):
  a=ax[j]
  for k,route in enumerate(('periodic','harmonic')):
   for off,phase,col in [(-.22,'warm','#269B83'),(0,'mid','#3280B8'),(.22,'late','#B0423D')]:
    d=z[(z.route==route)&(z.phase==phase)].set_index('param').loc[ps]
    ds=d.delta.to_numpy()
    a.errorbar(np.arange(2)+3*k+off,ds,yerr=np.array([ds-d.lo.to_numpy(),d.hi.to_numpy()-ds]),fmt='o',label=phase if k==0 else None,capsize=4,color=col)
  a.set_xticks([0,1,3,4],['Periodic\n'+ps[0],'Periodic\n'+ps[1],'Harmonic\n'+ps[0],'Harmonic\n'+ps[1]])
  a.axhline(0,color='#434950',linewidth=1,zorder=0);a.grid(axis='y',alpha=.25)
  a.set_ylabel('200−100 ms MAE (kg)' if j==0 else '200−100 ms MAE (N m s/rad)')
 ax[1].legend(frameon=False,ncol=3,loc='best')
 fig.suptitle('R33 | Offline estimate error on identical stress-C trajectories\nNegative is better; paired plant resampling intervals',fontweight='bold',fontsize=15)
 for fmt in ('png','svg','pdf'):fig.savefig(H/f'R33-paired-estimator.{fmt}',dpi=180)
 plt.close(fig)
if __name__=='__main__':main();charts()
