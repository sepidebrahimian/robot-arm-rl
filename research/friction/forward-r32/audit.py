from r32 import *
from identifier_source import LO,HI
from collections import defaultdict
import pandas as pd
def dump(n,o): (H/n).write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
def main():
 integrity()
 cases={(x['case'],int(x['start'])):np.array([float(x[k]) for k in NAMES]) for x in rows(H/'cases.csv')}
 metrics=[]; win=[]; outcomes=[]
 for route in REFS:
  with gzip.open(H/f'raw-{route}.csv.gz','rt') as f:
   ep=defaultdict(list)
   for r in csv.DictReader(f): ep[r['noise'],r['case'],int(r['start'])].append(r)
  assert len(ep)==108
  cols=lambda rr,ks:np.array([[float(r[k]) for k in ks.split()] for r in rr])
  innovations={}
  for (noise,case,start),rr in ep.items():
   t=cols(rr,'t')[:,0]; est=cols(rr,'em1 em2 eb1 eb2'); z=cols(rr,'q1 q2 v1 v2'); zm=cols(rr,'qm1 qm2 vm1 vm2')
   e=cols(rr[:-1],'err1 err2'); u=cols(rr[:-1],'u1 u2'); truth=cases[case,start]
   assert np.array_equal(cols(rr,'step')[:,0],np.arange(len(rr)))
   assert np.isfinite(np.c_[t,est,z,zm]).all() and np.all(abs(u)<=np.array([20.,8.])+1e-12)
   assert np.array_equal(est[0],NOM)
   assert np.array_equal(cols(rr[:-1],'end_t')[:,0],t[1:])
   assert int(rr[-2]['trunc'])+int(rr[-2]['term'])==1 and not cols(rr[:-2],'trunc term').any()
   assert np.array_equal(est[1:,][np.arange(1,len(rr))%5!=0],est[:-1][np.arange(1,len(rr))%5!=0])
   refq=np.array([REFS[route].at(x)[0] for x in t[1:]])
   np.testing.assert_allclose(np.rad2deg(refq-z[1:,:2]),e,atol=1e-12)
   dif=zm-z
   if noise=='clean': assert not dif.any()
   else:
    sig=np.array([.0005,.0005,.005,.005] if noise=='mild' else [.002,.002,.025,.025])
    key=(case,start); normalized=dif/sig
    if key in innovations: np.testing.assert_allclose(innovations[key][:min(len(normalized),len(innovations[key]))],normalized[:min(len(normalized),len(innovations[key]))],rtol=0,atol=5e-13)
    else: innovations[key]=normalized
   base=dict(route=route,noise=noise,case=case,group=case[0],start=start)
   outcomes.append(dict(**base,complete=int(len(rr)==201 and rr[-2]['trunc']=='1'),steps=len(rr)-1,reason='time_limit' if rr[-2]['trunc']=='1' else 'angle_or_speed',tracking_rmse_deg=float(np.sqrt((e**2).mean(axis=0)).mean()),effort=float(np.sum(u*u*np.diff(t)[:,None]))))
   for name,a,b in [('warm',0.,.5),('mid',.5,2.),('late',2.,4.)]:
    sel=(t[:-1]>=a)&(t[:-1]<b)
    if not sel.any(): continue
    E=est[:-1][sel]-truth; d=dif[:-1][sel]
    for j,k in enumerate(NAMES):
     metrics.append(dict(**base,phase=name,param=k,truth=truth[j],N=int(sel.sum()),bias=E[:,j].mean(),mae=abs(E[:,j]).mean(),rmse=np.sqrt((E[:,j]**2).mean()),prior_mae=abs(NOM[j]-truth[j]),boundary=np.mean((est[:-1][sel,j]==LO[j])|(est[:-1][sel,j]==HI[j])),qnoise=np.sqrt(np.mean(d[:,:2]**2)),vnoise=np.sqrt(np.mean(d[:,2:]**2)),tracking=np.sqrt((e[sel]**2).mean(axis=0)).mean()))
   for i in range(5,len(rr),5):
    Y=reg(zm[i-5:i+1]); Z=reg(z[i-5:i+1]); U=.02*u[i-5:i].sum(axis=0)
    win.append(dict(**base,end_t=t[i],phase='warm' if t[i]<=.5 else ('mid' if t[i]<=2 else 'late'),pred_res=np.linalg.norm(U-Y@est[i-5]),truth_m_res=np.linalg.norm(U-Y@truth),truth_z_res=np.linalg.norm(U-Z@truth),measured=(Y*SCALE).tolist(),actual=(Z*SCALE).tolist(),U=U.tolist()))
 outcomes=pd.DataFrame(outcomes); metrics=pd.DataFrame(metrics)
 outcomes.to_csv(H/'rollouts.csv',index=False); metrics.to_csv(H/'episode-phases.csv',index=False)
 with gzip.open(H/'regressor-windows.json.gz','wt') as f: json.dump(win,f,allow_nan=False)
 gp=['route','noise','group','phase','param']
 plant=metrics.groupby(gp+['case'],as_index=False).mean(numeric_only=True)
 mean=plant.groupby(gp,as_index=False).mean(numeric_only=True)
 mean.to_csv(H/'estimator-summary.csv',index=False)
 rng=np.random.default_rng(203233); effects=[]; cor=[]
 for (route,g,phase,par),x in plant.groupby(['route','group','phase','param']):
  for n in ('mild','stress'):
   p=x.pivot(index='case',columns='noise',values='mae').dropna(subset=['clean',n])
   d=(p[n]-p.clean).to_numpy()
   b=rng.choice(d,size=(4000,len(d)),replace=True).mean(axis=1)
   effects.append(dict(route=route,group=g,phase=phase,param=par,noise=n,n_plants=len(d),delta=d.mean(),lo=np.quantile(b,.025),hi=np.quantile(b,.975),clean=p.clean.mean(),other=p[n].mean()))
  if phase!='warm':continue
  p=x.pivot(index='case',columns='noise',values='mae').dropna(subset=['clean','stress'])
  tr=plant[(plant.route==route)&(plant.group==g)&(plant.phase=='late')&(plant.param==par)].pivot(index='case',columns='noise',values='tracking').dropna(subset=['clean','stress'])
  xx,yy=(p.stress-p.clean).align(tr.stress-tr.clean,join='inner')
  d,y=xx.to_numpy(),yy.to_numpy(); loo=[]; baseline=[]
  for j in range(len(d)):
   q=np.arange(len(d))!=j
   if np.std(d[q])>0:
    slope=np.cov(d[q],y[q],ddof=0)[0,1]/np.var(d[q]); loo.append((y[q].mean()+slope*(d[j]-d[q].mean())-y[j])**2)
   else: loo.append((y[q].mean()-y[j])**2)
   baseline.append((y[q].mean()-y[j])**2)
  cor.append(dict(route=route,group=g,param=par,n_plants=len(d), pearson=np.corrcoef(d,y)[0,1] if min(np.std(d),np.std(y))>0 else None,loo_rmse=np.sqrt(np.mean(loo)),loo_null_rmse=np.sqrt(np.mean(baseline)),mean_delta_tracking=y.mean()))
 pd.DataFrame(effects).to_csv(H/'paired-estimator-effects.csv',index=False)
 pd.DataFrame(cor).to_csv(H/'exploratory-prediction.csv',index=False)
 blocks=defaultdict(list)
 for r in win:blocks[tuple(r[k] for k in ('route','noise','group','phase'))].append(r)
 ident=[]
 for (route,noise,group,phase),w in sorted(blocks.items()):
  for key in ('measured','actual'):
   A=np.vstack([r[key] for r in w]); sv=np.linalg.svd(A,compute_uv=False)
   for j,par in enumerate(NAMES):
    v=A[:,j]; Z=np.delete(A,j,axis=1); norm=np.linalg.norm(v); unique=np.linalg.norm(v-Z@np.linalg.lstsq(Z,v,rcond=None)[0])
    ident.append(dict(route=route,noise=noise,group=group,phase=phase,source=key,param=par,scaled_norm=norm/np.sqrt(len(w)),unique_norm=unique/np.sqrt(len(w)),unique_fraction=unique/norm if norm else 0.,cond=sv[0]/sv[-1],n_windows=len(w),n_plants=len({x['case'] for x in w})))
 pd.DataFrame(ident).to_csv(H/'sensitivity.csv',index=False)
 pd.DataFrame(win).drop(columns=['measured','actual','U']).groupby(['route','noise','group','phase','case'],as_index=False).mean(numeric_only=True).groupby(['route','noise','group','phase'],as_index=False).mean(numeric_only=True).to_csv(H/'residual-summary.csv',index=False)
 dump('verification.json',dict(rollouts=len(outcomes),completed=int(outcomes.complete.sum()),steps=int(outcomes.steps.sum()),windows=len(win),planned=216,physical_plants=18,action_equality='bitwise with original R23 and R30 path at each decision',offline_checks='applied caps, timing, matched normalized sensing, nominal start, estimate update cadence, recompute tracking from true states',covariance='scaled measured Gram verified exactly during rollout'))
if __name__=='__main__':main()
