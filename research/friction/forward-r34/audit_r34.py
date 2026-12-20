from r34 import *
from collections import defaultdict
import pandas as pd
from robot_arm_rl.dynamics import model_terms
ARMS=('p100','p200','hybrid')
PN=('inertia','coriolis','gravity','friction','total')
def dump(n,o): (H/n).write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
def tensor(kin,p):
 q,v,a=kin;p=params(p); M,C,G,B=model_terms(q,v,p)
 A=M@a
 return np.array([A,C,G,B,A+C+G+B])
def main():
 integrity();check_normalization()
 physical={(x['case'],int(x['start'])):np.array([float(x[k]) for k in NAMES]) for x in rows(H/'cases.csv')}
 estrows=[]; prows=[]; launch=[]; nstep=0; check=0; probe_count=0; identities=0
 with gzip.open(H/'torque-probes.csv.gz','wt',newline='') as f, gzip.open(H/'estimates.csv.gz','wt',newline='') as ef:
  w=csv.writer(f); ew=csv.writer(ef)
  w.writerow(['route','noise','case','start','k','t','probe_t','q1','q2','v1','v2','a1','a2']+[f'{m}_{x}_j{j}' for m in ['truth',*ARMS] for x in PN for j in (1,2)])
  ew.writerow(['route','noise','case','start','k','t']+[f'{m}_{p}' for m in ARMS for p in NAMES])
  for route,ref in REFS.items():
   with gzip.open(H/f'raw-{route}.csv.gz','rt') as raw:
    ep=defaultdict(list)
    for row in csv.DictReader(raw):ep[row['noise'],row['case'],int(row['start'])].append(row)
   assert len(ep)==108
   cols=lambda d,k: np.array([[float(r[k0]) for k0 in k.split()] for r in d])
   innovations={}
   for (noise,case,start),rr in ep.items():
    t=cols(rr,'t')[:,0];tm=cols(rr[:-1],'end_t')[:,0]; steps=cols(rr,'step')[:,0].astype(int)
    z=cols(rr,'q1 q2 v1 v2'); zm=cols(rr,'qm1 qm2 vm1 vm2'); u=cols(rr[:-1],'u1 u2')
    e=cols(rr[:-1],'err1 err2'); old=cols(rr,'em1 em2 eb1 eb2')
    complete=len(t)==201 and rr[-2]['trunc']=='1'
    assert np.array_equal(steps,np.arange(len(t))) and np.array_equal(t[1:],tm)
    assert np.isfinite(np.c_[t,z,zm,old]).all() and np.max(np.abs(u)/[20,8])<=1+1e-14
    assert int(rr[-2]['term'])+int(rr[-2]['trunc'])==1 and not cols(rr[:-2],'term trunc').any()
    key=(case,start)
    if noise=='clean':np.testing.assert_array_equal(z,zm)
    else:
     m=(zm-z)/np.array([.0005,.0005,.005,.005] if noise=='mild' else [.002,.002,.025,.025])
     if key in innovations:
      before=innovations[key];nn=min(len(before),len(m));np.testing.assert_allclose(before[:nn],m[:nn],rtol=0,atol=5e-13)
     else:innovations[key]=m
    x,*_=offline(zm,u,5); y,*_=offline(zm,u,10); h=hybrid(x,y)
    np.testing.assert_array_equal(old,x);np.testing.assert_array_equal(h[:10],x[:10]);np.testing.assert_array_equal(h[:,2:],x[:,2:])
    for k in (0,5,9,10,30,max(0,len(t)-2)):
     if k>=len(t): continue
     p,*_=offline(zm[:k+1],u[:k],5);q,*_=offline(zm[:k+1],u[:k],10)
     np.testing.assert_array_equal(h[:k+1],hybrid(p,q))
    np.testing.assert_allclose(e,np.rad2deg(np.array([ref.at(a)[0] for a in t[1:]])-z[1:,:2]),rtol=0,atol=1e-12)
    truth=physical[case,start]; nstep+=len(u);check+=len(x)
    base=dict(route=route,noise=noise,case=case,group=case[0],start=start)
    launch.append(dict(**base,complete=complete,reason='time_limit' if rr[-2]['trunc']=='1' else 'angle_or_speed',steps=len(u),effort=float(np.sum(u*u*np.diff(t)[:,None])),tracking_rmse_deg=float(np.sqrt((e**2).mean(axis=0)).mean())))
    for k,a,b,c in zip(steps,x,y,h):ew.writerow([route,noise,case,start,k,t[k],*a,*b,*c])
    common=steps%10==0
    phase={'warm':(t<.5)&common,'mid':(t>=.5)&(t<2)&common,'late':(t>=2)&common,'at_100ms':steps==5}
    for pname,s in phase.items():
     if not s.any():continue
     for a,vec in zip(ARMS,(x,y,h)):
      d=vec[s]-truth
      for j,p in enumerate(NAMES):estrows.append(dict(**base,phase=pname,method=a,param=p,mae=abs(d[:,j]).mean(),bias=d[:,j].mean()))
    ps=[j for j in range(10,len(t)-1,10) if t[j]<=3.8+1e-12]
    if not ps:continue
    D=[]
    for j in ps:
     tp=t[j]+.02
     q,v,a=ref.at(tp); acc=a+np.array([.35,-.45]); kin=(q,v,acc)
     expect=tensor(kin,truth)
     pred=np.array([tensor(kin,p[j]) for p in (x,y,h)])
     np.testing.assert_array_equal(pred[0,3],pred[2,3]); identities+=1
     D.append(pred-expect)
     w.writerow([route,noise,case,start,j,t[j],tp,*q,*v,*acc,*expect.ravel(),*pred.ravel()])
    probe_count+=len(D); D=np.array(D); ts=t[ps]
    for pname,s in [('warm',ts<.5),('mid',(ts>=.5)&(ts<2)),('late',ts>=2)]:
     if not s.any():continue
     for i,m in enumerate(ARMS):
      for j,p in enumerate(PN):
       delta=D[s,i,j,:]
       for jn,k in [('both',slice(None)),('j1',0),('j2',1)]:
        sub=delta[:,k]
        prows.append(dict(**base,phase=pname,method=m,param=p,joint=jn,rmse=np.sqrt(np.mean(sub*sub)),bias=np.mean(sub)))
 S=pd.DataFrame(launch);S.to_csv(H/'trajectories.csv',index=False)
 est=pd.DataFrame(estrows); p=pd.DataFrame(prows)
 est.to_csv(H/'estimator-episodes.csv',index=False);p.to_csv(H/'probe-episodes.csv',index=False)
 fx=pair(est,[],'mae');fq=pair(p,['joint'],'rmse')
 fx.to_csv(H/'estimator-paired.csv',index=False);fq.to_csv(H/'probe-paired.csv',index=False)
 X=fx[(fx.phase=='late')&(fx.method=='hybrid')]; J=fq[(fq.phase=='late')&(fq.param=='total')&(fq.method=='hybrid')]
 mass=X[(X.group=='C')&(X.noise=='stress')&(X.param.str.startswith('m'))].copy(); mass['passed']=(mass.delta_pct<=-20)&(mass.hi<0)&(mass.n_plants==6)
 c=X[(X.param.str.startswith('b'))|(X.group.isin(['B','D'])&X.param.str.startswith('m'))].copy();c['passed']=(c.delta<=.005)&(c.n_plants==6)
 primary=J[(J.group=='C')&(J.noise=='stress')&(J.joint=='both')].copy()
 primary['passed']=(primary.delta_pct<=-10)&(primary.delta<=-.005)&(primary.hi<0)&(primary.n_plants==6)
 others=J[(J.joint!='both')|~((J.group=='C')&(J.noise=='stress'))].copy()
 others['passed']=(others.delta<=np.where(others.joint=='both',.015,.025))&(others.n_plants==6)
 gates=[('mass',mass,4),('parameter_guard',c,60),('primary_probe',primary,2),('probe_guard',others,52)]
 score={}
 for name,x,n in gates:
  x.to_csv(H/f'gate-{name}.csv',index=False)
  score[name]={'passed':int(x.passed.sum()),'required':n,'observed':len(x)}
 dump('verification.json',dict(trajectory_count=len(S),complete=int(S.complete.sum()),action_equalities=nstep,exact_publications=check,probe_count=probe_count,exact_friction_component_identities=identities,gates=score,eligible=bool(len(S)==216 and S.complete.all() and all(v['passed']==v['required']==v['observed'] for v in score.values()))))
def pair(data,extra,metric):
 keys=['route','group','noise','phase','param',*extra]
 d=data.groupby(keys+['method','case'],as_index=False).mean(numeric_only=True)
 records=[];rng=np.random.default_rng(203344)
 for lab,z in d.groupby(keys):
  p=z.pivot(index='case',columns='method',values=metric)
  for m in ('p200','hybrid'):
   q=p[['p100',m]].dropna().sort_index()
   ref=q.p100.mean(); new=q[m].mean(); delta=(q[m]-q.p100).to_numpy()
   b=rng.choice(delta,size=(4000,len(delta)),replace=True).mean(axis=1)
   records.append(dict(zip(keys,lab),method=m,baseline=ref,candidate=new,delta=delta.mean(),delta_pct=100*delta.mean()/ref if ref>0 else None,n_plants=len(delta),lo=np.quantile(b,.025),hi=np.quantile(b,.975)))
 return pd.DataFrame(records)
if __name__=='__main__':main()
