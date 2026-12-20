"""Independent raw trace checks and result summary for the R44 snapshot."""
import csv, gzip, hashlib, json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
O=P/'run'
A=('fixed','R14','R14wide','P5','P5ridge')
PARAMS=('m1','m2','b1','b2','mp')
def save(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def angle_at(t,r):
    return np.radians([r['origin'][j]+sum(
        ar[j]*(np.cos(pr[j])-np.cos(pr[j]+np.pi/2*cr[j]*t))
        for ar,cr,pr in zip(r['amp'],r['cycles'],r['phase'])) for j in range(2)])
def raw_audit():
    lock=json.loads((O/'lock.json').read_text())
    rows=json.loads((O/'rows.json').read_text())
    assert len(rows)==len(lock['cases'])*len(lock['arms'])==660
    cases={c['id']:c for c in lock['cases']}
    seen=set(); steps=0; finish=0
    with gzip.open(O/'traces.jsonl.gz','rt') as f:
        for index,line in enumerate(f):
            v=json.loads(line);c=v['case'];raw=v['trace'];m=v['metrics'];a=v['method']
            cid=c['id']; key=(cid,a)
            assert c==cases[cid] and key not in seen; seen.add(key)
            assert m==rows[index]['metrics'] and c==rows[index]['case'] and a==rows[index]['method']
            joint=np.rad2deg([x['q'] for x in raw]); u=np.array([x['u'] for x in raw])
            t=np.array([x['t'] for x in raw]);dt=np.diff(np.r_[0,t])
            commands=np.array([x['raw'] for x in raw]); cap=np.array([20,8])
            np.testing.assert_allclose(np.clip(commands,-cap,cap),u,atol=4e-15,rtol=0)
            for k,x in enumerate(raw):
                assert x['k']==k+1 and (k==0 or raw[k-1]['post']==x['pre'])
                assert k==len(raw)-1 or (not x['term'] and not x['trunc'])
                if (k+1)%5: assert x['pre']==x['post']
                np.testing.assert_allclose(angle_at(x['t'],lock['routes'][c['route']])-np.asarray(x['z'][:2]),x['q'],rtol=0,atol=1e-14)
            np.testing.assert_allclose(np.sqrt(np.mean(joint**2,axis=0)),m['rmse'],atol=1e-12,rtol=0)
            np.testing.assert_allclose(np.sum(dt[:,None]*u**2,axis=0),m['weighted_effort'],atol=1e-10,rtol=0)
            np.testing.assert_allclose(np.max(abs(u),axis=0),m['torque_peak'],atol=1e-12,rtol=0)
            np.testing.assert_allclose(np.mean(abs(u)>=.99*cap,axis=0),m['near_limit'],atol=1e-12,rtol=0)
            assert len(raw)==m['steps'] and m['end']==raw[-1]['end']
            flag=len(raw)==200 and raw[-1]['trunc'] and not raw[-1]['term']
            assert flag==m['complete']
            assert m['end_estimate']==(raw[-1]['post']+[0.]*4)[:5]
            upper=1.4 if a=='R14' else 2.8
            if a!='fixed': assert abs(np.mean([x['post'][1]>=upper-1e-12 for x in raw])-m['m2_cap_fraction'])<1e-12
            tail=np.array([(x['post']+[0.]*4)[:5] for x in raw if x['t']>=2.0])
            if len(tail): np.testing.assert_allclose(np.mean(abs(tail-c['vals']),axis=0),m['late_mae'],atol=1e-12,rtol=0)
            steps+=len(raw);finish+=flag
    assert len(seen)==660
    save(O/'verification.json',dict(steps=steps,rollouts=len(seen),completed=finish,checked_all_keys_torques_rmse_estimates=True,
                                     lock_sha256=hashlib.sha256((O/'lock.json').read_bytes()).hexdigest()))
    return cases,rows

def summarize(cases,rows):
    data={c:{v['method']:v['metrics'] for v in rows if v['case']['id']==c} for c in cases}
    groups=list(dict.fromkeys(c['group'] for c in cases.values()))
    noises=['clean','mild','stress']
    routes=['Q1','Q2']
    scopes = {k:[c for c,v in cases.items() if v['group']==k] for k in groups}
    scopes.update({f'{g}/{n}/{r}':[c for c in scopes[g] if cases[c]['noise']==n and cases[c]['route']==r]
                   for g in groups for n in noises for r in routes})
    scopes.update({f'plant/{group}/{vals}':[c for c in scopes[group] if tuple(cases[c]['vals'])==vals]
                   for group in groups for vals in sorted(set(tuple(cases[c]['vals']) for c in scopes[group]))})
    def aggregate(cs,a):
        rr=[data[c][a] for c in cs]; gg=[v for v in rr if v['complete']]
        def avg(f): return np.mean([v[f] for v in gg],axis=0).tolist() if gg else None
        return dict(n=len(rr),complete=len(gg),rmse=avg('rmse'),mean_rmse=float(np.mean(avg('rmse'))) if gg else None,
                    effort=avg('weighted_effort'),near_limit=avg('near_limit'),late_mae=avg('late_mae'),
                    peak=np.max([v['torque_peak'] for v in rr],axis=0).tolist(),
                    mean_m2_cap_frac=avg('m2_cap_fraction') if a!='fixed' else None)
    ag={s:{a:aggregate(cs,a) for a in A} for s,cs in scopes.items()}
    for key in ('TipHeavy','Friction'):
        for a in A: print(key,a,ag[key][a])
    # Post-hoc paired deltas on matched complete attempts per declared contrasts.
    compare={}
    for s,cs in scopes.items():
        compare[s]={}
        for lhs,rhs in [('R14wide','R14'),('P5','R14wide'),('P5','R14'),('P5ridge','R14')]:
            k=lhs+'-'+rhs
            q=[(data[c][lhs],data[c][rhs]) for c in cs if data[c][lhs]['complete'] and data[c][rhs]['complete']]
            d=np.array([np.array(x['rmse'])-y['rmse'] for x,y in q])
            eff=np.array([np.array(x['weighted_effort'])-y['weighted_effort'] for x,y in q])
            compare[s][k]=dict(n=len(q), avg_joint_delta=np.mean(d,axis=0).tolist() if q else None,
                               average_joint_effort_delta=np.mean(eff,axis=0).tolist() if q else None,
                               wins_mean=sum(bool(x.mean()<0) for x in d),wins_both=sum(bool(np.all(x<0)) for x in d))
    gates={}
    for a in ['P5','P5ridge']:
        heavy={};fri={}
        for n in noises:
            for r in routes:
                k=n+'/'+r;h=ag['TipHeavy/'+k];f=ag['Friction/'+k]
                heavy[k]=(h[a]['n']==h[a]['complete'] and h[a]['mean_rmse']<2 and np.all(np.asarray(h[a]['rmse'])<=h['R14']['rmse'])).item() if h[a]['complete']==h[a]['n'] and h[a]['mean_rmse']<2 else False
                fri[k]=f[a]['complete']==f[a]['n'] and f[a]['mean_rmse'] <=f['R14']['mean_rmse']+.15
        gates[a]=dict(heavy=heavy, friction=fri, passes=all(heavy.values()) and all(fri.values()))
    save(O/'summary.json',dict(aggregates=ag,contrasts=compare,gates=gates))
    return groups,ag

def figures(groups,ag):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#8193a1','#a45824','#027a74','#2667b1','#8c4499']
    tags=['Fixed CT','R14','R14, higher cap','P5','P5, stronger ridge']
    fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    xs=np.arange(len(groups)); w=.15
    with (P/'R44-figure-data.csv').open('w',newline='') as f:
        cw=csv.writer(f);cw.writerow(['plant group','controller','complete','attempts','mean joint RMSE deg','J1 RMSE deg','J2 RMSE deg','mean m2 cap fraction'])
        for i,a in enumerate(A):
            d=[ag[g][a] for g in groups]
            for g,v in zip(groups,d):cw.writerow([g,a,v['complete'],v['n'],v['mean_rmse'],*v['rmse'],v['mean_m2_cap_frac']])
            ax[0].bar(xs+w*(i-2),[v['mean_rmse'] for v in d],w,color=colors[i],label=tags[i])
            if i>0:ax[1].bar(xs+w*(i-2),[100*v['mean_m2_cap_frac'] for v in d],w,color=colors[i])
    for a in ax:
        a.set_xticks(xs,groups,rotation=35,ha='right');a.grid(axis='y',alpha=.2);a.set_axisbelow(True)
    ax[0].set_ylabel('Mean of joint RMSEs (degrees)');ax[0].set_yscale('log')
    ax[1].set_ylabel('Mean time steps at m2 bound (%)')
    fig.legend(*ax[0].get_legend_handles_labels(),loc='outside upper center',ncols=5,frameon=False)
    for ext in ('svg','png','pdf'):fig.savefig(P/f'R44-payload-estimation.{ext}',dpi=180)

if __name__=='__main__':figures(*summarize(*raw_audit()))

