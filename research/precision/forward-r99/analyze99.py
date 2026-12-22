"""Prespecified causal projection analysis and all-row raw reconstruction, no refitting."""
from collections import defaultdict, Counter
import csv,io,json,zipfile
import numpy as np
import run99 as r
import policy99 as p
from policy99 import a,t
P=r.P;D=r.D;TESTOUT=r.W/'r100'/'run'
BOOT=65536;SEED=970277
def paired(rows,ref,cand,window,j):
    by=defaultdict(list)
    for x in rows:by[x['zero']['route']].append(a.score(x[cand],window,j)-a.score(x[ref],window,j))
    names=sorted(by);N=len(names);assert N==12
    z=np.array([np.mean(by[k]) for k in names])
    sample=np.random.default_rng(SEED).integers(0,N,(BOOT,N))
    interval=np.quantile(z[sample].mean(axis=1),[.0125,.9875])
    return dict(cand_minus_ref=float(z.mean()),interval_97p5=interval.tolist(),candidate_better_routes=int(sum(z<0)),route_values=dict(zip(names,z.tolist())),reference_mean=float(np.mean([a.score(x[ref],window,j) for x in rows])),candidate_mean=float(np.mean([a.score(x[cand],window,j) for x in rows])))
def csvout(path,rows):
    if not rows:return
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def audit(phase):
    r.verify_frozen();parts=r.parts(phase);cases={x['id']:x for x in r.bank(phase)}
    seen=set();count=holds=substeps=probe=projected=0;shards=[];max_bound_violation=0.
    proposals=[]
    for j,block in enumerate(parts):
        path=(P/'dev'/f'R99-dev-part-{j:03}.zip') if phase=='dev' else (r.W/'r100'/'raw'/f'R100-test-part-{j:03}.zip')
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            m=json.loads(z.read('metadata.json'))
            assert m['frozen_sha']==r.SHA(D/'frozen.json') and m['fits_sha']==r.SHA(D/f'{phase}-fits.json')
            if phase=='test': assert m['selection_sha']==r.SHA(D/'selection.json')
            assert [(x['case_id'],x['arm']) for x in m['rows']]==[(c['id'],k) for c,k,_ in block]
            with np.load(io.BytesIO(z.read('traces.npz')),allow_pickle=False) as data:
                assert set(data.files)=={'physical','controller','plant','residual','projection'}
                T,V,E,U,Z=(data[k] for k in ('physical','controller','plant','residual','projection'))
                assert len(T)==len(V)==len(E)==len(U)==len(Z)==len(m['rows'])
                for i,M in enumerate(m['rows']):
                    cid=M['case_id'];role=M['arm'];assert (cid,role) not in seen;seen.add((cid,role))
                    quality=a.quality(cases[cid],M,T[i],U[i])
                    assert quality==M['quality'],(phase,j,cid,role)
                    n=M['steps'];count+=1;holds+=n;substeps+=M['n_substeps'];probe+=int(M['archive_exact_replay'])
                    par,L=r.decode(role)
                    if par is None:
                        assert np.isnan(Z[i]).all()
                        continue
                    w=Z[i,:n];assert np.isfinite(w).all() and np.isnan(Z[i,n:]).all()
                    assert w.shape==(n,len(p.COL))
                    base=U[i,:n,6:8];ray=U[i,:n,2:4];lo=U[i,:n,4];hi=U[i,:n,5];issued=T[i,:n,7:9]
                    prev_b=np.vstack([np.zeros((1,2)),base[:-1]])
                    prev_u=np.vstack([np.zeros((1,2)),issued[:-1]])
                    p.p.q.bits(w[:,8:10],prev_b);p.p.q.bits(w[:,10:12],prev_u)
                    p.p.q.bits(w[:,2],U[i,:n,0]);np.testing.assert_allclose(w[:,3],U[i,:n,1],rtol=0,atol=2e-14)
                    proposal=w[:,0];c0=proposal*np.where(proposal>0,hi,-lo)
                    np.testing.assert_allclose(c0,w[:,1],rtol=0,atol=2e-14)
                    if L==p.IDENTITY:
                        p.p.q.bits(w[:,0],w[:,2]);np.testing.assert_allclose(w[:,4],lo,rtol=0,atol=1e-14);np.testing.assert_allclose(w[:,5],hi,rtol=0,atol=1e-14)
                        assert np.all(w[:,6:8]==0.)
                    else:
                        h=np.maximum(abs(base-prev_b)+L*p.DELTA_CAP,abs(base-prev_u))
                        np.testing.assert_allclose(h,w[:,6:8],rtol=0,atol=2e-13)
                        d0=base-prev_u;lower=lo.copy();upper=hi.copy()
                        for jj in (0,1):
                            v=ray[:,jj];use=v!=0.
                            assert np.all(abs(d0[~use,jj])<=h[~use,jj]+2e-13)
                            x=(-h[use,jj]-d0[use,jj])/v[use];y=(h[use,jj]-d0[use,jj])/v[use]
                            lower[use]=np.maximum(lower[use],np.minimum(np.minimum(x,y),0.))
                            upper[use]=np.minimum(upper[use],np.maximum(np.maximum(x,y),0.))
                        assert np.all(lower<=0) and np.all(upper>=0)
                        np.testing.assert_allclose(lower,w[:,4],rtol=0,atol=2e-13)
                        np.testing.assert_allclose(upper,w[:,5],rtol=0,atol=2e-13)
                        expect=np.clip(c0,lower,upper);np.testing.assert_allclose(expect,w[:,3],rtol=0,atol=2e-13)
                        violation=float(np.max(abs(issued-prev_u)-h));assert violation<=2e-12
                        max_bound_violation=max(max_bound_violation,violation)
                    projected+=int(np.sum(abs(w[:,2]-w[:,0])>1e-14))
                    proposals.append(dict(case=cid,arm=role,group=M['group'],posture=M['posture'],delay=M['delay'],projected_holds=int(np.sum(abs(w[:,2]-w[:,0])>1e-14)),mean_abs_proposal=float(np.mean(abs(w[:,0]))),mean_abs_submitted=float(np.mean(abs(w[:,2]))),mean_signed_residual_J1=float(np.mean(U[i,:n,8])),mean_signed_residual_J2=float(np.mean(U[i,:n,9])),mean_interval_width=float(np.mean(w[:,5]-w[:,4]))))
        shards.append(dict(file=path.name,sha256=r.SHA(path),bytes=path.stat().st_size,rows=len(block)))
        if j%20==0:print('AUDIT',phase,j+1,len(parts),count,flush=True)
    out=D if phase=='dev' else TESTOUT;prefix='R99-dev' if phase=='dev' else 'R100-test'
    csvout(out/f'{prefix}-proposal-diagnostic.csv',proposals)
    t.jsonsave(out/f'{prefix}-raw-audit.json',dict(phase=phase,rows=count,holds=holds,substeps=substeps,exact_prefix_audited=probe,all_row_metrics_exact=True,all_projection_intervals_and_state_updates_reconstructed=True,projected_holds=projected,max_relative_bound_violation_Nm=max_bound_violation,parts=shards,physical_simulations_this_audit=0))
    print('AUDIT_DONE',phase,count,holds,substeps,flush=True)
def analyze():
    r.verify_frozen();r.marked('selection',P/'R99-development-selection.zip');r.marked('r99',P/'R99-final-manifest.json')
    X=r.rows('test');role=r.test_roles();T=a.rows_by_case(X,role)
    assert len(T)==1008
    target=[x for x in T if (x['zero']['posture'],x['zero']['delay'])==a.PRIMARY and x['zero']['stimulus']=='step']
    assert len(target)==48
    flat={k:[x[k] for x in T] for k in role}
    gs={};outflags=[]
    for ref in ('zero','deterministic'):
        for k in role:
            if k==ref:continue
            f=r.flags(flat[ref],flat[k]);gs[(ref,k)]=f
            outflags.extend(dict(reference=ref,candidate=k,**z) for z in f)
    csvout(TESTOUT/'R100-guard-failures.csv',outflags)
    L=r.LOAD(D/'selection.json')['common_slack'];comparisons={};cmpcsv=[]
    def signature(f):return (f['posture'],f['physical_delay_ms'],f['group'],f['rule'])
    for par in r.families():
        base=r.role(par,p.IDENTITY);cand=r.role(par,L)
        windows={f'{w}_J{j+1}':paired(target,base,cand,w,j) for w in ('early','late','full') for j in (0,1)}
        signs={g:{f'{w}_J{j+1}':paired([x for x in target if x['zero']['group']==g],base,cand,w,j) for w in ('early','late','full') for j in (0,1)} for g in ('tip-up','tip-down')}
        ret={w:r.retain(flat['deterministic'],flat[base],flat[cand],w) for w in ('late','full')}
        rate={ref:{k:sum(r.rate_flag(u) for u in gs[(ref,k)]) for k in (base,cand)} for ref in ('zero','deterministic')}
        before=sum(x[base] for x in rate.values());after=sum(x[cand] for x in rate.values());reduction=(before-after)/before if before else None
        new_nonrate={};nonrate_counts={}
        for ref in ('zero','deterministic'):
            a0={signature(f) for f in gs[(ref,base)] if not r.rate_flag(f)};a1={signature(f) for f in gs[(ref,cand)] if not r.rate_flag(f)}
            new_nonrate[ref]=[list(z) for z in sorted(a1-a0)]
            nonrate_counts[ref]={base:len(a0),cand:len(a1)}
        acc=windows['late_J2']['interval_97p5'][1]<=.10 and windows['full_J2']['interval_97p5'][1]<=.05 and all(signs[g]['late_J2']['interval_97p5'][1]<=.10 for g in signs)
        mech=bool(reduction is not None and reduction>=.5 and all(v is not None and v>=.7 for v in ret.values()) and acc and not any(new_nonrate.values()) and all(z[cand]<=z[base] for z in nonrate_counts.values()))
        protect=not any(gs[(ref,cand)] for ref in ('zero','deterministic')) and all(z['complete'] for z in flat[cand])
        comparisons[par]=dict(base=base,candidate=cand,paired=windows,signed=signs,rate=rate,pooled_rate_flag_reduction=reduction,retention=ret,new_nonrate_cells=new_nonrate,nonrate_counts=nonrate_counts,primary_noninferiority=acc,mechanism_success=mech,all_absolute_hard_guards=protect)
        for k,v in windows.items():cmpcsv.append(dict(parent=par,window_joint=k,delta=v['cand_minus_ref'],lower=v['interval_97p5'][0],upper=v['interval_97p5'][1],parent_mean=v['reference_mean'],child_mean=v['candidate_mean']))
    csvout(TESTOUT/'R100-paired-target.csv',cmpcsv)
    allcase=[]
    for M in X:
        allcase.append(dict(case=M['case_id'],arm=M['arm'],route=M['route'],posture=M['posture'],delay=M['delay'],group=M['group'],complete=M['complete'],**{f'{w}_J{j+1}_deg':a.score(M,w,j) for w in ('early','late','full') for j in (0,1)},terminal=M['quality']['terminal_band'],abs_residual_J1=M['quality']['mean_abs_residual_Nm'][0],abs_residual_J2=M['quality']['mean_abs_residual_Nm'][1]))
    csvout(TESTOUT/'R100-case-metrics-reader.csv',allcase)
    out=dict(qualification_cases=len(T),physical_rollouts=len(X),complete_rollouts=sum(x['complete'] for x in X),common_slack=L,guard_counts={f'{ref}/{k}':len(v) for (ref,k),v in gs.items()},comparison=comparisons,holdout_reused_for_tuning=False,no_new_training=True)
    t.jsonsave(TESTOUT/'R100-summary.json',out);print('QUALIFICATION_ANALYSIS_DONE',len(X),flush=True)
if __name__=='__main__':
    import argparse
    q=argparse.ArgumentParser();q.add_argument('action',choices=['dev-audit','test-audit','analyze']);args=q.parse_args()
    if args.action=='analyze':analyze()
    else:audit(args.action.split('-')[0])
