"""R95 fixed dose calibration, matched-route effects, unchanged absolute safeguards."""
import math
from collections import Counter,defaultdict
import numpy as np
import policy95 as p
A=p.a
BOOTSEED=950277
B=65536
LATE_MIN=.10;LATE_REL=.12;FULL_MIN=.05;FULL_REL=.05
SHAM_MIN=.10;MAX_HARM=.10;N_POS=9
RETENTION=.70
DOSE_MIN=1e-9;DOSE_MAX=.10
COMPARATORS=('zero','deterministic')
PRIMARY=('gravity-loaded',2)
DOSE_FIELDS=('all','primary')
PHYS_TEST_ROWS=19152;DEV_ROWS=15456
f=lambda z,w,j: A.score(z,w,j-1)
def prim(r):
    return r['posture']=='gravity-loaded' and r['delay']==2 and r['stimulus']=='step'
def check_role_rows(rows,n=None):
    assert len({r['case_id'] for r in rows})==len(rows)
    if n is not None:assert len(rows)==n
    assert all(r['quality']['issued_residual_dose_normalized_seconds']>=0. for r in rows)
def dose(rows):
    check_role_rows(rows)
    d={}
    for s,xx in [('all',rows),('primary',[r for r in rows if prim(r)])]:
        assert xx
        d[s]=dict(mean=float(np.mean([r['quality']['issued_residual_dose_normalized_seconds'] for r in xx])),
            audit_delivered_component_mean=float(np.mean([r['quality']['audit_delivered_attribution_dose_normalized_seconds'] for r in xx])),
            full=all(r['complete'] for r in xx),n=len(xx))
    return d
def dose_cmp(g,s):
    for k in DOSE_FIELDS:assert g[k]['n']==s[k]['n']
    rel={k:abs(s[k]['mean']-g[k]['mean'])/max(g[k]['mean'],DOSE_MIN) for k in DOSE_FIELDS}
    return dict(gated=g,static=s,relative_mismatch=rel,
                pass_both=(all(x<=DOSE_MAX for x in rel.values()) and all(g[k]['mean']>DOSE_MIN and g[k]['full'] and s[k]['full'] for k in rel)))
def choose(tab):
    assert set(tab)==set(p.DEV_ROLES) and sum(map(len,tab.values()))==DEV_ROWS
    Z=dose(tab['zero']);assert Z['all']['mean']==Z['primary']['mean']==0.
    ids={r['case_id'] for r in tab['zero']}
    for rr in tab.values():
        assert len(rr)==len(ids)==336 and {r['case_id'] for r in rr}==ids
    X={}
    for k in p.SEEDS:
        G=dose(tab[f'ddpg_{k}_gated'])
        cand={'0':dose_cmp(G,Z)}
        for j in range(1,9):cand[str(j)]=dose_cmp(G,dose(tab[f'ddpg_{k}_dev{j}']))
        prime=min(range(9),key=lambda j:(max(cand[str(j)]['relative_mismatch'].values()),j))
        X[str(k)]=dict(coefficient=p.GRID[prime],index=prime,selection_max_relative=max(cand[str(prime)]['relative_mismatch'].values()),
                       selected_dose=cand[str(prime)],all_grid_doses=cand)
    return dict(chosen_static_coefficients={k:x['coefficient'] for k,x in X.items()},ranked_dose_only=X,
                physically_executed_validation_rows=DEV_ROWS,no_accuracy_or_guard_tuning=True)
def paired(P,calc):
    by=defaultdict(list)
    for x in P:by[x['zero']['route']].append(calc(x))
    N=len(by); assert N==12
    keys=sorted(by); d=np.asarray([np.mean(by[k]) for k in keys])
    ix=np.random.default_rng(BOOTSEED).integers(0,N,(B,N))
    v=np.quantile(d[ix].mean(axis=1),[.0125,.9875])
    drop=(d.sum()-d)/(N-1)
    return dict(mean=float(d.mean()),interval_97p5=v.tolist(),positive_routes=int(np.sum(d>0.)),
               negative_routes=int(np.sum(d<0.)),route_values=dict(zip(keys,d.tolist(),strict=True)),
               leave_one_out_min_max=[float(drop.min()),float(drop.max())])
def track(primary,gate,base,always=None):
    windows={}
    for w in ('early','late','full'):
        for j in (1,2):
            R=paired(primary,lambda y:f(y[base],w,j)-f(y[gate],w,j))
            b=np.mean([f(t[base],w,j) for t in primary])
            R.update(base_mean=float(b),candidate_mean=float(b-R['mean']),relative_gain=R['mean']/max(float(b),1e-20))
            if j==2 and w in ('late','full'):
                m0,rel0=(LATE_MIN,LATE_REL) if w=='late' else (FULL_MIN,FULL_REL)
                R['primary_accuracy_pass']=(R['mean']>=m0 and R['relative_gain']>=rel0 and
                    R['interval_97p5'][0]>0. and (w!='late' or R['positive_routes']>=N_POS))
                if always is not None:
                    d=paired(primary,lambda y:f(y[base],w,j)-f(y[always],w,j))
                    z=paired(primary,lambda y:(f(y[base],w,j)-f(y[gate],w,j))-RETENTION*(f(y[base],w,j)-f(y[always],w,j)))
                    R.update(always_on_gain=d,point_retention=R['mean']/d['mean'] if d['mean']>0 else None,
                             retention_pass=bool(d['mean']>0. and R['mean']>=RETENTION*d['mean']),
                             retention_margin_paired=z)
            windows[f'{w}_J{j}']=R
    signs={}
    for g0 in ('tip-up','tip-down'):
        S=[r for r in primary if r['zero']['group']==g0]; assert len(S)==24
        z=paired(S,lambda y:f(y[gate],'late',2)-f(y[base],'late',2))
        signs[g0]=dict(late_J2_harm=z,no_harm_pass=z['interval_97p5'][1]<=MAX_HARM,
                       all_window_joint_gains={f'{w}_J{j}':paired(S,lambda y:f(y[base],w,j)-f(y[gate],w,j)) for w in ('early','late','full') for j in (1,2)})
    ok=all(windows[w]['primary_accuracy_pass'] for w in ('late_J2','full_J2')) and all(z['no_harm_pass'] for z in signs.values())
    retained=all(windows[w]['retention_pass'] for w in ('late_J2','full_J2')) if always is not None else None
    return dict(windows=windows,signed=signs,accuracy_pass=ok,retention_pass=retained)
def sham(pool,gate,reference):
    R={}
    for k,s in pool.items():
        z=paired(s,lambda y:f(y[reference],'late',2)-f(y[gate],'late',2))
        tx=paired(s,lambda y:float(y[gate]['quality']['terminal_band'])-float(y[reference]['quality']['terminal_band']))
        g=paired(s,lambda y:f(y[gate],'late',2)-f(y[reference],'late',2))
        eb=lambda a:float(np.mean([v[a]['quality']['mean_abs_residual_Nm'][1] for v in s]))
        a,b=float(np.mean([f(r[reference],'late',2) for r in s])),float(np.mean([f(r[gate],'late',2) for r in s]))
        R[k]=dict(late_gain=z,terminal_fraction_gain=tx,gate_minus_reference_harm=g,
            reference_late_J2=a,gated_late_J2=b,mean_abs_issued_residual_J2_by_arm={reference:eb(reference),gate:eb(gate)},
            diagnostic_improvement_pass=z['mean']>=SHAM_MIN and z['interval_97p5'][0]>0 and z['positive_routes']>=N_POS,
            no_harm_pass=(g['interval_97p5'][1]<=MAX_HARM))
    return R
def qualify(rows,sel,name):
    assert len(rows)==PHYS_TEST_ROWS and len(p.ROLES)==19
    X=A.rows_by_case(rows,p.ROLES); assert len(X)==1008
    primary=[r for r in X if prim(r['zero'])]
    assert len(primary)==48 and Counter(x['zero']['group'] for x in primary)=={'tip-up':24,'tip-down':24}
    Sh={k:[r for r in X if (r['zero']['posture'],r['zero']['delay'])==PRIMARY and r['zero']['group']==k] for k in ('sham0','shamL')}
    assert all(len(v)==24 for v in Sh.values())
    flat={k:[r[k] for r in X] for k in p.ROLES}
    ds={k:dose(v) for k,v in flat.items()}
    policy={}
    for n in p.SEEDS:
        aw,gt,st=f'ddpg_{n}_always',f'ddpg_{n}_gated',f'ddpg_{n}_static'
        guards={k:A.guard(flat[k],flat[gt]) for k in COMPARATORS}
        ap={k:track(primary,gt,k,aw) for k in COMPARATORS}
        controls={k:track(primary,gt,k) for k in ('hard_reset','strong')}
        stat=track(primary,gt,st)
        sh_aw=sham(Sh,gt,aw);sh_stat=sham(Sh,gt,st)
        m=dose_cmp(ds[gt],ds[st]);dev_equal=sel['ranked_dose_only'][str(n)]['selected_dose']['pass_both']
        stat_l=stat['windows']['late_J2'];stat_f=paired(primary,lambda y:f(y[gt],'full',2)-f(y[st],'full',2))
        timing=(dev_equal and m['pass_both'] and stat_l['interval_97p5'][0]>0. and stat_l['positive_routes']>=N_POS and
                stat_f['interval_97p5'][1]<=MAX_HARM and all(x['no_harm_pass'] for x in sh_stat.values()))
        safe=all(x['flag_total']==0 for x in guards.values())
        r=all(x['accuracy_pass'] and x['retention_pass'] for x in ap.values())
        policy[str(n)]=dict(operational_guard_pass=safe,accuracy_and_retention_pass=r,full_gate_pass=safe and r,
            comparisons_to_same_information=ap,operational_guards=guards,contextual_comparisons=controls,
            sham_vs_always=sh_aw,sham_vs_static=sh_stat,sham_dual_diagnostic=all(x['diagnostic_improvement_pass'] for x in sh_aw.values()),
            static_paired_tracking=stat,static_full_harm=stat_f,test_dose=m,dev_dose_pass=dev_equal,
            static_coefficient=sel['chosen_static_coefficients'][str(n)],dose_and_timing_pass=timing)
    passers=[k for k,v in policy.items() if v['full_gate_pass']]
    protectors=[k for k,v in policy.items() if v['operational_guard_pass']]
    retainers=[k for k,v in policy.items() if v['accuracy_and_retention_pass']]
    context={k:{'diagnostic_pure_step_tracking_vs_zero':track(primary,k,'zero'),
                 'operational_descriptive_guards_vs_zero':A.guard(flat['zero'],flat[k])} for k in p.ROLES if k!='zero'}
    return dict(attempts=len(rows),completed=sum(r['complete'] for r in rows),holds=sum(r['steps'] for r in rows),
                physical_substeps=sum(r['n_substeps'] for r in rows),matched_cases=len(X),independent_tapes=72,primary_routes=12,primary_cases=48,
                named_seed=str(name),all_five_protect=len(protectors)==5,
                accuracy_and_retention=retainers,full_gate_seed_passes=passers,
                full_diagnostic_gate_pass=(len(protectors)==5 and len(retainers)>=4 and str(name) in retainers),
                per_seed=policy, descriptive_always_and_context=context, no_new_training=True,no_promotion=True,no_R96=True)
