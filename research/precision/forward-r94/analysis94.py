"""R94 validation selection and separate held-out inference, no controller import effects."""
from collections import Counter,defaultdict
import numpy as np
import plant94 as p
A=p.s.prior
N_BOOT=65536
BOOT_SEED=940277
LATE_MIN_ABS=.10;LATE_MIN_FRACTION=.12
FULL_MIN_ABS=.05;FULL_MIN_FRACTION=.05
SIGN_MIN=9;SIGN_HARM_MARGIN=.10
assert A.END_FRAC==.75 and A.OBS_BAND==.75
ADV_B=('zero','deterministic')
PRIMARY=('gravity-loaded',2)

def groupkey(row):
    return row['posture'],row['delay'],row['group']
def quality(c,M,T,U):
    return A.metrics(c,M,T)|dict(mean_abs_scalar_action=float(np.mean(abs(U[:M['steps'],0]))),
        mean_abs_residual_Nm=np.mean(abs(U[:M['steps'],8:10]),axis=0).tolist(),
        policy_zero_actions=int(np.sum(U[:M['steps'],0]==0.)))
def score(row,w,j):
    return A.R(row,w,j)
def guard(base,arm):
    X={r['case_id']:r for r in base}; Y={r['case_id']:r for r in arm}
    assert set(X)==set(Y) and len(X)==len(base) and len(Y)==len(arm)
    cells=defaultdict(list)
    for k in sorted(X):
        a,b=X[k],Y[k]
        assert groupkey(a)==groupkey(b)
        cells[groupkey(a)].append((a|{'arm':A.ARM_A},b|{'arm':A.ARM_B}))
    res=[A.check_cell(v,*key) for key,v in sorted(cells.items())]
    flags=[r for g in res for r in g['guard_failures']]
    return dict(cells=res,flag_total=len(flags),classes=dict(Counter(x['rule'].split(':')[0] for x in flags)))
def val_rank(base,rows,label):
    t=guard(base,rows)
    S=[r for r in rows if (r['posture'],r['delay'])==PRIMARY and r['stimulus']=='step']
    assert len(S)==12 and sum(x['group']=='tip-up' for x in S)==6
    late=float(np.mean([score(r,'late',1) for r in S]))
    full=float(np.mean([score(r,'full',1) for r in S]))
    return dict(key=[t['flag_total'],late+.5*full,label],guard_flags=t['flag_total'],J2_primary_late_deg=late,
                J2_primary_full_deg=full,validation_partition_only=True)

def cluster(rows,key):
    by=defaultdict(list)
    for v in rows:by[v['zero']['route']].append(key(v))
    names=sorted(by);n=len(names)
    assert n==12
    x=np.array([np.mean(by[r]) for r in names])
    idx=np.random.default_rng(BOOT_SEED).integers(0,n,(N_BOOT,n))
    lo,hi=np.quantile(x[idx].mean(axis=1),[.0125,.9875])
    drop=(x.sum()-x)/(n-1)
    return dict(mean=float(x.mean()),interval_97p5=[float(lo),float(hi)],positive=int(np.sum(x>0)),
                negative=int(np.sum(x<0)),route_values=dict(zip(names,x.tolist(),strict=True)),
                leave_one_route_out_min_max=[float(drop.min()),float(drop.max())])
def track(primary,actor,base):
    out={}
    for w in ('early','late','full'):
        for j in (0,1):
            t=cluster(primary,lambda r:score(r[base],w,j)-score(r[actor],w,j))
            b=float(np.mean([score(r[base],w,j) for r in primary]))
            g=t['mean']/max(b,1e-20)
            t.update(base_mean=b,actor_mean=b-t['mean'],relative_point_gain=g)
            if j==1 and w=='late':
                t['pass_fixed_gain']=t['mean']>=LATE_MIN_ABS and g>=LATE_MIN_FRACTION and t['interval_97p5'][0]>0 and t['positive']>=SIGN_MIN
            if j==1 and w=='full':
                t['pass_fixed_gain']=t['mean']>=FULL_MIN_ABS and g>=FULL_MIN_FRACTION and t['interval_97p5'][0]>0
            out[f'{w}_J{j+1}']=t
    sign={}
    for x in ('tip-up','tip-down'):
        pop=[r for r in primary if r['zero']['group']==x]
        assert len(pop)==24
        z=cluster(pop,lambda r:score(r[actor],'late',1)-score(r[base],'late',1))
        sign[x]=dict(worsening=z,margin=SIGN_HARM_MARGIN,passes=z['interval_97p5'][1]<=SIGN_HARM_MARGIN)
        for w in ('early','late','full'):
            for j in (0,1):
                sign[x][f'{w}_J{j+1}_gain']=cluster(pop,lambda r:score(r[base],w,j)-score(r[actor],w,j))
    return dict(all_windows_by_joint=out,signed_late_no_harm=sign,pass_primary=(out['late_J2']['pass_fixed_gain'] and
                out['full_J2']['pass_fixed_gain'] and all(z['passes'] for z in sign.values())))
def rows_by_case(rows,roles):
    d=defaultdict(dict)
    for a in rows:
        k=a['case_id'];role=a['arm'];assert role not in d[k]
        d[k][role]=a
    assert all(set(r)==set(roles) for r in d.values())
    return [d[k] for k in sorted(d)]
def evaluate(rows,roles,selection):
    assert len(rows)==9072 and len(roles)==9
    table=rows_by_case(rows,roles);assert len(table)==1008
    primary=[r for r in table if (r['zero']['posture'],r['zero']['delay'])==PRIMARY and r['zero']['stimulus']=='step']
    assert len(primary)==48 and Counter(x['zero']['group'] for x in primary)=={'tip-up':24,'tip-down':24}
    flat={x:[r[x] for r in table] for x in roles}
    gates={};context={}
    for name in roles:
        if name.startswith('ddpg_'):
            pg={k:guard(flat[k],flat[name]) for k in ADV_B}
            pp={k:track(primary,name,k) for k in ADV_B}
            would=all(x['flag_total']==0 for x in pg.values()) and all(x['pass_primary'] for x in pp.values())
            q={k:track(primary,name,k) for k in ('hard_reset','strong')}
            gates[name]=dict(both_same_geometry_guards=pg,primary=pp,both_qualified=would,
                             protection_pass=all(x['flag_total']==0 for x in pg.values()),
                             context_comparisons_no_claim=q)
        elif name!='zero':
            context[name]=dict(guards_vs_zero=guard(flat['zero'],flat[name]),
                               descriptive_native_vs_zero=track(primary,name,'zero'))
    passed=[k for k,v in gates.items() if v['both_qualified']]
    all_protects=all(x['protection_pass'] for x in gates.values())
    target=f"ddpg_{selection['named_validation_median_seed']}"
    return dict(attempts=len(rows),completed=sum(r['complete'] for r in rows),
                physical_holds=sum(r['steps'] for r in rows),physical_substeps=sum(r['n_substeps'] for r in rows),
                matched_qualification_cases=len(table),primary_cases=len(primary),primary_independent_routes=12,
                all_seed_protections_pass=all_protects,passed_qualified_roles=passed,sealed_named_validation_role=target,
                subject_eligible_for_root_review=(all_protects and len(passed)>=4 and target in passed),
                actor_outcomes=gates,nonlearning_context_and_same_input_comparator=context,
                no_automatic_R95=True,not_a_direct_DDPG_comparison=True,private_selection_provenance=selection)
