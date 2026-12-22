"""Frozen R86 factorial and use-case checks. Descriptive oracle never ranks."""
from collections import Counter,defaultdict
from statistics import mean
import numpy as np
from controller86 import ARMS,DT,prior

G='gravity-loaded'
METRIC_KEYS=(('d0_late','late',0,1.50),('d40_late','late',2,3.00),('d40_full','full',2,1.00))
N_BOOT=65536
BOOT_SEED=860622
SIGN_MIN=5

def checks(row):
    r=[]
    for rule in row:
        high=rule['comparison']=='upper'
        over=(rule['observed']-rule['limit'])*(1 if high else -1)
        assert over>0
        r.append(rule|{'threshold_excess':float(over),
                       'threshold_excess_pct':float(100*over/abs(rule['limit'])) if rule['limit'] else None})
    return r
def c_by(rows):
    by=defaultdict(dict)
    for r in rows:
        k=r['case_id'];a=r['arm'];assert a not in by[k]
        by[k][a]=r
    assert len(by)==864 and all(set(b)==set(ARMS) for b in by.values())
    return by

def trace_stats(c,V,n):
    k=c['event_step'];act=np.flatnonzero(V[:n,10]).tolist()
    a={'reset_holds':act,'reset_count':len(act),'pre_or_same_event_resets':sum(j<=k for j in act),
          'resets_strictly_after_event':sum(j>k for j in act),
          'first_reset_after_event_ms':next(((j-k)*20 for j in act if j>k),None)}
    if c['before']!=c['after'] and k<n:
        a['load_step_capture_fraction']={}
        a['load_absolute_error_kg']={}
        for d in (5,15,35,50):
            if k+d<n:
                u=V[k+d,2]
                a['load_step_capture_fraction'][str(d*20)]=float((u-V[k,2])/(c['after']-c['before']))
                a['load_absolute_error_kg'][str(d*20)]=float(abs(u-c['after']))
    return a

def cluster(data,seed):
    """Paired, equal weight over the six independent route clusters."""
    x=np.asarray(data,dtype=float);n=len(x);assert n==6
    i=np.random.default_rng(seed).integers(0,n,size=(N_BOOT,n))
    vals=x[i].mean(axis=1)
    loo=np.asarray([np.delete(x,j).mean() for j in range(n)])
    return dict(mean=float(np.mean(x)),
                route_paired_97p5_interval_deg=np.quantile(vals,[.0125,.9875]).tolist(),
                leave_one_route_out_range_deg=[float(loo.min()),float(loo.max())],
                n_positive_routes=int(np.sum(x>0)),n_routes=n,route_values_deg=x.tolist())

def evaluate(rows):
    by=c_by(rows); cells=defaultdict(list)
    for k,Y in by.items():
        r=Y['original']
        cells[r['posture'],r['delay'],r['group']].append(Y)
    assert len(cells)==36 and {len(v) for v in cells.values()}=={24}
    primary={}; primary_order=list(METRIC_KEYS)
    for i,(tag,w,d,threshold) in enumerate(primary_order):
        Q=defaultdict(list)
        for B in cells[G,d,'tip-up']:
            n=B['original']['route']
            Q[n].append([prior.R(B[a],w,1) for a in ARMS])
        assert len(Q)==6 and {len(q) for q in Q.values()}=={4}
        names=sorted(Q)
        A=np.array([np.mean(Q[n],axis=0) for n in names])
        assert A.shape==(6,5)
        v0,v1,v2,v3,v4=A.T
        contrast={'reset_gain':.5*((v0-v2)+(v1-v3)),
                  'filter_gain':.5*((v0-v1)+(v2-v3)),
                  'gain_interaction':(v1-v3)-(v0-v2),
                  'reset_gain_no_filter':v0-v2,'reset_gain_with_filter':v1-v3,
                  'filter_gain_no_reset':v0-v1,'filter_gain_with_reset':v2-v3}
        if d==0:assert np.all(v0==v1) and np.all(v2==v3)
        E={name:cluster(x,BOOT_SEED+i) for name,x in contrast.items()}
        E['reset_gain']['weakest_required_lower_bound_deg']=threshold
        E['reset_gain']['registered_effect_test_pass']=bool(
            E['reset_gain']['route_paired_97p5_interval_deg'][0]>=threshold and
            E['reset_gain']['n_positive_routes']>=SIGN_MIN and E['reset_gain']['leave_one_route_out_range_deg'][0]>0)
        E.update(dict(mean_rmse_deg=dict(zip(ARMS,A.mean(axis=0).tolist())),route_ids=names,
                      n_tapes=24,candidate_gains={arm:cluster(v0-A[:,j],BOOT_SEED+i) for j,arm in enumerate(ARMS) if j}))
        E['raw_route_table']={name:dict(zip(ARMS,a.tolist())) for name,a in zip(names,A,strict=True)}
        primary[tag]=E
    attribution=all(primary[k]['reset_gain']['registered_effect_test_pass'] for k,_,_,_ in METRIC_KEYS)
    guards={}; detailed=[]; passing=[]
    for arm in ARMS[1:]:
        rr=[];aa=[]
        for (po,d,kind),Z in sorted(cells.items()):
            pairs=[(B['original'],B[arm]|{'arm':prior.ARM_B}) for B in Z]
            s=prior.check_cell(pairs,po,d,kind)
            abs_fail=checks(s['guard_failures'])
            rr+=abs_fail
            ag=s['native_vs_filtered'];u=ag[prior.ARM_B]['terminal_band_fraction'];v=ag[prior.ARM_A]['terminal_band_fraction']
            limit=v-prior.MARGIN_END
            alt=[f for f in abs_fail if f['rule']!='terminal-band']
            if u<limit:
                h=dict(posture=po,physical_delay_ms=20*d,group=kind,matched_cases=len(Z),rule='terminal-band-relative',
                       observed=u,limit=limit,comparison='lower')
                alt+=checks([h])
            aa+=alt
            detailed.append(dict(arm=arm,posture=po,physical_delay_ms=20*d,group=kind,match_count=len(Z),
              original=ag[prior.ARM_A],candidate=ag[prior.ARM_B],absolute_floor_failures=abs_fail,
              relative_only_sensitivity_failures=alt))
        # Keep R85 practical gains, and require retained sign when leaving a route out.
        qualifying=[]
        for w in ('d40_late','d40_full'):
            gain=primary[w]['candidate_gains'][arm];baseline=primary[w]['mean_rmse_deg']['original']
            qualifying.append(bool(gain['mean']>=prior.MIN_ABS and gain['mean']/baseline>=prior.MIN_FRACTION and
                                   gain['route_paired_97p5_interval_deg'][0]>0 and gain['n_positive_routes']>=SIGN_MIN and
                                   gain['leave_one_route_out_range_deg'][0]>0))
        op=bool(arm!='oracle_params' and not rr and all(qualifying)
                and (arm=='filter80' or attribution))
        sens=bool(arm!='oracle_params' and not aa and all(qualifying)
                and (arm=='filter80' or attribution))
        guards[arm]={'primary_absolute_floor_guard_failures':rr,'sensitivity_relative_only_failures':aa,
                     'class_counts':dict(Counter(f['rule'].split(':')[0] for f in rr)),
                     'practical_both_j2_windows':all(qualifying),'operational_pass':op,
                     'relative_only_sensitivity_pass':sens}
        if op:passing.append(arm)
    T=[]
    for (po,d,kind),Z in sorted(cells.items()):
        for a in ARMS:
            K=[X[a]['reset_diagnostics'] for X in Z]
            Q={}
            if kind in ('tip-up','tip-down'):
                for fld in ('load_step_capture_fraction','load_absolute_error_kg'):
                    Q[fld]={str(t):float(np.median(v)) if (v:=[g[fld][str(t)] for g in K if str(t) in g.get(fld,{})]) else None
                            for t in (100,300,700,1000)}
            reset_wait=[x['first_reset_after_event_ms'] for x in K if x['first_reset_after_event_ms'] is not None]
            T.append(dict(posture=po,delay_ms=20*d,group=kind,arm=a,cases=len(Z),
                any_reset_cases=sum(g['reset_count']>0 for g in K),total_reset_count=sum(g['reset_count'] for g in K),
                pre_or_same_event_reset_cases=sum(g['pre_or_same_event_resets']>0 for g in K),
                post_event_reset_cases=len(reset_wait),
                median_first_post_event_reset_ms=float(np.median(reset_wait)) if reset_wait else None,**Q))
    recommendation=next((x for x in ('reset_filter80','reset','filter80') if x in passing),None)
    return dict(tracking_window_definition={'late':'+.30 to +.70 s decisions, frozen R85 index definition',
                                            'full':'all 200 decisions of 4s episode'},
                effect_sign='positive gain means lower J2 RMSE',
                signed_factorial_primary=primary,registered_reset_attribution_gate=attribution,
                historical_r85_rule_is_operational_primary=True,
                terminal_relative_rule_is_sensitivity_only=True,
                guard_comparisons=guards,guard_details=detailed,reset_timing_and_load_progress=T,
                operational_pass_roles=passing,operational_candidate=recommendation,
                attempts=len(rows),completed=sum(r['complete'] for r in rows),
                physical_holds=sum(r['steps'] for r in rows),
                actual_physical_substeps=sum(r['n_substeps'] for r in rows),
                no_training=True,unknown_delay_solution_tested=False,real_hardware=False)

