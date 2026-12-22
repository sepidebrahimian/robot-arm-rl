"""Fixed-stage and selector-stage locks, distinct guard feasibility, and paired route statistics."""
from collections import defaultdict,Counter
from statistics import mean
import numpy as np
import plan82 as p
from bank82 import GROUPS
POS={'up','down','bounce'}
NEG={'load-control','friction-control'}
EFF=('command_effort_Nm2_s','delivered_effort_Nm2_s')
METRICS=('late_rmse','full_rmse')
def avg(x):
    v=list(x);assert v
    return float(mean(v))

def err(r,k,j):
    return float((r[k] or [20.,20.])[j]) if r['complete'] else 20.

def by_arm(R,per_route):
    A=defaultdict(list)
    for r in R:A[r['arm']].append(r)
    F=lambda r:{x['case_id'] for x in r}
    common=F(next(iter(A.values()))); assert all(len(v)==len(common)==len(F(v)) and F(v)==common for v in A.values())
    assert len({r['route'] for r in next(iter(A.values()))})==per_route
    return A

def strat(R,depth='pooled'):
    A=defaultdict(list)
    for r in R:
        if depth=='route':k=(r['route'],r['group'])
        else:k=(r['posture'],r['group'])
        A[k].append(r)
    return A

def guards(R,B,depth='pooled'):
    S,T=strat(R,depth),strat(B,depth);assert set(S)==set(T)
    bad=[];ledger=[]
    for (a,g),rr in sorted(S.items()):
        bb=T[a,g];assert len(rr)==len(bb)>0
        K=dict(unit=a,depth=depth,group=g,cases=len(rr))
        M={}
        fail=lambda name,val,limit:bad.append(K|dict(rule=name,value=float(val),limit=float(limit)))
        frac=avg(r['final_band'] for r in rr);M['final_band_fraction']=frac
        if frac<p.FINISH_FLOOR:fail('final-band-lower',frac,p.FINISH_FLOOR)
        if not all(r['complete'] for r in rr):fail('incomplete-upper',sum(not r['complete'] for r in rr),0)
        for key in METRICS:
            for j in (0,1) if g not in POS else (0,):
                gap=avg(err(r,key,j) for r in rr)-avg(err(r,key,j) for r in bb)
                if gap>p.JOINT_TOL_DEG:fail(f'{key}-J{j+1}-upper',gap,p.JOINT_TOL_DEG)
        for key in EFF:
            v=avg(sum(r[key]) for r in rr);ref=avg(sum(r[key]) for r in bb);bound=p.RESOURCE_MULT*ref+p.RESOURCE_FLOOR_NM2_S
            M[key]={'mean':v,'weak_reference':ref,'limit':bound,'ratio':v/ref if ref>0. else None}
            if v>bound:fail(key+'-upper',v,bound)
        for j in (0,1):
            v=avg(r['mean_abs_delta_command_Nm'][j] for r in rr);ref=avg(r['mean_abs_delta_command_Nm'][j] for r in bb)
            bound=p.RESOURCE_MULT*ref+p.CHATTER_FLOOR_NM
            M[f'chatter_J{j+1}']={'mean':v,'weak_reference':ref,'limit':bound,'ratio':v/ref if ref>0. else None}
            if v>bound:fail(f'chatter-J{j+1}-upper',v,bound)
        ledger.append(K|M)
    return bad,ledger

def objective(R):
    # Equal weight across eight prespecified scenario groups and both windows; no cherry picking a moving window.
    v={g:{m:avg(err(r,m,1) for r in R if r['group']==g) for m in METRICS} for g in GROUPS}
    return avg(w for a in v.values() for w in a.values()),v

def case_meta_text(R):
    N={x['case_id']:x for x in R}
    T=[r for r in R if r['group'] in NEG]
    assert all(r['placebo_id'] in N for r in T)
    S=[N[r['placebo_id']] for r in T]
    def eventflag(r):return int(r['timing_windows'][0]['switches_first20']>0)
    n=avg(eventflag(r) for r in T);s=avg(eventflag(r) for r in S)
    det=[r for r in R if r['group'] in POS]
    hist=np.sum([r['steady_true_label_hist'] for r in det],axis=0);h=int(sum(hist))
    assert h>0
    acc=sum(r['steady_issued_label_matches'] for r in det)/h
    age=sum(r['steady_delivered_age_matches'] for r in det)/h
    return { 'negative_episodes':len(T),'negative_switch_near_event_rate':n,'matched_no_plant_switch_near_event_rate':s,
       'excess_negative_switch_rate':n-s,'fixed_current_d_label_best_possible_shiftless_accuracy':float(max(hist)/h),
       'switch_stream_steady_issued_delay_accuracy':float(acc),'switch_stream_steady_effective_age_accuracy':float(age)}

def constrain(R,ref):
    v,m=objective(R);bad,_=guards(R,ref)
    return dict(objective_deg=v,windows_by_group=m,eligible=not bad,failed_guards=bad)

def choose_fixed(R):
    A=by_arm(R,6);assert set(A)==set(p.GRID)
    Q=[]
    for k in sorted(A):
        a=constrain(A[k],A[p.WEAK]);Q.append({'arm':k,'parameters':p.GRID[k],**a})
    perf=lambda a:(round(a['objective_deg'],12),a['arm'])
    top=min(Q,key=perf);safe=min([a for a in Q if a['eligible']],key=perf,default=None)
    risk=min(Q,key=lambda a:(len(a['failed_guards']),*perf(a)))
    common=safe if safe else risk
    return {'fixed_full_grid':Q,'best_error':top['arm'],'guard_eligible_selected':safe['arm'] if safe else None,
            'fallback_risk_first':risk['arm'],'primary_fixed':common['arm'],'common_gain_and_fallback':p.GRID[common['arm']],
            'no_safe_fixed_found':safe is None,'choice_uses_only_fixed_dev':True}

def choose_selector(R):
    A=by_arm(R,4);assert set(A)-{p.WEAK,'matched-fixed'}==set(p.SEL)
    Q=[]
    for k in sorted(p.SEL):
        a=constrain(A[k],A[p.WEAK]);diag=case_meta_text(A[k])
        a['negative_control_ok']=diag['excess_negative_switch_rate']<=p.MAX_EXCESS_NEGATIVE_SWITCH_EPISODES
        a['eligible']=a['eligible'] and a['negative_control_ok']
        Q.append(dict(arm=k,parameters=p.SEL[k],diagnostics=diag,**a))
    key=lambda a:(round(a['objective_deg'],12),a['arm'])
    safe=min([a for a in Q if a['eligible']],key=key,default=None)
    risk=min(Q,key=lambda a:(not a['negative_control_ok'],len(a['failed_guards']),*key(a)))
    s=safe or risk
    return dict(selected_selector=s['arm'],parameters=p.SEL[s['arm']],selection_used_eligible=bool(safe),
                best_error_selector=min(Q,key=key)['arm'],candidate_grid=Q,choice_uses_only_selector_dev=True)

def cluster(A,B):
    aa={r['case_id']:r for r in A if r['group'] in POS};bb={r['case_id']:r for r in B if r['group'] in POS}
    assert aa.keys()==bb.keys()
    Q=defaultdict(list)
    for k in aa:
        a,b=aa[k],bb[k];unit=(a['posture'],a['route'])
        Q[unit].append(np.array([err(a,m,1)-err(b,m,1) for m in METRICS]))
    ids=sorted(Q);assert len(ids)==12
    V=np.asarray([np.mean(Q[k],axis=0) for k in ids])
    rng=np.random.default_rng(p.BOOT_SEED);tr=[]
    for type_ in sorted({k[0] for k in ids}):
        f=V[[i for i,k in enumerate(ids) if type_==k[0]]];assert len(f)==6
        tr.append(f[rng.integers(len(f),size=(p.BOOT_N,len(f)))].sum(axis=1))
    Draw=np.sum(tr,axis=0)/len(ids)
    loo=np.stack([np.mean(np.delete(V,j,axis=0),axis=0) for j in range(len(V))])
    return {m:{'mean':float(np.mean(V[:,j])),'cluster95':np.quantile(Draw[:,j],[.025,.975]).tolist(),
      'cluster97p5':np.quantile(Draw[:,j],[.0125,.9875]).tolist(),
      'leave_one_route_out':[float(min(loo[:,j])),float(max(loo[:,j]))],
      'route_points':[dict(route=k[1],posture=k[0],value=float(V[i,j])) for i,k in enumerate(ids)]} for j,m in enumerate(METRICS)}

def breakdown(R):
    by=defaultdict(list)
    for r in R:
        for k in [(r['group'],r['posture']),(r['group'],'all'),('all','all')]+([('switch','all')] if r['group'] in POS else []):
            by[k].append(r)
    Z={}
    for (g,po),rs in sorted(by.items()):
        W={}
        for m in ('full_rmse','late_rmse','transient_issue_rmse','transient_actual_rmse'):
            W[m]={}
            for j in (0,1):
                a=[err(r,m,j) for r in rs]
                W[m][str(j+1)]={'mean':avg(a),'p95':float(np.quantile(a,.95)),'max':max(a)}
        Z[g+':'+po]={'counts':len(rs),'completed':sum(r['complete'] for r in rs),'mean_final_band':avg(r['final_band'] for r in rs),
            'mean_segment_recovery':avg(r['recovery_rate'] for r in rs),'tracking':W,
            'effort':{k:[avg(r[k][j] for r in rs) for j in (0,1)] for k in EFF+('mean_abs_delta_command_Nm','sumsq_delta_command_Nm2')}}
    return Z

def decision(A,lock):
    Z={k:breakdown(R) for k,R in A.items()}
    at={};weak=A[p.WEAK]
    for k,v in A.items():
        f,l=guards(v,weak);f2,_=guards(v,weak,'route')
        at[k]={'eligible':not f,'coarse_failures':f,'coarse_ledger':l,'descriptive_route_failures':f2,
               'diagnostics':case_meta_text(v)}
    base=lock['fixed']['primary_fixed']; opt='receipt-oracle';sel='causal'
    def values(k):return {m:Z[k]['switch:all']['tracking'][m]['2']['mean'] for m in METRICS}
    B,V,Y=values(base),values(opt),values(sel)
    ob=cluster(A[base],A[opt]);cb=cluster(A[base],A[sel])
    W={}
    for m in METRICS:
        head=B[m]-V[m];recovered=B[m]-Y[m]
        W[m]={'fixed':B[m],'privileged':V[m],'causal':Y[m],'headroom':head,'fractional_headroom':head/B[m] if B[m]>0. else None,
              'fraction_causal_recovered':recovered/head if head>0. else None,'remaining':Y[m]-V[m],
              'practical_headroom':head>=p.MIN_MEAN_HEADROOM_DEG and head>=p.MIN_FRACTIONAL_HEADROOM*B[m] and ob[m]['cluster97p5'][0]>0}
    d=at[sel]['diagnostics']
    identifiable=d['switch_stream_steady_issued_delay_accuracy']>=p.MIN_STEADY_ACCURACY and (
       d['switch_stream_steady_issued_delay_accuracy']>=d['fixed_current_d_label_best_possible_shiftless_accuracy']+.10)
    negative_ok=d['excess_negative_switch_rate']<=p.MAX_EXCESS_NEGATIVE_SWITCH_EPISODES
    feasible=(not lock['fixed']['no_safe_fixed_found']) and at[base]['eligible'] and at[opt]['eligible']
    causal_feasible=at[sel]['eligible'] and lock['selection']['selection_used_eligible'] and negative_ok
    if not feasible:
        gate='no_R83_feasible_fixed_and_privileged_reference_not_both_validated'
    elif not all(W[m]['practical_headroom'] for m in METRICS):
        gate='no_R83_practical_privileged_headroom_not_shown_in_both_windows'
    elif causal_feasible and all(W[m]['fraction_causal_recovered']>=p.CLASSICAL_FILL for m in METRICS):
        gate='no_R83_causal_classical_fills_at_least_80_percent'
    elif causal_feasible and identifiable and all(W[m]['remaining']>=p.REMAIN_DEG for m in METRICS):
        gate='R83_eligible_for_root_review_not_automatic'
    else:
        gate='no_R83_operational_or_identifiability_endpoints_blocked'
    return {'primary_fixed':base,'accuracy_only_fixed':lock['fixed']['best_error'],'privileged_receipt_reference':opt,
        'summaries':Z,'per_arm_operational':at,'paired_reference_minus_privileged':ob,'paired_reference_minus_causal':cb,
        'paired_matched_fixed_same_gains_minus_causal':cluster(A[lock['matched_fixed_arm']],A[sel]),
        'paired_label_minus_receipt_privileged':cluster(A['label-oracle'],A['receipt-oracle']),
        'headroom_windows_switch_cases':W,'fixed_and_privileged_feasible':feasible,'causal_feasible':causal_feasible,
        'causal_observable_steady_evidence':identifiable,'negative_control_ok':negative_ok,
        'R83_gate':gate,'oracle_is_privileged_benchmark_not_a_general_upper_bound':True}
