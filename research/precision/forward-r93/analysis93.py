"""Frozen metrics for causal graded forgetting; no decision sees evaluation marks."""
from collections import Counter,defaultdict
import numpy as np
import controller93 as g
import bank93 as b
A=g.s.prior; R=g.ROLE
NBOOT=65536
SEED=930247
SIGN=9
DETECT_LOWER_PP=25.
GRADE_EXCESS_UPPER_PP=15.
POST_MASS_UPPER_KG=.030
HARD_NI_DEG=.50
DOSE_MAX_REL=.10
assert (A.END_FRAC,A.OBS_BAND,A.MIN_ABS,A.MIN_FRACTION)==(.75,.75,.05,.10)

def episode(c,M,T,V,E,W):
    n=M['steps'];e=c['event_step'];kind=c['stimulus']
    end=e+(b.RAMP if kind=='ramp' else c['pulse_holds'])
    term=e+20
    # Dose already applied via the ingest of the indexed hold, no future command receipt.
    meaning=(None if n<term else bool(W[e:term,5].sum()>=g.EXTRA_LOG_MAX-1e-14 or np.any(W[e:term,6]==1.)))
    speed=False
    evt=np.flatnonzero((W[:n,5]>0)|(W[:n,6]>0))
    tips={}
    errs=np.rad2deg(T[:n,1:3])
    for h in (15,35,50):
        if end+h<n:
            tips[str(h*20)]={'estimate_kg':float(V[end+h,2]),'true_target_kg':float(c['after']),
                            'abs_error_kg':float(abs(V[end+h,2]-c['after'])),
                            'fraction_of_displacement':float((V[end+h,2]-V[min(e,n-1),2])/(c['after']-c['before'])) if c['before']!=c['after'] else None}
    rec=[];joint_trace=[]
    for j in (0,1):
        good=np.abs(errs[:,j])<=A.OBS_BAND+1e-12
        z=next((k for k in range(min(end,n),n-9) if np.all(good[k:k+10])),None)
        rec.append((z-end)*20 if z is not None else None)
        v=errs[end:min(end+35,n),j]
        joint_trace.append(float(np.sqrt(np.mean(v**2))) if len(v)==35 and M['complete'] else None)
    a=np.flatnonzero(W[:n,6]).tolist()
    d=np.flatnonzero(W[:n,5]>0.).tolist()
    return dict(quality=A.metrics(c,M,T),memory=dict(
        full_extra_log_dose=float(W[:n,5].sum()),snapshot_updates=int(W[:n,3].sum()),hard_reset_holds=a,
        nonzero_extra_forgetting_holds=d,pre_event_any_extra=int(np.any(evt<e)),
        first_at_or_after_event_mechanism_ms=next(((int(k)-e)*20 for k in evt if k>=e),None),
        meaningful_event_window_action=meaning,
        event_extra_log_dose=float(W[e:term,5].sum()) if n>=term else None,
        event_band_hard_discards=sum(e<=k<term for k in a),
        held_mass_error_after_target=tips,recovery_ms_by_joint=rec,post_target_700ms_RMSE_by_joint=joint_trace,
        signed_scalar_end_mass_kg=float(V[n-1,2]),cause_not_identified_at_onset=True))

def paired_mass(c,M,V,sham_c,sham_M,sham_V):
    if c['stimulus'] not in ('pulse-short','pulse-long','visc'):return None
    assert sham_c['stimulus']=='sham' and (c['pair'],c['delay'],c['event_step'])==(sham_c['pair'],sham_c['delay'],sham_c['event_step'])
    e=c['event_step']+c['pulse_holds']
    if min(M['steps'],sham_M['steps'])<e+35:return None
    D=V[e+10:e+35,2]-sham_V[e+10:e+35,2]
    return dict(mean_abs_mass_departure_kg=float(np.mean(abs(D))),mean_signed_mass_departure_kg=float(np.mean(D)),count=len(D))

def cluster(data,n):
    x=np.array(data,float);assert len(x)==n and n>=6
    idx=np.random.default_rng(SEED).integers(0,n,(NBOOT,n))
    lo,hi=np.quantile(x[idx].mean(axis=1),[.0125,.9875])
    drop=(x.sum()-x)/(n-1)
    return dict(mean=float(x.mean()),interval_97p5=[float(lo),float(hi)],route_values=x.tolist(),
         positive=int(np.sum(x>0)),negative=int(np.sum(x<0)),leave_one_route_out_min_max=[float(drop.min()),float(drop.max())])
def find_route(items,n,key):
    cols=defaultdict(list);miss=0
    for x in items:
        r=x['filter80']['route']
        val=key(x)
        if val is None:miss+=1
        else:cols[r].append(val)
    if miss or len(cols)!=n:
        return {'indeterminate':True,'missing_cases':miss,'routes_valid':len(cols),'attempts':len(items)}
    r=sorted(cols)
    vals=[float(np.mean(cols[k])) for k in r]
    return cluster(vals,n)|{'indeterminate':False,'route_ids':r,'attempts':len(items)}

def paired_table(rows):
    by=defaultdict(dict)
    for r in rows:
        k=r['case_id'];a=r['arm'];assert a not in by[k]
        by[k][a]=r
    assert len(by)==864 and all(set(x)==set(R) for x in by.values())
    plan={}
    for x in by.values():
        u=x['filter80'];n=(u['pair'],u['delay'],u['stimulus'])
        assert n not in plan;plan[n]=x
    return list(by.values()),plan

def specificity(cases,match):
    pop=[r for r in cases if r['filter80']['posture']=='gravity-loaded' and r['filter80']['delay']==2 and r['filter80']['stimulus']=='pulse-short']
    assert len(pop)==48 and set(Counter(r['filter80']['route'] for r in pop).values())=={4}
    def excess(r,which):
        a=r[which];sham=match[a['pair'],a['delay'],'sham'][which]
        x=a['memory']['meaningful_event_window_action'];y=sham['memory']['meaningful_event_window_action']
        return None if x is None or y is None else 100*(int(x)-int(y))
    def benefit(r):
        h,z=(excess(r,k) for k in ('hard_reset','graded'))
        return None if h is None or z is None else h-z
    hard=find_route(pop,12,lambda r:excess(r,'hard_reset'))
    grade=find_route(pop,12,lambda r:excess(r,'graded'))
    change=find_route(pop,12,benefit)
    ok=not any(r['indeterminate'] for r in (hard,grade,change))
    ok=bool(ok and change['interval_97p5'][0]>=DETECT_LOWER_PP and change['positive']>=SIGN and grade['interval_97p5'][1]<=GRADE_EXCESS_UPPER_PP)
    # Counts and directions remain visible rather than reducing the result to one assertion.
    counts={}
    for name in R:
        a=[r[name]['memory']['meaningful_event_window_action'] for r in pop]
        b=[match[r[name]['pair'],r[name]['delay'],'sham'][name]['memory']['meaningful_event_window_action'] for r in pop]
        counts[name]=dict(attempts=len(pop),pulse_true=sum(x is True for x in a),pulse_missing=a.count(None),
                          sham_true=sum(x is True for x in b),sham_missing=b.count(None))
    return dict(pass_false_activation=ok,hard_reset_excess_pp=hard,graded_excess_pp=grade,hard_minus_grade_excess_pp=change,
                counters=counts,matched_short_pairs=48,route_clusters=12,thresholds=dict(required_lower_reduction_pp=DETECT_LOWER_PP,
                max_graded_excess_upper_pp=GRADE_EXCESS_UPPER_PP,min_positive_routes=SIGN))

def massgate(cases):
    out={}
    for st in ('pulse-short','pulse-long','visc'):
        M=[r for r in cases if r['filter80']['posture']=='gravity-loaded' and r['filter80']['delay']==2 and r['filter80']['stimulus']==st]
        assert len(M)==48
        if not M:raise ValueError(st)
        foreach={}
        for arm in R:
            foreach[arm]=find_route(M,12,lambda x:None if x[arm]['paired_mass_vs_sham'] is None else x[arm]['paired_mass_vs_sham']['mean_abs_mass_departure_kg'])
        u=foreach['graded']
        out[st]=dict(roles=foreach,required_grade_upper_kg=POST_MASS_UPPER_KG,
              grade_pass=not u['indeterminate'] and u['interval_97p5'][1]<=POST_MASS_UPPER_KG)
    return out

def trackgate(cases):
    W={}
    for sign in ('tip-up','tip-down'):
        pop=[r for r in cases if r['filter80']['posture']=='gravity-loaded' and r['filter80']['delay']==2 and r['filter80']['group']==sign]
        assert len(pop)==24
        for window in ('late','full'):
            V=find_route(pop,12,lambda r:A.R(r['filter80'],window,1)-A.R(r['graded'],window,1))
            bas=float(np.mean([A.R(r['filter80'],window,1) for r in pop]))
            ok=not V['indeterminate'] and V['mean']>=A.MIN_ABS and V['mean']/max(bas,1e-15)>=A.MIN_FRACTION and V['interval_97p5'][0]>0 and V['positive']>=SIGN and V['leave_one_route_out_min_max'][0]>0
            W[sign+'_'+window]=dict(gain=V,original_baseline_RMSE=bas,pass_original_practical_gain=ok,
                                     required_as_gate=(sign=='tip-up'))
        H=find_route(pop,12,lambda r:A.R(r['graded'],'late',1)-A.R(r['hard_reset'],'late',1))
        W[sign+'_late_vs_hard']=dict(worsening=H,pass_hard_NI=not H['indeterminate'] and H['interval_97p5'][1]<=HARD_NI_DEG,
                                   worsening_upper_margin_deg=HARD_NI_DEG)
    return W

def inherited(cases):
    by=defaultdict(list)
    for v in cases:
        r=v['filter80']
        by[r['posture'],r['delay'],r['group']].append(v)
    out={}
    for c in ('graded','hard_reset','static_dose'):
        bases={}
        for arm in ('filter80','hard_reset'):
            if arm==c:continue
            checks=[]
            for (p,d,k),V in sorted(by.items()):
                pack=[(v[arm]|{'arm':A.ARM_A},v[c]|{'arm':A.ARM_B}) for v in V]
                Z=A.check_cell(pack,p,d,k)
                checks.append(Z)
            F=[r for x in checks for r in x['guard_failures']]
            bases[arm]=dict(inherited_number_of_flags=len(F),classes=dict(Counter(r['rule'].split(':')[0] for r in F)),groups=checks)
        out[c]=bases
    return out

def dose(cases):
    out={}
    for label,subset in [('all',cases),('signed_step_G_d40',[x for x in cases if x['filter80']['posture']=='gravity-loaded' and x['filter80']['delay']==2 and x['filter80']['stimulus']=='step'])]:
        if not subset:raise ValueError(label)
        y,z=(np.mean([r[name]['memory']['full_extra_log_dose'] for r in subset]) for name in ('graded','static_dose'))
        diff=abs(y-z)/y if y>0. else None
        out[label]=dict(attempts=len(subset),grade_mean=float(y),static_mean=float(z),relative_mismatch=float(diff) if diff is not None else None,
                        dose_pass=bool(diff is not None and diff<=DOSE_MAX_REL))
    return out

def summarize(rows,dev,static_fixed):
    assert len(rows)==3456
    cases,match=paired_table(rows)
    S=specificity(cases,match);M=massgate(cases);T=trackgate(cases);I=inherited(cases);D=dose(cases)
    pop=[r for r in cases if r['filter80']['posture']=='gravity-loaded' and r['filter80']['delay']==2 and r['filter80']['group']=='tip-up']
    td=find_route(pop,12,lambda r:A.R(r['static_dose'],'late',1)-A.R(r['graded'],'late',1))
    timed=bool(all(q['dose_pass'] for q in D.values()) and not td['indeterminate'] and td['mean']>=.05 and
               td['interval_97p5'][0]>0. and td['positive']>=SIGN)

    return dict(attempts=len(rows),completed=sum(r['complete'] for r in rows),
                physical_holds=sum(r['steps'] for r in rows),physical_substeps=sum(r['n_substeps'] for r in rows),
                matched_holdout_cases=len(cases),physical_cases_by_role=dict(Counter(r['arm'] for r in rows)),
                roles=R,can_promote_automatically=False,no_new_learning=True,development_fixed_dose=dev,
                static_lambda=static_fixed,primary_specificity=S,negative_control_persistent_mass=M,tracking=T,
                inherited_absolute_guards=I,dose_match=D,timing_dose_prerequisite_met=all(t['dose_pass'] for t in D.values()),
                heldout_graded_timing_gain_vs_static=td,timing_attribution_supported=timed,
                graded_operational_thresholds_pass=(S['pass_false_activation'] and all(z['grade_pass'] for z in M.values())
                    and T['tip-up_late']['pass_original_practical_gain'] and T['tip-up_full']['pass_original_practical_gain']
                    and all(T[x+'_late_vs_hard']['pass_hard_NI'] for x in ('tip-up','tip-down'))
                    and I['graded']['filter80']['inherited_number_of_flags']==0),
                any_no_event_real_cause_classified=False,requires_root_review_before_R94=True)
