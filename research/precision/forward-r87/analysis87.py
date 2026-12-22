"""R87 fixed specificity estimands and no-promotion guard audit."""
from collections import defaultdict, Counter
import math
import numpy as np
from controller86 import prior
from bank87 import PULSE_HOLDS, RAMP_HOLDS

ALPHA=.025
N_BOOT=65536
BOOT_SEED=870211
FALSE_RATE=.10
BIAS=.030
DIRECTION_MIN=5

def stats(c,M,V):
    n=M['steps'];e=c['event_step'];k=np.arange(n)
    idx=np.flatnonzero(V[:n,10]).tolist()
    first=next((i for i in idx if i>e),None)
    out=dict(reset_holds=idx,any_pre_or_same_decision_reset=any(f<=e for f in idx),
             observed_pulse_response_window=n>e+20,
             any_strict_post_reset_within_400ms=any(e+1<=f<=e+20 for f in idx),
             first_strict_post_reset_ms=20*(first-e) if first is not None else None,
             full_capture_window=n>=e+PULSE_HOLDS+35,
             event_minus_one_kg=float(V[e,2]) if n>e else None)
    if c['stimulus'] in ('step','ramp') and n>e:
        R={}
        for since in (5,15,35,50,65,85):
            if e+since>=n:continue
            u=float(V[e+since,2]);true=float(c['before']+(c['after']-c['before'])*min(1.,(since+1)/RAMP_HOLDS)) if c['stimulus']=='ramp' else float(c['after'])
            R[str(since*20)]={'fraction_of_final_signed_change':float((u-V[e,2])/(c['after']-c['before'])),
                             'absolute_error_from_true_mass_kg':abs(u-true)}
        out['estimation_from_onset']=R
    return out

def comparisons(C,H):
    """Exactly paired same tape, controller and actual unchanged physical mass."""
    assert set(C)=={'sham','pulse','ramp','step'} and set(H)==set(C)
    e=C['sham']['event_step']
    N={k:H[k][0]['steps'] for k in H}
    assert all(v['event_step']==e for v in C.values())
    A=H['pulse'][2];B=H['sham'][2]
    base=H['sham'][0];p=H['pulse'][0]
    assert p['arm']==base['arm'] and p['pair']==base['pair']
    x0=e+PULSE_HOLDS+10;x1=e+PULSE_HOLDS+35
    observed=min(N['pulse'],N['sham'])>e+20
    bias=float(np.mean(abs(A[x0:x1,2]-B[x0:x1,2]))) if min(N['pulse'],N['sham'])>=x1 else None
    diff=dict(
        route=base['route'],pair=base['pair'],posture=base['posture'],direction=base['direction'],delay_ms=20*base['delay'],arm=base['arm'],
        pulse_reset_event=p['diagnostics']['any_strict_post_reset_within_400ms'] if observed else None,
        sham_reset_event=base['diagnostics']['any_strict_post_reset_within_400ms'] if observed else None,
        pulse_minus_sham_false_reset=None if not observed else int(p['diagnostics']['any_strict_post_reset_within_400ms'])-int(base['diagnostics']['any_strict_post_reset_within_400ms']),
        pulse_post_end_persistent_abs_mass_differential_kg=bias)
    for k in ('step','ramp'):
        if min(N[k],N['sham'])<200:
            diff[f'{k}_shared_J2_full_minus_sham_deg']=None
            continue
        r=H[k][0]
        diff[f'{k}_shared_J2_full_minus_sham_deg']=prior.R(r,'full',1)-prior.R(base,'full',1)
        # R85 window relative to the declared onset, not to the ramp's end.
        diff[f'{k}_shared_J2_late_minus_sham_deg']=prior.R(r,'late',1)-prior.R(base,'late',1)
        # Extra descriptive post-completion fixed 0.30–0.70s window.
        finalize=e+(RAMP_HOLDS if k=='ramp' else 0)
        err=np.rad2deg(H[k][1][finalize+15:finalize+35,2])
        assert len(err)==20
        diff[f'{k}_late_after_completion_J2_deg']=float(np.sqrt(np.mean(err*err)))
    return diff

def cluster(D,key,lower,seed):
    pairs=defaultdict(list)
    for r in D:pairs[r['route']].append(r[key])
    assert len(pairs)==6 and {len(v) for v in pairs.values()}=={8}
    counts={q:sum(v is not None for v in vals) for q,vals in pairs.items()}
    if not all(v==8 for v in counts.values()):
        return dict(complete_pairs_by_route=counts,verdict='indeterminate_missing_registered_window',practical_threshold=lower)
    values=np.asarray([np.mean(pairs[key]) for key in sorted(pairs)],float)
    rng=np.random.default_rng(seed)
    q=np.quantile(values[rng.integers(6,size=(N_BOOT,6))].mean(axis=1),[ALPHA/2,1-ALPHA/2])
    npos=int(np.sum(values>0))
    return dict(complete_pairs_by_route=counts,verdict='falsifies_practical_specificity' if q[0]>=lower and npos>=DIRECTION_MIN
           else 'no_registered_falsification',equal_weighted_route_mean=float(np.mean(values)),
           paired_route_97p5_interval=q.tolist(),positive_routes=npos,practical_threshold=lower,
           left_out_route_min_max=[float(np.min([(sum(values)-v)/5 for v in values])),
                                    float(np.max([(sum(values)-v)/5 for v in values]))],
           route_values={n:float(v) for n,v in zip(sorted(pairs),values,strict=True)})

def summarize(rows,paired):
    assert len(rows)==len({(r['case_id'],r['arm']) for r in rows})==3072 and len(paired)==768
    x=[r for r in paired if r['posture']=='gravity-loaded' and r['delay_ms']==40 and r['arm']=='reset_filter80']
    assert len(x)==48 and Counter(r['direction'] for r in x)=={'up':24,'down':24}
    P=cluster(x,'pulse_minus_sham_false_reset',FALSE_RATE,BOOT_SEED)
    Q=cluster(x,'pulse_post_end_persistent_abs_mass_differential_kg',BIAS,BOOT_SEED+1)
    out=any(g['verdict']=='falsifies_practical_specificity' for g in (P,Q))
    D=[]
    for arm in ('original','filter80','reset','reset_filter80'):
        for (po,d) in ((po,d) for po in ('gravity-loaded','near-vertical') for d in (0,40)):
            for sign in ('up','down'):
                ds=[r for r in paired if r['posture']==po and r['delay_ms']==d and r['arm']==arm and r['direction']==sign]
                assert len(ds)==24
                def av(k):
                    v=[r[k] for r in ds if r.get(k) is not None]
                    return dict(mean=float(np.mean(v)) if v else None,n=len(v))
                D.append(dict(arm=arm,posture=po,known_delay_ms=d,direction=sign,tapes=len(ds),
                   pulse_false_resets=sum(bool(r['pulse_reset_event']) for r in ds if r['pulse_reset_event'] is not None),
                   matched_sham_resets=sum(bool(r['sham_reset_event']) for r in ds if r['sham_reset_event'] is not None),
                   observed_reset_windows=sum(r['pulse_reset_event'] is not None for r in ds),
                   pulse_persistent_mass_offset_kg=av('pulse_post_end_persistent_abs_mass_differential_kg'),
                   ramp_late_post_completion_J2_deg=av('ramp_late_after_completion_J2_deg'),
                   step_late_post_completion_J2_deg=av('step_late_after_completion_J2_deg')))
    V=defaultdict(dict)
    for r in rows:V[r['case_id']][r['arm']]=r
    checks=[];timing=[]
    groups=defaultdict(list)
    grouproles=defaultdict(list)
    for B in V.values():
        r=B['original'];key=(r['posture'],r['delay'],r['group'])
        groups[key].append(B)
        for k,r in B.items():grouproles[(*key,k)].append(r)
    assert len(groups)==32 and {len(v) for v in groups.values()}=={24}
    for (po,d0,g),Z in sorted(groups.items()):
        for arm in ('filter80','reset','reset_filter80'):
            key=dict(posture=po,known_delay_ms=20*d0,group=g,arm=arm)
            C=prior.check_cell([(z['original'],z[arm]|{'arm':prior.ARM_B}) for z in Z],po,d0,g)
            checks.append(key|dict(original=C['native_vs_filtered'][prior.ARM_A],
                                   candidate=C['native_vs_filtered'][prior.ARM_B],guard_flags=C['guard_failures']))
    for (po,d0,g,arm),Z in sorted(grouproles.items()):
        if not (g.startswith('ramp') or g.startswith('tip')):continue
        X=[z['diagnostics'] for z in Z]
        A={}; B={}
        for t in (100,300,700,1000,1300,1700):
            K=[x.get('estimation_from_onset',{}).get(str(t)) for x in X]
            Y=[q['fraction_of_final_signed_change'] for q in K if q]
            E=[q['absolute_error_from_true_mass_kg'] for q in K if q]
            A[str(t)]=float(np.median(Y)) if Y else None
            B[str(t)]=float(np.median(E)) if E else None
        ft=[r['first_strict_post_reset_ms'] for r in X if r['first_strict_post_reset_ms'] is not None]
        timing.append(dict(posture=po,known_delay_ms=20*d0,group=g,arm=arm,
                first_post_reset_median_ms=float(np.median(ft)) if ft else None,observed_reset_count=len(ft),denominator=len(Z),
                estimated_fraction_of_final_change_from_onset=A,absolute_error_from_true_mass_kg=B))
    guard_by_arm={k:dict(failures=sum(len(v['guard_flags']) for v in checks if v['arm']==k),
                     failure_type=dict(Counter(f['rule'].split(':')[0] for v in checks if v['arm']==k for f in v['guard_flags'])))
                  for k in ('filter80','reset','reset_filter80')}
    return dict(phase='fresh_r87',all_arms_frozen_from_r86=True,primary_context=dict(arm='reset_filter80',known_delay_ms=40,posture='gravity-loaded',matched=48),
                primary_false_reset_case_rate_point_delta=P,primary_persistent_bias_abs_kg=Q,
                established_specificity_falsification_by_at_least_one_primary=out,
                absence_of_falsification_not_evidence_of_specificity=True,
                attempts=len(rows),completed=sum(r['complete'] for r in rows),physical_holds=sum(r['steps'] for r in rows),
                physical_substeps=sum(r['n_substeps'] for r in rows),signed_descriptive=D,
                secondary_inherited_R85_guards_only=checks,secondary_guard_counts=guard_by_arm,
                ramp_step_estimator_diagnostics=timing,no_training=True,no_candidate_promotion=True)

