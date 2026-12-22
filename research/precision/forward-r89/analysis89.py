"""Fixed gain-by-reset effects and existing independent actuator guard ledger."""
from collections import defaultdict, Counter
import math
import numpy as np
from plant89 import s, ARMS, GSET
prior=s.prior
N_BOOT=65536
BOOT_SEED=890271
DIRECTION_MIN=5
INTERACTION_MARGIN=1.
ENDPOINTS={'d0_late':(0,'late',1.5),'d40_late':(2,'late',3.0),'d40_full':(2,'full',1.0)}
RESET_PAIR=((ARMS[0],ARMS[2]),(ARMS[1],ARMS[3]))

def qual(c,M,V):
    n=M['steps'];e=c['event_step']
    idx=np.flatnonzero(V[:n,10]).tolist()
    estim={}
    if c['before']!=c['after'] and n>e:
        for i in [5,15,35,50]:
            if e+i<n:
                v=float(V[e+i,2])
                estim[str(i*20)]={'complete':True,'estimate_kg':v,'true_kg':float(c['after']),
                    'fraction_captured_from_onset':float((v-V[e,2])/(c['after']-c['before']))}
    return dict(reset_holds=idx,estimate_after_event=estim,
                reset_post_400ms_window_observed=n>e+20,
                reset_in_first_400ms=any(e+1<=i<=e+20 for i in idx))

def val(r,w,j):
    v=r['quality']['windows'][w]
    return v['rmse_deg'][j] if v['window_complete'] else None

def equal_sum(seq):
    return float(np.mean(seq)) if seq and all(x is not None for x in seq) else None

def effect_for_tape(row,w,j):
    delta=[None if (v:=val(row[x],w,j)) is None or (q:=val(row[y],w,j)) is None else v-q for x,y in RESET_PAIR]
    return equal_sum(delta)

def summarize(rows):
    assert len(rows)==len({(r['case_id'],r['gain_set'],r['arm']) for r in rows})==3072
    raw=defaultdict(dict)
    for r in rows:
        key=(r['case_id'],r['gain_set']);assert r['arm'] not in raw[key]
        raw[key][r['arm']]=r
    by_case=defaultdict(dict)
    for (cid,g),v in sorted(raw.items()):
        assert set(v)==set(ARMS)
        by_case[cid][g]=v
    assert len(by_case)==384
    space=[]; cells=defaultdict(list)
    for cid,vs in sorted(by_case.items()):
        assert set(vs)==set(GSET)
        original=vs[GSET[0]][ARMS[0]]
        values=[]
        for g,v in vs.items():
            row={k:original[k] for k in ('case_id','route','posture','delay','group','pair','direction','noise','stimulus')}
            row['gain_set']=g
            for w in prior.WINDOWS:
                for j in (0,1):
                    for aa,r in v.items():row[f'{aa}_{w}_J{j+1}_deg']=val(r,w,j)
                    row[f'reset_main_{w}_J{j+1}_benefit_deg']=effect_for_tape(v,w,j)
            for aa,r in v.items():
                row[f'{aa}_complete']=r['complete'];row[f'{aa}_end_reason']=r['end_reason']
                row[f'{aa}_terminal_band']=r['quality']['terminal_band']
            space.append(row);values.append(row)
        assert [x['gain_set'] for x in values]==list(GSET)
        key=(original['posture'],original['delay'],original['group'])
        cells[key].append(vs)
    assert len(cells)==16 and set(len(v) for v in cells.values())=={24}
    primary={}
    seed=np.random.default_rng(BOOT_SEED)
    ix=seed.integers(6,size=(N_BOOT,6))
    for name,(d,w,margin) in ENDPOINTS.items():
        key=('gravity-loaded',d,'tip-up')
        A=cells[key];G=defaultdict(list)
        for B in A:G[B[GSET[0]][ARMS[0]]['route']].append(B)
        assert len(G)==6 and set(len(v) for v in G.values())=={4}
        route=[]
        win={}
        for g in GSET:
            win[g]=[(u,v,aa,r['end_reason']) for u,L in G.items() for B in L for aa,r in B[g].items()
                    if not r['quality']['windows'][w]['window_complete'] for v in (r['case_id'],)]
        for routeid,L in sorted(G.items()):
            row=dict(route=routeid,matched_tapes=len(L))
            for g in GSET:
                ds=[effect_for_tape(B[g],w,1) for B in L]
                row[g]=dict(complete_matched_tapes=sum(x is not None for x in ds),mean_reset_main_benefit_deg=equal_sum(ds))
            route.append(row)
        P={}
        for g in GSET:
            v=[r[g]['mean_reset_main_benefit_deg'] for r in route]
            means={a0:equal_sum([val(B[g][a0],w,1) for B in A]) for a0 in ARMS}
            if not all(x is not None for x in v):
                P[g]=dict(verdict='indeterminate_missing_registered_window',incomplete=win[g],role_means_deg=means)
                continue
            u=np.array(v)
            lo,hi=np.quantile(u[ix].mean(axis=1),[.0125,.9875])
            n=int(np.sum(u>0))
            loo=np.array([np.delete(u,j).mean() for j in range(len(u))])
            P[g]=dict(verdict='passes_original_attribution_margin' if lo>=margin and n>=DIRECTION_MIN else 'does_not_clear_original_attribution_margin',
                      mean_reset_main_benefit_deg=float(u.mean()),paired_route_97p5_interval_deg=[float(lo),float(hi)],
                      positive_routes=n,leave_one_route_out_delta_min_max_deg=[float(loo.min()),float(loo.max())],
                      role_means_deg=means,incomplete=[])
        if any(P[g]['incomplete'] for g in GSET):
            x=dict(verdict='indeterminate_missing_registered_window')
        else:
            I=np.array([r[GSET[1]]['mean_reset_main_benefit_deg']-r[GSET[0]]['mean_reset_main_benefit_deg'] for r in route])
            lo,hi=np.quantile(I[ix].mean(axis=1),[.0125,.9875]);pos=int(np.sum(I>0));neg=int(np.sum(I<0))
            loo=np.array([np.delete(I,j).mean() for j in range(len(I))])
            x=dict(verdict='stronger_gain_increases_benefit' if lo>=INTERACTION_MARGIN and pos>=DIRECTION_MIN else
                   'stronger_gain_decreases_benefit' if hi<=-INTERACTION_MARGIN and neg>=DIRECTION_MIN else 'no_determinate_large_difference',
                   mean_strong_minus_original_reset_benefit_deg=float(I.mean()),
                   paired_route_97p5_interval_deg=[float(lo),float(hi)],loocv_pair_delta_min_max_deg=[float(loo.min()),float(loo.max())],
                   positive_routes=pos,negative_routes=neg)
        primary[name]=dict(delay_ms=20*d,window=w,practical_attribution_margin_deg=margin,
                           matched_tapes=24,equal_route_means=route,within_gain=P,interaction=x,
                           interaction_scope='registered_primary' if name=='d40_late' else 'secondary_descriptive')
    # Guard calibration is within the same gain; cross-gain values do not change a limit.
    guard=[];cum=defaultdict(Counter);absolute=[];reset_stats=[]
    for (post,d,g),L in sorted(cells.items()):
        block=dict(posture=post,known_delay_ms=20*d,group=g,contexts=len(L))
        whole={}
        for gg in GSET:
            whole[gg]={}
            for arm in ARMS:
                R=[B[gg][arm]|{'arm':prior.ARM_A} for B in L]
                whole[gg][arm]=prior.aggregate(R)[prior.ARM_A]
                if arm in ('reset','reset_filter80'):
                    r=[x['estimator'] for x in R]
                    cap=[x['estimate_after_event'].get('700',{}).get('fraction_captured_from_onset') for x in r]
                    done=[x for x in cap if x is not None]
                    reset_stats.append(block|dict(gain_set=gg,arm=arm,
                                observation_windows=sum(x['reset_post_400ms_window_observed'] for x in r),
                                post_marker_resets=sum(x['reset_post_400ms_window_observed'] and x['reset_in_first_400ms'] for x in r),
                                complete_capture_n=len(done),median_fraction_captured_after_700ms=float(np.median(done)) if done else None))
                if arm=='original':continue
                Y=[(B[gg]['original']|{'arm':prior.ARM_A},B[gg][arm]|{'arm':prior.ARM_B}) for B in L]
                Z=prior.check_cell(Y,post,d,g);falls=Z['guard_failures']
                base_rate=Z['native_vs_filtered'][prior.ARM_A]['terminal_band_fraction']
                alternate=[x for x in falls if not (x['rule']=='terminal-band' and x['observed']>=base_rate-prior.MARGIN_END)]
                guard.append(block|dict(gain_set=gg,arm=arm,primary_flags=falls,terminal_relative_only_sensitivity_flags=alternate))
                k=(gg,arm)
                cum[k]['original_guard_flags']+=len(falls)
                cum[k]['relative_only_sensitivity_flags']+=len(alternate)
                for r in falls:cum[k]['original_'+r['rule'].split(':')[0]]+=1
        absolute.append(block|dict(per_gain_and_control=whole))
    return dict(phase='fresh_r89',attempts=len(rows),completed=sum(r['complete'] for r in rows),physical_holds=sum(r['steps'] for r in rows),
                physical_substeps=sum(r['n_substeps'] for r in rows),incomplete_reason=dict(Counter(r['end_reason'] for r in rows if not r['complete'])),
                primary=primary,replicates_original_scientific_gate_per_gain={g:all(r['within_gain'][g]['verdict']=='passes_original_attribution_margin'
                         for r in primary.values()) for g in GSET},main_interaction_margin_deg=INTERACTION_MARGIN,
                inherited_paired_guard_checks=guard,guard_totals={f'{g}__{a}':dict(c) for (g,a),c in sorted(cum.items())},
                absolute_cross_gain_cells=absolute,estimator_diagnostics=reset_stats,bank_uses_only_native_measurement=True,
                no_training=True,no_tuning=True,no_promotion_of_any_candidate=True),space
