"""Fixed R88 route estimand, guard ledger, observation diagnostics; no promotion."""
from collections import defaultdict, Counter
import math
import numpy as np
from sensor88 import s, ARMS, SENSORS
prior=s.prior
N_BOOT=65536
BOOT_SEED=880227
MARGIN=.10
DIRECTION_MIN=5

def stats(c,M,V,observed,x):
    n=M['steps'];e=c['event_step'];k=np.arange(n+1)
    idx=np.flatnonzero(V[:n,10]).tolist()
    d=observed-x
    head={}
    for name,m in [('warm_full',k>=1),('startup_200ms',k<=10),('late',((k>=e+16)&(k<=e+35)))]:
        Q=d[m]
        head[name]={'sample_count':len(Q),'position_rmse_rad':np.sqrt(np.mean(Q[:,:2]**2,axis=0)).tolist() if len(Q) else None,
                    'velocity_rmse_rad_s':np.sqrt(np.mean(Q[:,2:]**2,axis=0)).tolist() if len(Q) else None}
    return dict(reset_holds=idx,observed_reset_window=n>e+20,
                strict_post_reset_within_400ms=any(e+1<=f<=e+20 for f in idx),measurement_error=head)

def rmse(r,w,j):
    v=r['quality']['windows'][w]
    return v['rmse_deg'][j] if v['window_complete'] else None

def paired_cases(rows):
    by=defaultdict(dict)
    for r in rows:
        k=(r['case_id'],r['arm']);assert r['sensor'] not in by[k]
        by[k][r['sensor']]=r
    out=[]
    for (cid,arm),roles in sorted(by.items()):
        assert set(roles)==set(SENSORS)
        A=roles['native']
        k={x:A[x] for x in ('case_id','route','posture','delay','group','pair','direction','noise','arm','stimulus')}
        out.append(k|{v+'_'+q+'_J'+str(j+1):rmse(r,q,j) for v,r in roles.items() for q in prior.WINDOWS for j in (0,1)}
                   |{v+'_stop':r['end_reason'] for v,r in roles.items()}
                   |{v+'_complete':r['complete'] for v,r in roles.items()}
                   |{v+'_reset_window':r['diagnostics']['observed_reset_window'] for v,r in roles.items()}
                   |{v+'_postreset':r['diagnostics']['strict_post_reset_within_400ms'] for v,r in roles.items()})
    return out

def mean_extent(values):
    V=[float(x) for x in values if x is not None]
    return dict(n=len(V),mean=float(np.mean(V)) if V else None,
                p95=float(np.quantile(V,.95)) if V else None,max=max(V) if V else None)
def differences(seq,k,j,w):
    return [None if ((v:=a[f'{k}_{w}_J{j}']) is None or (q:=a[f'{j_component(k)}_{w}_J{j}']) is None) else v-q for a in seq]
def j_component(k):
    return {'qder':'qdirect','qdirect':'native'}[k]

def primary(pairs):
    x=[r for r in pairs if r['posture']=='gravity-loaded' and r['delay']==2 and r['arm']=='filter80' and r['stimulus']=='step']
    assert len(x)==48 and Counter(r['direction'] for r in x)=={'up':24,'down':24}
    groups=defaultdict(list)
    for r in x:groups[r['route']].append(r)
    assert len(groups)==6 and set(len(v) for v in groups.values())=={8}
    tab=[]
    for name,R in sorted(groups.items()):
        a=mean_extent(r['qdirect_late_J2'] for r in R)
        b=mean_extent(r['qder_late_J2'] for r in R)
        d=mean_extent(differences(R,'qder',2,'late'))
        tab.append(dict(route=name,attempts=8,complete_pairs=d['n'],QDirect_J2_deg=a['mean'],QDer_J2_deg=b['mean'],
                    delta_deg=d['mean'],full_episodes_by_sensor={s:sum(r[s+'_complete'] for r in R) for s in ('qdirect','qder')}))
    out=dict(metric='QDer minus QDirect late J2 RMSE',units='deg',practical_margin_deg=MARGIN,
          fixed_arm='filter80',posture='gravity-loaded',delay_ms=40,paired_attempts=48,route_values=tab,
          complete_primary_pairs=sum(t['complete_pairs'] for t in tab),
          incomplete_primary=[{'case_id':r['case_id'],'qdirect':r['qdirect_stop'],'qder':r['qder_stop']}
                              for r in x if r['qdirect_late_J2'] is None or r['qder_late_J2'] is None])
    if out['complete_primary_pairs']!=48:
        return out|dict(verdict='indeterminate_missing_registered_window')
    d=np.array([r['delta_deg'] for r in tab]);g=np.random.default_rng(BOOT_SEED)
    Q=np.quantile(d[g.integers(6,size=(N_BOOT,6))].mean(axis=1),[.0125,.9875])
    pos=int(np.sum(d>0.));neg=int(np.sum(d<0.))
    v='material_harm' if Q[0]>=MARGIN and pos>=DIRECTION_MIN else \
      'material_improvement_in_tested_channel_only' if Q[1]<=-MARGIN and neg>=DIRECTION_MIN else \
      'no_determinate_practical_difference'
    loo=[float(np.mean(np.delete(d,j))) for j in range(len(d))]
    return out|dict(verdict=v,equal_weight_route_delta_deg=float(d.mean()),
            equal_weight_route_QDirect_deg=float(np.mean([r['QDirect_J2_deg'] for r in tab])),
            equal_weight_route_QDer_deg=float(np.mean([r['QDer_J2_deg'] for r in tab])),
            route_97p5_interval_deg=Q.tolist(),positive_routes=pos,negative_routes=neg,
            leave_one_route_out_delta_min_max_deg=[min(loo),max(loo)])

def guards(rows):
    cells=defaultdict(dict)
    for r in rows:
        K=(r['posture'],r['delay'],r['group'])
        cells[K].setdefault(r['case_id'],{})[r['sensor'],r['arm']]=r
    assert len(cells)==16 and set(len(v) for v in cells.values())=={24}
    outcomes=[]
    def compute(B,mode,baseline,candidate,po,d,g):
        Pa=[(R[baseline]|{'arm':prior.ARM_A},R[candidate]|{'arm':prior.ARM_B}) for R in B.values()]
        D=prior.check_cell(Pa,po,d,g)
        return dict(comparison_family=mode,baseline_sensor=baseline[0],baseline_controller=baseline[1],
                    candidate_sensor=candidate[0],candidate_controller=candidate[1],
                    observations=D)
    for (po,d,g),B in sorted(cells.items()):
        for sen in SENSORS:
            for a in ARMS[1:]:
                outcomes.append(compute(B,'controller_vs_original_with_sensor',(sen,'original'),(sen,a),po,d,g))
        for a in ARMS:
            for sen in SENSORS[1:]:
                outcomes.append(compute(B,'sensor_vs_native_with_controller',('native',a),(sen,a),po,d,g))
    assert len(outcomes)==16*(3*3+4*2)
    L=defaultdict(Counter)
    for x in outcomes:
        k='__'.join((x['comparison_family'],x['candidate_sensor'],x['candidate_controller']))
        for f in x['observations']['guard_failures']:
            L[k][f['rule'].split(':')[0]]+=1
        L[k].setdefault('terminal-band',0)
    return outcomes,{k:{'flags':sum(v.values()),'types':dict(v)} for k,v in sorted(L.items())}

def summaries(rows):
    assert len(rows)==len({(r['case_id'],r['sensor'],r['arm']) for r in rows})==4608
    pair=paired_cases(rows)
    assert len(pair)==1536
    P=primary(pair)
    G,H=guards(rows)
    stratified=[]
    matched=defaultdict(list)
    for p in pair:matched[p['posture'],p['delay'],p['group'],p['noise'],p['arm']].append(p)
    for (po,d,g,noise,arm),R in sorted(matched.items()):
        K={f'{name}_{w}_J{j}':mean_extent(differences(R,comparator,j,w))
           for name,comparator in [('derived_minus_direct','qder'),('quantization_only','qdirect')]
           for w in prior.WINDOWS for j in (1,2)}
        stratified.append(dict(posture=po,known_delay_ms=d*20,group=g,noise=noise,controller=arm,n=len(R),deltas=K))
    diagnostic=[]; C=defaultdict(list)
    for M in rows:C[M['posture'],M['delay'],M['group'],M['noise'],M['sensor'],M['arm']].append(M)
    for (po,d,g,noise,sen,arm),L in sorted(C.items()):
        def meas(name,win,j):
            return mean_extent(V[j] if (V:=m['diagnostics']['measurement_error'][win][name]) is not None else None for m in L)
        W=dict(posture=po,known_delay_ms=d*20,group=g,noise=noise,sensor=sen,controller=arm,
                attempts=len(L),complete=sum(r['complete'] for r in L),
                incomplete=dict(Counter(r['end_reason'] for r in L if not r['complete'])),
                terminal_pass_count=sum(r['quality']['terminal_band'] for r in L),
                reset_window_observed=sum(r['diagnostics']['observed_reset_window'] for r in L),
                reset_first_400ms_count=sum(r['diagnostics']['observed_reset_window'] and r['diagnostics']['strict_post_reset_within_400ms'] for r in L),
                whole_episode_case_with_reset_count=sum(bool(r['diagnostics']['reset_holds']) for r in L),
                observed_vs_true={w:{k:[meas(k,w,j) for j in (0,1)]
                            for k in ('position_rmse_rad','velocity_rmse_rad_s')}
                            for w in ('warm_full','startup_200ms','late')})
        diagnostic.append(W)
    report=dict(attempts=len(rows),completed=sum(r['complete'] for r in rows),physical_holds=sum(r['steps'] for r in rows),
                physical_substeps=sum(r['n_substeps'] for r in rows),
                incomplete_reason=dict(Counter(r['end_reason'] for r in rows if not r['complete'])),
                primary_registered=P,secondary_per_cell_guard_comparison=G,guard_counts=H,stratified_matched_differences=stratified,
                sensors_by_cell_observed_true_reset_terminal=diagnostic,
                inference_only_native_common_calibration=True,no_new_controller_tuning_or_training=True,no_candidate_promotion=True)
    return report,pair
