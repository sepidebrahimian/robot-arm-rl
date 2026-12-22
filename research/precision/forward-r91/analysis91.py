"""Frozen offline R91 endpoint scoring and practical paired route gates."""
from collections import Counter
from itertools import product
import numpy as np
from passive91 import ARM_NAMES,BASELINES,DT,backward
BOOT_SEED=910211
DRAWS=65536
PRIMARY_POINT_FRACTION=.25
MIN_PRIMARY_ROUTE_DIRECTION=9
NI_RMS_DEG_S=.25
CANDIDATES=tuple(BASELINES)
GROUPS=('sham0','shamL','tip-up','tip-down')
POSTURES=('gravity-loaded','near-vertical')
WINDOWS=('cold','pre','early','late','full')
COUNTS=(15,20,15,20,200)
BIDX=ARM_NAMES.index('QDer')
MODEL_ROLES=('endpoint_start_acceleration','dynamic_observer_start_acceleration')

def window_indices(event):
    return {'cold':np.arange(15),'pre':np.arange(event-20,event),
            'early':np.arange(event,event+15),'late':np.arange(event+15,event+35),
            'full':np.arange(1,201)}

def metric(c,M,X,Y,H):
    finish=len(X)
    assert M['steps']+1==finish and finish<=201
    equivalent=(2./DT)*(X[:,2:]-backward(X[:,:2]))
    error=Y-X[:,None,2:]
    result={}
    for (key,t),count in zip(window_indices(c['event_step']).items(),COUNTS,strict=True):
        assert len(t)==count and t[0]>=0 and t[-1]<201
        if t[-1]>=finish:
            result[key]=None
            continue
        ev=np.rad2deg(error[t])
        H0=t[t>=1]
        assert len(H0)
        ref=np.rad2deg(equivalent[H0])
        pred=np.rad2deg(np.stack([H[H0,3:5],H[H0,5:7]],axis=1))
        model=pred-ref[:,None,:]
        out=dict(samples=count,model_diagnostic_samples=len(H0),
                 offline_weighted_equivalent_accel_deg_s2=ref.mean(axis=0).tolist(),
                 measurement_by_role={},model_accel_by_role={})
        for i,k in enumerate(ARM_NAMES):
            er=ev[:,i]
            if not np.isfinite(er).all():
                out['measurement_by_role'][k]=None
                continue
            mse=np.mean(er**2,axis=0)
            out['measurement_by_role'][k]=dict(mse_deg2_s2=mse.tolist(),rms_deg_s=np.sqrt(mse).tolist(),
                signed_bias_deg_s=er.mean(axis=0).tolist(),p95_abs_error_deg_s=np.quantile(abs(er),.95,axis=0).tolist())
        for i,k in enumerate(MODEL_ROLES):
            x=model[:,i]
            if not np.isfinite(x).all():
                out['model_accel_by_role'][k]=None
                continue
            out['model_accel_by_role'][k]=dict(predicted_mean_deg_s2=pred[:,i].mean(axis=0).tolist(),
                bias_deg_s2=x.mean(axis=0).tolist(),rmse_deg_s2=np.sqrt(np.mean(x*x,axis=0)).tolist(),
                sign_disagreement_rate=np.mean(np.sign(pred[:,i])!=np.sign(ref),axis=0).tolist())
        result[key]=out
    return result

def get(r,arm,w,j,field):
    v=r['windows'][w]
    if v is None or v['measurement_by_role'][arm] is None:return None
    return float(v['measurement_by_role'][arm][field][j])

def pair_stats(rows,field,w,j,base,cand,expect):
    route=sorted(set(r['route'] for r in rows))
    assert len(route)==expect and len(rows)>0,(len(route),expect)
    valid=[];missing=[]
    for r in rows:
        a=get(r,base,w,j,field);b=get(r,cand,w,j,field)
        if a is None or b is None:missing.append(r['case_id'])
        else:valid.append((r['route'],a,b))
    meta=dict(attempts=len(rows),valid=len(valid),route_clusters=len(route),metric=field,
              candidate=cand,baseline=base,missing_case_ids=missing)
    if missing:return meta|{'verdict':'indeterminate_missing_registered_window_or_nonfinite'}
    V=np.array([[np.mean([p[i] for p in valid if p[0]==n]) for i in (1,2)] for n in route])
    D=V[:,0]-V[:,1];p=float(D.mean())
    idx=np.random.default_rng(BOOT_SEED).integers(0,expect,size=(DRAWS,expect))
    Lo,Hi=np.quantile(D[idx].mean(axis=1),[.0125,.9875])
    drop=(D.sum()-D)/(expect-1)
    return meta|dict(mean_baseline=float(V[:,0].mean()),mean_candidate=float(V[:,1].mean()),
         paired_mean_benefit=p,paired_route_97p5_interval=[float(Lo),float(Hi)],positive_routes=int(np.sum(D>0)),
         negative_routes=int(np.sum(D<0)),route_benefit=dict(zip(route,D.tolist(),strict=True)),
         leave_one_route_out_min_max=[float(drop.min()),float(drop.max())])

def descriptive(rows,w):
    out=dict(attempts=len(rows),valid_windows=sum(r['windows'][w] is not None for r in rows))
    out['measurement_by_role']={};out['model_accel_by_role']={}
    for level,arms in [('measurement_by_role',ARM_NAMES),('model_accel_by_role',MODEL_ROLES)]:
        for i in arms:
            xs=[r['windows'][w][level][i] for r in rows if r['windows'][w] is not None and r['windows'][w][level][i] is not None]
            data={k:np.mean([x[k] for x in xs],axis=0).tolist() for k in xs[0]} if xs else {}
            if 'mse_deg2_s2' in data:data['rms_from_mean_mse_deg_s']=np.sqrt(data['mse_deg2_s2']).tolist()
            out[level][i]=dict(valid=len(xs),**data)
    return out

def signed(r):return r['group'] in ('tip-up','tip-down')

def primary(Y):
    focus=[r for r in Y if r['posture']=='gravity-loaded' and r['delay']==2 and signed(r)]
    assert len(focus)==96 and Counter(r['group'] for r in focus)=={'tip-up':48,'tip-down':48}
    assert set(Counter(r['route'] for r in focus).values())=={8}
    R={}
    for c in CANDIDATES:
        base=pair_stats(focus,'mse_deg2_s2','late',1,'QDer',c,12)
        cmp=pair_stats(focus,'mse_deg2_s2','late',1,BASELINES[c],c,12)
        for t in (base,cmp):
            t['passes_nonzero_and_direction_requirement']=bool(
                'paired_route_97p5_interval' in t and t['paired_route_97p5_interval'][0]>0
                and t['positive_routes']>=MIN_PRIMARY_ROUTE_DIRECTION)
        B=base.get('mean_baseline',0.)
        gain=base['paired_mean_benefit']/B if B>0 else None
        base['point_fraction_MSE_reduction']=gain
        base['passes_point_fraction_requirement']=gain is not None and gain>=PRIMARY_POINT_FRACTION
        R[c]=dict(main_QDer=base,own_model_ablation=cmp)
    return R,focus

def guards(R,Y):
    arms={}
    for candidate in CANDIDATES:
        cases=[]
        for ps,d,w in product(POSTURES,(0,2),('early','late')):
            xs=[r for r in Y if (r['posture'],r['delay'])==(ps,d) and signed(r)]
            cases.append((ps,d,w,0,'all_signed_J1',xs))
        for ps,d,g,j in product(POSTURES,(0,2),('sham0','shamL'),(0,1)):
            xs=[r for r in Y if (r['posture'],r['delay'],r['group'])==(ps,d,g)]
            cases.append((ps,d,'full',j,g,xs))
        for g in ('tip-up','tip-down'):
            xs=[r for r in Y if (r['posture'],r['delay'],r['group'])==('gravity-loaded',2,g)]
            cases.append(('gravity-loaded',2,'late',1,g,xs))
        out=[]
        for ps,d,w,j,g,rows in cases:
            n=12 if ps=='gravity-loaded' else 6
            assert len(rows)==n*(8 if g=='all_signed_J1' else 4)
            r=pair_stats(rows,'rms_deg_s',w,j,'QDer',candidate,n)
            diff=r.get('paired_mean_benefit')
            upper=-r['paired_route_97p5_interval'][0] if diff is not None else None
            out.append(dict(posture=ps,known_delay_ms=d*20,guard=g,joint=j+1,window=w,
              candidate_minus_QDer_mean=None if diff is None else -diff,
              candidate_minus_QDer_97p5_upper_rms_deg_s=upper,margin_rms_deg_s=NI_RMS_DEG_S,
              pass_NI=upper is not None and upper<=NI_RMS_DEG_S,paired_raw=r))
        assert len(out)==26
        lost=[x['case_id'] for x in Y if x['valid_samples_by_role'][candidate] != x['steps']+1 or not x['complete']]
        P=R[candidate]
        fail=sum(not q['pass_NI'] for q in out)
        arms[candidate]=dict(guards=out,fail_NI=fail,passed_NI=len(out)-fail,invalid_anywhere_case_ids=lost,physical_completion_required=True,
            candidate_eligible_for_root_review=(not lost and fail==0 and P['main_QDer']['passes_point_fraction_requirement']
               and P['main_QDer']['passes_nonzero_and_direction_requirement'] and P['own_model_ablation']['passes_nonzero_and_direction_requirement']))
    return arms

def summarize(R):
    assert len(R)==len(set(r['case_id'] for r in R))==576
    Y=sorted(R,key=lambda r:r['case_id'])
    p,crit=primary(Y)
    g=guards(p,Y)
    diagnostics=[]
    for ps,d,st,n,w in product(POSTURES,(0,2),GROUPS,('mild','stress'),WINDOWS):
        xs=[r for r in Y if (r['posture'],r['delay'],r['group'],r['noise'])==(ps,d,st,n)]
        expected=24 if ps=='gravity-loaded' else 12
        assert len(xs)==expected,(ps,d,st,n,w,len(xs))
        diagnostics.append(dict(posture=ps,known_delay_ms=d*20,stimulus=st,noise=n,window=w,**descriptive(xs,w)))
    S=dict(comparison='One exact R88 native Filter80 donor and six passive signals per physical trace; no controller actions by variants.',
       physical_cases=len(Y),complete=sum(x['complete'] for x in Y),passive_channel_count=6*len(Y),
       physical_hold_count=sum(x['steps'] for x in Y),physical_substep_count=sum(x['n_substeps'] for x in Y),
       stopped_physical_reasons=dict(Counter(x['end_reason'] for x in Y if not x['complete'])),
       groups_by_route=dict(Counter(x['route'] for x in Y)),candidate_main_plus_own_baseline=p,guards=g,eligible_candidates=[k for k in CANDIDATES if g[k]['candidate_eligible_for_root_review']],
       main_population={'posture':'gravity-loaded','delay_ms':40,'window':'late','joint':'J2','signed_cases':96,'route_clusters':12,'window_summary':descriptive(crit,'late')},
       fixed_diagnostic_by_sign={k:{w:descriptive([r for r in crit if r['group']==k],w) for w in WINDOWS} for k in ('tip-up','tip-down')},
       fixed_diagnostic_by_noise={k:descriptive([r for r in crit if r['noise']==k],'late') for k in ('mild','stress')},
       fixed_diagnostic_by_family={k:descriptive([r for r in crit if r['route_type']==k],'late') for k in sorted(set(r['route_type'] for r in crit))},
       fixed_diagnostic_cells=diagnostics,
       bootstrap=dict(seed=BOOT_SEED,draws=DRAWS,cluster='fresh route',interval='marginal 97.5% paired',point_MSE_min_fraction=PRIMARY_POINT_FRACTION,
            min_positive_primary_routes=MIN_PRIMARY_ROUTE_DIRECTION,NI_RMS_margin_deg_s=NI_RMS_DEG_S),
       initial_true_rest_donors=sum(r['true_initial_state'][2:]==[0.,0.] for r in Y),
       limitations=['Passive on identical native controlled donor paths; no exogenous intervention on motor commands.',
           'Known constant actuator delays only; no sensor delay, future reference or runtime target acceleration accessed.',
           'Fixed nominal model has zero tip mass under changed actual load.',
           'Only root may decide whether to test any future candidate; no automatic R92.'])
    A=[]
    for r in Y:
        for w in WINDOWS:
            M=r['windows'][w]
            for j in (0,1):
                row={k:r[k] for k in ('case_id','pair','route','route_type','posture','noise','group','delay','event_step','steps','complete','physical_sha')}
                row.update(window=w,joint=j+1,valid_window=(M is not None))
                if M:
                    row.update(samples=M['samples'],model_diagnostic_samples=M['model_diagnostic_samples'],
                               offline_weighted_equivalent_accel_deg_s2=M['offline_weighted_equivalent_accel_deg_s2'][j])
                    for level,arms in [('measurement_by_role',ARM_NAMES),('model_accel_by_role',MODEL_ROLES)]:
                        for k in arms:
                            a=M[level][k]
                            if a:
                                for b,v in a.items():row[k+'__'+b]=v[j]
                A.append(row)
    assert len(A)==576*5*2
    return S,A
