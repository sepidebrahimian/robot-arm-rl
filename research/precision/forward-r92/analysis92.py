"""Frozen R92 diagnostic scoring. Route uncertainty never treats holds as independent."""
from collections import Counter
from itertools import product
import numpy as np
from passive92 import ARM_NAMES,FACTOR_LANES,COMP,CROSS

BOOT_SEED=920237
DRAWS=65536
PRACTICAL_MSE_MARGIN=10.
MIN_ROUTES=9
ALPHA_FWER=.05
HEADROOM_FRACTION=.25
GROUPS=('sham0','shamL','tip-up','tip-down')
POSTURES=('gravity-loaded','near-vertical')
WINDOWS=('cold','pre','early','late','full')
COUNTS=(14,20,15,20,200)
CONTRASTS=('parameter_main','state_main','interaction',
           'parameter_at_estimated_state','parameter_at_true_state',
           'state_at_nominal_parameters','state_at_true_parameters')

def window_indices(event):
    return {'cold':np.arange(1,15),'pre':np.arange(event-20,event),
            'early':np.arange(event,event+15),'late':np.arange(event+15,event+35),
            'full':np.arange(1,201)}

def metric(c,M,X,Y,H,E):
    assert len(X)==M['steps']+1<=201 and np.isfinite(Y).all()
    result={}
    for (w,t),n in zip(window_indices(c['event_step']).items(),COUNTS,strict=True):
        assert len(t)==n and t[0]>=1 and t[-1]<201
        if t[-1]>=len(X):
            result[w]=None
            continue
        err=np.rad2deg(Y[t]-X[t,None,2:])
        Z=np.mean(err**2,axis=0)
        A=np.rad2deg(E[t])
        J=np.mean(A**2,axis=0)
        W=np.stack([2.*np.mean(A[:,i]*A[:,j],axis=0) for i,j in CROSS])
        p=Z[3]-Z[5];pt=Z[4]-Z[6]
        s=Z[3]-Z[4];st=Z[5]-Z[6]
        contrasts=np.stack((.5*(p+pt),.5*(s+st),p-pt,p,pt,s,st))
        delta=float(np.max(abs(J.sum(axis=0)+W.sum(axis=0)-Z[3])))
        np.testing.assert_allclose(J.sum(axis=0)+W.sum(axis=0),Z[3],rtol=2e-12,atol=2e-9)
        np.testing.assert_allclose(p-pt,s-st,rtol=2e-12,atol=2e-9)
        acc=np.rad2deg(H[t,5:].reshape(n,6,2))
        result[w]=dict(samples=n,role_MSE_deg2_s2=Z.tolist(),role_RMS_deg_s=np.sqrt(Z).tolist(),
                       role_signed_bias_deg_s=err.mean(axis=0).tolist(),
                       exact_moment_closure_abs_deg2_s2=delta,
                       diagonal_component_energies_deg2_s2=J.tolist(),signed_cross_energies_deg2_s2=W.tolist(),
                       component_signed_mean_deg_s=A.mean(axis=0).tolist(),
                       signed_contrast_deg2_s2=contrasts.tolist(),
                       mean_model_correction_deg_s=np.mean(acc,axis=0).tolist(),
                       scalar_mean_tip_kg=float(H[t,4].mean()),offline_true_mean_tip_kg=float(H[t,3].mean()))
    return result

def pair_boot(routes,values,alpha):
    x=np.array(values)
    n=len(routes)
    assert len(x)==n and len(set(routes))==n and n>=6
    i=np.random.default_rng(BOOT_SEED).integers(0,n,size=(DRAWS,n))
    lo,hi=np.quantile(x[i].mean(axis=1),[alpha/2,1-alpha/2])
    drop=(x.sum()-x)/(n-1)
    return dict(mean=float(x.mean()),interval=[float(lo),float(hi)],confidence=1.-alpha,positive_routes=int(np.sum(x>0)),
                negative_routes=int(np.sum(x<0)),route_means=dict(zip(routes,x.tolist(),strict=True)),
                leave_one_route_out_min_max=[float(drop.min()),float(drop.max())])

def descriptive(rows,w):
    good=[r['windows'][w] for r in rows if r['windows'][w] is not None]
    out={'attempts':len(rows),'valid':len(good),'omitted_missing_window_case_ids':[r['case_id'] for r in rows if r['windows'][w] is None]}
    if not good:return out
    for f in ('role_MSE_deg2_s2','role_signed_bias_deg_s','diagonal_component_energies_deg2_s2','signed_cross_energies_deg2_s2',
              'component_signed_mean_deg_s','signed_contrast_deg2_s2','mean_model_correction_deg_s','scalar_mean_tip_kg','offline_true_mean_tip_kg'):
        out[f]=np.mean([r[f] for r in good],axis=0).tolist()
    out['role_RMS_from_mean_MSE_deg_s']=np.sqrt(out['role_MSE_deg2_s2']).tolist()
    return out

def primary(rows):
    Y=sorted([r for r in rows if r['posture']=='gravity-loaded' and r['delay']==2 and r['group']=='tip-up'],
             key=lambda r:r['case_id'])
    clusters=sorted(set(r['route'] for r in Y))
    assert len(Y)==48 and len(clusters)==12 and set(Counter(r['route'] for r in Y).values())=={4}
    miss=[r['case_id'] for r in Y if r['windows']['late'] is None]
    out={}
    for i,k in enumerate(CONTRASTS):
        if miss:
            out[k]={'verdict':'indeterminate_missing_registered_window','missing_cases':miss}
            continue
        vals=[np.mean([r['windows']['late']['signed_contrast_deg2_s2'][i][1] for r in Y if r['route']==j]) for j in clusters]
        B=pair_boot(clusters,vals,ALPHA_FWER/3 if i<3 else .025)
        if i<3:
            l,h=B['interval']
            v=('material_positive' if l>PRACTICAL_MSE_MARGIN and B['positive_routes']>=MIN_ROUTES else
               'material_negative' if h<-PRACTICAL_MSE_MARGIN and B['negative_routes']>=MIN_ROUTES else 'not_material_or_unresolved')
            out[k]=B|dict(preregistered=True,verdict=v,practical_margin_deg2_s2=PRACTICAL_MSE_MARGIN)
        else:
            out[k]=B|dict(preregistered=False,verdict='descriptive_signed_conditional')
    consistency={}
    for name,pair in [('parameter',('parameter_at_estimated_state','parameter_at_true_state')),
                      ('state',('state_at_nominal_parameters','state_at_true_parameters'))]:
        if not miss:
            a,b=(out[k]['mean'] for k in pair)
            consistency[name]={'point_means':[a,b],'opposite_signs':a*b<0}
    H={}
    for noise in ('mild','stress'):
        cases=[r for r in Y if r['noise']==noise]
        assert len(cases)==24 and set(Counter(r['route'] for r in cases).values())=={2}
        if any(r['windows']['late'] is None for r in cases):
            H[noise]=dict(verdict='indeterminate_missing_registered_window');continue
        means=[]
        for j in clusters:
            V=np.mean([r['windows']['late']['role_MSE_deg2_s2'] for r in cases if r['route']==j],axis=0)
            means.append([float(V[2,1]),float(V[8,1])])
        Q,C=np.mean(means,axis=0)
        p=pair_boot(clusters,[x-y for x,y in means],.025)
        fraction=(Q-C)/Q if Q>0. else None
        H[noise]=p|dict(attempts=len(cases),QDer_MSE=float(Q),exact_condition_MSE=float(C),
                       point_fraction_reduction=float(fraction) if fraction is not None else None,
                       satisfies_conditional_headroom=bool(fraction is not None and fraction>=HEADROOM_FRACTION and p['interval'][0]>0))
    return dict(cases=48,route_clusters=12,posture='gravity-loaded',fixed_delay_ms=40,role='tip-up',window='late',joint='J2',
                aggregate=descriptive(Y,'late'),contrasts=out,conditional_sign_consistency=consistency,
                exact_headroom_vs_QDer=H,raw_angle_chain_decisive_offline_headroom_both_noise_strata=all(H[k].get('satisfies_conditional_headroom',False) for k in H))

def summarize(R):
    assert len(R)==len(set(r['case_id'] for r in R))==576
    Y=sorted(R,key=lambda r:r['case_id'])
    main=primary(Y)
    diag=[]
    for ps,d,st,n,w in product(POSTURES,(0,2),GROUPS,('mild','stress'),WINDOWS):
        xs=[r for r in Y if (r['posture'],r['delay'],r['group'],r['noise'])==(ps,d,st,n)]
        expected=24 if ps=='gravity-loaded' else 12
        assert len(xs)==expected,(ps,d,st,n,w,len(xs))
        diag.append(dict(posture=ps,known_delay_ms=d*20,stimulus=st,noise=n,window=w,**descriptive(xs,w)))
    S=dict(comparison='Passive 2×2 offline source-of-error factorial on one unchanged native Filter80 donor per case.',
       physical_cases=len(Y),complete=sum(x['complete'] for x in Y),passive_channel_count=len(ARM_NAMES)*len(Y),
       physical_hold_count=sum(x['steps'] for x in Y),physical_substep_count=sum(x['n_substeps'] for x in Y),
       stopped_physical_reasons=dict(Counter(x['end_reason'] for x in Y if not x['complete'])),
       groups_by_route=dict(Counter(x['route'] for x in Y)),primary=main,roles=ARM_NAMES,components=COMP,
       cross_order=[(COMP[i],COMP[j]) for i,j in CROSS],contrast_order=CONTRASTS,
       maximum_sample_closure_rad_s=max(r['closure_rad_s'] for r in Y),
       maximum_MSE_closure_deg2_s2=max(w['exact_moment_closure_abs_deg2_s2'] for r in Y for w in r['windows'].values() if w is not None),
       separate_signed_and_sham_G_d40={k:{w:descriptive([r for r in Y if r['posture']=='gravity-loaded' and r['delay']==2 and r['group']==k],w)
                           for w in WINDOWS} for k in GROUPS},
       primary_family_descriptive={k:descriptive([r for r in Y if r['posture']=='gravity-loaded' and r['delay']==2 and r['group']=='tip-up' and r['route_type']==k],'late')
                           for k in sorted(set(r['route_type'] for r in Y))},
       fixed_diagnostic_cells=diag,
       bootstrap=dict(seed=BOOT_SEED,draws=DRAWS,cluster='fresh route',main_confidence=1.-ALPHA_FWER/3,
           min_practical_margin_deg2_s2=PRACTICAL_MSE_MARGIN,min_direction_count=MIN_ROUTES,
           headroom_min_point_fraction=HEADROOM_FRACTION),
       limitations=['Nothing is actuated by an alternative measurement.',
          'Offline true parameter, state and exact correction are counterfactual diagnostics; no deployment implication.',
          'Truth prior state bundles true position and velocity.',
          'Noisy+rounded backward angle path exact correction is not a universal estimator bound.',
          'Same known constant actuator delays, no sensor latency or real hardware, no automatic next stage.'])
    A=[]
    for r in Y:
        for w in WINDOWS:
            M=r['windows'][w]
            for j in (0,1):
                row={k:r[k] for k in ('case_id','pair','route','route_type','posture','noise','group','delay','event_step','steps','complete','physical_sha')}
                row.update(window=w,joint=j+1,valid_window=(M is not None))
                if M:
                    row.update(samples=M['samples'],mean_shadow_tip_kg=M['scalar_mean_tip_kg'],mean_true_tip_kg=M['offline_true_mean_tip_kg'])
                    for k,v,b in zip(ARM_NAMES,M['role_MSE_deg2_s2'],M['role_signed_bias_deg_s'],strict=True):
                        row[k+'__MSE_deg2_s2']=v[j];row[k+'__signed_bias_deg_s']=b[j]
                    for k,v in zip(CONTRASTS,M['signed_contrast_deg2_s2'],strict=True):row[k+'__MSE_difference']=v[j]
                    for k,v,b in zip(COMP,M['diagonal_component_energies_deg2_s2'],M['component_signed_mean_deg_s'],strict=True):
                        row[k+'__energy']=v[j];row[k+'__signed_mean']=b[j]
                    for (i,k),v in zip(CROSS,M['signed_cross_energies_deg2_s2'],strict=True):
                        row['cross__'+COMP[i]+'__'+COMP[k]]=v[j]
                A.append(row)
    assert len(A)==576*5*2
    return S,A
