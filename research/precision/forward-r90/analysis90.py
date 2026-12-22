"""Frozen same-motion factorial metrics and paired route statistics."""
from collections import Counter,defaultdict
from itertools import product
import numpy as np
from passive90 import BITS,CODES,COMP,CROSS

BOOT_SEED=900217
DRAWS=65536
CONTRASTS=('structural_minus_acquisition_mse','net_fixed_smoothing_mse')
WINDOWS=('cold','pre','early','late','full')
COUNTS=(15,20,15,20,200)
GROUPS=('sham0','shamL','tip-up','tip-down')

def window_indices(event):
    return {'cold':np.arange(15),'pre':np.arange(event-20,event),
            'early':np.arange(event,event+15),'late':np.arange(event+15,event+35),
            'full':np.arange(1,201)}

def mobius(E):
    result=[]
    for b in BITS:
        keep=[i for i,f in enumerate(BITS) if all(x<=y for x,y in zip(f,b,strict=True))]
        total=np.sum([(((-1)**(sum(b)-sum(BITS[i])))*E[i]) for i in keep],axis=0)
        result.append(total)
    R=np.array(result)
    reconstructed=np.stack([R[[i for i,f in enumerate(BITS) if all(x<=y for x,y in zip(f,b,strict=True))]].sum(axis=0) for b in BITS])
    closure=float(np.max(abs(reconstructed-E)))
    np.testing.assert_allclose(reconstructed,E,atol=2e-9,rtol=2e-12)
    return R,closure

def metric(c,M,X,N,Y,P):
    finish=len(X)
    assert M['steps']+1==finish and finish<=201
    result={}
    for (key,t),count in zip(window_indices(c['event_step']).items(),COUNTS,strict=True):
        assert len(t)==count and t[0]>=0 and t[-1]<201
        if t[-1]>=finish:
            result[key]=None
            continue
        v=X[t,2:]
        E=np.rad2deg(Y[t]-v[:,None,:])
        A=np.rad2deg(P[t])
        Z=np.mean(E**2,axis=0)
        ZM,e0=mobius(Z)
        diagonal=np.mean(A**2,axis=0)
        cross=np.stack([2*np.mean(A[:,i]*A[:,j],axis=0) for i,j in CROSS])
        C=diagonal.sum(axis=0)+cross.sum(axis=0)
        mseclosure=float(np.max(np.abs(C-Z[7])))
        np.testing.assert_allclose(C,Z[7],atol=2e-9,rtol=2e-12)
        # Reconstruct the grouped three clean-motion terms and two acquisition terms
        # without conflating "marginal energy" and total MSE. All have same timestamps.
        a=A[:,:3].sum(axis=1)
        b=A[:,3:].sum(axis=1)
        struct=np.mean(a**2,axis=0);acq=np.mean(b**2,axis=0)
        cov=2*np.mean(a*b,axis=0)
        groupedclosure=float(np.max(abs(struct+acq+cov-Z[7])))
        np.testing.assert_allclose(struct+acq+cov,Z[7],atol=2e-9,rtol=2e-12)
        direct=np.mean(np.rad2deg(N[t,2:]-v)**2,axis=0)
        result[key]={'samples':len(t),'cell_mse_deg2_s2':Z.tolist(),'mobius_coefficients_deg2_s2':ZM.tolist(),
                     'diagonal_energies_deg2_s2':diagonal.tolist(),'signed_cross_energies_deg2_s2':cross.tolist(),
                     'structural_and_acquisition_mse_cross_deg2_s2':np.stack([struct,acq,cov]).tolist(),
                     'native_direct_velocity_mse_deg2_s2':direct.tolist(),
                     'contrast_deg2_s2':np.stack([struct-acq,Z[7]-Z[6]]).tolist(),
                     'worst_abs_second_moment_or_factorial_closure_deg2_s2':max(e0,mseclosure,groupedclosure)}
    return result

def inference(routes,values):
    assert isinstance(values,np.ndarray) and values.shape==(6,) and len(routes)==6 and len(set(routes))==6
    idx=np.random.default_rng(BOOT_SEED).integers(0,6,size=(DRAWS,6))
    lo,hi=np.quantile(values[idx].mean(axis=1),[.0125,.9875])
    pos=int(np.sum(values>0));neg=int(np.sum(values<0))
    sign='positive' if lo>0 and pos>=5 else 'negative' if hi<0 and neg>=5 else 'direction_unresolved'
    av=float(values.mean());drop=(values.sum()-values)/5
    return {'mean_deg2_s2':av,'interval_97p5_deg2_s2':[float(lo),float(hi)],'positive_routes':pos,'negative_routes':neg,'verdict':sign,
            'route_means_deg2_s2':dict(zip(routes,values.tolist(),strict=True)),
            'leave_one_route_out_min_max_deg2_s2':[float(drop.min()),float(drop.max())]}

METRIC_GROUPS=('cell_mse_deg2_s2','mobius_coefficients_deg2_s2','diagonal_energies_deg2_s2','signed_cross_energies_deg2_s2',
              'structural_and_acquisition_mse_cross_deg2_s2','native_direct_velocity_mse_deg2_s2','contrast_deg2_s2')

def aggregate(rows,w):
    if not rows:return {'attempts':0,'valid':0}
    out={};valid=[r['windows'][w] for r in rows if r['windows'][w] is not None]
    out['attempts']=len(rows);out['valid']=len(valid)
    out['all_windows_present']=len(valid)==len(rows)
    out['incomplete_event_ids']=[r['case_id'] for r in rows if r['windows'][w] is None]
    if not valid:return out
    for m in METRIC_GROUPS:
        out[m]=np.mean([k[m] for k in valid],axis=0).tolist()
    out['rms_label_note']='RMS is square root of the mean trajectory-level MSE; no hold is an independent replicate.'
    out['cell_RMS_deg_s']=np.sqrt(np.array(out['cell_mse_deg2_s2'])).tolist()
    out['native_direct_velocity_RMS_deg_s']=np.sqrt(np.array(out['native_direct_velocity_mse_deg2_s2'])).tolist()
    return out

def summarize(R):
    assert len(R)==len(set(r['case_id'] for r in R))==384
    Y=sorted(R,key=lambda r:r['case_id'])
    matched=[r for r in Y if r['posture']=='gravity-loaded' and r['delay']==2 and r['group'] in ('tip-up','tip-down')]
    route=sorted(set(r['route'] for r in matched))
    assert len(matched)==48 and len(route)==6
    assert {v for v in Counter(x['route'] for x in matched).values()}=={8}
    assert Counter(x['group'] for x in matched)=={'tip-up':24,'tip-down':24}
    primary={'window':'late','joint':'J2','posture':'gravity-loaded','known_delay_ms':40,'attempts':48,'route_clusters':6,
             'signed_tip_up_count':24,'signed_tip_down_count':24,'holdout_smoothing_time_constant_ms':40,
             'aggregate':aggregate(matched,'late'),'paired_uncertainty':{},'contrast_units':'(deg/s)^2'}
    missing=[r['case_id'] for r in matched if r['windows']['late'] is None]
    for j,key in enumerate(CONTRASTS):
        if missing:
            primary['paired_uncertainty'][key]={'verdict':'indeterminate_missing_registered_window','missing_cases':missing}
            continue
        values=np.array([np.mean([r['windows']['late']['contrast_deg2_s2'][j][1] for r in matched if r['route']==k]) for k in route])
        primary['paired_uncertainty'][key]=inference(route,values)
    primary['fixed_diagnostic_sign_breakdown']={g:aggregate([r for r in matched if r['group']==g],'late')
      for g in ('tip-up','tip-down')}
    primary['fixed_diagnostic_family_breakdown']={g:aggregate([r for r in matched if r['route_type']==g],'late')
      for g in sorted(set(r['route_type'] for r in matched))}
    primary['fixed_diagnostic_noise_breakdown']={g:aggregate([r for r in matched if r['noise']==g],'late')
      for g in ('mild','stress')}
    secondary=[]
    for ps,d,g,w in product(('gravity-loaded','near-vertical'),(0,2),GROUPS,WINDOWS):
        cell=[r for r in Y if (r['posture'],r['delay'],r['group'])==(ps,d,g)]
        assert len(cell)==24,(ps,d,g,w,len(cell))
        secondary.append(dict(posture=ps,known_delay_ms=d*20,fixed_stimulus=g,window=w,**aggregate(cell,w)))
    S=dict(comparison='One exact R88 native Filter80 donor and 8 passive signals per physical trace; no controller actions by variants.',
           n_donor_physical_cases=len(Y),n_passive_variants=8*len(Y),complete=sum(x['complete'] for x in Y),
           physical_hold_count=sum(x['steps'] for x in Y),physical_substep_count=sum(x['n_substeps'] for x in Y),
           stopped_physical_reasons=dict(Counter(x['end_reason'] for x in Y if not x['complete'])),
           variants_coded_order_N_Q_S=list(CODES),component_order=list(COMP),
           second_moment_cross_order=[[COMP[i],COMP[j]] for i,j in CROSS],
           contrast_order=list(CONTRASTS),counts_by_route=dict(Counter(x['route'] for x in Y)),
           bootstrap={'seed':BOOT_SEED,'draws':DRAWS,'cluster':'route','min_direction_count':5,'interval':'marginal 97.5% paired'},
           primary=primary,secondary=secondary,
           maximum_vector_closure_rad_s=max(x['closure_rad_s'] for x in Y),
           maximum_scalar_mse_or_factorial_closure_deg2_s2=max(t['worst_abs_second_moment_or_factorial_closure_deg2_s2']
              for row in Y for t in row['windows'].values() if t is not None),
           limitations=['Offline one-donor intervention, not closed-loop correction.',
                        'One matched simulated tape/noise model, not physical hardware.',
                        'Finite backward difference includes discretization and phase lag, not separately identified by this experiment.',
                        'First-state oracle initialization is an algebraic reference only.',
                        'Neither DDPG training nor tuning nor promotion. Stop at this stage.'])
    A=[]
    for r in Y:
        for window,x in r['windows'].items():
            for joint in range(2):
                out={k:r[k] for k in ('case_id','pair','route','route_type','posture','noise','group','delay','event_step','steps','complete','physical_sha')}
                out.update(window=window,joint=joint+1,valid=(x is not None))
                if x:
                    for case,layer in zip(CODES,x['cell_mse_deg2_s2'],strict=True):out['mse_'+case]=layer[joint]
                    for case,layer in zip(CODES,x['mobius_coefficients_deg2_s2'],strict=True):out['factorial_'+case]=layer[joint]
                    for case,layer in zip(COMP,x['diagonal_energies_deg2_s2'],strict=True):out['term_mse_'+case]=layer[joint]
                    for (i,j),layer in zip(CROSS,x['signed_cross_energies_deg2_s2'],strict=True):out['cross_'+COMP[i]+'__'+COMP[j]]=layer[joint]
                    for name,layer in zip(('structural_mse','acquisition_mse','signed_cross_mse'),x['structural_and_acquisition_mse_cross_deg2_s2'],strict=True):out[name]=layer[joint]
                    for name,layer in zip(CONTRASTS,x['contrast_deg2_s2'],strict=True):out[name]=layer[joint]
                    out.update(native_direct_velocity_mse=x['native_direct_velocity_mse_deg2_s2'][joint],samples=x['samples'])
                A.append(out)
    assert len(A)==384*5*2
    return S,A
