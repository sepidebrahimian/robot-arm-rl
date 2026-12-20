"""Reproduce the preregistered simulation-only friction excitation diagnostic."""
from pathlib import Path
import numpy as np
import csv, json, hashlib, sys, argparse
from dataclasses import replace
from robot_arm_rl.dynamics import load_nominal, model_terms

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/'protocol.json').read_text())
NOMINAL_B=np.full(2,.05)

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def basis(period, t, k):
    ph=t[:,None]*2*np.pi*np.arange(1,k+1)[None,:]/period
    w=2*np.pi*np.arange(1,k+1)/period
    q=np.column_stack([np.sin(ph),np.cos(ph)])
    v=np.column_stack([w*np.cos(ph),-w*np.sin(ph)])
    a=np.column_stack([-w*w*np.sin(ph),-w*w*np.cos(ph)])
    return q,v,a

def reg(v):
    x=np.zeros((len(v),2,4))
    x[:,0,0]=v[:,0];x[:,1,2]=v[:,1]
    y=np.tanh(v/P['smooth_coulomb_speed_rad_s'])
    x[:,0,1]=y[:,0];x[:,1,3]=y[:,1]
    return x.reshape(-1,4)

def draw(r,b):
    nq,nv,na=b
    k=P['harmonics']
    for _ in range(4096):
        w=r.normal(size=(2*k,2))/np.tile(np.arange(1,k+1),2)[:,None]**1.5
        w*=P['matched_peak_speed_rad_s']/np.max(abs(nv@w),axis=0)
        q,v,a=nq@w,nv@w,na@w
        amp=np.max(abs(q),axis=0)
        if np.max(amp)<=P['max_dev_rad'] and np.max(abs(a))<=P['max_acc_rad_s2']:
            stats=np.array([amp,np.max(abs(v),axis=0),np.max(abs(a),axis=0),np.sqrt(np.mean(v*v,axis=0)),np.sqrt(np.mean(a*a,axis=0))])
            return w,stats
    raise RuntimeError('No candidate within frozen constraints')

def compatible(s,a):
    diff=abs(s-a)
    return bool(np.all(diff[[0,3,4]]<=np.array([P['match_amp_delta_rad'],P['match_rms_speed_delta'],P['match_rms_acc_delta']])[:,None]))

def conditions(x):
    s1=np.linalg.svd(x,compute_uv=False)
    s2=np.linalg.svd(x/np.linalg.norm(x,axis=0),compute_uv=False)
    return float(s2[0]/s2[-1]),float(s1[-1])

def platform_base(b,w,p):
    q,v,a=b
    q=q@w+P['angle_center_rad'];v=v@w;a=a@w
    base=np.array([M@ad+c+g for (M,c,g,_),ad in zip((model_terms(qi,vi,p) for qi,vi in zip(q,v)),a)])
    return base,q,v,a

def fixed_test_oracle(a,b,c,fitx):
    assert np.max(np.abs(fitx@np.linalg.lstsq(fitx,fitx@c,rcond=None)[0]-fitx@c))<1e-12
    p=replace(a,b1=NOMINAL_B[0],b2=NOMINAL_B[1])
    q,v=b
    native=np.array([model_terms(qi,vi,p)[3] for qi,vi in zip(q,v)]).ravel()
    np.testing.assert_allclose(fitx@c,native,rtol=0,atol=1e-13)
    np.testing.assert_allclose(np.linalg.lstsq(fitx,native,rcond=None)[0],c,rtol=0,atol=1e-12)

def writecsv(p, rows, columns):
    with p.open('w',newline='') as f:w=csv.writer(f); w.writerow(columns);w.writerows(rows)

def experiment(dest,cfg,design_only):
    dest.mkdir(exist_ok=False,parents=True)
    t=np.arange(0,P['period_s'],P['dt_s']);dense=np.arange(0,P['period_s'],.002)
    assert len(t)==200 and len(dense)==2000
    b=basis(P['period_s'],t,P['harmonics']);bd=basis(P['period_s'],dense,P['harmonics'])
    p=load_nominal(cfg)
    nominal=replace(p,b1=0.,b2=0.)
    lo,hi=np.array(P['theta_lower']),np.array(P['theta_upper'])
    source=np.random.default_rng(P['selection_seed'])
    tests=np.random.default_rng(P['test_seed'])
    held=np.random.default_rng(P['holdout_trace_seed'])
    metrics=[];rows=[];cases=[];arrs={}; design=[]; torque_max=[]; drift_max=0.
    fixed=np.array([.05,0,.05,0])
    for n in range(P['n_pairs']):
        pool=[]
        for _ in range(P['candidate_count_per_pair']):
            w,stat=draw(source,bd);x=reg(b[1]@w);pool.append((conditions(x)[0],w,stat))
        anchor=pool[0]
        viable=[(i,o) for i,o in enumerate(pool) if compatible(o[2],anchor[2])]
        opt_idx,opt=min(viable,key=lambda z:(z[1][0],z[0]))
        assert opt[0]<=anchor[0]+1e-12
        if n==0:assert len(viable)>1,'No matching alternatives'
        for method,(_,w,stat) in zip(('random','optimized'),(anchor,opt)):
            base,q,v,a=platform_base(b,w,nominal);x=reg(v)
            fixed_test_oracle(p,(q,v),fixed,x)
            base_dense,_,vd,_=platform_base(bd,w,nominal)
            xd=reg(vd)
            tp=np.maximum(np.abs(base_dense+(xd@lo).reshape(-1,2)),np.abs(base_dense+(xd@hi).reshape(-1,2)))
            max_tau=tp.max(axis=0)
            assert np.all(max_tau<=[20,8]), ('torque limit',n,method,max_tau)
            cond,smin=conditions(x)
            design.append([n,method,cond,smin,len(viable),opt_idx if method=='optimized' else 0,*stat.ravel(),*max_tau])
            torque_max.append(max_tau)
            arrs[f'{n}_{method}_coef']=w
            arrs[f'{n}_{method}_trace']=np.column_stack([t,q,v,a,base])
            if not design_only:cases.append((n,method,base,x))
    writecsv(dest/'design.csv',design,['pair','method','normalized_cond','raw_sigma_min','eligible_count','candidate_index','excursion1_rad','excursion2_rad','peak_speed1_rad_s','peak_speed2_rad_s','peak_acc1_rad_s2','peak_acc2_rad_s2','rms_speed1_rad_s','rms_speed2_rad_s','rms_acc1_rad_s2','rms_acc2_rad_s2','max_torque1_nm','max_torque2_nm'])
    np.savez_compressed(dest/'design_trace.npz',**arrs)
    if design_only:return
    cache={}
    for n,method,base,x in cases:
        if n not in cache:
            samples=[]
            for j in range(P['eval_draws_per_pair']):
                theta=tests.uniform(lo,hi);e=tests.normal(size=x.shape[0])
                wh,_=draw(held,bd);ho=reg(b[1]@wh)
                arrs[f'{n}_{j}_holdout_coef']=wh
                samples.append((theta,e,ho))
            cache[n]=samples
        for j,(theta,e,ho) in enumerate(cache[n]):
            friction=x@theta
            full=base.ravel()+friction
            residual=full-base.ravel()
            drift_max=max(drift_max,float(np.max(abs(residual-friction))))
            for noise in P['noise_levels_nm']:
                y=residual+noise*e
                fit=np.linalg.lstsq(x,y,rcond=None)[0]
                parm=float(np.sqrt(np.mean(((fit-theta)/(hi-lo))**2)))
                pred=float(np.sqrt(np.mean((ho@(fit-theta))**2)))
                if noise==0:assert parm<1e-10 and pred<1e-10
                rows.append([n,method,j,noise,parm,pred,*theta,*fit])
    writecsv(dest/'heldout_recovery.csv',rows,['pair','method','draw','noise_sd_nm','normalized_parameter_rmse','holdout_torque_rmse_nm','b1_true','fc1_true','b2_true','fc2_true','b1_est','fc1_est','b2_est','fc2_est'])
    np.savez_compressed(dest/'all_traces.npz',**arrs)
    r,o=(np.array([z[2] for z in design if z[1]==m]) for m in ('random','optimized'))
    sr,so=(np.array([z[3] for z in design if z[1]==m]) for m in ('random','optimized'))
    out={'pairs':len(r),'paired_condition_median_reduction_pct':float(np.median(100*(1-o/r))), 'condition_count_improved':int(sum(o<r-1e-12)), 'condition_median':dict(random=float(np.median(r)),optimized=float(np.median(o))), 'sigma_min_median':dict(random=float(np.median(sr)),optimized=float(np.median(so))), 'peak_torque_nm':np.max(torque_max,axis=0).tolist(),'oracle_roundoff_max_nm':drift_max,'orthogonal_rng_patient':False,'protocol_sha256':digest(HERE/'protocol.json'),'frozen_dynamics_sha256':digest(cfg.parent.parent/'src/robot_arm_rl/dynamics.py'),'recovery':{}}
    del out['orthogonal_rng_patient']
    for heat in P['noise_levels_nm']:
        rec={}
        for j,key in ((4,'parameter_rmse_norm'),(5,'holdout_torque_rmse_nm')):
            rs,os=[np.array([np.mean([z[j] for z in rows if z[0]==n and z[1]==m and z[3]==heat]) for n in range(len(r))]) for m in ('random','optimized')]
            rec[key]={'random_median_pair_mean':float(np.median(rs)),'optimized_median_pair_mean':float(np.median(os)),'median_paired_reduction_pct':float(np.median(100*(1-os/rs))) if heat>0 else None,'pairs_improved':int(sum(os<rs))}
        out['recovery'][str(heat)]=rec
    (dest/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--config',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--design-only',action='store_true');s=a.parse_args()
    experiment(s.out,s.config,s.design_only)
