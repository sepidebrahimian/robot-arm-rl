"""R83 alternatives are read-only forecasts. Actual commands come from pristine R82 fixed mode."""
from pathlib import Path
import math
import sys
import numpy as np

P=Path(__file__).resolve().parent; W=P.parent
sys.path.insert(0,str(W/'r82'))
import launch_r82            # pinned archive and original scalar-module alias; not a new controller
import ctrl82 as m
import queue82 as q
import plan82 as p
from bank81 import Path81

b=m.b; rc=m.rc; orig=m.orig; DT=q.DT; CAP=q.CAP; B=b.r65
GAINS=tuple(p.GRID[p.WEAK][:3])
BASECOL=('prefix_time_s','prefix_yq1_rad','prefix_yq2_rad','prefix_yv1_rad_s','prefix_yv2_rad_s',
         'm1_est_kg','m2_est_kg','b1_est','b2_est','mp_est_kg','miss1_Nm','miss2_Nm',
         'insert_u1_Nm','insert_u2_Nm','origin_hold0','origin_hold1',
         'u1_hold0_Nm','u2_hold0_Nm','u1_hold1_Nm','u2_hold1_Nm')
FCOL=BASECOL+tuple(f'{v}_{x}' for v in ('nominal','carry') for x in ('q1_rad','q2_rad','v1_rad_s','v2_rad_s'))
OLD=m.known.route
def native_ref(r):
    return Path81(r) if isinstance(r,dict) and r.get('family','').startswith('r83-') else OLD(r)
def bind():
    q.install();b.r60.ref_of=native_ref;b.r58.ref_of=native_ref

def xyz(s):
    return [s.m1,s.m2,s.b1,s.b2,s.mp]
def roll_forecast(y,U,plant,tau_hat):
    """Unmodelled positive resisting torque subtracts from equivalent nominal input; no plant command is changed."""
    v=y.copy()
    if not len(U):return v
    zero=not np.any(tau_hat!=0.)
    for u in U:
        v=q.RK(v,u if zero else u-tau_hat,plant,DT)
    return v

def initial(c,ref):
    # Recreate the initial sensor sample exactly as the pristine R82 entry; no hidden plant state is exposed to shadow.
    e=q.ENV(b.r49.CFG)
    e.reset(options=dict(physical_params=b.r49.phys(c),reference=ref,state=b.r60.r54.start(c,ref),case_id=c['id']))
    return e.state+b.r49.tape(c['test_seed'],c['noise'])[0]

def extract(c,F,trace,n,stop=None):
    """Replay policy on observed prefix only; neither forecast interacts with simulation control."""
    d=c['delay']
    ref=Path81(c['route'])
    ctr=m.Blind(ref,initial(c,ref),F,*GAINS,d)
    assert len(ctr.lanes)==1 and B.WG==5
    R=[];count=0
    for k in range(n if stop is None else stop):
        x=ctr.y[-1];lane=ctr.lanes[d];q0=lane.est.physical()
        missing=B.missing(ctr.y,lane.assumed,q0)
        idx=list(range(k-d,k));assert len(idx)==d and all(i<k for i in idx)
        history=[ctr.assumed_input(j).copy() for j in idx]
        base=roll_forecast(x,history,q0,q.ZERO)
        candidate=roll_forecast(x,history,q0,missing)
        if not d or not np.any(missing):q.bits(base,candidate)
        # Match the exact horizon/queue/original policy independently before looking at y[k+1].
        t=0. if k==0 else trace[k-1,0]
        cmd=ctr.issue(k,t)[0]
        A=m.safe_command(ctr.ctl,q0,base,ref.at(t+d*DT),missing,ctr.gain)
        q.bits(A,cmd)
        u=np.clip(cmd,-1.,1.)*CAP
        q.bits(u,trace[k,7:9])
        row=[t,*x,*xyz(q0),*missing,*u,*(idx+[-999]*(2-d)),
             *np.concatenate(history+[np.full(2,np.nan)]*(2-d)),*base,*candidate]
        assert len(row)==len(FCOL)
        R.append(row)
        ctr.seal_preview(k,u)
        ctr.ingest(k,trace[k,7:9],trace[k,37:41].copy())
        count+=1
    return np.asarray(R,dtype=float),count

def subject(c,F):
    d=c['delay']
    name='r82-fixed-known-'+str(d)
    R,tr=m.drive(c,F,{'name':name,'mode':'fixed','values':[ *GAINS,d]})
    assert R['only_upstream_torque_and_measurement_inference'] and not R['privileged_applied_receipt']
    S,h=extract(c,F,tr,int(R['steps']))
    assert h==R['steps'] and np.isfinite(S[:,20:28]).all()
    Q=np.full((200,len(FCOL)),np.nan);Q[:h]=S
    return {'id':c['id'],'pair':c['pair'],'delay':d,'group':c['group'],'route':c['route']['family'],'route_type':c['route']['kind'],
            'posture':c['route']['posture'],'noise':c['noise'],'event_step':c['event_step'],'n':h,'complete':R['complete'],
            'end_reason':R['end_reason'],'n_substeps':R['n_substeps'],'exact_replayed_command_rows':h},tr,Q

def sign_fixtures():
    c={'nuisance':[1.01,1.04,.045,.047],'before':0.}
    phys=b.r49.phys(c)
    z=np.array([-.87,1.10,.09,-.07])
    histories=[np.array([.92,.17]),np.array([.87,.21]),np.array([.77,.23]),np.array([.68,.22]),np.array([.62,.24])]
    future=[np.array([.58,.27]),np.array([.52,.23])]
    wlist=[np.array([.19,-.24]),np.array([-.24,.29])]
    advance=lambda x,u,p: _fine_advance(x,u,p)
    evidence=[]
    for w in wlist:
        yy=[z.copy()]
        for u in histories:yy.append(advance(yy[-1],u-w,phys))
        est=B.missing(yy,histories,phys)
        assert np.all(np.sign(est)==np.sign(w)),(w,est)
        assert np.max(abs(est-w))<.035,(w,est)
        for h in (0,1,2):
            K=future[:h];tar=yy[-1].copy()
            for u in K:tar=advance(tar,u-w,phys)
            base=roll_forecast(yy[-1],K,phys,q.ZERO);car=roll_forecast(yy[-1],K,phys,est)
            if not h:q.bits(car,base)
            else:assert abs(car[1]-tar[1]) < .30*abs(base[1]-tar[1]),(w,h,car,base,tar)
            zz=roll_forecast(yy[-1],K,phys,np.array([0.,-0.]));q.bits(zz,base)
            evidence.append(dict(added_resisting_torque_Nm=w.tolist(),causal_observer_torque_Nm=est.tolist(),delay_steps=h,
                abs_elbow_nominal_deg=float(np.rad2deg(abs(base[1]-tar[1]))),
                abs_elbow_with_existing_deficit_deg=float(np.rad2deg(abs(car[1]-tar[1])))))
    return evidence

def _fine_advance(z,u,p):
    x=z.copy()
    for _ in range(10):x=q.RK(x,u,p,.002)
    return x
