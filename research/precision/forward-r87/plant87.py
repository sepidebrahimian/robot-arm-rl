"""R86 policies untouched; only an out-of-controller plant perturbation."""
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict,replace
from pathlib import Path
import sys
import numpy as np
P=Path(__file__).resolve().parent
W=P.parent
sys.path.insert(0,str(W/'r86'))
import controller86 as s
import bank87 as b87
b=s.b; q=s.q; m=s.m
ARMS=s.ARMS[:4]
EXP=ContextVar('r87_alien_plant_input',default=None)
COL=('true_mp_kg','external_1_Nm','external_2_Nm','net_joint_1_Nm','net_joint_2_Nm','physical_substeps')

def mp(c,k):
    n=k-c['event_step'];m=c['before']
    if n<0 or c['stimulus'] in ('sham','pulse'):return m
    if c['stimulus']=='step':return c['after']
    assert c['stimulus']=='ramp'
    if n>=b87.RAMP_HOLDS-1:return c['after']
    return m+(c['after']-m)*(n+1)/b87.RAMP_HOLDS

def pulse(c,k):
    if c['stimulus']=='pulse' and c['event_step']<=k<c['event_step']+b87.PULSE_HOLDS:
        return np.array([0.,c['pulse_torque_J2_Nm']],dtype=np.float64)
    return q.ZERO

def downstream(z,u,p,dt):
    ex=EXP.get(); h=q.ACTIVE.get()
    if ex is None or h is None:return q.integrate(z,u,p,dt)
    assert h.in_tick and dt==q.H and (h.env is not None)
    if h.u is None:
        k=h.rx.k
        external=pulse(ex['c'],k)
    else:
        k=h.rx.k-1
        external=ex['current_external']
    if h.u is None:ex['current_external']=external
    assert p.mp==mp(ex['c'],k)
    if not external[1]:
        out=q.integrate(z,u,p,dt)
    else:
        # Exact frozen R82 packet metering; modify only the joint torque passed
        # to RK after delivery is determined. Recorded arrived motor torque is
        # still y, not net. q.RK itself and every forecaster remain unchanged.
        if h.u is None:
            h.u=u;h.rxrow=h.rx.issue(u,h.schedule[h.rx.k])
        else:assert h.u is u
        y,j,n,reject,hold=h.rxrow
        out=q.RK(z,y+external,p,dt)
        h.rows.append((dt,u[0],u[1],y[0],y[1],j,n,reject,hold))
    y=h.rxrow[0]
    net=y+external if external[1] else y
    ex['substeps'].append((k,p.mp,*external,*net))
    return out

@contextmanager
def plant_scope(c):
    assert q.plant_env.rk4_step is q.integrate and q.dynamics.rk4_step is q.RK
    data={'c':c,'substeps':[],'current_external':q.ZERO}
    tok=EXP.set(data);q.plant_env.rk4_step=downstream
    try:yield data
    finally:
        q.plant_env.rk4_step=q.integrate;EXP.reset(tok)
def bind():
    # r54.calibrate uses its own fixed calibration trajectory already.
    s.bind()
def run(c,cal,arm):
    ref=s.r85.Path81(c['route'])
    tape=b.r49.tape(c['test_seed'],c['noise'])
    e=q.ENV(b.r49.CFG)
    z=b.r60.r54.start(c,ref)
    e.reset(options=dict(physical_params=b.r49.phys(c),reference=ref,state=z,case_id=c['id']))
    d=c['delay'];ds=(d,)*200
    ctr=s.Causal(ref,e.state+tape[0],cal,d,arm)
    X=[]
    with plant_scope(c) as ledger, q.observe(ds) as meter:
        for k in range(200):
            t=e.time_s
            a,info=ctr.issue(k,t)
            ctr.seal_preview(k,np.clip(np.asarray(a,dtype=np.float64),-1.,1.)*s.CAP)
            mk=mp(c,k)
            if mk!=e.plant.mp:
                e.plant=replace(e.plant,mp=mk);e._physical_info=asdict(e.plant)
            _,_,term,trunc,I=e.step(a)
            u=I['torque_nm']
            y=e.state+tape[k+1]
            pred=ctr.ingest(k,u,y)
            X.append([k,I['time_s'],I['time_s']-t,*I['q_error_rad'],*I['state_after'],*u,*info,*pred.ravel(),*y])
            if term or trunc:break
    R=np.array(X,float);n=len(R);assert R.shape==(n,35)
    dU=R[:,9:11];dT=R[:,2]
    actual,rx,sizes=q.custody(meter,dU,dT)
    phys=np.c_[R[:,1],R[:,3:9],dU,dT,R[:,11:18],actual,rx,sizes,ds[:n],R[:,19:],R[:,18],
               [i-int(j) if j>=0 else -1 for i,j in enumerate(rx[:,0])]]
    T=np.full((200,len(m.COL)),np.nan); T[:n]=phys
    V=np.full((200,len(s.A_COL)),np.nan); V[:n]=ctr.tele
    Xs=np.asarray(ledger['substeps'])
    starts=np.r_[0,np.cumsum(sizes)[:-1]]
    assert len(Xs)==sum(sizes)
    assert np.array_equal(Xs[:,0],np.repeat(np.arange(n),sizes))
    E=np.full((200,len(COL)),np.nan); E[:n]=np.c_[Xs[starts,1:],sizes]
    q.bits(Xs[:,1:],np.repeat(E[:n,:5],sizes,axis=0))
    M=dict(arm=arm,case_id=c['id'],pair=c['pair'],route=c['route']['family'],route_type=c['route']['kind'],
            posture=c['route']['posture'],noise=c['noise'],group=c['group'],stream=c['stream'],
            steps=n,complete=bool(trunc and not term and n==200),end_reason=I['end_reason'],n_substeps=int(sizes.sum()),
            delay=d,event_step=c['event_step'],stimulus=c['stimulus'],direction=c['direction'],privileged_current_parameters=False)
    return M,T,V,E

def audit_plant(c,M,T,V,E):
    n=s.validate(c,M,T,V)
    assert E.shape==(200,len(COL)) and np.isnan(E[n:]).all()
    np.testing.assert_array_equal(E[:n,-1],T[:n,23])
    e0=c['event_step']
    C=np.stack([pulse(c,k) for k in range(n)])
    expected=[mp(c,k) for k in range(n)]
    q.bits(E[:n,0],expected)
    q.bits(C,E[:n,1:3])
    q.bits(np.where(C[:,1:2]!=0.,T[:n,17:19]+C,T[:n,17:19]),E[:n,3:5])
    if c['stimulus']=='pulse':
        assert c['before']==c['after'] and np.all(E[:n,0]==c['before'])
        assert np.count_nonzero(E[:n,2])==max(0,min(n-e0,b87.PULSE_HOLDS))
        assert np.all(E[:n,1]==0.)
    else:
        assert np.all(E[:n,1:3]==0.)
        if c['stimulus']=='sham':assert c['before']==c['after'] and np.all(E[:n,0]==c['before'])
    # Independent state proof for selected late/pre-onset/edge holds. Use the
    # actual fixed-queue delivered torque plus strictly offline plant inputs,
    # never the estimator internals or wrapped simulation integrator.
    selected=(1,e0-1,e0,e0+1,e0+4,e0+5,e0+24,e0+49,e0+50,197)
    checked=0
    for k in sorted(set(k for k in selected if k<n)):
        z=T[k-1,3:7].copy()
        p=replace(b.r49.phys(c),mp=expected[k])
        u=T[k,17:19]+C[k] if C[k,1] else T[k,17:19]
        for _ in range(int(T[k,23])):z=q.RK(z,u,p,q.H);checked+=1
        q.bits(z,T[k,3:7])
    return n,checked

