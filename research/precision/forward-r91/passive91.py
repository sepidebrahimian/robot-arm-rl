"""Approved causal velocity hypotheses; no new control policy or privileged test input."""
from pathlib import Path
import math,sys,hashlib
import numpy as np
P=Path(__file__).resolve().parent
W=P.parent
sys.path.insert(0,str(W/'r88'))
import sensor88 as previous
s=previous.s;q=previous.q;m=previous.m;DT=previous.DT
ARM='filter80'
RHO=math.exp(-DT/.040);ALPHA=1-RHO;DELTA=2*math.pi/4096
A=1-RHO**2;B=(1-RHO)**2
assert (DT,RHO,ALPHA,DELTA)==(.02,previous.RHO,previous.ALPHA,previous.DELTA)
MODEL=q.dynamics.load_nominal(W/'r42/pinned/configs/study.json')
assert tuple(getattr(MODEL,i) for i in ('L1','L2','m1','m2','b1','b2','g','mp'))==(.5,.5,1.,1.,.05,.05,9.81,0.)
ARM_NAMES=('native_direct_anchor','raw_backward','QDer','endpoint','kinematic_ab','dynamic_ab')
BASELINES={'endpoint':'raw_backward','dynamic_ab':'kinematic_ab'}
MODEL_FIELDS=('source_issued_index','u_assumed_j1','u_assumed_j2','endpoint_accel_j1','endpoint_accel_j2',
              'observer_accel_j1','observer_accel_j2','kinematic_innovation_j1','kinematic_innovation_j2',
              'dynamic_innovation_j1','dynamic_innovation_j2')
def bind():previous.bind()

def advance(q_now,v_now,measure,a):
    qp=q_now+DT*v_now+(.5*DT*DT)*a
    vp=v_now+DT*a
    innovation=measure-qp
    return qp+A*innovation,vp+(B/DT)*innovation,innovation

def accel(q_now,v_now,u):
    return q.dynamics.state_derivative(np.r_[q_now,v_now],u,MODEL)[2:]

def backward(x):
    R=np.zeros_like(x)
    R[1:]=(x[1:]-x[:-1])/DT
    return R

def infer(measured_quantized,issued,delay):
    """Only angles and upstream issued history; returned model telemetry is passive."""
    X=np.asarray(measured_quantized,dtype=np.float64)
    U=np.asarray(issued,dtype=np.float64)
    assert X.ndim==2 and X.shape[1]==2 and U.shape==(len(X)-1,2) and delay in (0,2)
    assert np.isfinite(X).all() and np.isfinite(U).all() and np.all(abs(U)<=q.CAP)
    n=len(X)
    out=np.full((n,5,2),np.nan)
    tele=np.full((n,len(MODEL_FIELDS)),np.nan)
    out[0]=0.;tele[0]=np.r_[-1,np.zeros(10)]
    qk=X[0].copy();qd=X[0].copy()
    out[:,0]=backward(X)
    valid=True
    for k in range(1,n):
        out[k,1]=RHO*out[k-1,1]+ALPHA*out[k,0]
        j=k-1-delay
        u=q.ZERO if j<0 else U[j]
        ae=accel(X[k-1],out[k-1,1],u)
        out[k,2]=out[k,0]+.5*DT*ae
        qk,out[k,3],rk=advance(qk,out[k-1,3],X[k],q.ZERO)
        if valid:
            with np.errstate(over='ignore',invalid='ignore'):
                ad=accel(qd,out[k-1,4],u)
                cand,v,rd=advance(qd,out[k-1,4],X[k],ad)
            valid=bool(np.all(np.isfinite(np.r_[cand,v,ad,rd])) and np.all(np.abs(v)<1000.))
            if valid:qd=cand;out[k,4]=v
            else:ad=rd=np.full(2,np.nan)
        else:ad=rd=np.full(2,np.nan)
        tele[k]=np.r_[max(-1,j),u,ae,ad,rk,rd]
    return out,tele

def observations(x,tape,issued,delay):
    native=x+tape
    angles=np.rint(native[:,:2]/DELTA)*DELTA
    assert np.max(np.abs(angles-native[:,:2]))<=DELTA/2+1e-14
    V,H=infer(angles,issued,delay)
    return native,angles,np.concatenate((native[:,None,2:],V),axis=1),H

def independent_check(c,T,n,x,tape,theta,V,H):
    observed,true=previous.measure_from_true(c,T,n,'qder')
    q.bits(x,true)
    q.bits(observed[:,:2],theta)
    q.bits(observed[:,2:],V[:,2])
    donor,other=previous.measure_from_true(c,T,n,'native')
    q.bits(true,other)
    q.bits(donor,x+tape)
    q.bits(donor[1:],T[:n,37:41])
    q.bits(donor[:,2:],V[:,0])
    d=c['delay']
    expected=np.r_[np.full(min(n,d),-1,dtype=float),np.arange(max(0,n-d),dtype=float)]
    q.bits(expected,H[1:,0])
    # Receipt read only here as audit, never in the infer() API.
    q.bits(H[1:,1:3],T[:n,17:19])
    return donor

def trajectory(c,T,n):
    _,tape,env=previous.init(c)
    X=np.concatenate((env.state[None,:],T[:n,3:7]),axis=0)
    np.testing.assert_allclose(np.r_[0.,T[:n,0]],DT*np.arange(n+1),atol=2e-13,rtol=0.)
    return X,tape[:n+1].copy()

def digest(T,E,n):
    h=hashlib.sha256()
    for a in (T[:n],E[:n]):
        f=np.ascontiguousarray(a,dtype='<f8')
        h.update(str(f.shape).encode('ascii'))
        h.update(f.tobytes(order='C'))
    return h.hexdigest()

def analytic_fixtures():
    a=previous.algebra_fixture();K=31;k=np.arange(K);t=k*DT
    v=np.array([.31,-.48]);a0=np.array([.75,-.53]);jerk=np.array([.15,-.21])
    # Endpoint numerical algebra isolated from choice of nominal dynamic model.
    pos=.22+t[:,None]*v+.5*t[:,None]**2*a0
    exact=v+t[:,None]*a0
    val=backward(pos)[1:]+DT*a0/2
    tol=3e-13
    np.testing.assert_allclose(val,exact[1:],rtol=0.,atol=tol)
    cubic=pos+(t[:,None]**3/6.)*jerk
    vv=exact+(t[:,None]**2/2.)*jerk
    acc_start=a0+t[:-1,None]*jerk
    err=vv[1:]-(backward(cubic)[1:]+DT*acc_start/2)
    np.testing.assert_allclose(err,(DT*DT/3)*np.broadcast_to(jerk,err.shape),rtol=0.,atol=tol)
    pp=.08+t[:,None]*v
    np.testing.assert_allclose(backward(pp)[1:],np.broadcast_to(v,(K-1,2)),rtol=0.,atol=tol)
    # Analytic alpha-beta poles for the a=0 model, and exact zero innovation for a known acceleration.
    F=np.array([[1-A,(1-A)*DT],[-B/DT,1-B]])
    np.testing.assert_allclose(np.poly(F),[1,-2*RHO,RHO**2],rtol=0.,atol=5e-14)
    hp,hv,rr=advance(pos[3],exact[3],pos[4],a0)
    np.testing.assert_allclose(hp,pos[4],rtol=0.,atol=tol)
    np.testing.assert_allclose(hv,exact[4],rtol=0.,atol=tol)
    np.testing.assert_allclose(rr,0.,rtol=0.,atol=tol)
    Z=np.zeros((K-1,2));obs=np.rint(pp/DELTA)*DELTA
    volt=np.c_[np.sin(t[:-1]),np.cos(t[:-1])]
    V,H=infer(obs,volt,2)
    q.bits(H[1:3,1:3],Z[:2]);q.bits(H[3:,1:3],volt[:-2])
    _,H0=infer(obs,volt,0)
    q.bits(H0[1:,1:3],volt)
    cut=13;obs2=obs.copy();obs2[cut:]+=[.02,-.05]
    U=volt.copy();U[cut-1:]*=-.34
    U0,H2=infer(obs2,U,2)
    q.bits(V[:cut],U0[:cut]);q.bits(H[:cut],H2[:cut]);assert np.any(V[cut:]!=U0[cut:])
    return dict(a,constant_velocity_max_abs_rad_s=float(np.max(abs(backward(pp)[1:]-v))),
        constant_acceleration_endpoint_max_abs_rad_s=float(np.max(abs(val-exact[1:]))),
        known_jerk_identity_max_abs_rad_s=float(np.max(abs(err-(DT*DT/3)*jerk))),
        observer_repeated_pole_rho=RHO,observer_linear_characteristic_proved=True,delay_zero_two_past_issue_verified=True,
        changed_future_angle_and_command_prefix_samples=cut,nominal_model_fixed_not_fit=True,no_data_from_active_controller_estimator=True)
