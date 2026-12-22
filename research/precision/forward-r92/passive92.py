"""Diagnostic-only 2×2 oracle analysis on the unchanged native donor motion."""
from pathlib import Path
from itertools import combinations
import sys
import numpy as np
P=Path(__file__).resolve().parent
W=P.parent
sys.path.insert(0,str(W/'r91'))
import passive91 as z
previous=z.previous;s=z.s;q=z.q;m=z.m;DT=z.DT;ARM=z.ARM
MODEL=z.MODEL
RHO=z.RHO;ALPHA=z.ALPHA;DELTA=z.DELTA
ARM_NAMES=('native_direct_anchor','raw_noisy_rounded_BD','QDer','NE','NT','PE','PT','scalar_shadow',
           'exact_noisy_rounded','exact_clean','exact_noise_only','exact_round_only')
FACTOR_LANES=('NE','NT','PE','PT')
COMP=('angle_noise','noisy_round_residual','ideal_state_param_half_step_remainder',
      'nominal_param_at_truth_state','estimated_state_at_truth_params','param_state_correction_interaction')
CROSS=tuple(combinations(range(6),2))
FIELDS=('source_issued_index','u_assumed_j1','u_assumed_j2','true_hold_start_tip_kg_offline','scalar_past_only_tip_kg',
        'c_NE_j1','c_NE_j2','c_NT_j1','c_NT_j2','c_PE_j1','c_PE_j2','c_PT_j1','c_PT_j2','c_shadow_j1','c_shadow_j2',
        'exact_endpoint_correction_j1','exact_endpoint_correction_j2')
bind=z.bind
backward=z.backward
trajectory=z.trajectory
digest=z.digest

def acc(qx,vx,u,p):
    return q.dynamics.state_derivative(np.r_[qx,vx],u,p)[2:]

def observed_only(theta,issued,d):
    assert d in (0,2) and len(issued)==len(theta)-1
    n=len(theta);B=backward(theta);V=np.zeros_like(B)
    for k in range(1,n):V[k]=RHO*V[k-1]+ALPHA*B[k]
    U=np.concatenate((np.zeros((min(d,len(issued)),2)),issued[:max(0,len(issued)-d)]),axis=0)
    assert U.shape==issued.shape
    # Native original scalar estimator construction; nominal nuisance and independent observed inputs only.
    shadow=s.r50.Scalar(s.b.r49.Memory(np.r_[theta[0],V[0]]))
    assert tuple(shadow.locked)==(1.,1.,.05,.05)
    assert s.r50.FORGET==.88 and shadow.est.w==5
    PN=np.zeros(n);N=np.zeros_like(B);J=np.zeros_like(B)
    for k in range(1,n):
        prev=k-1
        p=shadow.physical()
        PN[k]=p.mp
        N[k]=.5*DT*acc(theta[prev],V[prev],U[prev],MODEL)
        J[k]=.5*DT*acc(theta[prev],V[prev],U[prev],p)
        shadow.push(U[prev],np.r_[theta[k],V[k]])
    return B,V,U,N,J,PN

def measurements(c,X,tape,issued,params=None):
    """Call only after donor returns. Oracle fields cross no online function boundaries."""
    native=X+tape
    theta=(np.rint(native[:,:2]/DELTA)*DELTA)
    assert np.max(np.abs(theta-native[:,:2]))<=DELTA/2+1e-14
    d=c['delay'];event=c['event_step'];B,V,U,NE,sc,PN=observed_only(theta,issued,d)
    n=len(X)
    before=s.b.r49.phys(c) if params is None else params[0]
    after=s.change(before,c) if params is None else params[1]
    NT=np.zeros_like(B);PE=np.zeros_like(B);PT=np.zeros_like(B);Ptrue=np.zeros(n)
    for k in range(1,n):
        prev=k-1
        p_star=before if prev<event else after
        Ptrue[k]=p_star.mp
        NT[k]=.5*DT*acc(X[prev,:2],X[prev,2:],U[prev],MODEL)
        PE[k]=.5*DT*acc(theta[prev],V[prev],U[prev],p_star)
        PT[k]=.5*DT*acc(X[prev,:2],X[prev,2:],U[prev],p_star)
    qx=X[:,:2];noise=tape[:,:2];vx=X[:,2:]
    clean_B=backward(qx)
    e_noise=backward(noise);e_round=backward(theta-native[:,:2])
    exact=vx-clean_B;exact[0]=0.
    Y=np.stack((native[:,2:],B,V,B+NE,B+NT,B+PE,B+PT,B+sc,B+exact,clean_B+exact,
          backward(native[:,:2])+exact,backward(np.rint(qx/DELTA)*DELTA)+exact),axis=1)
    H=np.zeros((n,len(FIELDS)));H[:,0]=-1
    H[1:,0]=np.maximum(-1,np.arange(n-1)-d)
    H[1:,1:3]=U
    H[:,3]=Ptrue;H[:,4]=PN;H[:,5:]=np.concatenate((NE,NT,PE,PT,sc,exact),axis=1)
    E=np.stack((e_noise,e_round,PT-exact,NT-PT,PE-PT,NE-NT-PE+PT),axis=1)
    v=Y[:,3]-vx
    e_exact=Y[:,8]-vx
    err=float(max(np.max(abs(v[1:]-E[1:].sum(axis=1))),np.max(abs(e_exact[1:]-E[1:,:2].sum(axis=1))),
                  np.max(abs(Y[1:,9]-vx[1:])))) if n>1 else 0.
    assert err<2e-12,err
    return native,theta,Y,H,E,err

def independent_check(c,T,n,X,tape,theta,Y,H):
    observed,true=previous.measure_from_true(c,T,n,'qder')
    q.bits(X,true);q.bits(observed[:,:2],theta);q.bits(observed[:,2:],Y[:,2])
    donor,other=previous.measure_from_true(c,T,n,'native')
    q.bits(true,other);q.bits(donor,X+tape);q.bits(donor[1:],T[:n,37:41]);q.bits(donor[:,2:],Y[:,0])
    d=c['delay']
    expected=np.r_[np.full(min(n,d),-1,dtype=float),np.arange(max(0,n-d),dtype=float)]
    q.bits(expected,H[1:,0]);q.bits(H[1:,1:3],T[:n,17:19])
    # Original, independently implemented R91 produces exactly the NE and same raw/QDer lanes.
    V,Q=z.infer(theta,T[:n,7:9].copy(),d)
    q.bits(V[:,:3],Y[:,1:4])
    q.bits(Q[1:,:3],H[1:,:3])
    return donor

def analytic_fixtures():
    a=z.analytic_fixtures()
    k=np.arange(21);t=k*DT
    v=np.array([.31,-.48]);a0=np.array([.75,-.53]);jerk=np.array([.15,-.21])
    pos=.22+t[:,None]*v+.5*t[:,None]**2*a0+(t[:,None]**3/6.)*jerk
    vv=v+t[:,None]*a0+(t[:,None]**2/2.)*jerk
    b=backward(pos)[1:]
    exact=vv[1:]-b
    err=exact-(DT*.5)*(a0+t[:-1,None]*jerk)
    tol=3e-13
    np.testing.assert_allclose(err,(DT*DT/3)*np.broadcast_to(jerk,err.shape),rtol=0.,atol=tol)
    positive=s.b.r49.PhysicalParams(.5,.5,1.10,.99,.049,.051,9.81,.26)
    before=s.b.r49.PhysicalParams(.5,.5,1.10,.99,.049,.051,9.81,0.)
    X=np.c_[pos,vv];T=np.zeros_like(X);U=np.c_[np.sin(t[:-1]),np.cos(t[:-1])]
    c={'delay':2,'event_step':8}
    _,theta,Y,H,E,e=measurements(c,X,T,U,params=(before,positive))
    q.bits(H[1:9,3],np.zeros(8));q.bits(H[9:,3],np.full(12,.26))
    x2=X.copy();t2=T.copy();u2=U.copy();x2[12:]+=[.02,-.05,13.,-11.]
    t2[12:]+=[.04,-.01,2.,-3.];u2[11:]*=-.45
    _,_,C,G,K,f=measurements(c,x2,t2,u2,params=(before,positive))
    q.bits(Y[:12],C[:12]);q.bits(H[:12],G[:12]);q.bits(E[:12],K[:12]);assert np.any(Y[12:]!=C[12:])
    # Direct velocity noise is never consumed by any of the encoder-only/true offline comparisons.
    v2=T.copy();v2[:,2:]+=[10.,-9.]
    _,_,O,B,F,h=measurements(c,X,v2,U,params=(before,positive))
    q.bits(Y[:,1:],O[:,1:]);q.bits(H,B);q.bits(E,F)
    return dict(a,exact_endpoint_jerk_identity_max_abs_rad_s=float(np.max(abs(err-(DT*DT/3)*jerk))),
                six_term_closure_synthetic_max_rad_s=e,
                oracle_plant_switch_first_correct_interval=9,
                shadow_and_all_offline_channels_prefix_causal_samples=12,
                all_non_native_channels_ignore_direct_velocity_noise=True)
