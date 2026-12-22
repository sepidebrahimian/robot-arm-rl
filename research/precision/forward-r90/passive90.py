"""Fixed R90 offline measurements; physical donor remains the exact original native R88 role."""
from itertools import product,combinations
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
assert (DT,RHO,ALPHA,DELTA)==(.02,previous.RHO,previous.ALPHA,previous.DELTA)
BITS=tuple(product((0,1),repeat=3))
CODES=tuple(''.join(map(str,t)) for t in BITS)
COMP=('finite_difference_floor','ewm_clean_dynamics','ewm_initialization_offset','angle_noise_through_ewm','rounding_residual_through_ewm')
CROSS=tuple(combinations(range(5),2))
TOL_V=2e-12
def bind():previous.bind()

def backward(x):
    B=np.zeros_like(x)
    B[1:]=(x[1:]-x[:-1])/DT
    return B

def smooth(B):
    F=np.zeros_like(B)
    for k in range(1,len(B)):
        F[k]=RHO*F[k-1]+ALPHA*B[k]
    return F

def measurements(X,tape):
    assert X.shape==tape.shape and X.ndim==2 and X.shape[1]==4 and len(X)>0
    Q0=X[:,:2]; V0=X[:,2:]; N=tape[:,:2]
    variants=[]
    for noise,quant,ewm in BITS:
        a=Q0+N if noise else Q0
        if quant:
            z=np.rint(a/DELTA)*DELTA
            assert np.max(np.abs(z-a))<=DELTA/2+1e-14
            a=z
        B=backward(a)
        variants.append(smooth(B) if ewm else B)
    V=np.stack(variants,axis=1)
    QN=Q0+N
    rnd=np.rint(QN/DELTA)*DELTA-QN
    prior=np.power(RHO,np.arange(len(X)))[:,None]*V0[:1]
    terms=np.stack([V[:,0]-V0,V[:,1]+prior-V[:,0],-prior,smooth(backward(N)),smooth(backward(rnd))],axis=1)
    E=V[:,7]-V0
    primary_closure=float(np.max(np.abs(E-terms.sum(axis=1))))
    assert primary_closure<=TOL_V,primary_closure
    return V,terms,primary_closure

def independent_check(c,T,n,X,tape,V):
    # Independent package's replay reconstructs from state endpoints, causal initialization,
    # quantizer, diff and EWM. It is not the score path and never issues commands.
    observed,true=previous.measure_from_true(c,T,n,'qder')
    q.bits(X,true)
    q.bits(observed[:,2:],V[:,7])
    donor,other=previous.measure_from_true(c,T,n,'native')
    q.bits(true,other)
    q.bits(donor,X+tape)
    q.bits(donor[1:],T[:n,37:41])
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
    a=previous.algebra_fixture();K=31;k=np.arange(K)
    V=np.array([.5,-.75]);es=np.column_stack((k*DT*V[0],k*DT*V[1]))
    x=np.c_[es,np.broadcast_to(V,(K,2))];t=np.zeros_like(x)
    meas,C,err=measurements(x,t)
    # Exact constant, signed constant-slope identity after k=0, causal EWM response.
    X0=np.broadcast_to([0.,0.,0.,0.],(K,4))
    q.bits(measurements(X0,np.zeros_like(X0))[0],np.zeros((K,8,2)))
    # Position products and their subtraction are bounded by O(eps * max(q) / DT).
    atol=8*np.finfo(np.float64).eps*max(1.,float(np.max(np.abs(es))))/DT
    np.testing.assert_allclose(meas[1:,0],np.broadcast_to(V,(K-1,2)),rtol=0.,atol=atol)
    clean=(1-np.power(RHO,k))[:,None]*V
    np.testing.assert_allclose(meas[:,1],clean,rtol=0.,atol=atol)
    # k=0 has no finite difference. The true-primed EWM minus the zero BD is v0 there.
    q.bits(C[0,1],V)
    q.bits(C[0,0],-V)
    q.bits(C[0,2],-V)
    np.testing.assert_allclose(C[1:,1],0.,rtol=0.,atol=atol)
    np.testing.assert_allclose(meas[:,1]+np.power(RHO,k)[:,None]*V,V[None,:]+np.zeros((K,2)),rtol=0.,atol=atol)
    changed=x.copy();noise_changed=t.copy()
    # True q is an offline sequence here; changing only suffix data must not change earlier variants.
    cut=17
    changed[cut:]+=[.23,-.27,.31,-.42];noise_changed[cut:]+=[.01,.02,123.,-123.]
    U,CU,_=measurements(changed,noise_changed)
    q.bits(U[:cut],meas[:cut]);q.bits(CU[:cut],C[:cut]);assert np.any(U[cut:]!=meas[cut:])
    # All passive modes must ignore direct velocity noise, including during preprocessing.
    Xn=t.copy();Xn[:,2:]=[97.,-61.];
    q.bits(measurements(x,Xn)[0],meas)
    return dict(a,**{'all_eight_constant_zero_exact':True,'exact_causal_prefix_samples':cut,
                     'oracle_initialization_identity_max_error_rad_s':float(np.max(np.abs(C[1:,1]))),
                     'example_vector_closure_max_error_rad_s':err,
                     'all_variants_ignore_direct_velocity_noise':True})
