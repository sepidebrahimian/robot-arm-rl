"""One fixed causal scalar multiplier, using the exact frozen R94 online plant path."""
from pathlib import Path
import math,sys
import numpy as np
P=Path(__file__).resolve().parent
W=P.parent
sys.path.insert(0,str(W/'r94'))
import plant94 as p
import evaluate94 as e
import analysis94 as a
q=p.q
from bank95 import TRAIN_SEEDS as SEEDS
BASES=p.CONTEXT
MODES=('always','gated','static')
ROLES=BASES+tuple(f'ddpg_{k}_{m}' for k in SEEDS for m in MODES)
GRID=tuple(j/8 for j in range(9))
DEV_ROLES=('zero',)+tuple(f'ddpg_{k}_gated' for k in SEEDS)+tuple(f'ddpg_{k}_dev{j}' for k in SEEDS for j in range(1,9))
EXTRA=('actor_proposed_unscaled','fixed_multiplier','actor_action_submitted','causal_evidence_obs16')
CAP=p.s.CAP
assert p.FEATURES[16]=='signed_evidence' and len(ROLES)==19 and len(DEV_ROLES)==46
assert tuple(CAP)==(20.,8.) and len(p.GRID)==38
def g(evidence):
    x=float(evidence)
    assert math.isfinite(x)
    return min(1.,max(0.,(abs(x)-.5)/.5))
def decompose(role,configured):
    if role in BASES:return None,None
    preset,key,op=role.split('_')
    assert preset=='ddpg' and int(key) in SEEDS
    if op=='gated':c=None
    elif op in ('always','forceone'):c=1.
    elif op=='forcezero':c=0.
    elif op=='static':c=float(configured[key])
    elif op.startswith('dev'):
        i=int(op[3:]);assert 1<=i<=8;c=GRID[i]
    else:raise ValueError(role)
    assert c is None or c in GRID
    return key,c
class Wrapped:
    """Methods have no access to event, time, true state, scenario, or delivered torque."""
    def __init__(self,exact_actor,constant):
        self.model=exact_actor
        self.constant=constant
        self.hist=[]
    def predict(self,x,deterministic):
        assert deterministic is True and x.shape==(30,) and x.dtype==np.dtype(np.float32)
        proposal=float(self.model.predict(x,deterministic=True)[0][0])
        assert math.isfinite(proposal) and -1.<=proposal<=1.
        ev=float(x[16]);G=g(ev) if self.constant is None else self.constant
        u=0. if G==0. else proposal if G==1. else proposal*G
        self.hist.append((proposal,G,u,ev))
        return np.array([u],dtype=np.float64),None
    def rows(self,n):
        A=np.full((200,4),np.nan)
        assert len(self.hist)==n;A[:n]=self.hist
        return A
def choice(role,models,configured):
    k,c=decompose(role,configured)
    return Wrapped(models[k],c) if k is not None else None
def sim(c,fit,role,models,configured,deterministic_code):
    wrap=choice(role,models,configured)
    M,T,V,E,U=e.sim(c,fit,role,model=wrap,code=deterministic_code if role=='deterministic' else None)
    if wrap is not None: X=wrap.rows(M['steps'])
    else:
        X=np.full((200,4),np.nan);X[:M['steps']]=0.
    M.update(has_actor_multiplier_trace=(wrap is not None),no_new_actor_training=True)
    return M,T,V,E,U,X
def check(c,M,T,V,E,U,X,fit,models,configured,deterministic_code):
    role=M['arm'];wrap=choice(role,models,configured)
    n,ticks=e.check(c,M,T,V,E,U,fit,model=wrap,code=deterministic_code if role=='deterministic' else None)
    assert X.shape==(200,4) and np.isnan(X[n:]).all()
    if wrap is None:
        assert not M['has_actor_multiplier_trace'];q.bits(X[:n],np.zeros((n,4)))
    else:
        assert M['has_actor_multiplier_trace'] and M['no_new_actor_training']
        q.bits(wrap.rows(n),X);q.bits(X[:n,2],U[:n,0])
        assert np.all((0.<=X[:n,1])&(X[:n,1]<=1.))
        no=X[:n,1]==0.; q.bits(X[:n][no,2],np.zeros(no.sum()))
        q.bits(U[:n][no,8:10],np.zeros((no.sum(),2)))
    return n,ticks
def metrics(c,M,T,U,X):
    n=M['steps'];v=T[:n]; R=U[:n,8:10]
    E=(R/CAP)**2*v[:,9:10]
    Q=a.quality(c,M,T,U)
    k=np.arange(n);s=c['event_step']; z={}
    for name,use in [('before',k<s),('late',(k>=s+15)&(k<s+35)),('tail',k>=s+35)]:
        z[name]=dict(holds=int(sum(use)),mean_abs_issued_residual_Nm=np.mean(abs(R[use]),axis=0).tolist() if sum(use) else None,
                     mean_gate_multiplier=float(np.mean(X[:n][use,1])) if M['has_actor_multiplier_trace'] and sum(use) else None)
    d=c['delay']
    # Audit-only: align this arm's own issued correction with fixed receiver delay, not a causal input.
    arrived=np.zeros_like(R)
    if d:arrived[d:]=R[:-d]
    else:arrived[:]=R
    return Q|{'issued_residual_dose_normalized_seconds':float(np.sum(E)),
              'issued_residual_dose_by_joint_normalized_seconds':np.sum(E,axis=0).tolist(),
              'audit_delivered_attribution_dose_normalized_seconds':float(np.sum((arrived/CAP)**2*v[:,9:10])),
              'exact_zero_gate_holds':int(np.sum(X[:n,1]==0.)) if M['has_actor_multiplier_trace'] else None,
              'mean_gate_multiplier':float(np.mean(X[:n,1])) if M['has_actor_multiplier_trace'] else None,
              'causal_dose_intervention_windows':z}
def algebra():
    for v,w in [(0.,0.),(.5,0.),(-.5,0.),(.75,.5),(-.75,.5),(1.,1.),(-1.,1.),(1.02,1.),(-.51,.02)]:
        assert abs(g(v)-w)<3e-16
        x=np.zeros(30,dtype=np.float32);x[16]=v
        # The exact scalar schedule used in R94 comparator candidate family is authoritative.
        g0=float(np.clip((abs(float(x[16]))-.5)/.5,0.,1.))
        assert g(x[16])==g0
    return dict(causal_coordinate=16,dimensions=30,fixed_formula_no_tuning=True,max_signed_scalar=1.,
                fixed_model_geometry_R94=True,deterministic_scale_grid=GRID)
