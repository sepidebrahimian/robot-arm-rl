"""One causal normalized proposal-slew factor on exact R96b/R94 policies."""
from pathlib import Path
import math,sys,json
import numpy as np
P=Path(__file__).resolve().parent;W=P.parent
sys.path.insert(0,str(W/'r96b'))
import policy96b as b
from policy96b import p,e,a,t
LEVELS=(.1,.25,.5,1.)
IDENTITY=2.
class Slew:
    def __init__(self,parent,limit):
        assert limit in (*LEVELS,IDENTITY)
        self.parent=parent;self.limit=limit;self.prev=0.;self.trace=[]
    def predict(self,x,deterministic=True):
        assert deterministic
        proposal=float(self.parent.predict(x,deterministic=True)[0][0])
        assert math.isfinite(proposal) and -1.<=proposal<=1.
        prev=self.prev
        out=proposal if self.limit==IDENTITY else float(np.clip(proposal,max(-1.,prev-self.limit),min(1.,prev+self.limit)))
        assert -1.<=out<=1. and abs(out-prev)<=self.limit+1e-14
        self.prev=out;self.trace.append((proposal,prev,out,out-proposal))
        return np.array([out],np.float64),None
def algebra():
    class Script:
        def __init__(self):self.i=0;self.x=[1.,-1.,0.,.75,-.5,0.]
        def predict(self,x,deterministic=True):
            z=self.x[self.i%len(self.x)];self.i+=1;return np.array([z]),None
    x=np.zeros(30,dtype=np.float32)
    for L in (*LEVELS,IDENTITY):
        q=Slew(Script(),L)
        for _ in range(60):q.predict(x)
        arr=np.array(q.trace)
        assert np.all(abs(arr[:,2]-arr[:,1])<=L+1e-14)
        assert np.array_equal(arr[1:,1],arr[:-1,2])
        if L==IDENTITY:assert np.array_equal(arr[:,2],arr[:,0])
    return dict(causal_reset_zero=True,identity_exact=True,normalized_bound_not_physical_guarantee=True)
def wrapped(parent,limit,models):
    model=b.Analytical(json.loads((W/'r96b/run/selection.json').read_text())['accuracy_first']) if parent=='analytical' else models[parent]
    return Slew(model,limit)
def simulation(c,fit,role,models,det,parent=None,limit=None):
    if parent is None:
        M,T,V,E,U=e.sim(c,fit,role,model=None,code=det if role=='deterministic' else None)
        Z=np.full((200,4),np.nan)
    else:
        f=wrapped(parent,limit,models)
        M,T,V,E,U=e.sim(c,fit,'ddpg_wrapped_interface',model=f)
        Z=np.full((200,4),np.nan);Z[:M['steps']]=np.array(f.trace)
        p.q.bits(Z[:M['steps'],2],U[:M['steps'],0])
        M.update(arm=role,actor_tag=parent if parent!='analytical' else None,role_base='ddpg',parent_policy=parent,slew=limit,nonlearning_analytical=(parent=='analytical'))
    return M,T,V,E,U,Z
def replay(c,res,fit,models,det,parent=None,limit=None):
    M,T,V,E,U,Z=res
    if parent is None:
        assert np.isnan(Z).all()
        return e.check(c,M,T,V,E,U,fit,model=None,code=det if M['arm']=='deterministic' else None)
    f=wrapped(parent,limit,models)
    M=dict(M,arm='ddpg_wrapped_interface',actor_tag='ddpg_wrapped_interface')
    stat=e.check(c,M,T,V,E,U,fit,model=f)
    p.q.bits(np.array(f.trace),Z[:M['steps']])
    assert np.isnan(Z[M['steps']:]).all()
    return stat
