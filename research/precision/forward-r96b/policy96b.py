"""Nonlearning bounded deterministic family. Shared R94 plant and observation geometry."""
from pathlib import Path
import math,sys
from itertools import product
import numpy as np
P=Path(__file__).resolve().parent;W=P.parent
sys.path.insert(0,str(W/'r94'))
import plant94 as p
import evaluate94 as e
import analysis94 as a
import train94 as t
GRID={}
for kp,kd,ki,z in product((1.2,3.,5.),(.35,1.5),(0.,.85),(0.,.2,.4)):
    GRID[f'det_{len(GRID):02d}']=(kp,kd,ki,0.,0.,z)
for delta,ev in ((-.25,0.),(.25,0.),(0.,.75),(0.,1.5)):
    GRID[f'det_{len(GRID):02d}']=(3.,1.5,.85,delta,ev,.2)
assert len(GRID)==40
assert p.FEATURES[5]=='err2' and p.FEATURES[7]=='ev2' and p.FEATURES[11]=='dob2' and p.FEATURES[15]=='delta_dob2' and p.FEATURES[16]=='signed_evidence'
class Analytical:
    def __init__(self,k):self.params=GRID[k]
    def predict(self,x,deterministic=True):
        assert deterministic and x.shape==(30,) and x.dtype==np.float32
        kp,kd,ki,delta,ev,z=self.params
        s=kp*float(x[5])+kd*float(x[7])+ki*float(x[11])+delta*float(x[15])+ev*float(x[16])
        f=math.tanh(math.copysign(max(0.,abs(s)-z),s)) if abs(s)>z else 0.
        assert math.isfinite(f) and abs(f)<=1.
        return np.array([f],np.float64),None
def algebra():
    for k in GRID:
        x=np.zeros(30,dtype=np.float32);assert Analytical(k).predict(x)[0][0]==0.
        for j in (5,7,11,15,16):
            v=x.copy();v[j]=.5
            assert Analytical(k).predict(v)[0][0]==-Analytical(k).predict(-v)[0][0]
    for v in np.linspace(-1,1,101):
        x=np.zeros(30,dtype=np.float32);x[5]=v;x[7]=v/2
        assert Analytical('det_00').predict(x)[0][0]==p.deterministic(x,'t30')
    return {'bounded_odd':True,'exact_det00_t30':True,'zero_input_zero_residual':True}
def simulate(c,fit,role,models,det):
    custom=role in GRID
    # Evaluator model-interface alias only; actual role labels and metadata explicitly NONLEARNING.
    alias='ddpg_analytical_interface' if custom else role
    model=Analytical(role) if custom else models.get(role)
    M,T,V,E,U=e.sim(c,fit,alias,model=model,code=det if role=='deterministic' else None)
    if custom:
        M.update(arm=role,actor_tag=None,nonlearning_analytical=True,role_base='ddpg')
    else:M['nonlearning_analytical']=False
    return M,T,V,E,U
def audit(c,res,fit,models,det):
    M,T,V,E,U=res;role=M['arm']; custom=role in GRID
    if custom:
        M=dict(M,arm='ddpg_analytical_interface',actor_tag='ddpg_analytical_interface')
    return e.check(c,M,T,V,E,U,fit,model=Analytical(role) if custom else models.get(role),code=det if role=='deterministic' else None)
