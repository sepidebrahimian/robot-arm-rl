"""R78b private actuator transmission and offline receipt tracking only."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass,field
import numpy as np
from robot_arm_rl import env as plant_env
from robot_arm_rl import dynamics as dyn

CAP=np.asarray([20.,8.],dtype=np.float64)
LIMITS={
    'native':(0.,0.),
    'modest':(.12,.06),
    'elevated':(.38,.16),
}
NATIVE=plant_env.rk4_step
assert NATIVE is dyn.rk4_step

@dataclass(slots=True)
class Meter:
    level:str
    rows:list=field(default_factory=list)
    recent:tuple|None=None
    delivered:np.ndarray|None=None

ACTIVE=ContextVar('r78b_private_actuator_meter',default=None)

def deliver(u,level):
    q=np.asarray(u,dtype=np.float64)
    delta=LIMITS[level]
    if delta==(0.,0.):
        return q
    a=np.abs(q)
    d=np.asarray(delta)
    mag=CAP*np.maximum(a-d,0.)/(CAP-d)
    scale=np.where(a==CAP,CAP,np.minimum(mag,a))
    return np.where(scale==0.,0.,np.copysign(scale,q))

def step(z,u,p,dt):
    m=ACTIVE.get()
    if m is None:
        return NATIVE(z,u,p,dt)
    k=(float(u[0]),float(u[1]))
    if m.level=='native':
        y=u
    else:
        if k!=m.recent:
            m.delivered=deliver(u,m.level);m.recent=k
            assert np.all(np.abs(u)<=CAP+1e-12) and np.all(np.abs(m.delivered)<=np.abs(u)+1e-14)
        y=m.delivered
    out=NATIVE(z,y,p,dt)
    m.rows.append((dt,u[0],u[1],y[0],y[1]))
    return out

def install():
    assert plant_env.rk4_step is NATIVE or plant_env.rk4_step is step
    assert dyn.rk4_step is NATIVE
    plant_env.rk4_step=step

@contextmanager
def observe(level):
    x=Meter(level);saved=ACTIVE.set(x)
    try:yield x
    finally:ACTIVE.reset(saved)

def receipted_decisions(m,dt,command):
    R=np.asarray(m.rows,dtype=np.float64)
    assert R.ndim==2 and R.shape[1]==5 and len(R)>0 and np.all(R[:,0]==.002)
    dt=np.asarray(dt)
    widths=np.rint(dt/.002).astype(int)
    np.testing.assert_allclose(widths*.002,dt,atol=2e-15,rtol=0.)
    assert np.all((widths>=1)&(widths<=10)) and int(np.sum(widths))==len(R)
    idx=np.r_[0,np.cumsum(widths)[:-1]]
    np.testing.assert_array_equal(R[:,1:3],np.repeat(command,widths,axis=0))
    y=R[idx,3:5]
    np.testing.assert_array_equal(R[:,3:5],np.repeat(y,widths,axis=0))
    np.testing.assert_array_equal(y,deliver(command,m.level))
    return y,widths

def check():
    log={}
    f=np.linspace(-1,1,10001)[:,None]*CAP
    p=dyn.PhysicalParams(.5,.5,1.08,.94,.055,.05,9.81,.28)
    z=np.array([-.83,1.1,.14,-.095])
    for name,d in LIMITS.items():
        w=deliver(f,name)
        np.testing.assert_array_equal(deliver(-f,name),-w)
        np.testing.assert_array_equal(deliver(np.asarray(d),name),[0.,0.])
        np.testing.assert_array_equal(deliver(-np.asarray(d),name),[0.,0.])
        np.testing.assert_array_equal(deliver(CAP,name),CAP)
        np.testing.assert_array_equal(deliver(-CAP,name),-CAP)
        assert np.all(np.diff(w,axis=0)>=0.) and np.all(np.abs(w)<=np.abs(f)) and np.all(np.abs(w)<=CAP)
        u=np.asarray(d)*.5
        with observe(name) as m:
            a=step(z,u,p,.002)
        b=NATIVE(z,deliver(u,name),p,.002)
        np.testing.assert_array_equal(a,b)
        assert len(m.rows)==1
        np.testing.assert_array_equal(m.rows[0][1:3],u)
        np.testing.assert_array_equal(m.rows[0][3:5],[0.,0.])
        if name!='native':
            u2=np.asarray(d)*1.01
            assert np.all(np.abs(deliver(u2,name))>0.)
        log[name]={'profile_half_width_Nm':d,'axis_command_fraction':(np.asarray(d)/CAP).tolist(),
                   'computed_grid_inputs_per_joint':len(f),'exact_full_scale_endpoints':True,
                   'deterministic_plant_step_with_half_width_commands':True}
    return log
