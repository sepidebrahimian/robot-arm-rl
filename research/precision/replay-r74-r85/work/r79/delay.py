"""Private post-drive FIFO; existing observer continues receiving the capped command."""
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass,field
import numpy as np
from robot_arm_rl import env as plant_env
from robot_arm_rl import dynamics as dyn

CAP=np.asarray([20.,8.],dtype=np.float64)
LEVELS={'native':0,'lag20':1,'lag40':2}
CONTROL_DT_S=.020
PHYSICS_DT_S=.002
NATIVE=plant_env.rk4_step
ENV=plant_env.DirectTorqueEnv
ENV_STEP=ENV.step
assert NATIVE is dyn.rk4_step
INIT=np.zeros(2,dtype=np.float64)
INIT.setflags(write=False)

def bits(u,v):
    """Check floating arrays byte-exactly, including signed zeros."""
    a,b=np.asarray(u,dtype=np.float64),np.asarray(v,dtype=np.float64)
    assert a.shape==b.shape and a.tobytes()==b.tobytes(),(a,b)

@dataclass(slots=True)
class FIFO:
    d:int
    k:int=0
    q:deque=field(init=False)
    def __post_init__(self):
        if type(self.d) is not int or self.d not in LEVELS.values():raise ValueError('Non-registered delay')
        self.q=deque(maxlen=self.d+1)
    def take(self,u):
        assert u.shape==(2,) and np.all(abs(u)<=CAP+1e-12)
        origin=self.k-self.d
        self.k+=1
        if self.d==0:return u,origin
        self.q.append(u.copy())
        return (INIT if origin<0 else self.q[0]),origin

@dataclass(slots=True)
class Meter:
    latency:int
    rows:list=field(default_factory=list)
    fifo:FIFO=field(init=False)
    environment:object|None=None
    in_decision:bool=False
    u:np.ndarray|None=None
    y:np.ndarray|None=None
    origin:int=0
    def __post_init__(self):self.fifo=FIFO(self.latency)

ACTIVE=ContextVar('r79_private_post_motor_delay',default=None)

def env_step(self,act):
    m=ACTIVE.get()
    if m is None:return ENV_STEP(self,act)
    assert not m.in_decision
    if m.environment is None:m.environment=self
    assert self is m.environment and self._decision_count==m.fifo.k
    assert self._dt==PHYSICS_DT_S and self._substeps==10
    k=m.fifo.k
    m.in_decision=True;m.u=None;m.y=None
    n0=len(m.rows)
    try:ret=ENV_STEP(self,act)
    finally:m.in_decision=False
    receipt=ret[-1]
    assert len(m.rows)-n0==receipt['substeps'] and m.fifo.k==k+1
    bits(m.u,receipt['torque_nm'])
    assert int(receipt['decision_count'])==k+1 and m.origin==k-m.latency
    return ret

def step(z,u,p,dt):
    m=ACTIVE.get()
    if m is None:return NATIVE(z,u,p,dt)
    assert m.in_decision and dt==PHYSICS_DT_S
    if m.u is None:
        m.u=u;m.y,m.origin=m.fifo.take(u)
    else:
        assert m.u is u
    y=m.y
    out=NATIVE(z,y,p,dt)
    m.rows.append((dt,u[0],u[1],y[0],y[1],m.origin))
    return out

def install():
    assert plant_env.rk4_step is NATIVE or plant_env.rk4_step is step
    assert ENV.step is ENV_STEP or ENV.step is env_step
    assert dyn.rk4_step is NATIVE
    plant_env.rk4_step=step;ENV.step=env_step

@contextmanager
def observe(level):
    x=Meter(LEVELS[level]);saved=ACTIVE.set(x)
    try:yield x
    finally:ACTIVE.reset(saved)

def receipted_decisions(m,dt,command):
    R=np.asarray(m.rows,dtype=np.float64);n=len(command)
    assert n==m.fifo.k and R.ndim==2 and R.shape[1]==6 and len(R)>0 and np.all(R[:,0]==PHYSICS_DT_S)
    dt=np.asarray(dt)
    widths=np.rint(dt/PHYSICS_DT_S).astype(int)
    np.testing.assert_allclose(widths*PHYSICS_DT_S,dt,atol=2e-15,rtol=0.)
    assert np.all((widths>=1)&(widths<=10)) and int(np.sum(widths))==len(R)
    idx=np.r_[0,np.cumsum(widths)[:-1]]
    bits(R[:,1:3],np.repeat(command,widths,axis=0))
    y=R[idx,3:5];src=R[idx,5].astype(int)
    bits(R[:,3:5],np.repeat(y,widths,axis=0))
    np.testing.assert_array_equal(R[:,5],np.repeat(src,widths,axis=0))
    np.testing.assert_array_equal(src,np.arange(n)-m.latency)
    prefix=np.zeros_like(command);valid=src>=0
    prefix[valid]=command[src[valid]]
    bits(y,prefix)
    return y,widths,src

def check():
    log={}
    pat=np.asarray([[20.,-8.],[-20.,8.],[.153,-.81],[.22,.39],[-0.,+0.],[8.,2.],[-6.,1.]])
    other=pat.copy();other[4:]=-pat[4:]
    def replay(d,seq):
        t=FIFO(d);res=[t.take(u) for u in seq]
        return np.stack([r[0] for r in res]),np.array([r[1] for r in res])
    for name,d in LEVELS.items():
        y,k=replay(d,pat);Y,K=replay(d,other)
        expected=np.concatenate((np.zeros((d,2)),pat),axis=0)[:len(pat)]
        bits(y,expected);bits(y[:4+d],Y[:4+d])
        np.testing.assert_array_equal(k,np.arange(len(y))-d);np.testing.assert_array_equal(k,K)
        assert np.all(abs(y)<=CAP) and bits(y[d:d+2],pat[:2]) is None
        reset=FIFO(d)
        if d:bits(reset.take(other[-1])[0],INIT)
        log[name]={'holds':d,'milliseconds':round(1000*d*CONTROL_DT_S),'cap_exact':True,
            'known_prefix_unchanged_under_divergent_future_commands':True,'fresh_buffer_does_not_inherit_prior_command':True,
            'fixed_nonnegative_delay':True,'test_commands':len(y)}
    return log
