"""Private simulator-only dissipative angular friction. No controller imports."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import numpy as np
from robot_arm_rl import env as plant_env
from robot_arm_rl import dynamics as dyn

@dataclass(frozen=True,slots=True)
class Law:
    name:str
    coulomb_nm:tuple[float,float]
    low_speed_cap_nm:tuple[float,float]
    stribeck_rad_s:float
    epsilon_rad_s:float

LEVELS={
    'familiar':Law('familiar',(0.,0.),(0.,0.),.16,.025),
    'modest':Law('modest',(.025,.018),(.040,.0288),.16,.025),
    'elevated':Law('elevated',(.060,.036),(.096,.0576),.16,.025)
}
ACTIVE=ContextVar('r78a_private_simulator_friction',default=LEVELS['familiar'])
NATIVE=plant_env.rk4_step
assert NATIVE is dyn.rk4_step

def resist(v,l):
    v=np.asarray(v,dtype=np.float64)
    c=np.asarray(l.coulomb_nm);s=np.asarray(l.low_speed_cap_nm)
    return (c+(s-c)*np.exp(-(v/l.stribeck_rad_s)**2))*np.tanh(v/l.epsilon_rad_s)

def der(z,u,p,l):
    M,C,G,B=dyn.model_terms(z[:2],z[2:],p)
    q=np.linalg.solve(M,u-C-G-B-resist(z[2:],l))
    return np.array([z[2],z[3],q[0],q[1]],dtype=np.float64)

def step_active(z,u,p,dt):
    l=ACTIVE.get()
    if l.low_speed_cap_nm==(0.,0.):
        return NATIVE(z,u,p,dt)
    assert np.isfinite(dt) and dt>0.
    z=np.asarray(z,dtype=np.float64);uu=np.asarray(u,dtype=np.float64);h=.5*dt
    a=der(z,uu,p,l);b=der(z+h*a,uu,p,l);c=der(z+h*b,uu,p,l);d=der(z+dt*c,uu,p,l)
    return z+(dt/6.)*(a+2.*b+2.*c+d)

def install():
    # Bind only the physical module's imported RK4 call; all model/controller modules retain their native routines.
    assert plant_env.rk4_step is NATIVE or plant_env.rk4_step is step_active
    assert dyn.rk4_step is NATIVE
    plant_env.rk4_step=step_active

@contextmanager
def using(level):
    x=ACTIVE.set(LEVELS[level])
    try:yield
    finally:ACTIVE.reset(x)

def check():
    from dataclasses import asdict
    v=np.linspace(-2.,2.,4001)
    rates=np.c_[v,-v]
    log={}
    p=dyn.PhysicalParams(.5,.5,1.08,.94,.055,.05,9.81,.28)
    z=np.array([-.83,1.1,.14,-.095])
    u=dyn.model_terms(z[:2],z[2:],p)[2].copy()
    dts=(.002,.001,.0005)
    native=NATIVE(z,u,p,.002)
    with using('familiar'):
        np.testing.assert_array_equal(step_active(z,u,p,.002),native)
    for k,l in LEVELS.items():
        w=resist(rates,l)
        np.testing.assert_array_equal(resist(np.zeros(2),l),np.zeros(2))
        np.testing.assert_array_equal(resist(-rates,l),-w)
        assert np.all(rates*w>=0.) and np.all(abs(w)<=np.asarray(l.low_speed_cap_nm)+1e-14)
        # Exogenous full second, independent of any held-out case or policy.
        zz=[]
        for dt in dts:
            f=z.copy()
            with using(k):
                for i in range(round(1/dt)):
                    torque=u+np.array([.25*np.sin(.8*i*dt),.14*np.cos(1.7*i*dt)])
                    f=step_active(f,torque,p,dt)
            zz.append(f)
        # Nonzero error is expected: inputs are sampled at each integration interval.
        a=float(np.max(abs(zz[0]-zz[2])));b=float(np.max(abs(zz[1]-zz[2])))
        assert a<1.5e-2 and b<a+1e-10
        log[k]=asdict(l)|{'grid_speeds':len(v),'max_bound_nm':np.max(abs(w),axis=0).tolist(),
            'max_sampled_power_loss_w':np.max(rates*w,axis=0).tolist(),
            'one_second_2ms_vs_half_ms_max_state_difference':a,
            'one_second_1ms_vs_half_ms_max_state_difference':b}
    assert dyn.rk4_step is NATIVE
    return log
