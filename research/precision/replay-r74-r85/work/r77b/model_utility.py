"""Pure local utility score. No simulator task, actor, case or clock in this module."""
from dataclasses import dataclass
import numpy as np

DT=.02
HORIZON=5
PROBE_GAIN=.5
READY=5
MARGINS=(.000,.005,.015,.030)
WIDTH=.010
RAD_TO_DEG=180/np.pi
LIMIT=(20.,8.)
CAP=(1.2,.60)

@dataclass(frozen=True,slots=True)
class Frame:
    err: tuple[float,float]
    vel_err: tuple[float,float]
    ref_acc: tuple[float,float]
    mass: tuple[float,float,float]  # symmetric m11,m12,m22
    bias: tuple[float,float]        # model C+g+friction
    missing: tuple[float,float]     # five received impulse intervals
    request: tuple[float,float]     # existing DOB demand (before headroom)
    applied_dob: tuple[float,float]
    kp: float
    kd: float

def _forecast(f:Frame,beta:float) -> tuple[float,float]:
    """Two lanes, same initial frame, signed single pulse versus exact DOB."""
    m11,m12,m22=f.mass
    det=m11*m22-m12*m12
    if not (det>0):raise ValueError('Nonpositive inertia determinant.')
    e0b,e1b=f.err
    d0b,d1b=f.vel_err
    e0p,e1p=e0b,e1b
    d0p,d1p=d0b,d1b
    a0,a1=f.ref_acc
    z0,z1=f.bias
    w0,w1=f.missing
    req0,req1=f.request
    lim0,lim1=LIMIT
    cap0,cap1=CAP
    brake=min(1.,cap0/abs(req0) if req0 else 1.,cap1/abs(req1) if req1 else 1.)
    def plant_error_acc(t0,t1):
        p0,p1=t0-z0-w0,t1-z1-w1
        return a0-(m22*p0-m12*p1)/det, a1-(-m12*p0+m11*p1)/det
    def feedback(x,y,u,v):
        ac0=a0+f.kp*x+f.kd*u
        ac1=a1+f.kp*y+f.kd*v
        raw0=max(-lim0,min(lim0,z0+m11*ac0+m12*ac1))
        raw1=max(-lim1,min(lim1,z1+m12*ac0+m22*ac1))
        scale=brake
        if req0:scale=min(scale,((lim0-raw0) if req0>0 else (lim0+raw0))/abs(req0))
        if req1:scale=min(scale,((lim1-raw1) if req1>0 else (lim1+raw1))/abs(req1))
        return raw0+scale*req0, raw1+scale*req1
    t0,t1=f.applied_dob
    q0=max(-lim0,min(lim0,t0+beta*m12))
    q1=max(-lim1,min(lim1,t1+beta*m22))
    Jb=Jp=0.
    h=.5*DT*DT
    for i in range(HORIZON):
        if i:
            t0,t1=feedback(e0b,e1b,d0b,d1b)
            q0,q1=feedback(e0p,e1p,d0p,d1p)
        g0,g1=plant_error_acc(t0,t1)
        p0,p1=plant_error_acc(q0,q1)
        e0b+=DT*d0b+h*g0;e1b+=DT*d1b+h*g1
        d0b+=DT*g0;d1b+=DT*g1
        e0p+=DT*d0p+h*p0;e1p+=DT*d1p+h*p1
        d0p+=DT*p0;d1p+=DT*p1
        Jb+=e1b*e1b;Jp+=e1p*e1p
    return ((Jb/HORIZON)**.5*RAD_TO_DEG,(Jp/HORIZON)**.5*RAD_TO_DEG)

def predict(f:Frame,beta:float) -> float:
    p,q=_forecast(f,PROBE_GAIN*beta)
    return p-q

def strength(u:float, margin:float) -> float:
    x=(u-margin)/WIDTH
    return 0. if x<=0. else PROBE_GAIN if x>=1. else PROBE_GAIN*(x*x*(3.-2.*x))

def sign_fixture():
    # Nominal symmetric synthetic model, no unknown force, nonsaturated motor commands.
    f=lambda err:Frame((0.,err),(0.,0.),(0.,0.),(1.,0.,.11),(0.,0.),(0.,0.),(0.,0.),
                       (0.,.11*64.*err),64.,16.)
    up=predict(f(.05),.80);wrong=predict(f(.05),-.80)
    down=predict(f(-.05),-.80);reverse=predict(f(-.05),.80)
    even=[predict(f(0.),a) for a in (-.80,.80)]
    assert up>0>wrong and down>0>reverse and max(even)<0.
    assert predict(f(.05),0.)==0. and predict(f(-.05),0.)==0.
    assert all(strength(0.,m)==0. and strength(-1.,m)==0. and strength(1.,m)==PROBE_GAIN for m in MARGINS)
    return {'correct_positive':up,'wrong_negative':wrong,'correct_negative':down,
        'wrong_positive':reverse,'no_error_pulse_always_harm':even}
