"""Private post-drive latest-issued packet receiver; primary controllers do not import a receipt."""
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass,field
import numpy as np
from robot_arm_rl import env as plant_env
from robot_arm_rl import dynamics

CAP=np.asarray([20.,8.],dtype=np.float64)
ZERO=np.zeros(2,dtype=np.float64);ZERO.setflags(write=False)
DT=.02;H=.002
ENV=plant_env.DirectTorqueEnv
ENV_STEP=ENV.step
RK=dynamics.rk4_step
assert plant_env.rk4_step is RK

def bits(a,b):
    x=np.asarray(a,dtype=np.float64);y=np.asarray(b,dtype=np.float64)
    assert x.shape==y.shape and x.tobytes()==y.tobytes()

@dataclass(slots=True)
class Receiver:
    future:dict=field(default_factory=lambda:defaultdict(list))
    accepted:int=-1
    torque:np.ndarray=field(default_factory=lambda:ZERO)
    k:int=0
    def issue(self,u,d):
        k=self.k
        assert type(d) is int and d in (0,1,2) and u.shape==(2,) and np.all(abs(u)<=CAP+1e-12)
        # Scheduling uses latency at issuance. Changing the schedule cannot reassign old arrivals.
        self.future[k+d].append((k,u.copy()))
        eligible=self.future.pop(k,[])
        prev=self.accepted
        if eligible:
            j,x=max(eligible,key=lambda v:v[0])
            if j>prev:self.accepted=j;self.torque=x
        rejected=len(eligible)-int(self.accepted>prev)
        assert prev<=self.accepted<=k and (self.accepted>=0 or np.all(self.torque==0.))
        assert not self.future or min(self.future)>k
        self.k+=1
        return self.torque,self.accepted,len(eligible),rejected,int(prev==self.accepted)

@dataclass(slots=True)
class Meter:
    schedule:tuple
    rx:Receiver=field(default_factory=Receiver)
    env:object|None=None
    in_tick:bool=False
    u:np.ndarray|None=None
    rxrow:tuple|None=None
    rows:list=field(default_factory=list)
    def __post_init__(self):
        assert len(self.schedule)==200 and all(type(v) is int and v in (0,1,2) for v in self.schedule)

ACTIVE=ContextVar('r82_hidden_transport',default=None)

def env_step(self,act):
    h=ACTIVE.get()
    if h is None:return ENV_STEP(self,act)
    assert not h.in_tick and self._decision_count==h.rx.k
    if h.env is None:h.env=self
    assert h.env is self and self._dt==H and self._substeps==10
    i=h.rx.k;k=len(h.rows)
    h.in_tick=True;h.u=None;h.rxrow=None
    try:o=ENV_STEP(self,act)
    finally:h.in_tick=False
    assert h.rx.k==i+1 and len(h.rows)-k==o[-1]['substeps']
    bits(h.u,o[-1]['torque_nm'])
    # No downstream values are attached to the public information record.
    return o

def integrate(z,u,p,dt):
    h=ACTIVE.get()
    if h is None:return RK(z,u,p,dt)
    assert h.in_tick and dt==H
    if h.u is None:
        h.u=u
        h.rxrow=h.rx.issue(u,h.schedule[h.rx.k])
    else:assert h.u is u
    y,seq,n,reject,hold=h.rxrow
    x=RK(z,y,p,dt)
    h.rows.append((dt,u[0],u[1],y[0],y[1],seq,n,reject,hold))
    return x

def plain():
    ENV.step=ENV_STEP
    plant_env.rk4_step=RK

def install():
    assert ENV.step is ENV_STEP or ENV.step is env_step
    assert plant_env.rk4_step is RK or plant_env.rk4_step is integrate
    assert dynamics.rk4_step is RK
    ENV.step=env_step;plant_env.rk4_step=integrate

@contextmanager
def observe(ds):
    x=Meter(tuple(ds));t=ACTIVE.set(x)
    try:yield x
    finally:ACTIVE.reset(t)

def expected(command,ds):
    # Independent prefix-set definition used for raw audit; not the Receiver implementation.
    y=np.zeros_like(command);seq=np.full(len(command),-1,dtype=int)
    n=np.zeros(len(command),int); drop=n.copy();hold=n.copy()
    for k in range(len(command)):
        prior=seq[k-1] if k else -1
        j=[i for i in range(max(0,k-2),k+1) if i+ds[i]==k]
        seq[k]=max(j+[int(prior)])
        n[k]=len(j);drop[k]=len(j)-int(seq[k]>prior);hold[k]=int(seq[k]==prior)
        if seq[k]>=0:y[k]=command[seq[k]]
    return y,np.c_[seq,n,drop,hold]

def custody(m,u,dt):
    R=np.asarray(m.rows,dtype=float);n=len(u)
    assert R.ndim==2 and R.shape[1]==9 and n==m.rx.k and len(R)>0 and np.all(R[:,0]==H)
    cnt=np.rint(np.asarray(dt)/H).astype(int);idx=np.r_[0,np.cumsum(cnt)[:-1]]
    assert np.all((cnt>=1)&(cnt<=10)) and int(cnt.sum())==len(R)
    np.testing.assert_allclose(cnt*H,dt,rtol=0.,atol=2e-15)
    bits(R[:,1:3],np.repeat(u,cnt,axis=0))
    y=R[idx,3:5];rows=R[idx,5:9]
    bits(R[:,3:5],np.repeat(y,cnt,axis=0))
    np.testing.assert_array_equal(R[:,5:9],np.repeat(rows,cnt,axis=0))
    expected_y,led=expected(u,m.schedule[:n])
    bits(y,expected_y);np.testing.assert_array_equal(rows,led)
    assert np.all(abs(y)<=CAP+1e-12)
    return y,rows.astype(int),cnt

def algebra_fixture():
    C=np.asarray([[20.,-8.],[-20.,8.],[.13,-.81],[.22,.39],[-0.,+0.],[8.,2.],[-6.,1.],[2.,-3.]])
    out={}
    for name,d in {'d0':[0]*8,'d1':[1]*8,'d2':[2]*8,
                   'rising':[0,0,2,2,2,2,2,2],
                   'falling':[2,2,2,0,0,0,0,0],
                   'bounce':[1,1,2,2,0,1,1,1]}.items():
        r=Receiver();z=np.array([[*y,i,n,x,h] for y,i,n,x,h in (r.issue(u,k) for u,k in zip(C,d,strict=True))])
        y,w=expected(C,d)
        bits(y,z[:,:2]);np.testing.assert_array_equal(w,z[:,2:])
        if name[0]=='d':
            a=d[0];bits(y,np.concatenate((np.zeros((a,2)),C),axis=0)[:len(y)])
        if name=='rising':assert sum(w[:,3])>=2
        if name=='falling':assert sum(w[:,2])>=2 and max(w[:,1])>=2
        Cf=C.copy();Cf[4:]=-Cf[4:]
        q=Receiver();r0=np.array([q.issue(u,j)[0] for u,j in zip(Cf,d,strict=True)])
        bits(y[:4],r0[:4])
        out[name]={'issued_d':d,'ledger_seq_arrivals_reject_hold':w.tolist()}
    return out
