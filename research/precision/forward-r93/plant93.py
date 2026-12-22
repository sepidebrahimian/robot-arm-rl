"""Fresh R93 plant challenges after unchanged motor delivery; no metadata to policies."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict,replace
import numpy as np
import controller93 as g
import bank93 as b93
s=g.s;b=s.b;q=s.q;m=s.m
D=q.dynamics
EXP=ContextVar('r93_plant_only_condition',default=None)
COL=('true_mp_kg','true_b1','true_b2','external_1_Nm','external_2_Nm','net_joint_1_Nm','net_joint_2_Nm','physical_substeps')

def param(c,p,k):
    n=k-c['event_step']
    if n<0:return p
    st=c['stimulus']
    if st=='visc':return replace(p,b1=c['fr_after'][0],b2=c['fr_after'][1])
    if st=='step':return replace(p,mp=c['after'])
    if st=='ramp':
        m1=c['after'] if n>=b93.RAMP-1 else c['before']+(c['after']-c['before'])*(n+1)/b93.RAMP
        return replace(p,mp=m1)
    assert st in ('sham','pulse-short','pulse-long')
    return p

def reference_pulse(c,p,ref):
    if not c['pulse_holds']:return q.ZERO
    x,v,a=ref.at(c['event_step']*s.DT)
    zd=np.r_[x,v]
    M,C,G,B=D.model_terms(x,v,p)
    before=M@a+C+G+B
    np.testing.assert_allclose(D.state_derivative(zd,before,p)[2:],a,rtol=0.,atol=5e-14)
    p1=replace(p,mp=c['payload_witness_target_kg'])
    target=D.state_derivative(zd,before,p1)[2:]
    add=M@(target-a)
    assert np.isfinite(add).all() and np.linalg.norm(add)>1e-8
    try_value=D.state_derivative(zd,before+add,p)[2:]
    np.testing.assert_allclose(try_value,target,rtol=0.,atol=5e-14)
    return add

def pulse(c,k,u):
    return u if c['event_step']<=k<c['event_step']+c['pulse_holds'] else q.ZERO

def downstream(z,u,p,dt):
    ex=EXP.get(); h=q.ACTIVE.get()
    if ex is None or h is None:return q.integrate(z,u,p,dt)
    assert h.in_tick and dt==q.H and (h.env is not None)
    if h.u is None:
        k=h.rx.k
        external=pulse(ex['c'],k,ex['constant_pulse'])
        ex['current_external']=external
    else:
        k=h.rx.k-1
        external=ex['current_external']
    # Underlying dynamics object and motor receipt are issued by R82 and preserved.
    if not np.any(external):
        out=q.integrate(z,u,p,dt)
    else:
        if h.u is None:
            h.u=u;h.rxrow=h.rx.issue(u,h.schedule[h.rx.k])
        else:assert h.u is u
        recieved,j,n,reject,hold=h.rxrow
        out=q.RK(z,recieved+external,p,dt)
        h.rows.append((dt,u[0],u[1],recieved[0],recieved[1],j,n,reject,hold))
    y=h.rxrow[0]
    net=y+external if np.any(external) else y
    ex['substeps'].append((k,p.mp,p.b1,p.b2,*external,*net))
    return out

@contextmanager
def plant_scope(c,external):
    assert q.plant_env.rk4_step is q.integrate and q.dynamics.rk4_step is q.RK
    data={'c':c,'constant_pulse':external,'substeps':[],'current_external':q.ZERO}
    tok=EXP.set(data);q.plant_env.rk4_step=downstream
    try:yield data
    finally:
        q.plant_env.rk4_step=q.integrate;EXP.reset(tok)

def bind():s.bind()

def initial(c):
    ref=s.r85.Path81(c['route'])
    tape=b.r49.tape(c['test_seed'],c['noise'])
    p=b.r49.phys(c)
    z=b.r60.r54.start(c,ref)
    return ref,tape,p,z

def simulate(c,cal,arm,fixed):
    ref,tape,p,z=initial(c)
    e=q.ENV(b.r49.CFG)
    e.reset(options=dict(physical_params=p,reference=ref,state=z,case_id=c['id']))
    d=c['delay'];ds=(d,)*200
    ctr=g.Controller(ref,e.state+tape[0],cal,d,arm,fixed)
    X=[]
    ext=reference_pulse(c,p,ref)
    with plant_scope(c,ext) as ledger, q.observe(ds) as meter:
        for k in range(200):
            t=e.time_s
            a,info=ctr.issue(k,t)
            ctr.seal_preview(k,np.clip(np.asarray(a,dtype=np.float64),-1.,1.)*s.CAP)
            pk=param(c,p,k)
            if pk!=e.plant:
                e.plant=pk;e._physical_info=asdict(pk)
            _,_,term,trunc,I=e.step(a)
            u=I['torque_nm']
            y=e.state+tape[k+1]
            pred=ctr.ingest(k,u,y)
            X.append([k,I['time_s'],I['time_s']-t,*I['q_error_rad'],*I['state_after'],*u,*info,*pred.ravel(),*y])
            if term or trunc:break
    R=np.array(X,float);n=len(R);assert R.shape==(n,35)
    dU=R[:,9:11];dT=R[:,2]
    actual,rx,sizes=q.custody(meter,dU,dT)
    phys=np.c_[R[:,1],R[:,3:9],dU,dT,R[:,11:18],actual,rx,sizes,ds[:n],R[:,19:],R[:,18],
               [i-int(j) if j>=0 else -1 for i,j in enumerate(rx[:,0])]]
    T=np.full((200,len(m.COL)),np.nan); T[:n]=phys
    V=np.full((200,len(s.A_COL)),np.nan); V[:n]=ctr.tele
    Xs=np.asarray(ledger['substeps'])
    starts=np.r_[0,np.cumsum(sizes)[:-1]]
    assert len(Xs)==sum(sizes)
    assert np.array_equal(Xs[:,0],np.repeat(np.arange(n),sizes))
    E=np.full((200,len(COL)),np.nan); E[:n]=np.c_[Xs[starts,1:],sizes]
    q.bits(Xs[:,1:],np.repeat(E[:n,:-1],sizes,axis=0))
    W=np.full((200,len(g.COL)),np.nan);W[:n]=ctr.R93
    M=dict(arm=arm,case_id=c['id'],pair=c['pair'],route=c['route']['family'],route_type=c['route']['kind'],
            posture=c['route']['posture'],noise=c['noise'],group=c['group'],stream=c['stream'],
            steps=n,complete=bool(trunc and not term and n==200),end_reason=I['end_reason'],n_substeps=int(sizes.sum()),
            delay=d,event_step=c['event_step'],stimulus=c['stimulus'],direction=c['direction'],privileged_current_parameters=False,
            raw_external_pulse_Nm=ext.tolist(),fixed_dose_lambda=(fixed if arm=='static_dose' else None))
    return M,T,V,E,W

def audit_plant(c,M,T,V,E,W):
    n=s.validate(c,M|{'arm':g.BASE_MODEL[M['arm']]},T,V)
    assert E.shape==(200,len(COL)) and np.isnan(E[n:]).all()
    assert W.shape==(200,len(g.COL)) and np.isnan(W[n:]).all() and np.isfinite(W[:n]).all()
    np.testing.assert_array_equal(E[:n,-1],T[:n,23])
    event=c['event_step'];ref,tape,p,z0=initial(c)
    q.bits(T[:n,37:41],T[:n,3:7]+tape[1:n+1])
    ext=reference_pulse(c,p,ref)
    q.bits(ext,np.array(M['raw_external_pulse_Nm']))
    P=[param(c,p,k) for k in range(n)]
    U=np.stack([pulse(c,k,ext) for k in range(n)])
    q.bits(E[:n,:3],np.array([[v.mp,v.b1,v.b2] for v in P]))
    q.bits(U,E[:n,3:5])
    q.bits(np.where(np.any(U!=0.,axis=1,keepdims=True),T[:n,17:19]+U,T[:n,17:19]),E[:n,5:7])
    if c['stimulus'].startswith('pulse'):
        assert c['before']==c['after'] and np.all(E[:n,0]==c['before'])
        assert np.count_nonzero(np.any(U!=0.,axis=1))==max(0,min(n-event,c['pulse_holds']))
    else:assert np.all(U==0.)
    checked=0
    selected=(0,1,event-1,event,event+1,event+4,event+5,event+9,event+10,event+24,event+49,event+50,197)
    for k in sorted(set(k for k in selected if k<n)):
        z=T[k-1,3:7].copy() if k else z0.copy()
        motor=T[k,17:19]
        u=motor+U[k] if np.any(U[k]) else motor
        for _ in range(int(T[k,23])):z=q.RK(z,u,P[k],q.H);checked+=1
        q.bits(z,T[k,3:7])
    return n,checked,z0+tape[0]
