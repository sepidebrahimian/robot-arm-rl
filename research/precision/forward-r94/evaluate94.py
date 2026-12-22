"""One physical qualification runner and separate stored-prefix exact replay."""
import hashlib
import numpy as np
import plant94 as p
import train94 as t
q=p.q;s=p.s;b=p.b;g=p.evidence
CAUSAL_FIELDS=('model_role','actor_tag','validation_comparator_code')
def choice(role,model=None,code=None):
    if model is not None:
        assert role.startswith('ddpg_')
        return lambda obs:float(model.predict(obs,deterministic=True)[0][0]),'ddpg'
    if role=='deterministic' or role in p.GRID:
        k=role if code is None else code
        assert k in p.GRID
        return lambda obs:p.deterministic(obs,k),'deterministic'
    assert role in ('zero','strong','hard_reset')
    return lambda obs:0.,role
def sim(c,fit,role,model=None,code=None):
    policy,kind=choice(role,model,code)
    env=p.Episode(c,fit,kind,record=True)
    x=env.obs
    while not env.done:
        y=policy(x)
        x,_,_,_=env.advance(y)
    M,T,V,E,U=env.finish()
    M.update(arm=role,actor_tag=role if model is not None else None,validation_comparator_code=(code or role) if kind=='deterministic' else None)
    return M,T,V,E,U

def check(c,M,T,V,E,U,fit,model=None,code=None):
    n=M['steps'];e=c['event_step'];d=c['delay']
    name=M['arm'];fn,kind=choice(name,model,code)
    n0=s.validate(c,M|{'arm':p.FORECAST[kind]},T,V)
    assert n0==n and E.shape==(200,len(p.prior.COL)) and U.shape==(200,len(p.COL))
    assert np.isnan(E[n:]).all() and np.isnan(U[n:]).all() and np.isfinite(U[:n]).all()
    ref,tape,base,z0=p.prior.initial(c)
    true_ext=p.prior.reference_pulse(c,base,ref)
    q.bits(true_ext,np.array(M['raw_external_pulse_Nm']))
    q.bits(T[:n,37:41],T[:n,3:7]+tape[1:n+1])
    q.bits(E[:n,-1],T[:n,23])
    conf=0.;last=0.;prior_issued=q.ZERO
    ctrl=s.Causal(ref,z0+tape[0],fit,d,p.FORECAST[kind])
    if kind=='strong':ctrl.ctl.kp,ctrl.ctl.kd,ctrl.gain=81.,18.,.80
    H=hashlib.sha256()
    for k in range(n):
        t0=T[k-1,0] if k else 0.
        orig,_=ctrl.issue(k,t0)
        base_u=np.clip(orig,-1.,1.)*s.CAP
        dd=np.array(ctrl.tele[-1][5:7],dtype=np.float64)
        _,conf,_=g.confidence(conf,dd[1])
        y=ctrl.y[-1];ps=ctrl.lanes[d].est.physical()
        inertia=q.dynamics.model_terms(y[:2],y[2:],ps)[0]
        ray=inertia[:,1]/inertia[1,1]
        l,h=p.scalar_range(base_u,ray)
        f=p.feature(y,ref.at(t0),ps,d,dd,dd[1]-last,conf,ctrl.sent,base_u,l,h)
        H.update(f.tobytes(order='C'))
        last=dd[1]
        act=fn(f)
        u,x=p.allocate(orig,base_u,ray,l,h,act)
        issued=np.clip(u,-1.,1.)*s.CAP
        ctrl.seal_preview(k,issued)
        q.bits(issued,T[k,7:9])
        ctrl.ingest(k,issued,T[k,37:41].copy())
        q.bits(np.array(ctrl.tele[-1]),V[k])
        r=p.reward_error(T[k,37:41],ref.at(T[k,0])[0],issued,prior_issued,issued-base_u,bool(not M['complete'] and k==n-1))
        q.bits(np.r_[act,x,ray,l,h,base_u,issued-base_u,r],U[k])
        prior_issued=issued
    assert H.hexdigest()==M['actor_input_feature_sha256']
    P=[p.param(c,base,k) for k in range(n)]
    ext=np.stack([p.prior.pulse(c,k,true_ext) for k in range(n)])
    q.bits(E[:n,:3],np.array([[v.mp,v.b1,v.b2] for v in P]))
    q.bits(ext,E[:n,3:5])
    q.bits(np.where(np.any(ext!=0.,axis=1,keepdims=True),T[:n,17:19]+ext,T[:n,17:19]),E[:n,5:7])
    phys=0
    selected=(0,1,e-1,e,e+1,e+4,e+5,e+9,e+10,e+24,e+49,e+50,197)
    for k in sorted(set(k for k in selected if k<n)):
        st=T[k-1,3:7].copy() if k else z0.copy()
        motor=T[k,17:19];u=(motor+ext[k]) if np.any(ext[k]) else motor
        for _ in range(int(T[k,23])):st=q.RK(st,u,P[k],q.H);phys+=1
        q.bits(st,T[k,3:7])
    return n,phys
