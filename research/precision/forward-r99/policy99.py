"""One causal relative-total-command interval on exact R94 allocation; no learning."""
from pathlib import Path
import math,sys,json
import numpy as np
P=Path(__file__).resolve().parent;W=P.parent
sys.path.insert(0,str(W/'r96b'))
import policy96b as b
from policy96b import p,e,a,t
LEVELS=(0.,.025,.05,.1)
IDENTITY=-1.
DELTA_CAP=np.array([p.MAX_J1,p.MAX_J2],dtype=np.float64)
COL=('proposal_a','proposal_scalar','applied_a','applied_scalar','interval_lo','interval_hi','bound_J1','bound_J2','prev_base_J1','prev_base_J2','prev_issued_J1','prev_issued_J2')
def project(proposal,base,ray,lo,hi,prev_b,prev_u,slack):
    a0=float(proposal);assert math.isfinite(a0) and -1.<=a0<=1.
    assert lo<=0.<=hi and ray[1]==1. and slack in (*LEVELS,IDENTITY)
    c0=(hi if a0>0 else -lo)*a0 if a0 else 0.
    # Identity is EXACT, including the original normalized action and allocation.
    if slack==IDENTITY:
        return a0,np.array([a0,c0,a0,c0,lo,hi,0.,0.,*prev_b,*prev_u])
    h=np.maximum(abs(base-prev_b)+slack*DELTA_CAP,abs(base-prev_u))
    d=base-prev_u;L=float(lo);H=float(hi)
    for j in (0,1):
        v=float(ray[j])
        if v==0.:
            assert abs(d[j])<=h[j]+2e-14
            continue
        x,y=(-float(h[j])-float(d[j]))/v,(float(h[j])-float(d[j]))/v
        # Both intervals include zero by construction, including rounding endpoints.
        l,u=min(x,y),max(x,y)
        assert l<=2e-13 and u>=-2e-13
        L=max(L,min(l,0.));H=min(H,max(u,0.))
    assert lo<=L<=0.<=H<=hi
    c=float(np.clip(c0,L,H))
    if c==c0:out=a0
    elif c==0.:out=0.
    else:
        s=hi if c>0 else -lo;assert s>0.
        out=float(np.clip(c/s,-1.,1.))
    actual=(hi if out>0 else -lo)*out if out else 0.
    assert abs(actual-c)<=2e-14 and abs(actual)<=abs(c0)+2e-14
    assert np.all(abs(base+ray*actual-prev_u)<=h+2e-13)
    return out,np.array([a0,c0,out,actual,L,H,*h,*prev_b,*prev_u])
def model_for(parent,models):
    return b.Analytical(json.loads((W/'r96b/run/selection.json').read_text())['accuracy_first']) if parent=='analytical' else models[parent]
def algebra():
    rng=np.random.default_rng(99)
    active=0
    for _ in range(1200):
        base=rng.uniform(-1,1,2)*p.s.CAP;prev_b=rng.uniform(-1,1,2)*p.s.CAP
        prev_u=rng.uniform(-1,1,2)*p.s.CAP;ray=np.r_[rng.uniform(-1.5,2.),1.]
        lo,hi=p.scalar_range(base,ray);a0=float(rng.uniform(-1,1))
        out,z=project(a0,base,ray,lo,hi,prev_b,prev_u,IDENTITY);assert out==a0
        for L in LEVELS:
            out,z=project(a0,base,ray,lo,hi,prev_b,prev_u,L)
            assert abs(out)<=abs(a0)+2e-14
            active+=int(out!=a0)
    # Construct explicit cross-direction constraint; zero always feasible.
    base=np.array([.1,.1]);old=np.zeros(2);ray=np.array([1.,1.])
    out,z=project(1.,base,ray,-.6,.6,old,old,0.)
    assert out==0. and z[4]<=0<=z[5]
    assert active>100
    return dict(identity_exact=True,random_checks=6000,zero_feasible=True,active_projection=active,relative_bound_not_absolute_physical_safety=True)
def simulation(c,fit,role,models,det,parent=None,slack=None):
    if parent is None:
        M,T,V,E,U=e.sim(c,fit,role,code=det if role=='deterministic' else None);Z=np.full((200,len(COL)),np.nan)
        return M,T,V,E,U,Z
    f=model_for(parent,models);env=p.Episode(c,fit,'ddpg',record=True)
    prev_b=p.q.ZERO.copy();Z=[]
    while not env.done:
        proposal=float(f.predict(env.obs,deterministic=True)[0][0])
        base=env.base.copy();prev_u=env.last.copy()
        out,row=project(proposal,base,env.ray,env.lo,env.hi,prev_b,prev_u,slack)
        env.advance(out)
        if slack!=IDENTITY:assert np.all(abs(env.last-prev_u)<=row[6:8]+2e-12)
        Z.append(row);prev_b=base
    M,T,V,E,U=env.finish();B=np.full((200,len(COL)),np.nan);B[:M['steps']]=np.array(Z)
    p.q.bits(B[:M['steps'],2],U[:M['steps'],0])
    M.update(arm=role,actor_tag=parent if parent!='analytical' else None,role_base='ddpg',parent_policy=parent,projection_slack=slack,nonlearning_analytical=(parent=='analytical'),relative_total_command_constraint=True)
    return M,T,V,E,U,B
def replay(c,res,fit,models,det,parent=None,slack=None):
    M,T,V,E,U,Z=res
    if parent is None:
        assert np.isnan(Z).all()
        return e.check(c,M,T,V,E,U,fit,code=det if M['arm']=='deterministic' else None)
    # Independent reconstruct of past-only controller, exact allocator geometry, and causal state.
    import hashlib
    q=p.q;s=p.s;b0=p.b;g=p.evidence
    n=M['steps'];e0=c['event_step'];d=c['delay'];f=model_for(parent,models)
    n0=s.validate(c,M|{'arm':p.FORECAST['ddpg']},T,V);assert n0==n
    assert E.shape==(200,len(p.prior.COL)) and U.shape==(200,len(p.COL))
    assert np.isnan(E[n:]).all() and np.isnan(U[n:]).all() and np.isfinite(U[:n]).all()
    ref,tape,base,z0=p.prior.initial(c);true_ext=p.prior.reference_pulse(c,base,ref)
    q.bits(true_ext,np.array(M['raw_external_pulse_Nm']))
    q.bits(T[:n,37:41],T[:n,3:7]+tape[1:n+1]);q.bits(E[:n,-1],T[:n,23])
    conf=0.;last=0.;prior_issued=q.ZERO.copy();prev_b=q.ZERO.copy()
    ctrl=s.Causal(ref,z0+tape[0],fit,d,p.FORECAST['ddpg']);H=hashlib.sha256()
    for k in range(n):
        t0=T[k-1,0] if k else 0.
        orig,_=ctrl.issue(k,t0);base_u=np.clip(orig,-1.,1.)*s.CAP
        dd=np.array(ctrl.tele[-1][5:7],dtype=np.float64);_,conf,_=g.confidence(conf,dd[1])
        y=ctrl.y[-1];ps=ctrl.lanes[d].est.physical();inertia=q.dynamics.model_terms(y[:2],y[2:],ps)[0];ray=inertia[:,1]/inertia[1,1];l,h=p.scalar_range(base_u,ray)
        x=p.feature(y,ref.at(t0),ps,d,dd,dd[1]-last,conf,ctrl.sent,base_u,l,h);H.update(x.tobytes(order='C'));last=dd[1]
        proposal=float(f.predict(x,deterministic=True)[0][0]);act,z=project(proposal,base_u,ray,l,h,prev_b,prior_issued,slack)
        q.bits(z,Z[k]);u,sc=p.allocate(orig,base_u,ray,l,h,act);issued=np.clip(u,-1.,1.)*s.CAP
        if slack!=IDENTITY:assert np.all(abs(issued-prior_issued)<=z[6:8]+2e-12)
        ctrl.seal_preview(k,issued);q.bits(issued,T[k,7:9]);ctrl.ingest(k,issued,T[k,37:41].copy());q.bits(np.array(ctrl.tele[-1]),V[k])
        rew=p.reward_error(T[k,37:41],ref.at(T[k,0])[0],issued,prior_issued,issued-base_u,bool(not M['complete'] and k==n-1))
        q.bits(np.r_[act,sc,ray,l,h,base_u,issued-base_u,rew],U[k]);prior_issued=issued;prev_b=base_u
    assert H.hexdigest()==M['actor_input_feature_sha256'] and np.isnan(Z[n:]).all()
    P=[p.param(c,base,k) for k in range(n)];ext=np.stack([p.prior.pulse(c,k,true_ext) for k in range(n)])
    q.bits(E[:n,:3],np.array([[v.mp,v.b1,v.b2] for v in P]));q.bits(ext,E[:n,3:5]);q.bits(np.where(np.any(ext!=0.,axis=1,keepdims=True),T[:n,17:19]+ext,T[:n,17:19]),E[:n,5:7])
    phys=0
    for k in sorted(set(k for k in (0,1,e0-1,e0,e0+1,e0+4,e0+5,e0+9,e0+10,e0+24,e0+49,e0+50,197) if 0<=k<n)):
        st=T[k-1,3:7].copy() if k else z0.copy();motor=T[k,17:19];u=(motor+ext[k]) if np.any(ext[k]) else motor
        for _ in range(int(T[k,23])):st=q.RK(st,u,P[k],q.H);phys+=1
        q.bits(st,T[k,3:7])
    return n,phys
