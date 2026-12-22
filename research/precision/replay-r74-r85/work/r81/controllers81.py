"""One-proposal attribution arms. No test assets, training, or actuator truth in the policy."""
from collections import deque
from dataclasses import asdict,replace
from pathlib import Path
import math,sys

P=Path(__file__).resolve().parent
W=P.parent
sys.path.insert(0,str(W/'r80'))
import run_r80 as orig
from bank81 import Path81
import plan

np=orig.np;rc=orig.rc;rb=orig.rb;b=orig.b;act=orig.act
LIM=orig.LIMIT;CAP=orig.CAP
PROFILES=tuple(act.PROFILES)
assert PROFILES==plan.PROFILES and tuple(rc.SEEDS)==plan.SEEDS
assert (round(1000*rb.HORIZON*.02),rb.PROBE_GAIN,rc.MARGIN,rb.WIDTH)==plan.FIXED_GATE
assert b.r65.GAIN==.60
OLD_ROUTE=orig.use_route
FITS={}; JOBS=[]
COLUMNS=orig.COLUMNS+('delivered_same_state_dob_J1_Nm','delivered_same_state_dob_J2_Nm')

def route(spec):
    if isinstance(spec,dict) and spec.get('family','').startswith('r81-'):return Path81(spec)
    return OLD_ROUTE(spec)

def bind():
    orig.wire()
    rc.path_dispatch=route;rc.route_binding()

def context(weights,fits,jobs):
    global FITS,JOBS
    # Actor assets are already frozen; load only old necessary baselines, original references and weights.
    old=orig.schema() if any(j['mode']=='r68' for j in jobs) else [j for j in orig.schema() if j[1]!='r68']
    orig.context(weights,fits,old)
    rc.path_dispatch=route;rc.route_binding()
    FITS=fits;JOBS=jobs

class ClassicalDOB(b.r65.Task):
    """Fixed gain, no learned action. Same R65 recurrence, in-process globals never changed."""
    def __init__(self,cases,fits,kp,kd,gain):
        self.kp81=float(kp);self.kd81=float(kd);self.gain81=float(gain)
        super().__init__(cases,fits,capture=True)
        self.mode='dob'
    def obs(self):
        self.ctl.kp,self.ctl.kd=self.kp81,self.kd81
        return super().obs()
    def step(self,action):
        assert self.mode=='dob'
        c=self.c;e=self.e;k=self.k;s=self.s
        onset=k==c['event_step']
        if onset:
            bt=[e.plant.b1,e.plant.b2];bf=c.get('fr_after',c['nuisance'][2:])
            e.plant=replace(e.plant,b1=bf[0],b2=bf[1])
        model=s.physical();res=b.r65.missing(self.ys,self.us,model);request=self.gain81*res
        anchor,scale,axis,room=b.r65.r57.asymmetric(self.raw,request);raw=anchor+scale*request
        obs_i,raw_sample,y=self.source(k);z=e.state.copy()
        if onset:
            rr=self.ref.at(e.time_s)
            self.ev=dict(k=k,t=e.time_s,z=z.tolist(),ref_qdot=rr[1].tolist(),ref_qddot=rr[2].tolist(),
                         before=e.plant.mp,after=c['after'],friction_before=bt,friction_after=bf)
            e.plant=replace(e.plant,mp=c['after']);e._physical_info=asdict(e.plant)
        _,_,term,trunc,inf=e.step(raw/LIM)
        self.last=float(inf['torque_nm'][1]);self.us.append(inf['torque_nm'].copy());self.ys.append(e.state+self.n[k+1]);pre=self.integral
        applied=inf['torque_nm']-anchor;aw=applied[1]
        if not ((raw[1]>=LIM[1] or aw>=.60-1e-10) and self.ep>0 or (raw[1]<=-LIM[1] or aw<=-.60+1e-10) and self.ep<0):
            self.integral=float(np.clip(pre+b.r55.DT*self.ep,-.20,.20))
        s.push(self.us[k],self.ys[k+1]);self.k+=1
        self.trace.append(dict(b.r49.row(k,raw,s,term,trunc,inf),base=self.raw.tolist(),delta=None,
            integral_before=pre,integral_after=self.integral,measured_error2=self.ep,
            request=request.tolist(),scale=scale,res_limit_scaling=axis,headroom_scaling=room,actual=applied.tolist(),
            q_meas=y[:2].tolist(),z_pre=z.tolist(),obs_i=obs_i,est_i=k,est_u=self.us[k].tolist(),raw_sample=raw_sample.tolist(),
            pred=y.tolist(),observed_missing=res.tolist()))
        return self.obs(),0.,term,trunc,{}

class Rule:
    def __init__(self,mode,k,d):
        assert mode in ('sign','pd','zero')
        self.spec=mode,float(k),float(d)
        self.calls=0
    def choose(self,angle_error,speed_error,lo,hi):
        self.calls+=1
        mode,k,d=self.spec
        if mode=='sign':return k*(hi if angle_error>0. else lo if angle_error<0. else 0.)
        if mode=='pd':return float(np.clip(k*angle_error+d*speed_error,lo,hi))
        return 0.

class ProposalTask(b.Task):
    """The original utility gate calls this override exactly once per eligible decision."""
    def projected(self,o,proposal):
        assert self.project is None and proposal.__class__ is Rule
        # The rule receives scalars from arrived measurement/current declared reference and original geometry only.
        vel=float(self.ref.at(self.e.time_s)[1][1]-self.ys[self.k][3])
        beta=float(proposal.choose(float(self.ep),vel,self.bl,self.bh))
        assert self.bl-1e-12<=beta<=self.bh+1e-12
        self.project=([0.,0.],beta)
        return (0.,)

def original_jobs():
    return [dict(name='R65',mode='dob',seed=0,setting=0.)]+[
        dict(name=f'RL{s}',mode='utility',seed=s,setting=0.) for s in plan.SEEDS]

def dev_jobs():
    return original_jobs()+[dict(name=k,mode='tuned',setting=list(v)) for k,v in plan.DOB.items()]+[
        dict(name=k,mode='proposal',setting=list(v)) for k,v in plan.PROPOSALS.items()]

def test_jobs(lock):
    J=original_jobs()+[dict(name='R68',mode='r68',seed=0,setting=0.),
                       dict(name='AdaptiveCT',mode='adaptive',seed=0,setting=0.)]
    for k in sorted(set(lock['roles']['classical'].values())-{None}):
        J.append(dict(name=k,mode='tuned',setting=list(plan.DOB[k])))
    for k in sorted(set(lock['roles']['proposal'].values())-{None}):
        J.append(dict(name=k,mode='proposal',setting=list(plan.PROPOSALS[k])))
    assert len({j['name'] for j in J})==len(J)
    return J

def raw_new(c,j):
    mode=j['mode'];pars=j['setting']
    if mode=='tuned':
        e=ClassicalDOB([c],FITS,*pars);g=None
        pi=b.r55.zero
    else:
        assert mode=='proposal'
        e=ProposalTask([c],FITS,None,capture=True)
        rule=Rule(*pars);g=rb.Gate('utility',rule,0.)
        pi=g
    row=b.r60.score(e,c,pi);T=e.trace;n=len(T)
    dt=np.asarray([x['dt'] for x in T]);u=np.asarray([x['u'] for x in T])
    d=np.asarray([x['dob'] for x in T]) if g else None
    base=np.clip(np.asarray([x['base'] for x in T]),-LIM,LIM)
    dob=np.clip((base+d)/LIM,-1.,1.)*LIM if g else u.copy()
    delta=u-dob
    nan=np.full(n,np.nan);ready=min(n,rb.READY)
    G=np.asarray(g.gains) if g else np.zeros(n);U=np.asarray(g.utilities) if g else nan
    B=np.asarray(g.candidates) if g else nan
    signal=np.asarray(g.signals) if g else np.abs([x['measured_error2'] for x in T])*180/np.pi
    beta=np.asarray([x['beta'] for x in T]) if g else nan
    if g:
        assert rule.calls==n-ready and np.isfinite(U[ready:]).all() and np.isnan(U[:ready]).all()
        np.testing.assert_array_equal(beta[ready:],(G*B)[ready:])
        assert np.all(beta[:ready]==0.) and np.all(delta[G==0.]==0.)
    I=np.asarray([x['obs_i'] for x in T],int)
    np.testing.assert_array_equal(I,np.arange(n))
    if g:np.testing.assert_allclose(delta,np.asarray([x['increment'] for x in T]),atol=5e-14,rtol=0.)
    Z=np.c_[[x['t'] for x in T],np.asarray([x['q'] for x in T]),np.asarray([x['z'] for x in T]),
        u,dob,G,signal,U,B,beta,dt,nan,nan,I]
    arr=np.full((200,len(rc.COLUMNS)),np.nan);arr[:n]=Z
    E=np.sum(dt[:,None]*u**2,axis=0);D=np.sum(dt[:,None]*delta**2,axis=0)
    pairs=dict(motor_effort=E.tolist(),residual_energy=D.tolist(),residual_energy_total=float(sum(D)),
          near_motor=np.mean(abs(u)>=.99*LIM,axis=0).tolist(),nonzero_duty=float(np.mean(G>0.)),
          gate_mean=float(np.mean(G)),gate_full_duty=float(np.mean(G==rb.PROBE_GAIN)) if g else 0.)
    return row|rb.meta(c)|rc.common(c)|pairs|dict(arm=j['name'],mode=mode,seed=0,setting=pars,
          end_reason=T[-1]['end'],last_time_s=float(T[-1]['t'])),arr

def run(c,j,p):
    mode=j['mode']
    if mode in ('dob','utility','r68','adaptive'):
        S,T=orig.run(c,(j['name'],mode,j['seed'],j['setting']),p)
    else:
        with act.observe(p) as meter:S,T=raw_new(c,j)
        n=S['steps'];dt=T[:n,16];cmd=T[:n,7:9]
        out,sub,src,arr=act.receipted_decisions(meter,dt,cmd)
        X=np.full((200,6),np.nan);X[:n]=np.c_[out,sub,src,arr]
        T=np.c_[T,X]
        S|=dict(actuator_level_offline_only=p,posture=c['route']['posture'],
             command_effort_Nm2_s=S['motor_effort'],delivered_effort_Nm2_s=np.sum(dt[:,None]*out**2,axis=0).tolist(),
             delivered_near_limit=np.mean(abs(out)>=.99*LIM,axis=0).tolist(),n_verified_RK4_substeps=int(sum(sub)))
    assert act.ACTIVE.get() is None and b.r65.GAIN==.60
    n=S['steps'];V=T[:n];C=V[:,7:9];B=V[:,9:11];dt=V[:,16];Y=V[:,20:22]
    delay,dead=act.PROFILES[p]
    # Offline only: hypothetical zero-residual command on exactly this recorded state path,
    # through the same actuator, not the causal trajectory of a second controller.
    arr=np.zeros_like(B)
    if n>delay:arr[delay:]=B[:n-delay]
    Y0=act.receive(arr,dead)
    out=np.full((200,2),np.nan);out[:n]=Y0
    pred_calls=(max(0,n-rb.READY) if mode in ('utility','proposal') else 0)
    if mode in ('utility','proposal'):
        assert int(np.isfinite(V[:,13]).sum())==pred_calls
        assert np.all(abs(C-B)<=2*CAP+1e-12)
    elif mode=='tuned':assert np.array_equal(C,B) and np.array_equal(Y,Y0)
    assert np.all(abs(C)<=LIM+1e-12) and np.all(abs(Y)<=LIM+1e-12)
    A=np.diff(C,axis=0) if n>1 else np.zeros((1,2))
    E=lambda z:np.sum(dt[:,None]*z**2,axis=0).tolist()
    extras=dict(command_dose_Nm2_s=E(C-B),delivered_dose_Nm2_s=E(Y-Y0),
        mean_abs_delta_command_Nm=np.mean(abs(A),axis=0).tolist(),sumsq_delta_command_Nm2=np.sum(A*A,axis=0).tolist(),
        independent_route=c['route']['family'],nominal_forecast_calls=pred_calls,
        candidate_options_per_eligible_decision=1 if mode in ('utility','proposal') else 0 if mode in ('dob','tuned','adaptive') else None,
        known_reference_preview=4 if mode=='r68' else 0)
    return S|extras,np.c_[T,out]

def run_case(c):
    return [run(c,j,p) for p in PROFILES for j in JOBS]
