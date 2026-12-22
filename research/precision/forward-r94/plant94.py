"""One exact R86 native OBS/controller base, bounded fair residual and Gym transitions."""
from collections import defaultdict
from dataclasses import asdict,replace
from itertools import product
from pathlib import Path
import math,sys,hashlib
import gymnasium as gym
from gymnasium import spaces
import numpy as np
P=Path(__file__).resolve().parent
W=P.parent
sys.path.insert(0,str(W/'r93'))
import plant93 as prior
import controller93 as evidence
s=prior.s;q=s.q;b=s.b;m=s.m;DT=s.DT
MAX_J1=1.20;MAX_J2=.60
FOUR=4
SENSOR='native'
CONTEXT=('zero','deterministic','hard_reset','strong')
FORECAST={
 'zero':'filter80','deterministic':'filter80','hard_reset':'reset_filter80','strong':'filter80','ddpg':'filter80',
}
FEATURES=('q1','q2','v1','v2','err1','err2','ev1','ev2','a_ref1','a_ref2','dob1','dob2','mp','m1','m2',
          'delta_dob2','signed_evidence','known_delay_holds',*[f'last_{j}_tau{k}' for j in range(1,5) for k in (1,2)],
          'base_tau1','base_tau2','positive_or_neg_lo','positive_or_neg_hi')
assert len(FEATURES)==30 and DT==.02
COL=('scalar_normalized','scalar_actual_before_float_rounding','ray_shoulder','ray_elbow','lo','hi','pre_res_base_tau1','pre_res_base_tau2',
     'actual_increment_tau1','actual_increment_tau2','reward_native')
GRID={}
for kp,kd,ki,gate in product((0.,.5,1.2),(0.,.35),(-.70,0.,.70),(False,True)):
    if kp or kd or ki:
        key=f"t{len(GRID):02d}"
        GRID[key]=('tanh',(kp,kd,ki),gate,1.)
for ki,level in product((-.70,.70),(.5,1.)):
    GRID[f"s{len(GRID):02d}"]=('sign',(1.,.35,ki),False,level)
assert len(GRID)==38
def deterministic(obs,code):
    mode,(a,b,c),gate,scale=GRID[code]
    val=a*float(obs[5])+b*float(obs[7])+c*float(obs[11])
    out=math.tanh(val) if mode=='tanh' else (math.copysign(1.,val) if val else 0.)
    g=min(1.,max(0.,(abs(float(obs[16]))-.5)/.5)) if gate else 1.
    return float(out*scale*g)

def param(c,p,k):
    if c['stimulus']!='compound':return prior.param(c,p,k)
    if k<c['event_step']:return p
    return replace(p,mp=c['after'],b1=c['fr_after'][0],b2=c['fr_after'][1])

def scalar_range(base,ray):
    base=np.array(base,dtype=np.float64)
    ray=np.array(ray,dtype=np.float64)
    assert base.shape==ray.shape==(2,) and ray[1]==1. and np.isfinite(ray).all() and np.all(abs(base)<=s.CAP)
    lo=-MAX_J2;hi=MAX_J2
    for y,v,motor_cap,extra_cap in zip(base,ray,s.CAP,(MAX_J1,MAX_J2),strict=True):
        if v==0.:continue
        L=(-motor_cap-y)/v;H=(motor_cap-y)/v
        lo=max(lo,min(L,H),-extra_cap/abs(v));hi=min(hi,max(L,H),extra_cap/abs(v))
    assert lo<=0.<=hi
    return lo,hi

def allocate(normalized_base,physical_base,ray,lo,hi,a):
    a=float(a);assert math.isfinite(a) and abs(a)<=1.
    if a==0.:
        return normalized_base.copy(),0.
    scalar=(hi if a>0. else -lo)*a
    desired=physical_base+ray*scalar
    assert np.all(abs(desired)<=s.CAP+2e-14)
    out=np.clip(desired/s.CAP,-1.,1.)
    actual=out*s.CAP
    assert np.all(abs(actual-physical_base)<=np.array([MAX_J1,MAX_J2])+5e-14)
    return out,scalar

def feature(obs,ref,fit_param,d,dob,diff,e,issued,base,lo,hi):
    qr,vr,ar=ref
    history=np.concatenate([(issued[-j] if len(issued)>=j else q.ZERO)/s.CAP for j in range(1,FOUR+1)])
    x=np.r_[obs[:2]/np.pi,obs[2:]/4.,(qr-obs[:2])/.25,(vr-obs[2:])/1.5,ar/8.,
            dob/2.,fit_param.mp/.55,(fit_param.m1-1.)/.2,(fit_param.m2-1.)/.2,diff/.4,e,d/2.,
            history,base/s.CAP,lo/.6,hi/.6]
    assert x.shape==(len(FEATURES),) and np.isfinite(x).all()
    return np.clip(x,-10.,10.).astype(np.float32)

def reward_error(c_obs,wanted,issued,prior_issued,res,term):
    e=wanted-c_obs[:2]
    cost=(e[1]/.12)**2+.3*(e[0]/.10)**2+.05*((res[0]/1.2)**2+(res[1]/.6)**2)
    cost+=.03*np.sum((issued/s.CAP)**2)+.02*np.sum(((issued-prior_issued)/s.CAP)**2)
    return -float(min(50.,cost))-25.*int(bool(term))

class Episode:
    """Shared exact online transition; any oracle is kept outside this class's features."""
    def __init__(self,c,fit,role='ddpg',record=False):
        self.c=c;self.role=role;self.record=record
        self.ref,self.tape,self.p,z=prior.initial(c)
        self.n=0;self.evidence=0.;self.last_dob=0.;self.done=False
        self.last=q.ZERO
        self.d=c['delay']
        self.env=q.ENV(b.r49.CFG)
        self.env.reset(options=dict(physical_params=self.p,reference=self.ref,state=z,case_id=c['id']))
        self.ctrl=s.Causal(self.ref,self.env.state+self.tape[0],fit,self.d,FORECAST[role])
        if role=='strong':
            self.ctrl.ctl.kp=81.;self.ctrl.ctl.kd=18.;self.ctrl.gain=.80
        self.meter=q.Meter((self.d,)*200)
        self.external=prior.reference_pulse(c,self.p,self.ref)
        self.rows=[];self.act=[];self.plant_rows=[];self.feature_hash=hashlib.sha256()
        self.end=None;self.term=False;self.trunc=False
        self.prepare()
    def prepare(self):
        k=self.n;t=self.env.time_s
        self.raw,self.info=self.ctrl.issue(k,t)
        self.base=np.clip(np.asarray(self.raw,dtype=np.float64),-1.,1.)*s.CAP
        y=self.ctrl.y[-1];p=self.ctrl.lanes[self.d].est.physical()
        mass=q.dynamics.model_terms(y[:2],y[2:],p)[0]
        self.ray=mass[:,1]/mass[1,1]
        self.lo,self.hi=scalar_range(self.base,self.ray)
        u=np.array(self.ctrl.tele[-1][5:7],dtype=np.float64)
        _,self.evidence,_=evidence.confidence(self.evidence,u[1])
        self.obs=feature(y,self.ref.at(t),p,self.d,u,u[1]-self.last_dob,self.evidence,self.ctrl.sent,self.base,self.lo,self.hi)
        self.last_dob=float(u[1])
    def advance(self,val):
        assert not self.done
        k=self.n;t=self.env.time_s
        if self.record:self.feature_hash.update(self.obs.tobytes(order='C'))
        action,scalar=allocate(self.raw,self.base,self.ray,self.lo,self.hi,val)
        expected=np.clip(action,-1.,1.)*s.CAP
        self.ctrl.seal_preview(k,expected)
        pp=param(self.c,self.p,k)
        if pp!=self.env.plant:
            self.env.plant=pp;self.env._physical_info=asdict(pp)
        if self.record:
            with prior.plant_scope(self.c,self.external) as ledger:
                tok=q.ACTIVE.set(self.meter)
                try:_,_,term,trunc,I=self.env.step(action)
                finally:q.ACTIVE.reset(tok)
            self.plant_rows.extend(ledger['substeps'])
        else:
            # Same receiver and joint physical input, but no per-substep history is retained between holds.
            with prior.plant_scope(self.c,self.external):
                tok=q.ACTIVE.set(self.meter)
                try:_,_,term,trunc,I=self.env.step(action)
                finally:q.ACTIVE.reset(tok)
        issued=I['torque_nm']
        q.bits(issued,expected)
        y=self.env.state+self.tape[k+1]
        predicted=self.ctrl.ingest(k,issued,y)
        rew=reward_error(y,self.ref.at(self.env.time_s)[0],issued,self.last,issued-self.base,term)
        self.last=issued.copy()
        if self.record:
            self.rows.append([k,I['time_s'],I['time_s']-t,*I['q_error_rad'],*I['state_after'],*issued,*self.info,*predicted.ravel(),*y])
            self.act.append([val,scalar,*self.ray,self.lo,self.hi,*self.base,*(issued-self.base),rew])
        self.n+=1;self.done=bool(term or trunc);self.term=bool(term);self.trunc=bool(trunc)
        self.end=I['end_reason']
        if not self.done:
            self.prepare()
            y2=self.obs
        else:
            # Use a causal terminal observation from the final sample; do not issue a terminal command.
            p=self.ctrl.lanes[self.d].est.physical()
            L=self.ctrl.lanes[self.d]
            dob=b.r65.missing(self.ctrl.y,L.assumed,p)
            b0=self.last.copy()
            M=q.dynamics.model_terms(y[:2],y[2:],p)[0];ray=M[:,1]/M[1,1]
            lo,hi=scalar_range(b0,ray)
            _,loc,_=evidence.confidence(self.evidence,dob[1])
            y2=feature(y,self.ref.at(self.env.time_s),p,self.d,dob,dob[1]-self.last_dob,loc,self.ctrl.sent,b0,lo,hi)
        return y2,rew,bool(term),bool(trunc)
    def finish(self):
        assert self.done and self.record
        R=np.array(self.rows,float);n=len(R);assert R.shape==(n,35) and self.n==n
        actual,rx,sizes=q.custody(self.meter,R[:,9:11],R[:,2])
        phys=np.c_[R[:,1],R[:,3:9],R[:,9:11],R[:,2],R[:,11:18],actual,rx,sizes,(self.d,)*n,R[:,19:],R[:,18],
            [i-int(j) if j>=0 else -1 for i,j in enumerate(rx[:,0])]]
        T=np.full((200,len(m.COL)),np.nan); T[:n]=phys
        V=np.full((200,len(s.A_COL)),np.nan); V[:n]=self.ctrl.tele
        Xs=np.asarray(self.plant_rows);starts=np.r_[0,np.cumsum(sizes)[:-1]]
        E=np.full((200,len(prior.COL)),np.nan); E[:n]=np.c_[Xs[starts,1:],sizes]
        q.bits(Xs[:,1:],np.repeat(E[:n,:-1],sizes,axis=0))
        U=np.full((200,len(COL)),np.nan); U[:n]=self.act
        c=self.c
        X=dict(case_id=c['id'],pair=c['pair'],route=c['route']['family'],route_type=c['route']['kind'],posture=c['route']['posture'],
               noise=c['noise'],group=c['group'],stream=c['stream'],steps=n,role_base=self.role,complete=(self.trunc and not self.term and n==200),end_reason=self.end,
               n_substeps=int(sizes.sum()),delay=self.d,event_step=c['event_step'],stimulus=c['stimulus'],direction=c['direction'],privileged_current_parameters=False,
               raw_external_pulse_Nm=self.external.tolist(),actor_input_feature_sha256=self.feature_hash.hexdigest())
        return X,T,V,E,U

class TrainEnv(gym.Env):
    """SB3 Gymnasium wrapper. Each 12k controlled interaction segment has a known end."""
    metadata={'render_modes':[]}
    def __init__(self,cases,fits,segment,budget=12000):
        super().__init__()
        self.observation_space=spaces.Box(-10.,10.,shape=(len(FEATURES),),dtype=np.float32)
        self.action_space=spaces.Box(-1.,1.,shape=(1,),dtype=np.float32)
        self.budget=budget; self.segment=segment
        self.steps=0;self.episodes=0;self.rng=np.random.default_rng(940701+segment)
        pool=defaultdict(list)
        for c in sorted(cases,key=lambda x:x['id']):pool[(c['stimulus'],c['delay'],c['route']['posture'],c['direction'])].append(c)
        assert len(pool)==56
        self.order=sorted({k[:3] for k in pool})
        self.rng.shuffle(self.order)
        self.N=defaultdict(int)
        self.draws={}
        for k,r in sorted(pool.items()):
            self.rng.shuffle(r);self.draws[k]=r
        self.fits=fits;self.active=None;self.final=None
        self.strata_counts=defaultdict(int);self.termination_counts=defaultdict(int)
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        k=self.order[self.episodes%len(self.order)]
        sign=('up','down')[(self.episodes//len(self.order)+self.segment)%2]
        p=k+(sign,)
        C=self.draws[p]
        case=C[self.N[p]%len(C)];self.N[p]+=1
        self.episodes+=1
        self.current_stratum='|'.join(map(str,p))
        self.active=Episode(case,self.fits[case['id']]['fit'],'ddpg')
        return self.active.obs,{}
    def step(self,action):
        assert self.steps<self.budget and self.active is not None
        a=np.asarray(action,dtype=np.float32)
        if a.shape!=(1,) or not np.isfinite(a).all() or abs(a[0])>1.:raise ValueError('action outside frozen box')
        if self.active.n==0:self.strata_counts[self.current_stratum]+=1
        o,r,term,trunc=self.active.advance(a[0])
        self.steps+=1
        boundary=self.steps==self.budget
        if boundary:
            # Stable Baselines wraps this final sample as terminal_observation on truncation.
            self.final={'physical_termination':bool(term),'internal_time_limit':bool(trunc),'segment_truncation_not_physical_failure':not term,
                        'closed_step_count':self.steps,'terminal_obs_sha':hashlib.sha256(o.tobytes()).hexdigest()}
        if term:self.termination_counts[self.active.end]+=1
        if trunc:self.termination_counts['sim_time_limit']+=1
        if boundary:self.termination_counts['segment_boundary']+=1
        return o,r,term,(trunc or (boundary and not term)),{}

def bind():prior.bind()
def algebra():
    delta=[]
    for base in (np.array([0.,0.]),np.array([20.,-8.]),np.array([-18.3,3.8]),np.array([17.1,-7.95])):
        normal=base/s.CAP
        base=np.clip(normal,-1.,1.)*s.CAP
        for direction in (np.array([2.,1.]),np.array([-.53,1.]),np.array([0.,1.])):
            lo,hi=scalar_range(base,direction)
            n,t=allocate(normal,base,direction,lo,hi,0.)
            q.bits(n,normal);assert t==0.
            for x in (-1.,-.7,-.1,.1,.7,1.):
                n,c=allocate(normal,base,direction,lo,hi,x)
                v=n*s.CAP-base;np.testing.assert_allclose(v,c*direction,atol=6e-14,rtol=0.)
                delta.append(np.max(np.abs(v)))
    for xi in (np.array([-1.,.41]),np.array([.8,1.3])):
        I=q.dynamics.model_terms(xi,np.array([.2,-.4]),b.r49.phys(dict(nuisance=[1.,1.,.05,.05],before=.15)))[0]
        c=np.linalg.solve(I,.6*I[:,1]/I[1,1])
        assert abs(c[0])<2e-14
    return dict(feature_count=len(FEATURES),analytic_signed_caps_and_zero=True,
                analytic_zero_estimated_instant_J1_accel=True,largest_checked_increment=float(max(delta)),deterministic_grid_nonzero_candidates=len(GRID))
