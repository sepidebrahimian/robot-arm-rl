"""R88: observation-only extension to the unchanged R86 causal controller."""
from dataclasses import asdict
from pathlib import Path
import math,sys
import numpy as np
P=Path(__file__).resolve().parent
W=P.parent
sys.path.insert(0,str(W/'r86'))
import controller86 as s
b=s.b; q=s.q; m=s.m; DT=s.DT
TAU=.04;RHO=math.exp(-DT/TAU);ALPHA=1-RHO
DELTA=2*math.pi/4096
SENSORS=('native','qdirect','qder')
ARMS=s.ARMS[:4]
assert DT==.02 and b.r49.SENSOR==dict(mild=[.0005,.0005,.005,.005],stress=[.002,.002,.025,.025])

def quantize(angle):
    return np.rint(angle/DELTA)*DELTA

class Sensor:
    def __init__(self,mode):
        assert mode in SENSORS
        self.mode=mode;self.previous=None;self.v=np.zeros(2,dtype=np.float64)
    def sample(self,state,noise):
        if self.mode=='native':
            return state+noise
        x=quantize(state[:2]+noise[:2])
        if self.mode=='qdirect':
            return np.r_[x,state[2:]+noise[2:]]
        # Do not read direct velocity/noise, including at the first sample.
        if self.previous is not None:
            self.v=RHO*self.v+ALPHA*((x-self.previous)/DT)
        self.previous=x.copy()
        return np.r_[x,self.v]

def init(c):
    ref=s.r85.Path81(c['route'])
    tape=b.r49.tape(c['test_seed'],c['noise'])
    env=q.ENV(b.r49.CFG)
    env.reset(options=dict(physical_params=b.r49.phys(c),reference=ref,state=b.r60.r54.start(c,ref),case_id=c['id']))
    return ref,tape,env

def bind():
    s.bind()

def simulate(c,cal,mode,arm):
    ref,tape,e=init(c)
    d=c['delay'];ds=(d,)*200
    chan=Sensor(mode); y0=chan.sample(e.state,tape[0])
    ctr=s.Causal(ref,y0,cal,d,arm)
    X=[]
    with q.observe(ds) as meter:
        for k in range(200):
            t=e.time_s
            a,info=ctr.issue(k,t)
            ctr.seal_preview(k,np.clip(np.asarray(a,dtype=np.float64),-1.,1.)*s.CAP)
            if k==c['event_step']:
                e.plant=s.change(e.plant,c)
                e._physical_info=asdict(e.plant)
            _,_,term,trunc,I=e.step(a)
            u=I['torque_nm']
            y=chan.sample(e.state,tape[k+1]);pred=ctr.ingest(k,u,y)
            X.append([k,I['time_s'],I['time_s']-t,*I['q_error_rad'],*I['state_after'],*u,*info,*pred.ravel(),*y])
            if term or trunc:break
    R=np.array(X,float);n=len(R);assert R.shape==(n,35)
    dU=R[:,9:11];dT=R[:,2]
    actual,ledger,sizes=q.custody(meter,dU,dT)
    phys=np.c_[R[:,1],R[:,3:9],dU,dT,R[:,11:18],actual,ledger,sizes,ds[:n],R[:,19:],R[:,18],
               [i-int(j) if j>=0 else -1 for i,j in enumerate(ledger[:,0])]]
    T=np.full((200,len(m.COL)),np.nan); T[:n]=phys
    V=np.full((200,len(s.A_COL)),np.nan); V[:n]=ctr.tele
    md=dict(sensor=mode,arm=arm,case_id=c['id'],pair=c['pair'],route=c['route']['family'],route_type=c['route']['kind'],
            posture=c['route']['posture'],noise=c['noise'],group=c['group'],stream=c['stream'],
            steps=n,complete=bool(trunc and not term and n==200),end_reason=I['end_reason'],n_substeps=int(sizes.sum()),
            delay=d,event_step=c['event_step'],stimulus=c['stimulus'],direction=c['direction'],privileged_current_parameters=False)
    return md,T,V

def measure_from_true(c,T,n,mode,noise_override=None):
    """Independent offline sensor reinference from already frozen archived states."""
    ref,tape,env=init(c)
    if noise_override is not None:tape=noise_override
    x=np.concatenate((env.state[None,:],T[:n,3:7]),axis=0)
    w=tape[:n+1]
    obs=x+w
    if mode=='native':return obs,x
    codes=np.rint(obs[:,:2]/DELTA)
    quant=codes*DELTA
    assert np.max(np.abs(quant-obs[:,:2]))<=DELTA/2+1e-14
    obs[:,:2]=quant
    if mode=='qder':
        raw=np.diff(quant,axis=0)/DT
        filtered=np.zeros_like(obs[:,2:])
        for j,wj in enumerate(raw,1):
            filtered[j]=(RHO*filtered[j-1])+(ALPHA*wj)
        obs[:,2:]=filtered
    return obs,x

def replay_from_observed(c,cal,mode,arm,T,V,y0,n,stop=None):
    """Only recorded sensed/issued prefixes (no sensor/plant on this path)."""
    fil,reset=s.FLAGS[arm]
    ref=s.r85.Path81(c['route']);d=c['delay']
    C=m.Blind(ref,y0.copy(),cal,*s.r85.GAINS,d)
    est=C.lanes[d].est
    prior_miss2=0.;recent=0;reacted=[];f=np.zeros(2,dtype=float);outcome=[]
    for k in range(n if stop is None else stop):
        for_ctrl=est.physical();p0=for_ctrl.mp
        hist=[q.ZERO if j<0 else T[j,7:9] for j in range(k-d,k)]
        assumed=[q.ZERO if j<0 else T[j,7:9] for j in range(-d,k-d)]
        tau=b.r65.missing(C.y,assumed,for_ctrl)
        recent=recent+1 if reset and abs(tau[1])>s.LIMIT else 0
        did=bool(reset and k>=s.WINDOW+1 and min(abs(prior_miss2),abs(tau[1]))>s.LIMIT and
                 (not reacted or k-reacted[-1]>=s.COOLDOWN))
        prior_miss2=tau[1];got=tau
        if did:
            reacted.append(k)
            E=est.est
            assert len(assumed)==k and len(C.y)==k+1
            coeff=np.array([s.r44.coeff5(x[:2],x[2:]) for x in C.y[k-s.WINDOW:k+1]])
            Y=coeff[-1,0]-coeff[0,0]+DT*(coeff[1:-1,1].sum(axis=0)+.5*(coeff[0,1]+coeff[-1,1]))
            U=DT*np.array(assumed[-s.WINDOW:]).sum(axis=0)
            X=Y*E.scale
            E.gram=X.T@X;E.rhs=X.T@(U-Y@E.nom)
            # Same one-dimensional ridge formula, separately re-expressed.
            den=E.gram[4,4]+E.ridge[4]
            t=(est.locked-E.nom[:4])/E.scale[:4]
            rhs=E.rhs[4]-E.gram[4,:4]@t
            mp=float(np.clip(E.nom[4]+E.scale[4]*rhs/den,E.lo[4],E.hi[4]))
            est.latest=np.r_[est.locked,mp];for_ctrl=est.physical()
            got=b.r65.missing(C.y,assumed,for_ctrl)
        if fil and d:f=s.RHO*f+s.ALPHA*got
        z=C.y[-1].copy()
        for u in hist:z=q.RK(z,u-f if np.any(f!=0.) else u,for_ctrl,DT)
        t=0. if k==0 else float(T[k-1,0])
        cmd=m.safe_command(C.ctl,for_ctrl,z,ref.at(t+d*DT),got,C.gain)
        u=np.clip(cmd,-1.,1.)*s.CAP
        q.bits(u,T[k,7:9])
        E=est.est
        row=np.array([k,p0,for_ctrl.mp,*tau,*got,*f,recent,int(did),k,E.gram[4,4],E.rhs[4]])
        q.bits(row,V[k]);outcome.append(np.r_[u,row])
        C.pending=k
        C.seal_preview(k,u)
        C.ingest(k,T[k,7:9],T[k,37:41].copy())
    return reacted,np.stack(outcome)

def audit_plant(c,T,n,x0):
    """True-state check is offline and never called to produce a command."""
    e=c['event_step'];selected=(0,1,e-1,e,e+1,e+4,e+5,e+14,e+34,197)
    checked=0
    before=b.r49.phys(c);after=s.change(before,c)
    for k in sorted(set(k for k in selected if k<n)):
        z=T[k-1,3:7].copy() if k else x0.copy()
        p=after if k>=e else before
        u=T[k,17:19]
        for _ in range(int(T[k,23])):z=q.RK(z,u,p,q.H);checked+=1
        q.bits(z,T[k,3:7])
    return checked

def algebra_fixture():
    Q=np.array([[.5,-.5],[1.5,-1.5],[2.5,-2.5],[.49,-.51],[3.,-4.]])*DELTA
    q.bits(quantize(Q),np.array([[0.,-0.],[2.,-2.],[2.,-2.],[0.,-1.],[3.,-4.]])*DELTA)
    Y=Sensor('qder')
    stat=np.array([-.31,.10,1.2,-2.3]);noise=np.array([.0008,-.012,8.,9.])
    q.bits(np.stack([Y.sample(stat,noise)[2:] for _ in range(7)]),np.zeros((7,2)))
    Z=Sensor('qder')
    ramp=np.array([Z.sample(np.array([k*DELTA,-k*DELTA,50.,-40.]),np.zeros(4))[2:] for k in range(16)])
    expected=(1-np.power(RHO,np.arange(16)))[:,None]*np.array([DELTA,-DELTA])[None,:]/DT
    np.testing.assert_allclose(ramp,expected,rtol=0.,atol=2e-15)
    A=Sensor('qdirect');B=Sensor('qder');C=Sensor('qder')
    state=[stat+np.array([n*.002,n*.001,8.,-10.]) for n in range(12)]
    L=np.stack([B.sample(v,noise) for v in state])
    U=np.stack([A.sample(v,noise) for v in state]);q.bits(L[:,:2],U[:,:2])
    J=np.stack([C.sample(v,noise + np.array([0.,0.,n+1.,-n-1.])+(np.array([.04,.05,0.,0.]) if n>=8 else 0.)) for n,v in enumerate(state)])
    q.bits(L[:8],J[:8]);assert np.any(L[8:]!=J[8:]) and np.any(L[:,2:]!=U[:,2:])
    return {'generic_equal_round_to_even_lattice':True,'constant_stationary_exact_zero':True,
            'exact_causal_ramp_closed_form_max_error_rad_s':float(np.max(np.abs(ramp-expected))),
            'identical_quantized_angle_at_fixed_input':True,'altered_future_and_unused_direct_velocity_prefix_checks':8}
