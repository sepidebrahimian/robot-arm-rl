"""R86 reconstructed from the supplied guide; no external reviewer code used."""
from dataclasses import replace,asdict
from pathlib import Path
import math,sys
import numpy as np

P=Path(__file__).resolve().parent
W=P.parent
sys.path.insert(0,str(W/'r85'))
import predict85 as r85
import measure85 as prior

m=r85.m; q=r85.q; R83=r85.R83; b=m.b; r50=b.r50; r44=r50.r44
CAP=q.CAP; DT=q.DT; WINDOW=b.r65.WG; LIMIT=.40; PERSIST=2; COOLDOWN=5
TAU=.08; RHO=math.exp(-DT/TAU); ALPHA=1-RHO
ARMS=('original','filter80','reset','reset_filter80','oracle_params')
FLAGS={'original':(False,False),'filter80':(True,False),'reset':(False,True),'reset_filter80':(True,True)}
A_COL=('decision','mp_before_kg','mp_used_kg','trigger_deficit_J1_Nm','trigger_deficit_J2_Nm',
       'post_update_DOB_J1_Nm','post_update_DOB_J2_Nm','virtual_deficit_J1_Nm','virtual_deficit_J2_Nm',
       'exceedance_run','reset_now','newest_used_sample','gram44_after','rhs4_after')
assert DT==.02 and WINDOW==5 and b.r49.FORGET==.88 and tuple(r85.GAINS)==(64.,16.,.60)
def window(est):
    a=est.est
    assert a.w==WINDOW and len(a.states)==len(a.torques)+1 and len(a.torques)>=WINDOW
    H=np.array([r44.coeff5(s[:2],s[2:]) for s in a.states[-a.w-1:]])
    Y=H[-1,0]-H[0,0]+DT*(H[1:-1,1].sum(axis=0)+.5*(H[0,1]+H[-1,1]))
    U=DT*np.array(a.torques[-a.w:]).sum(axis=0)
    return Y,U
def refresh(est):
    a=est.est
    Y,U=window(est)
    X=Y*a.scale
    a.gram=X.T@X
    a.rhs=X.T@(U-Y@a.nom)
    est.latest=r50.tip_given_nuisance(a.gram,a.rhs,a.nom,a.scale,a.ridge,est.locked,a.lo,a.hi)

class Causal(m.Blind):
    """Only receives observation and issued commands, plus declared constant delay."""
    def __init__(self,ref,y,cal,d,role):
        super().__init__(ref,y,cal,*r85.GAINS,d)
        self.use_filter,self.use_reset=FLAGS[role]
        self.high_count=0;self.last_reset=-COOLDOWN
        self.f=np.zeros(2,dtype=np.float64);self.tele=[]
    def _plan(self,k,d,t):
        L=self.lanes[d];s=L.est
        p0=s.physical()
        miss0=b.r65.missing(self.y,L.assumed,p0)
        self.high_count=self.high_count+1 if self.use_reset and abs(miss0[1])>LIMIT else 0
        did=self.high_count>=PERSIST and k-self.last_reset>=COOLDOWN
        if did:
            refresh(s);self.last_reset=k
        p1=s.physical() if did else p0
        # The trigger uses the pre-reset residual; normal command sees refreshed parameters.
        miss=b.r65.missing(self.y,L.assumed,p1) if did else miss0
        if self.use_filter and d:self.f=RHO*self.f+ALPHA*miss
        U=[self.assumed_input(j) for j in range(k-d,k)]
        z=R83.roll_forecast(self.y[-1],U,p1,self.f)
        u=m.safe_command(self.ctl,p1,z,self.ref.at(t+d*DT),miss,self.gain)
        self.tele.append([k,p0.mp,p1.mp,*miss0,*miss,*self.f,self.high_count,int(did),k,s.est.gram[4,4],s.est.rhs[4]])
        return u

class Oracle(Causal):
    """Explicitly privileged, contemporaneous physical parameters; never a candidate."""
    def __init__(self,ref,y,cal,d):
        super().__init__(ref,y,cal,d,'original')
    def issue_with_current_truth(self,k,t,plant):
        d,score,exc,switch,abstain,challenger=self.decide(k)
        assert not switch and not abstain
        L=self.lanes[d]
        mm=b.r65.missing(self.y,L.assumed,plant)
        U=[self.assumed_input(j) for j in range(k-d,k)]
        z=R83.roll_forecast(self.y[-1],U,plant,q.ZERO)
        raw=m.safe_command(self.ctl,plant,z,self.ref.at(t+d*DT),mm,self.gain)
        self.tele.append([k,plant.mp,plant.mp,*mm,*mm,0.,0.,0.,0.,k,0.,0.])
        self.pending=k
        return raw,(d,*score,exc,float(switch),float(abstain),float(challenger))

def change(p,c):
    return replace(p,mp=c['after'],b1=c['fr_after'][0],b2=c['fr_after'][1])
def bind():
    r85.bind()

def simulate(c,cal,arm):
    """Frozen R82 physical transport and metering (known fixed mode only)."""
    ref=r85.Path81(c['route'])
    tape=b.r49.tape(c['test_seed'],c['noise'])
    e=q.ENV(b.r49.CFG)
    z=b.r60.r54.start(c,ref)
    e.reset(options=dict(physical_params=b.r49.phys(c),reference=ref,state=z,case_id=c['id']))
    d=c['delay'];priv=arm=='oracle_params'
    y=e.state+tape[0]
    ctr=Oracle(ref,y,cal,d) if priv else Causal(ref,y,cal,d,arm)
    ds=(d,)*200
    X=[]
    with q.observe(ds) as meter:
        for k in range(200):
            t=e.time_s
            if priv:
                p=change(e.plant,c) if k==c['event_step'] else e.plant
                a,info=ctr.issue_with_current_truth(k,t,p)
            else:
                a,info=ctr.issue(k,t)
            ctr.seal_preview(k,np.clip(np.asarray(a,dtype=np.float64),-1.,1.)*CAP)
            if k==c['event_step']:
                e.plant=change(e.plant,c);e._physical_info=asdict(e.plant)
            _,_,term,trunc,I=e.step(a)
            u=I['torque_nm']
            y=e.state+tape[k+1]
            pred=ctr.ingest(k,u,y)
            X.append([k,I['time_s'],I['time_s']-t,*I['q_error_rad'],*I['state_after'],*u,*info,*pred.ravel(),*y])
            if term or trunc: break
    R=np.array(X,float);n=len(R);assert R.shape==(n,35)
    dU=R[:,9:11];dT=R[:,2]
    actual,ledger,sizes=q.custody(meter,dU,dT)
    phys=np.c_[R[:,1],R[:,3:9],dU,dT,R[:,11:18],actual,ledger,sizes,ds[:n],R[:,19:],R[:,18],
               [i-int(j) if j>=0 else -1 for i,j in enumerate(ledger[:,0])]]
    T=np.full((200,len(m.COL)),np.nan); T[:n]=phys
    V=np.full((200,len(A_COL)),np.nan); V[:n]=ctr.tele
    md=dict(arm=arm,case_id=c['id'],pair=c['pair'],route=c['route']['family'],route_type=c['route']['kind'],
            posture=c['route']['posture'],noise=c['noise'],group=c['group'],stream=c['stream'],
            steps=n,complete=bool(trunc and not term and n==200),end_reason=I['end_reason'],n_substeps=int(sizes.sum()),
            delay=d,event_step=c['event_step'],privileged_current_parameters=priv)
    return md,T,V

def validate(c,M,T,V):
    assert M['privileged_current_parameters']==(M['arm']=='oracle_params')
    # Reuse R85's original raw physics checks unchanged. Oracle privilege is recorded
    # separately; the normalizer here only adapts the role name to that validator.
    P=M|dict(arm='original',physical_compensation_unfiltered=True,filtered_virtual_deficit=False,
             only_upstream_torque_and_measurement_inference=True,privileged_applied_receipt=False,privileged_current_issue_metadata=False)
    n=prior.validate(c,P,T,recompute_reference=True)
    assert np.isfinite(V[:n]).all() and np.isnan(V[n:]).all()
    np.testing.assert_array_equal(V[:n,0],np.arange(n))
    np.testing.assert_array_equal(V[:n,11],np.arange(n))
    np.testing.assert_array_equal(V[:,10][n:],np.full(200-n,np.nan))
    assert np.all(V[:n,10][:(WINDOW+1)]==0)
    if M['arm'] not in ('reset','reset_filter80'):assert np.all(V[:n,10]==0)
    else:
        z=np.flatnonzero(V[:n,10])
        assert np.all(np.diff(z)>=COOLDOWN)
        assert np.all(abs(V[z,4])>LIMIT) and np.all(abs(V[z-1,4])>LIMIT)
    if c['delay']==0:q.bits(V[:n,7:9],np.zeros((n,2)))
    return n

def check_replay(c,cal,arm,T,V,n,stop=None):
    """Reconstruct only from issued and sensed prefixes (truth branch is named).
    
    Uses a second command construction with no use of Causal._plan, recomputes
    reset count via two consecutive strict comparisons plus previous reset,
    and rebuilds the two sufficient statistics independently from archived
    sensed states and issued commands selected with the known fixed delay.
    """
    priv=arm=='oracle_params'
    fil,reset=FLAGS['original' if priv else arm]
    ref=r85.Path81(c['route']);d=c['delay'];y=R83.initial(c,ref)
    C=m.Blind(ref,y,cal,*r85.GAINS,d)
    est=C.lanes[d].est
    prior_miss2=0.;recent=0;reacted=[];f=np.zeros(2,dtype=float)
    ptrue=b.r49.phys(c) if priv else None
    outcome=[]
    for k in range(n if stop is None else stop):
        for_ctrl=est.physical()
        if priv:
            if k==c['event_step']:ptrue=change(ptrue,c)
            for_ctrl=ptrue
        p0=for_ctrl.mp
        hist=[q.ZERO if j<0 else T[j,7:9] for j in range(k-d,k)]
        assumed=[q.ZERO if j<0 else T[j,7:9] for j in range(-d,k-d)]
        tau=b.r65.missing(C.y,assumed,for_ctrl)
        recent=recent+1 if reset and abs(tau[1])>LIMIT else 0
        did=bool(reset and k>=WINDOW+1 and min(abs(prior_miss2),abs(tau[1]))>LIMIT and
                 (not reacted or k-reacted[-1]>=COOLDOWN))
        prior_miss2=tau[1]
        got=tau
        if did:
            reacted.append(k)
            E=est.est
            assert len(assumed)==k and len(C.y)==k+1
            coeff=np.array([r44.coeff5(x[:2],x[2:]) for x in C.y[k-WINDOW:k+1]])
            Y=coeff[-1,0]-coeff[0,0]+DT*(coeff[1:-1,1].sum(axis=0)+.5*(coeff[0,1]+coeff[-1,1]))
            U=DT*np.array(assumed[-WINDOW:]).sum(axis=0)
            X=Y*E.scale
            E.gram=X.T@X;E.rhs=X.T@(U-Y@E.nom)
            # Check the locked column-scale solution and fixed nuisance/box range.
            denom=E.gram[4,4]+E.ridge[4]
            theta=(est.locked-E.nom[:4])/E.scale[:4]
            rhs=E.rhs[4]-E.gram[4,:4]@theta
            mp=float(np.clip(E.nom[4]+E.scale[4]*rhs/denom,E.lo[4],E.hi[4]))
            est.latest=np.r_[est.locked,mp]
            for_ctrl=est.physical()
            got=b.r65.missing(C.y,assumed,for_ctrl)
        if fil and d:f=RHO*f+ALPHA*got
        z=C.y[-1].copy()
        for u in hist:z=q.RK(z,u-f if np.any(f!=0.) else u,for_ctrl,DT)
        t=0. if k==0 else float(T[k-1,0])
        cmd=m.safe_command(C.ctl,for_ctrl,z,ref.at(t+d*DT),got,C.gain)
        u=np.clip(cmd,-1.,1.)*CAP
        q.bits(u,T[k,7:9])
        E=est.est
        row=np.array([k,p0,for_ctrl.mp,*tau,*got,*f,recent,int(did),k,
                      0. if priv else E.gram[4,4],0. if priv else E.rhs[4]])
        q.bits(row,V[k])
        outcome.append(np.r_[u,row])
        C.pending=k
        C.seal_preview(k,u)
        C.ingest(k,T[k,7:9],T[k,37:41].copy())
    return reacted,np.stack(outcome)

