"""One fixed three-gain preset factor in the otherwise unchanged R86 controller."""
from dataclasses import asdict
from pathlib import Path
import sys
import numpy as np
P=Path(__file__).resolve().parent
W=P.parent
sys.path.insert(0,str(W/'r88'))
import sensor88 as previous
s=previous.s;b=s.b;q=s.q;m=s.m;DT=s.DT
GAINS={'original_gain':(64.,16.,.60),'stronger_gain':(81.,18.,.80)}
GSET=tuple(GAINS)
ARMS=s.ARMS[:4]
assert GAINS['original_gain']==tuple(s.r85.GAINS)
assert 2*np.sqrt(GAINS['stronger_gain'][0])==GAINS['stronger_gain'][1]
def bind():s.bind()

class FixedPreset(s.Causal):
    def __init__(self,ref,y,cal,d,role,preset):
        super().__init__(ref,y,cal,d,role)
        self.ctl.kp,self.ctl.kd,self.gain=GAINS[preset]

def simulate(c,cal,preset,arm):
    ref,tape,e=previous.init(c)
    d=c['delay'];ds=(d,)*200
    ctr=FixedPreset(ref,e.state+tape[0],cal,d,arm,preset)
    X=[]
    with q.observe(ds) as meter:
        for k in range(200):
            t=e.time_s
            a,info=ctr.issue(k,t)
            ctr.seal_preview(k,np.clip(np.asarray(a,dtype=np.float64),-1.,1.)*s.CAP)
            if k==c['event_step']:
                e.plant=s.change(e.plant,c);e._physical_info=asdict(e.plant)
            _,_,term,trunc,I=e.step(a)
            u=I['torque_nm']
            y=e.state+tape[k+1]
            pred=ctr.ingest(k,u,y)
            X.append([k,I['time_s'],I['time_s']-t,*I['q_error_rad'],*I['state_after'],*u,*info,*pred.ravel(),*y])
            if term or trunc:break
    R=np.array(X,float);n=len(R);assert R.shape==(n,35)
    dU=R[:,9:11];dT=R[:,2]
    actual,ledger,sizes=q.custody(meter,dU,dT)
    phys=np.c_[R[:,1],R[:,3:9],dU,dT,R[:,11:18],actual,ledger,sizes,ds[:n],R[:,19:],R[:,18],
               [i-int(j) if j>=0 else -1 for i,j in enumerate(ledger[:,0])]]
    T=np.full((200,len(m.COL)),np.nan); T[:n]=phys
    V=np.full((200,len(s.A_COL)),np.nan); V[:n]=ctr.tele
    md=dict(gain_set=preset,arm=arm,case_id=c['id'],pair=c['pair'],route=c['route']['family'],route_type=c['route']['kind'],
            posture=c['route']['posture'],noise=c['noise'],group=c['group'],stream=c['stream'],
            steps=n,complete=bool(trunc and not term and n==200),end_reason=I['end_reason'],n_substeps=int(sizes.sum()),
            delay=d,event_step=c['event_step'],stimulus=c['stimulus'],direction=c['direction'],privileged_current_parameters=False)
    return md,T,V

def measure_from_true(c,T,n,noise_override=None):
    return previous.measure_from_true(c,T,n,'native',noise_override=noise_override)

def audit_plant(c,T,n,x0):return previous.audit_plant(c,T,n,x0)
def replay_from_observed(c,cal,preset,arm,T,V,y0,n,stop=None):
    """Only recorded sensed/issued prefixes (no sensor/plant on this path)."""
    fil,reset=s.FLAGS[arm]
    ref=s.r85.Path81(c['route']);d=c['delay']
    C=m.Blind(ref,y0.copy(),cal,*GAINS[preset],d)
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

