"""R82 primary policy uses issued torque and current sensed state only; true queue input is a distinct oracle type."""
from dataclasses import dataclass
from math import exp,log
from pathlib import Path
import sys
import numpy as np
P=Path(__file__).resolve().parent; W=P.parent
for p in (W/'r81',W/'r80'):sys.path.insert(0,str(p))
import controllers81 as known
from bank82 import Path81,expand
from queue82 import ENV,RK,CAP,ZERO,DT,observe,custody
import plan82 as p
b=known.b;rc=known.rc;orig=known.orig
assert np.array_equal(CAP,known.LIM)
WIDTH=np.asarray(p.SCORE_WIDTH)
COL=('time_s','err_J1_rad','err_J2_rad','state_q1_rad','state_q2_rad','state_dq1_rad_s','state_dq2_rad_s',
   'upstream_u1_Nm','upstream_u2_Nm','dt_s','selected_assumed_issue_delay','score_d0','score_d1','score_d2',
   'excite_fraction','mode_switched','abstain','arrived_u1_Nm','arrived_u2_Nm','origin_issued_index',
   'arriving_packet_count','ignored_packet_count','hold_last','actual_2ms_substeps','true_issued_delay_offline',
   'prednext_0_q1','prednext_0_q2','prednext_0_dq1','prednext_0_dq2','prednext_1_q1','prednext_1_q2',
   'prednext_1_dq1','prednext_1_dq2','prednext_2_q1','prednext_2_q2','prednext_2_dq1','prednext_2_dq2',
   'measured_after_q1','measured_after_q2','measured_after_dq1','measured_after_dq2','timing_challenger','latest_new_arrival_age')

@dataclass
class Lane:
    d:int
    est:object
    assumed:list

def estimator(y,fit):
    h=b.r49.Memory(y)
    h.latest[:2]=fit
    return b.r50.Scalar(h)

def safe_command(ctl,p0,z,r,miss,g):
    ctl.nominal=p0
    base,_=ctl.command(z,r)
    rq=g*miss
    a,s,_,_=b.r65.r57.asymmetric(base,rq)
    return (a+s*rq)/CAP

class Blind:
    """Fixed and causal selection both lack any API for network receipts or true issuance delays."""
    def __init__(self,ref,y,fit,kp,kd,gain,fallback,selector=None,multi=False):
        self.ref=ref;self.y=[np.asarray(y).copy()];self.sent=[];self.ctl=b.r60.load_controller(b.r49.CFG,b.r49.phys({
           'nuisance':[1.,1.,.05,.05],'before':0.}))
        self.ctl.kp=float(kp);self.ctl.kd=float(kd);self.gain=float(gain)
        self.fixed=int(fallback);self.active=int(fallback);self.selector=selector
        self.lanes={d:Lane(d,estimator(self.y[0],fit),[]) for d in ((0,1,2) if selector or multi else (self.fixed,))}
        self.filtered=np.zeros(3);self.initialized=False;self.last_switch=-100;self.vote=-1;self.vote_count=0
        self.pending=None
        if selector:
            h,margin,dwell=selector
            self.alpha=1.-exp(log(.5)/h);self.margin=float(margin);self.dwell=int(dwell)
    def assumed_input(self,j):
        return ZERO if j<0 else self.sent[j]
    def decide(self,k):
        assert len(self.sent)==k and len(self.y)==k+1
        score=self.filtered.copy() if self.selector and self.initialized else np.full(3,np.nan)
        changed=False;abstain=False;exc=0.;challenger=-1
        if self.selector:
            if k>=p.READY:
                h=np.stack([self.assumed_input(k-1-d) for d in (0,1,2)])/CAP
                exc=float(np.max(np.ptp(h,axis=0)))
                challenger=int(np.argmin(score))
                decisive=(self.filtered[self.active]-self.filtered[challenger])>=self.margin*max(.25,self.filtered[self.active])
                potential=(challenger!=self.active and decisive and exc>=p.EXCITE_FRACTION)
                if potential:
                    self.vote_count=self.vote_count+1 if self.vote==challenger else 1
                    self.vote=challenger
                else:self.vote=-1;self.vote_count=0
                if potential and self.vote_count>=p.PERSIST and k-self.last_switch>=self.dwell:
                    self.active=challenger;self.last_switch=k;self.vote=-1;self.vote_count=0;changed=True
                abstain=not changed and (challenger!=self.active or exc<p.EXCITE_FRACTION)
            else:abstain=True
        return self.active,score,exc,changed,abstain,challenger
    def _plan(self,k,d,t):
        lane=self.lanes[d];q=lane.est.physical();x=self.y[-1].copy()
        miss=b.r65.missing(self.y,lane.assumed,q)
        for h in range(d):
            assert k+h-d<k
            x=RK(x,self.assumed_input(k+h-d),q,DT)
        raw=safe_command(self.ctl,q,x,self.ref.at(t+d*DT),miss,self.gain)
        return raw
    def issue(self,k,t):
        d,score,exc,switch,abstain,challenger=self.decide(k)
        a=self._plan(k,d,t)
        self.pending=k
        return a,(d,*score,exc,float(switch),float(abstain),float(challenger))
    def seal_preview(self,k,command):
        assert self.pending==k==len(self.sent)
        R=np.full((3,4),np.nan)
        if self.selector:
            for d,L in self.lanes.items():
                was=command if d==0 else self.assumed_input(k-d)
                R[d]=RK(self.y[-1],was,L.est.physical(),DT)
        self.preview=(command.copy(),R)
    def ingest(self,k,u,y):
        assert self.pending==k==len(self.sent)
        from queue82 import bits
        command,R=self.preview;bits(u,command)
        self.sent.append(u.copy());self.y.append(y.copy())
        loss=np.zeros(3)
        for d,L in self.lanes.items():
            inp=self.assumed_input(k-d)
            if self.selector:
                loss[d]=float(np.mean(np.minimum(((self.y[-1]-R[d])/WIDTH)**2,p.LOSS_CAP)))
            L.assumed.append(inp.copy())
            L.est.push(inp,self.y[-1])
        if self.selector:
            self.filtered=loss if not self.initialized else (1-self.alpha)*self.filtered+self.alpha*loss
            self.initialized=True
        self.pending=None
        return R

class LabelOracle:
    """Privileged *current* issuance delay. Uses the same fixed-assumption lanes, no true receipts."""
    def __init__(self,ref,y,fit,kp,kd,gain,fallback):
        self.bank=Blind(ref,y,fit,kp,kd,gain,fallback,multi=True)
        self.active=int(fallback)
    def issue(self,k,t,true_d):
        switched=k>0 and int(true_d)!=self.active
        self.active=int(true_d);self.bank.pending=k
        a=self.bank._plan(k,self.active,t)
        return a,(self.active,np.nan,np.nan,np.nan,np.nan,float(switched),0.,np.nan)
    def seal_preview(self,k,u):return self.bank.seal_preview(k,u)
    def ingest(self,k,u,y):return self.bank.ingest(k,u,y)

class ReceiptOracle:
    """Explicitly unattainable under upstream-only telemetry; no future issued commands or latency."""
    def __init__(self,ref,y,fit,kp,kd,gain):
        self.ref=ref;self.ys=[y.copy()];self.received=[];self.est=estimator(y,fit)
        self.ctl=b.r60.load_controller(b.r49.CFG,b.r49.phys({'nuisance':[1.,1.,.05,.05],'before':0.}))
        self.ctl.kp=float(kp);self.ctl.kd=float(kd);self.gain=float(gain);self.last=None
    def issue_privileged(self,k,t,d,old_future_commands):
        assert len(old_future_commands)==d and len(self.received)==k
        q=self.est.physical();x=self.ys[-1].copy();miss=b.r65.missing(self.ys,self.received,q)
        for u in old_future_commands:x=RK(x,u,q,DT)
        switched=self.last is not None and d!=self.last
        self.last=d
        return safe_command(self.ctl,q,x,self.ref.at(t+d*DT),miss,self.gain),(d,np.nan,np.nan,np.nan,np.nan,float(switched),0.,np.nan)
    def ingest_receipt(self,k,delivered,y):
        assert len(self.received)==k
        self.received.append(delivered.copy());self.ys.append(y.copy());self.est.push(delivered,y)
        return np.full((3,4),np.nan)

def privileged_pending(rx,k,d):
    assert rx.k==k and rx.accepted<k
    held=rx.torque;prev=rx.accepted;out=[]
    for h in range(d):
        jobs=rx.future.get(k+h,[])
        if jobs:
            j,x=max(jobs,key=lambda y:y[0])
            assert j<k
            if j>prev:prev=j;held=x
        out.append(held.copy())
    return out

def drive(c,fit,arm,override_schedule=None,want_prefix=None,alter_future=False):
    ref=Path81(c['route'])
    tape=b.r49.tape(c['test_seed'],c['noise'])
    if want_prefix is not None:
        cut=int(want_prefix)
        if alter_future:tape=tape.copy();tape[cut+1:]+=.03
    e=ENV(b.r49.CFG)
    z=b.r60.r54.start(c,ref)
    e.reset(options=dict(physical_params=b.r49.phys(c),reference=ref,state=z,case_id=c['id']))
    y=e.state+tape[0];mode=arm['mode'];kp,kd,g,d=arm['values']
    if mode=='label':controller=LabelOracle(ref,y,fit,kp,kd,g,d)
    elif mode=='receipt':controller=ReceiptOracle(ref,y,fit,kp,kd,g)
    else:
        assert mode in ('fixed','causal')
        controller=Blind(ref,y,fit,kp,kd,g,d,arm.get('selector') if mode=='causal' else None)
    ds=expand(c) if override_schedule is None else override_schedule
    X=[]
    with observe(ds) as meter:
        for k in range(200 if want_prefix is None else cut):
            start=e.time_s
            if mode=='receipt':
                a,info=controller.issue_privileged(k,start,ds[k],privileged_pending(meter.rx,k,ds[k]))
            elif mode=='label':
                a,info=controller.issue(k,start,ds[k])
            else:a,info=controller.issue(k,start)
            if mode!='receipt':controller.seal_preview(k,np.clip(np.asarray(a,dtype=np.float64),-1.,1.)*CAP)
            if k==c['event_step']:
                from dataclasses import replace,asdict
                b1,b2=c['fr_after']
                e.plant=replace(e.plant,mp=c['after'],b1=b1,b2=b2);e._physical_info=asdict(e.plant)
            _,_,term,trunc,I=e.step(a)
            u=I['torque_nm'];y=e.state+tape[k+1]
            # This receipt is passed only through a distinct explicitly privileged entry point.
            if mode=='receipt':pred=controller.ingest_receipt(k,meter.rx.torque,y)
            else:pred=controller.ingest(k,u,y)
            t=I['time_s'];X.append([k,t,t-start,*I['q_error_rad'],*I['state_after'],*u,*info,*pred.ravel(),*y])
            if term or trunc:break
    R=np.array(X,float);n=len(R);assert R.shape==(n,35)
    dU=R[:,9:11];dT=R[:,2]
    actual,ledger,sizes=custody(meter,dU,dT)
    with_cols=np.c_[R[:,1],R[:,3:9],dU,dT,R[:,11:18],actual,ledger,sizes,ds[:n],R[:,19:],R[:,18],[i-int(j) if j>=0 else -1 for i,j in enumerate(ledger[:,0])]]
    assert with_cols.shape==(n,len(COL)),(with_cols.shape,len(COL))
    pad=np.full((200,len(COL)),np.nan);pad[:n]=with_cols
    if want_prefix is not None:return pad
    md={'arm':arm['name'],'mode':mode,'case_id':c['id'],'pair':c['pair'],'route':c['route']['family'],'route_type':c['route']['kind'],
        'posture':c['route']['posture'],'noise':c['noise'],'group':c['group'],'stream':c['stream'],'plant_class':c['plant'],
        'steps':n,'complete':bool(trunc and not term and n==200),'end_reason':I['end_reason'],'n_substeps':int(sizes.sum()),
        'only_upstream_torque_and_measurement_inference':mode in ('fixed','causal'),
        'privileged_current_issue_metadata':mode in ('label','receipt'),'privileged_applied_receipt':mode=='receipt'}
    return md,pad
