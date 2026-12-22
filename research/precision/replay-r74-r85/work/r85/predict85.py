"""One fixed EWM in the virtual forward predictor only. Real compensation is original DOB."""
from contextlib import contextmanager
from math import exp
from pathlib import Path
import numpy as np
import sys
P=Path(__file__).resolve().parent;W=P.parent
sys.path.insert(0,str(W/'r84'))
import predict84 as U84
from bank81 import Path81

m=U84.m;q=U84.q;b=m.b;orig=m.orig;R83=U84.R83
DT=q.DT;CAP=q.CAP;GAINS=U84.GAINS
Original=U84.Original;Unfiltered=U84.Carry
OLD=m.known.route
ARM_A='original'
ARM_B='filtered'
REFERENCE='unfiltered'
TAU_S=.040
RHO=exp(-DT/TAU_S)
ALPHA=1.-RHO
HF_BAND_HZ=(10.,25.)

def new_ref(r):
    return Path81(r) if isinstance(r,dict) and r.get('family','').startswith('r85-') else OLD(r)
def bind():
    q.install();b.r60.ref_of=new_ref;b.r58.ref_of=new_ref
def ewm(previous,current):
    return RHO*previous+ALPHA*current

class Filtered(Original):
    """Same fixed-known-delay controller; the prediction's constant deficit only is EWM filtered."""
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.filtered_virtual=np.zeros(2,dtype=np.float64)
        self._virtual_step=-1
    def _plan(self,k,d,t):
        if not d:return super()._plan(k,d,t)
        assert k==self._virtual_step+1 and d in (1,2)
        lane=self.lanes[d];q0=lane.est.physical();x=self.y[-1].copy()
        miss=b.r65.missing(self.y,lane.assumed,q0)
        self.filtered_virtual=ewm(self.filtered_virtual,miss);self._virtual_step=k
        U=[self.assumed_input(j) for j in range(k-d,k)]
        assert len(U)==d
        x=R83.roll_forecast(x,U,q0,self.filtered_virtual)
        # Actuating command still receives the exact original *unfiltered* missing torque.
        return m.safe_command(self.ctl,q0,x,self.ref.at(t+d*DT),miss,self.gain)

def clazz(arm):
    return {ARM_A:Original,ARM_B:Filtered,REFERENCE:Unfiltered}[arm]
@contextmanager
def only_plan_replaced(arm):
    assert m.Blind is Original
    m.Blind=clazz(arm)
    try:yield
    finally:
        m.Blind=Original
def roles(c):
    return (ARM_A,ARM_B,REFERENCE)
def config(c,arm):
    return {'name':arm,'mode':'fixed','values':[ *GAINS,c['delay']]}
def raw(c,F,arm):
    with only_plan_replaced(arm):
        M,T=m.drive(c,F,config(c,arm))
    A=M|{'known_physical_constant_d':c['delay'],'forecast_carries_missing_disturbance':arm!=ARM_A,
         'filtered_virtual_deficit':arm==ARM_B,'physical_compensation_unfiltered':True,
         'known_delay_controller_assumption':c['delay'],'starting_load_context':c['start_context'],
         'event_step':c['event_step'],'paired_no_event_id':c['control_id']}
    return A,T

def replay_commands(c,F,arm,T,n,stop=None):
    """Using only the saved measured state/issued prefix, reproduce original physical actions bitwise."""
    assert 0<n<=200 and np.isnan(T[n:]).all()
    d=c['delay']
    ref=Path81(c['route'])
    C=clazz(arm)(ref,R83.initial(c,ref),F,*GAINS,d)
    n_deficit=0;worst_virtual_delta=np.zeros(4);asked=0;previous=np.zeros(2)
    for k in range(n if stop is None else stop):
        assert k<n
        t=0. if k==0 else T[k-1,0]
        if arm in (ARM_B,REFERENCE) and d:
            lane=C.lanes[d];p0=lane.est.physical()
            w=b.r65.missing(C.y,lane.assumed,p0)
            virtual=ewm(previous,w) if arm==ARM_B else w
            previous=virtual
            hist=[C.assumed_input(j) for j in range(k-d,k)]
            y=C.y[-1]
            alt=R83.roll_forecast(y,hist,p0,virtual)
            orig=R83.roll_forecast(y,hist,p0,q.ZERO)
            if np.any(virtual!=0.):
                n_deficit+=1
                worst_virtual_delta=np.maximum(worst_virtual_delta,abs(alt-orig))
            else:q.bits(alt,orig)
        u0,info=C.issue(k,t)
        assert info[0]==d and not info[-3]
        if arm==ARM_B and d:q.bits(C.filtered_virtual,previous)
        u=np.clip(u0,-1.,1.)*CAP
        q.bits(u,T[k,7:9])
        C.seal_preview(k,u)
        C.ingest(k,T[k,7:9],T[k,37:41].copy())
        asked+=1
    return {'holds':asked,'nonzero_carry_deficit_holds':n_deficit,
            'maximum_same_prefix_forecast_state_delta':worst_virtual_delta.tolist()}

def filter_fixture():
    assert TAU_S==.040 and DT==.02 and abs(ALPHA-.3934693402873666)<2e-15
    step=[];prior=np.zeros(2)
    for k in range(20):
        if k<5:
            prior=ewm(prior,q.ZERO);q.bits(prior,q.ZERO)
        else:
            u=np.array([.30,-.24]);prior=ewm(prior,u)
            np.testing.assert_allclose(prior,(1.-RHO**(k-4))*u,rtol=0.,atol=2e-15)
        step.append(prior.tolist())
    wave=[]
    frames=np.arange(340)
    for f in (2.,5.,10.,20.):
        w=2*np.pi*f*DT;x=np.sin(w*frames)
        y=[];z=0.
        for value in x:
            z=ewm(z,value);y.append(z)
        ix=slice(100,300)
        A=float(2*abs(np.mean(np.asarray(y)[ix]*np.exp(-1j*w*frames[ix]))))
        theo=float(ALPHA/abs(1-RHO*np.exp(-1j*w)))
        assert abs(A-theo)<1e-10
        wave.append({'sine_Hz':f,'analytic_ratio':theo,'measured_ratio':A})
    assert wave[2]['measured_ratio']<.45 and wave[3]['measured_ratio']<.32
    return {'hold_s':DT,'tau_s':TAU_S,'alpha':ALPHA,'zero_start_step_Nm':step,'amplitude_evidence':wave}
