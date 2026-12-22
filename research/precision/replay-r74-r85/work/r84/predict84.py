"""Single R84 policy difference inside native constant-delay simulation only."""
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import sys
P=Path(__file__).resolve().parent;W=P.parent
sys.path.insert(0,str(W/'r83'))
import shadow83 as R83
from bank81 import Path81

m=R83.m;q=R83.q;b=m.b;orig=m.orig
DT=q.DT;CAP=q.CAP;GAINS=R83.GAINS
Original=m.Blind
OLD=m.known.route
ARM_A='original'
ARM_B='carry'
REFERENCE='R65-context'
def new_ref(r):
    return Path81(r) if isinstance(r,dict) and r.get('family','').startswith('r84-') else OLD(r)
def bind():
    q.install();b.r60.ref_of=new_ref;b.r58.ref_of=new_ref

class Carry(Original):
    """Same fixed-known-delay controller except for virtual disturbance in forward state prediction."""
    def _plan(self,k,d,t):
        if not d:return super()._plan(k,d,t)
        lane=self.lanes[d];q0=lane.est.physical();x=self.y[-1].copy()
        miss=b.r65.missing(self.y,lane.assumed,q0)
        U=[self.assumed_input(j) for j in range(k-d,k)]
        assert d in (1,2) and len(U)==d
        x=R83.roll_forecast(x,U,q0,miss)
        return m.safe_command(self.ctl,q0,x,self.ref.at(t+d*DT),miss,self.gain)

@contextmanager
def only_plan_replaced(arm):
    assert m.Blind is Original
    if arm==ARM_B:m.Blind=Carry
    else:assert arm in (ARM_A,REFERENCE)
    try:yield
    finally:
        m.Blind=Original

def roles(c):
    return (ARM_A,ARM_B,REFERENCE) if c['delay'] else (ARM_A,ARM_B)
def config(c,arm):
    d=c['delay'] if arm!=REFERENCE else 0
    return {'name':arm,'mode':'fixed','values':[ *GAINS,d]}
def raw(c,F,arm):
    with only_plan_replaced(arm):
        M,T=m.drive(c,F,config(c,arm))
    A=M|{'known_physical_constant_d':c['delay'],'forecast_carries_missing_disturbance':arm==ARM_B,
         'known_delay_controller_assumption':c['delay'] if arm!=REFERENCE else 0,'starting_load_context':c['start_context'],
         'event_step':c['event_step'],'paired_no_event_id':c['control_id']}
    return A,T
def replay_commands(c,F,arm,T,n,stop=None):
    """Rebuild the controller command from saved public observations, not the physical state or rollout runner."""
    assert 0<n<=200 and np.isnan(T[n:]).all()
    name=Carry if arm==ARM_B else Original
    d=config(c,arm)['values'][-1]
    ref=Path81(c['route'])
    C=name(ref,R83.initial(c,ref),F,*GAINS,d)
    n_deficit=0;worst_virtual_delta=np.zeros(4);asked=0
    for k in range(n if stop is None else stop):
        assert k<n
        t=0. if k==0 else T[k-1,0]
        if arm==ARM_B and d:
            lane=C.lanes[d];p0=lane.est.physical()
            w=b.r65.missing(C.y,lane.assumed,p0)
            hist=[C.assumed_input(j) for j in range(k-d,k)]
            y=C.y[-1]
            alt=R83.roll_forecast(y,hist,p0,w)
            orig=R83.roll_forecast(y,hist,p0,q.ZERO)
            if np.any(w!=0.):
                n_deficit+=1
                worst_virtual_delta=np.maximum(worst_virtual_delta,abs(alt-orig))
            else:q.bits(alt,orig)
        u0,info=C.issue(k,t)
        assert info[0]==d and not info[-3]
        u=np.clip(u0,-1.,1.)*CAP
        q.bits(u,T[k,7:9])
        C.seal_preview(k,u)
        C.ingest(k,T[k,7:9],T[k,37:41].copy())
        asked+=1
    return {'holds':asked,'nonzero_carry_deficit_holds':n_deficit,
            'maximum_same_prefix_forecast_state_delta':worst_virtual_delta.tolist()}
