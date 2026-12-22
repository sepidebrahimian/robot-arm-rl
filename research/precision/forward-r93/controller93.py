"""Only the existing R50 Gram/RHS memory coefficient can change."""
from pathlib import Path
import math,sys
import numpy as np
P=Path(__file__).resolve().parent
W=P.parent
sys.path.insert(0,str(W/'r86'))
import controller86 as s
ROLE=('filter80','hard_reset','graded','static_dose')
BASE_MODEL={'filter80':'filter80','hard_reset':'reset_filter80','graded':'filter80','static_dose':'filter80'}
GAMMA=math.exp(-s.DT/.10)
REF_LAMBDA=.88
LIM=.40
EXTRA_LOG_MAX=math.log(2.)
COL=('evidence_drive','evidence_state','extra_fraction','will_update_statistics','lambda_applied','extra_log_dose','hard_reset_legacy_discard')
assert s.WINDOW==5 and s.LIMIT==LIM and s.r50.FORGET==REF_LAMBDA

def drove(residual):
    return math.copysign(min(1.,max(0.,(abs(float(residual))-LIM)/LIM)),float(residual))

def confidence(prev,residual):
    x=drove(residual)
    e=GAMMA*prev+(1.-GAMMA)*x
    a=min(1.,max(0.,(abs(e)-.5)/.5))
    return x,e,a

def allocation(k,evidence_fraction,role,fixed):
    hit=(k+1)%s.WINDOW==0
    weight=((2.**(-evidence_fraction) if role=='graded' else fixed/REF_LAMBDA if role=='static_dose' else 1.) if hit else 1.)
    lam=REF_LAMBDA*weight if hit else 1.
    dose=-math.log(weight) if weight<1. else 0.
    assert 0.5<=weight<=1. and 0.44<=lam<=1. and 0.<=dose<=EXTRA_LOG_MAX
    return hit,weight,lam,dose

class Controller(s.Causal):
    def __init__(self,ref,y,cal,d,role,fixed=REF_LAMBDA):
        assert role in ROLE and REF_LAMBDA*.5<=fixed<=REF_LAMBDA
        super().__init__(ref,y,cal,d,BASE_MODEL[role])
        self.role=role;self.fixed_lambda=fixed;self.R93prev=0.;self.R93=[];self.next_multiplier=1.
    def _plan(self,k,d,t):
        u=super()._plan(k,d,t)
        x,e,a=confidence(self.R93prev,self.tele[-1][4])
        self.R93prev=e
        hit,w,lam,dose=allocation(k,a,self.role,self.fixed_lambda)
        self.next_multiplier=w
        self.R93.append([x,e,a,int(hit),lam,dose,self.tele[-1][10]])
        return u
    def ingest(self,k,u,y):
        if self.next_multiplier!=1.:
            assert (k+1)%s.WINDOW==0
            saved=self.lanes[self.fixed].est.est
            saved.gram*=self.next_multiplier
            saved.rhs*=self.next_multiplier
        return super().ingest(k,u,y)

def algebra():
    e=0.;J=[]
    for k in range(35):
        d,e,a=confidence(e,1.)
        assert d==1.
        assert math.isclose(e,1-GAMMA**(k+1),rel_tol=0.,abs_tol=2e-15)
        assert 0.<=a<=1.
        h,W,lam,dose=allocation(k,a,'graded',.88)
        assert (h and abs(lam-REF_LAMBDA*math.exp(-dose))<2e-16) or (not h and dose==0. and lam==1.)
        J.append(dose)
    assert J[:4]==[0.]*4 and sum(J)>0. and abs(e)<1.
    x,e,a=confidence(e,-1.)
    assert x==-1 and e<1-GAMMA**35
    for k in range(100):
        x,e,a=confidence(e,.40)
        assert x==0. and abs(e)<=1. and a>=0.
    assert a==0. and abs(e)<1e-8
    for k in range(40):
        A=allocation(k,0.,'graded',.88);B=allocation(k,0.,'filter80',.88);C=allocation(k,0.,'static_dose',.88)
        assert A==B==C
    return dict(max_extra_log_dose=EXTRA_LOG_MAX,minimum_lambda_when_updating=.44,old_forget=.88,
                static_inert_and_graded_zero_are_exact_original=True,constant_prefix_recurrence=True,
                analytic_saturated_positive_35hold_dose=sum(J),sign_reversal_leaks_evidence=True)
