"""Bitwise independent prefix replay without the live R93 policy or plant oracle."""
import math
import numpy as np
import controller93 as g
s=g.s;q=s.q;m=s.m;b=s.b;DT=s.DT

def reproduce(c,cal,arm,lam_static,T,V,W,y0,n,stop=None):
    ref=s.r85.Path81(c['route']);d=c['delay']
    C=m.Blind(ref,y0.copy(),cal,*s.r85.GAINS,d)
    est=C.lanes[d].est
    prior=0.;recent=0;reacted=[];f=np.zeros(2,dtype=float);result=[]
    e=0.;decay=math.exp(-DT/.10)
    for k in range(n if stop is None else stop):
        for_ctrl=est.physical();p0=for_ctrl.mp
        hist=[q.ZERO if j<0 else T[j,7:9] for j in range(k-d,k)]
        assumed=[q.ZERO if j<0 else T[j,7:9] for j in range(-d,k-d)]
        tau=b.r65.missing(C.y,assumed,for_ctrl)
        recent=recent+1 if arm=='hard_reset' and abs(tau[1])>s.LIMIT else 0
        did=bool(arm=='hard_reset' and k>=s.WINDOW+1 and min(abs(prior),abs(tau[1]))>s.LIMIT and
                 (not reacted or k-reacted[-1]>=s.COOLDOWN))
        prior=tau[1];got=tau
        if did:
            reacted.append(k)
            E=est.est
            assert len(assumed)==k and len(C.y)==k+1
            coeff=np.array([s.r44.coeff5(x[:2],x[2:]) for x in C.y[k-s.WINDOW:k+1]])
            Y=coeff[-1,0]-coeff[0,0]+DT*(coeff[1:-1,1].sum(axis=0)+.5*(coeff[0,1]+coeff[-1,1]))
            U=DT*np.array(assumed[-s.WINDOW:]).sum(axis=0)
            X=Y*E.scale
            E.gram=X.T@X;E.rhs=X.T@(U-Y@E.nom)
            den=E.gram[4,4]+E.ridge[4]
            t=(est.locked-E.nom[:4])/E.scale[:4]
            rhs=E.rhs[4]-E.gram[4,:4]@t
            mp=float(np.clip(E.nom[4]+E.scale[4]*rhs/den,E.lo[4],E.hi[4]))
            est.latest=np.r_[est.locked,mp];for_ctrl=est.physical()
            got=b.r65.missing(C.y,assumed,for_ctrl)
        if d:f=s.RHO*f+s.ALPHA*got
        z=C.y[-1].copy()
        for u in hist:z=q.RK(z,u-f if np.any(f!=0.) else u,for_ctrl,DT)
        t=0. if k==0 else float(T[k-1,0])
        cmd=m.safe_command(C.ctl,for_ctrl,z,ref.at(t+d*DT),got,C.gain)
        u=np.clip(cmd,-1.,1.)*s.CAP
        q.bits(u,T[k,7:9])
        E=est.est
        row=np.array([k,p0,for_ctrl.mp,*tau,*got,*f,recent,int(did),k,E.gram[4,4],E.rhs[4]])
        q.bits(row,V[k])
        # Independently express clipping without calling proposal code.
        x=max(0.,min((abs(float(tau[1]))-.40)/.40,1.))
        x=math.copysign(x,float(tau[1]))
        e=decay*e+(1.-decay)*x
        frac=max(0.,min((abs(e)-.5)/.5,1.))
        hit=(k+1)%5==0
        w=1.
        if hit and arm=='graded':w=2.**(-frac)
        if hit and arm=='static_dose':w=lam_static/.88
        lam=.88*w if hit else 1.
        dose=-math.log(w) if w<1. else 0.
        diag=np.array([x,e,frac,int(hit),lam,dose,int(did)])
        q.bits(diag,W[k])
        result.append(np.r_[u,row,diag])
        C.pending=k
        C.seal_preview(k,u)
        if w!=1.:
            E.gram*=w
            E.rhs*=w
        C.ingest(k,T[k,7:9],T[k,37:41].copy())
    return reacted,np.stack(result)
