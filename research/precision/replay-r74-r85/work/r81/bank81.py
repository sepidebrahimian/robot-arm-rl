"""Fresh preregistered route units; original plant distributions, fully paired controller inputs."""
from collections import Counter
import numpy as np
from ref_and_cases import CLASSES,NOISE,Path2R,physical

PROFILE_ROUTE_SEEDS={'fixture':(81010003,81010117,81010229),
                     'dev':(81020237,81020347,81020473),
                     'test':(81030509,81030613,81030751)}
POSTURES=('gravity-loaded','near-vertical')
KINDS=('enveloped','waypoints','double-reach')
ROUTE_COUNTS={'fixture':2,'dev':8,'test':12}

class Path81:
    def __init__(self,r):
        self.kind=r['kind']
        self.base=Path2R(r) if self.kind!='double-reach' else None
        self.anchor=np.deg2rad(r['anchor'])
        self.pulses=r.get('pulses',[])
    def at(self,t):
        if self.base is not None:return self.base.at(t)
        q=self.anchor.copy();v=np.zeros(2);a=np.zeros(2)
        for start,end,dd in self.pulses:
            h=end-start;s=(t-start)/h
            if not 0.<s<1.:continue
            R=s*(1.-s);d=1.-2.*s;u=np.deg2rad(dd)
            q+=64*R**3*u
            v+=192*R*R*d/h*u
            a+=384*R*(d*d-R)/h**2*u
        return q,v,a

def routes(stage,g):
    r=[]
    for j in range(ROUTE_COUNTS[stage]//2):
        for i,posture in enumerate(POSTURES):
            # Two independent waveforms per family and posture in test, no test time shifts of dev waveform.
            kind=KINDS[(j+(2*i if stage=='fixture' else 0))%3]
            side=1. if g.integers(2) else -1.
            anchor=(np.array([-52.,62.])+g.uniform([-5.,-6.],[6.,6.])).tolist() if i==0 else (
                np.array([-87.7,-.4])+g.uniform([-2.,-3.],[2.,3.])).tolist()
            start=float(g.uniform(.420,.475));end=float(g.uniform(3.35,3.49))
            if kind=='enveloped':
                a=np.array([[8.4,-6.8],[2.25,1.7],[.58,-.54]])*g.uniform(.75,1.22,(3,2))*side
                dyn=dict(hold=start,end=end,amp=a.tolist(),freq=g.uniform([.92,1.68,2.38],[1.37,2.19,3.28]).tolist(),
                         phase=g.uniform(-2.2,2.2,(3,2)).tolist())
            elif kind=='waypoints':
                T=[start];T+=list((np.array([.99,1.56,2.14,2.75])+g.uniform(-.07,.07,4)));T+=[end]
                wiggle=np.array([[3.9,-4.2],[-3.4,4.6],[4.4,-3.3],[-3.0,2.8]])*g.uniform(.74,1.20,(4,2))*side
                dyn=dict(knots=[float(x) for x in T],delta=[[0.,0.],*wiggle.tolist(),[0.,0.]])
            else:
                z=side*np.array([[8.8,-7.2],[-7.6,6.6]])*g.uniform(.80,1.19,(2,2))
                mids=g.uniform([1.62,1.64],[1.75,1.89])
                dyn=dict(pulses=[[start,float(mids[0]),z[0].tolist()],[float(mids[1]),end,z[1].tolist()]])
            r.append(dict(family=f'r81-{stage}-{i}-{j}-{kind}',kind=kind,posture=posture,**dyn,anchor=anchor))
    return r

def exact_derivative_checks(spec):
    p=Path81(spec); t=np.linspace(0,4,4001)
    X=np.asarray([p.at(s) for s in t])
    assert np.isfinite(X).all()
    np.testing.assert_array_equal(X[0],X[-1])
    q=float(np.max(abs(X[:,0])));v=float(np.max(np.linalg.norm(X[:,1],axis=1)));a=float(np.max(np.linalg.norm(X[:,2],axis=1)))
    assert q<np.deg2rad(105.) and v<1.8 and a<11.,(spec['family'],q,v,a)
    knots=spec.get('knots',[]) or [v for k in spec.get('pulses',[]) for v in k[:2]] or [spec['hold'],spec['end']]
    e1=e2=0.
    for s in np.linspace(.05,3.95,157):
        if np.min(abs(s-np.asarray(knots)))<=3e-5:continue
        L=p.at(s-1e-5);H=p.at(s+1e-5);O=p.at(s)
        e1=max(e1,float(np.max(abs((H[0]-L[0])/2e-5-O[1]))))
        e2=max(e2,float(np.max(abs((H[1]-L[1])/2e-5-O[2]))))
    assert e1<4e-7 and e2<4e-6,(spec['family'],e1,e2)
    return dict(max_angle_deg=float(np.rad2deg(q)),peak_speed_rad_s=v,peak_accel_rad_s2=a,
                central_difference_velocity=e1,central_difference_acceleration=e2,
                profile=spec['posture'],shape=spec['kind'])

def draw(stage):
    sg,sgp,sgt=PROFILE_ROUTE_SEEDS[stage]
    waves,pr,t=np.random.default_rng(sg),np.random.default_rng(sgp),np.random.default_rng(sgt)
    out=[]; kinematics={}
    for i,r in enumerate(routes(stage,waves)):
        kinematics[r['family']]=exact_derivative_checks(r)
        p=Path81(r)
        speeds={k:float(np.linalg.norm(p.at(k*.02)[1])) for k in range(42,80)}
        moving=[k for k in speeds if .20<=speeds[k]<=.92]
        assert len(moving)>=3,(r['family'],min(speeds.values()),max(speeds.values()))
        for j,g in enumerate(CLASSES):
            shift=int(t.integers(0,2))
            noises=(NOISE[(j+i)%2],) if stage=='fixture' else NOISE
            for z,n in enumerate(noises):
                motion=('rest','moving')[(z+shift)%2]
                key=f'{r["family"]}-{g}-{n}'
                a,b=(int(k) for k in t.integers(10**8,2*10**9,2))
                when=int(t.integers(13,20) if motion=='rest' else t.choice(moving))
                assert (float(np.linalg.norm(p.at(when*.02)[1]))==0.)==(motion=='rest')
                out.append(physical(pr,g,'familiar',i+j+z)|dict(id=key,pair=key,plant=g,route=r,regime='familiar',
                           noise=n,cal_seed=a,test_seed=b,tier=motion,motion=motion,event_step=when))
    n=ROUTE_COUNTS[stage]*len(CLASSES)*(1 if stage=='fixture' else 2)
    assert len(out)==len({r['id'] for r in out})==n
    assert len({r[k] for r in out for k in ('cal_seed','test_seed')})==2*n
    nc=Counter(r['route']['family'] for r in out)
    assert set(nc.values())==({8} if stage=='fixture' else {16})
    if stage=='test':
        assert set(Counter((s['profile'],s['shape']) for s in kinematics.values()).values())=={2}
    return out,kinematics
