"""Independent R78b reference and base case definitions; no controller evaluations."""
from collections import Counter
import numpy as np
from ref_and_cases import CLASSES,NOISE,Path2R,physical

SPECS={
    'fixture':(
      dict(kind='enveloped',posture='gravity-loaded',anchor=[-48.31,61.99],hold=.47,end=3.56,
           amp=[[7.9,-8.4],[2.5,1.2],[-1.02,.52]],freq=[1.29,1.87,3.15],
           phase=[[.23,-.33],[1.23,.12],[-.50,.97]]),
      dict(kind='waypoints',posture='near-vertical',anchor=[-89.72,-.21],knots=[.49,1.09,1.66,2.24,2.89,3.53],
           delta=[[0,0],[4.4,-3.6],[-4.7,5.6],[5.3,-4.4],[-3.4,2.1],[0,0]])),
    'test':(
      dict(kind='enveloped',posture='gravity-loaded',anchor=[-51.71,63.92],hold=.45,end=3.64,
           amp=[[9.1,-7.2],[-2.8,2.2],[.91,1.21]],freq=[1.31,2.24,3.42],
           phase=[[-.34,.38],[.65,1.01],[.62,-.51]]),
      dict(kind='waypoints',posture='near-vertical',anchor=[-88.41,-1.47],knots=[.47,1.04,1.63,2.20,2.82,3.61],
           delta=[[0,0],[-4.6,4.7],[5.1,-4.2],[-3.8,5.0],[3.6,-2.3],[0,0]]))
}

def draw(stage):
    seeds={'fixture':(783952701,783952719,783952743),'test':(783981401,783981493,783981529)}[stage]
    pp,nn,kk=(np.random.default_rng(s) for s in seeds)
    rr=[]
    for i,proto in enumerate(SPECS[stage]):
        rt=proto|{'family':f'r78b-{stage}-{proto["kind"]}'}
        p=Path2R(rt)
        for j,g in enumerate(CLASSES):
            if stage=='fixture' and i!=j%2:continue
            for noise in (NOISE if stage=='test' else (NOISE[j//2%2],)):
                pa=f'r78b-{stage}-{proto["kind"]}-{g}-{noise}'
                k0,k1=map(int,nn.integers(10**8,2*10**9,2))
                base=physical(pp,g,'familiar',j+i)|dict(plant=g,route=rt,pair=pa,noise=noise,
                       regime='familiar',cal_seed=k0,test_seed=k1)
                ti=('rest','moving') if stage=='test' else (('rest','moving')[j//2%2],)
                for tier in ti:
                    if tier=='rest':k=int(kk.integers(15,21))
                    else:
                        v={k:float(np.linalg.norm(p.at(k*.02)[1])) for k in range(46,79)}
                        opts=sorted([k for k in v if .24<=v[k]<=1.05],key=lambda s:abs(v[s]-.39))[:6]
                        assert opts,(stage,proto['kind'],min(v.values()),max(v.values()))
                        k=int(kk.choice(opts))
                    assert (np.linalg.norm(p.at(.02*k)[1])==0.)==(tier=='rest')
                    rr.append(base|dict(tier=tier,motion=tier,event_step=k,id=f'{pa}-{tier}'))
    n=64 if stage=='test' else 8
    assert len(rr)==len({r['id'] for r in rr})==n
    assert len({r[k] for r in rr for k in ('cal_seed','test_seed')})==(n if stage=='test' else 2*n)
    assert set(Counter(r['pair'] for r in rr).values())==({2} if stage=='test' else {1})
    if stage=='test':assert len({(r['plant'],r['noise'],r['tier'],r['route']['kind']) for r in rr})==64
    return rr

def preintegrate_shapes():
    rows={}
    for s,sh in SPECS.items():
        for r in sh:
            x=Path2R(r)
            U=np.asarray([x.at(t) for t in np.linspace(0,4,4001)])
            assert np.isfinite(U).all() and np.array_equal(U[0],U[-1])
            q=float(np.max(abs(U[:,0])));v=float(np.max(np.linalg.norm(U[:,1],axis=1)));a=float(np.max(np.linalg.norm(U[:,2],axis=1)))
            assert q<=np.deg2rad(105.) and v<=1.8 and a<=11.
            e1=e2=0.
            boundaries=np.asarray(r['knots'] if r['kind']=='waypoints' else [r['hold'],r['end']])
            for t in boundaries:
                # The reference is C2, but jerk can change at compact-support boundaries.
                # Compare the C2 terms themselves from both sides separately there.
                y=np.asarray(x.at(float(t))); lo=np.asarray(x.at(float(t-1e-8))); hi=np.asarray(x.at(float(t+1e-8)))
                assert np.max(np.abs(lo-y))<1e-5 and np.max(np.abs(hi-y))<1e-5
            for t in np.linspace(.05,3.95,157):
                if np.min(abs(t-boundaries))<3e-5:continue
                _,u1,u2=x.at(t);p=x.at(t-1e-5);r1=x.at(t+1e-5)
                e1=max(e1,float(np.max(abs((r1[0]-p[0])/2e-5-u1))))
                e2=max(e2,float(np.max(abs((r1[1]-p[1])/2e-5-u2))))
            assert e1<3e-7 and e2<3e-6
            rows[s+'-'+r['kind']]={'posture':r['posture'],'maximum_absolute_angle_deg':float(np.rad2deg(q)),
                'max_reference_speed_rad_s':v,'max_reference_accel_rad_s2':a,
                'max_central_diff_velocity_residual':e1,'max_central_diff_acceleration_residual':e2}
    return rows
