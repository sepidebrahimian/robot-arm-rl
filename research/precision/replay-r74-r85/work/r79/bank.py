"""Independent R79 reference and base case definitions; no controller evaluations."""
from collections import Counter
import numpy as np
from ref_and_cases import CLASSES,NOISE,Path2R,physical

SPECS={
    'fixture':(
      dict(kind='enveloped',posture='gravity-loaded',anchor=[-46.92,66.71],hold=.438,end=3.478,
           amp=[[8.4,-9.6],[-1.85,2.1],[-1.2,.96]],freq=[1.43,2.19,3.38],
           phase=[[.47,-.04],[.52,.83],[-.83,.77]]),
      dict(kind='waypoints',posture='near-vertical',anchor=[-86.92,1.63],
           knots=[.455,1.012,1.593,2.192,2.837,3.497],
           delta=[[0,0],[4.3,-4.8],[-4.8,5.1],[4.9,-4.1],[-3.9,3.6],[0,0]])),
    'test':(
      dict(kind='enveloped',posture='gravity-loaded',anchor=[-54.78,67.43],hold=.431,end=3.483,
           amp=[[7.8,-9.4],[-3.0,2.1],[1.35,-1.05]],freq=[1.47,2.08,3.49],
           phase=[[-.12,.46],[.72,-.55],[-.62,.49]]),
      dict(kind='waypoints',posture='near-vertical',anchor=[-87.35,1.08],
           knots=[.463,.998,1.586,2.211,2.869,3.495],
           delta=[[0,0],[-4.3,4.2],[5.3,-5.1],[-4.1,4.5],[3.3,-3.4],[0,0]]))
}

def draw(stage):
    seeds={'fixture':(790251027,790251047,790251107),'test':(790288379,790288391,790288423)}[stage]
    pp,nn,kk=(np.random.default_rng(s) for s in seeds)
    rr=[]
    for i,proto in enumerate(SPECS[stage]):
        rt=proto|{'family':f'r79-{stage}-{proto["kind"]}'}
        p=Path2R(rt)
        for j,g in enumerate(CLASSES):
            if stage=='fixture' and i!=j%2:continue
            for noise in (NOISE if stage=='test' else (NOISE[j//2%2],)):
                pa=f'r79-{stage}-{proto["kind"]}-{g}-{noise}'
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
