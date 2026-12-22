"""Independent R80 reference and base case definitions; no controller evaluations."""
from collections import Counter
import numpy as np
from ref_and_cases import CLASSES,NOISE,Path2R,physical

SPECS={
    'fixture':(
      dict(kind='enveloped',posture='gravity-loaded',anchor=[-45.28,62.93],hold=.428,end=3.466,
           amp=[[8.7,-8.6],[2.25,1.3],[-.85,1.02]],freq=[1.33,2.13,3.47],
           phase=[[.51,-.14],[.55,.76],[-.79,.67]]),
      dict(kind='waypoints',posture='near-vertical',anchor=[-88.75,-.86],
           knots=[.456,1.021,1.622,2.251,2.906,3.481],
           delta=[[0,0],[4.4,-5.1],[-4.7,5.2],[5.3,-4.7],[-3.4,2.8],[0,0]])),
    'test':(
      dict(kind='enveloped',posture='gravity-loaded',anchor=[-50.24,66.84],hold=.442,end=3.469,
           amp=[[9.6,-8.4],[-2.8,1.8],[1.11,-.93]],freq=[1.33,2.18,3.48],
           phase=[[-.29,.32],[.56,-.63],[-.46,.44]]),
      dict(kind='waypoints',posture='near-vertical',anchor=[-88.92,.74],
           knots=[.459,1.019,1.601,2.239,2.861,3.482],
           delta=[[0,0],[-4.1,4.3],[5.1,-4.8],[-4.0,4.1],[3.5,-3.6],[0,0]]))
}

def draw(stage):
    seeds={'fixture':(803379011,803379143,803379187),'test':(803497723,803497781,803497793)}[stage]
    pp,nn,kk=(np.random.default_rng(s) for s in seeds)
    rr=[]
    for i,proto in enumerate(SPECS[stage]):
        rt=proto|{'family':f'r80-{stage}-{proto["kind"]}'}
        p=Path2R(rt)
        for j,g in enumerate(CLASSES):
            if stage=='fixture' and i!=j%2:continue
            for noise in (NOISE if stage=='test' else (NOISE[j//2%2],)):
                # Fully crossed base plus predeclared additional sham0 and shamL pairs.
                nrep=2 if stage=='test' and g.startswith('sham') else 1
                for rep in range(nrep):
                    pa=f'r80-{stage}-{proto["kind"]}-{g}-{noise}-p{rep}'
                    k0,k1=map(int,nn.integers(10**8,2*10**9,2))
                    base=physical(pp,g,'familiar',j+i+rep)|dict(plant=g,route=rt,pair=pa,noise=noise,
                           regime='familiar',cal_seed=k0,test_seed=k1,draw_replicate=rep)
                    ti=('rest','moving') if stage=='test' else (('rest','moving')[j//2%2],)
                    for tier in ti:
                        if tier=='rest':k=int(kk.integers(14,20))
                        else:
                            v={k:float(np.linalg.norm(p.at(k*.02)[1])) for k in range(46,79)}
                            opts=sorted([k for k in v if .24<=v[k]<=1.05],key=lambda s:abs(v[s]-.42))[:6]
                            assert opts,(stage,proto['kind'],min(v.values()),max(v.values()))
                            k=int(kk.choice(opts))
                        assert (np.linalg.norm(p.at(.02*k)[1])==0.)==(tier=='rest')
                        rr.append(base|dict(tier=tier,motion=tier,event_step=k,id=f'{pa}-{tier}'))
    n=80 if stage=='test' else 8
    assert len(rr)==len({r['id'] for r in rr})==n
    assert len({r[k] for r in rr for k in ('cal_seed','test_seed')})==(n if stage=='test' else 2*n)
    assert set(Counter(r['pair'] for r in rr).values())==({2} if stage=='test' else {1})
    if stage=='test':
        assert len({(r['plant'],r['noise'],r['tier'],r['route']['kind'],r['draw_replicate']) for r in rr})==80
        assert Counter('sham0' if r['plant']=='sham0' else 'shamL' if r['plant']=='shamL' else 'changed'
                       for r in rr)=={'sham0':16,'shamL':16,'changed':48}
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
