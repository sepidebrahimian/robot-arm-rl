"""Independent R78a case/route generation; no outcomes."""
from collections import Counter
import numpy as np
from ref_and_cases import CLASSES,NOISE,Path2R,physical

SPECS={
    'fixture':(
      dict(kind='waypoints',anchor=[-48.73,63.66],knots=[.48,1.17,1.60,2.25,2.97,3.54],
           delta=[[0,0],[8.2,-6.8],[5.7,-8.4],[9.1,2.7],[-4.3,4.2],[0,0]]),
      dict(kind='enveloped',anchor=[-50.71,59.86],hold=.47,end=3.58,
           amp=[[8.6,-7.4],[-2.8,-1.7],[-.44,.68]],freq=[1.31,2.07,3.81],
           phase=[[.51,-.61],[.72,-.56],[.97,.23]])),
    'test':(
      dict(kind='waypoints',anchor=[-53.31,68.14],knots=[.48,1.02,1.66,2.20,2.68,3.55],
           delta=[[0,0],[5.9,-6.7],[10.6,1.3],[-1.3,-9.6],[-4.8,4.4],[0,0]]),
      dict(kind='enveloped',anchor=[-48.92,60.87],hold=.44,end=3.56,
           amp=[[8.7,-7.6],[2.5,2.8],[.87,-1.21]],freq=[1.19,2.19,3.38],
           phase=[[.03,.22],[-.91,.54],[.28,.73]]))
}

def draw(stage):
    seeds={'fixture':(78393491,78515817,78748533),'test':(78074657,78074673,78074721)}[stage]
    pp,nn,kk=(np.random.default_rng(s) for s in seeds)
    rr=[]
    for i,proto in enumerate(SPECS[stage]):
        rt=proto|{'family':f'r78a-{stage}-{proto["kind"]}'}
        p=Path2R(rt)
        for j,g in enumerate(CLASSES):
            if stage=='fixture' and i!=j%2:continue
            for noise in (NOISE if stage=='test' else (NOISE[j//2%2],)):
                pa=f'r78a-{stage}-{proto["kind"]}-{g}-{noise}'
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
            assert q<=np.deg2rad(95.) and v<=1.8 and a<=11.
            e1=e2=0.
            for t in np.linspace(.05,3.95,157):
                if r['kind']=='waypoints' and np.min(abs(t-np.asarray(r['knots'])))<3e-5:continue
                _,u1,u2=x.at(t);p=x.at(t-1e-5);r1=x.at(t+1e-5)
                e1=max(e1,float(np.max(abs((r1[0]-p[0])/2e-5-u1))))
                e2=max(e2,float(np.max(abs((r1[1]-p[1])/2e-5-u2))))
            assert e1<3e-7 and e2<3e-6
            rows[s+'-'+r['kind']]={'maximum_absolute_angle_deg':float(np.rad2deg(q)),
                'max_reference_speed_rad_s':v,'max_reference_accel_rad_s2':a,
                'max_central_diff_velocity_residual':e1,'max_central_diff_acceleration_residual':e2}
    return rows
