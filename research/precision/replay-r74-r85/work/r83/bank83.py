"""Fresh grouped R83 study banks; physics changes solely for paired diagnosis at constant delays."""
from collections import Counter
import numpy as np
from bank81 import routes, exact_derivative_checks, Path81
from ref_and_cases import physical

SEEDS={'fixture':(83011763,83011777,83011787),
       'dev':(83022441,83022453,83022467),'test':(83033977,83033999,83034009)}
N={'fixture':2,'dev':8,'test':12}
MODES=('no-change','load-step','viscosity-step')
NOISE=('mild','stress')
DT=.02
def bank(stage):
    wg,pg,tg=(np.random.default_rng(s) for s in SEEDS[stage])
    X=[];routeqa={};physical_base=set();seeds=set()
    for i,r in enumerate(routes(stage,wg)):
        r=dict(r);r['family']=r['family'].replace('r81-','r83-',1)
        routeqa[r['family']]=exact_derivative_checks(r)
        ref=Path81(r)
        moving=[k for k in range(42,80) if .17<=float(np.linalg.norm(ref.at(k*DT)[1]))<=1.35]
        assert len(moving)>=3,(r['family'],moving)
        for j in range(2):
            for m,noise in enumerate(NOISE):
                base=f'{r["family"]}-base{j}-{noise}'
                a,b=(int(x) for x in tg.integers(10**8,2*10**9,2))
                assert a!=b and a not in seeds and b not in seeds
                seeds.update((a,b))
                physical0=physical(pg,'sham0','familiar',i+j+m)
                assert physical0['before']==physical0['after']==0.
                key=tuple(physical0['nuisance']+physical0['start_offset'])
                assert key not in physical_base;physical_base.add(key)
                s=int(tg.choice(moving))
                owned=physical0|dict(pair=base,route=r,regime='familiar',noise=noise,
                     cal_seed=a,test_seed=b,tier='moving',motion='moving',event_step=s)
                u=(i+j+m)%2==0
                pv=np.asarray(owned['nuisance'][2:])
                v=pv+pg.uniform(.023,.037,2) if u else pv-pg.uniform(.016,.022,2)
                assert np.all((v>.014)&(v<.13)) and np.all(v!=pv)
                F=(('sham0',{}),('tipUp',{'after':float(pg.uniform(.18,.31))}),
                   ('viscUp' if u else 'viscDown',{'fr_after':v.tolist()}))
                for d in (0,1,2):
                    for mode,(plant,change) in zip(MODES,F,strict=True):
                        X.append(owned|change|dict(id=f'{base}-d{d}-{mode}',stream=f'fixed{d}',group=mode,plant=plant,
                            schedule=[[0,d]],delay=d,control_id=f'{base}-d{d}-no-change'))
    assert len(X)==N[stage]*36 and len({c['id'] for c in X})==len(X)
    assert len(physical_base)==len(seeds)//2==N[stage]*4
    assert set(Counter(c['pair'] for c in X).values())=={9}
    assert set(Counter((s['profile'],s['shape']) for s in routeqa.values()).values())=={2} if stage=='test' else True
    return X,routeqa
