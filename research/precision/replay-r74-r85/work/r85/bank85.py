"""Fresh, known-delay R85 plant cases matched by initial tape and event marker."""
from collections import Counter
import numpy as np
from bank81 import routes, exact_derivative_checks, Path81
from ref_and_cases import physical

SEEDS={'fixture':(85011761,85011767,85011771),'dev':(85022703,85022717,85022737),
       'test':(85033943,85033969,85033973)}
N={'fixture':2,'dev':8,'test':12}
STATES=('unloaded','loaded')
NOISE=('mild','stress')
GROUPS=('sham0','shamL','tip-up','tip-down','visc0','viscL')
def bank(stage):
    wg,pg,tg=(np.random.default_rng(s) for s in SEEDS[stage])
    X=[];routeqa={};physical_base=set();seeds=set()
    for i,r in enumerate(routes(stage,wg)):
        r=dict(r);r['family']=r['family'].replace('r81-','r85-',1)
        routeqa[r['family']]=exact_derivative_checks(r)
        ref=Path81(r)
        moving=[k for k in range(42,80) if .17<=float(np.linalg.norm(ref.at(k*.02)[1]))<=1.35]
        assert len(moving)>=3,(r['family'],moving)
        for j,start in enumerate(STATES):
            for rep in range(2):
                for m,noise in enumerate(NOISE):
                    base=f'{r["family"]}-{start}-base{rep}-{noise}'
                    a,b=(int(x) for x in tg.integers(10**8,2*10**9,2))
                    assert a!=b and a not in seeds and b not in seeds
                    seeds.update((a,b))
                    shk=('sham0','shamL')[j]
                    phy=physical(pg,shk,'familiar',i+j+m+rep)
                    if j:
                        old=float(pg.uniform(.215,.355));phy|=dict(before=old,after=old)
                    else:assert phy['before']==phy['after']==0.
                    key=tuple(phy['nuisance']+phy['start_offset']+[phy['before']])
                    assert key not in physical_base;physical_base.add(key)
                    when=int(tg.choice(moving))
                    own=phy|dict(pair=base,route=r,regime='familiar',noise=noise,start_context=start,
                         cal_seed=a,test_seed=b,tier='moving',motion='moving',event_step=when)
                    up_visc=(i+j+rep+m)%2==0
                    pv=np.asarray(own['nuisance'][2:])
                    v=pv+pg.uniform(.023,.037,2) if up_visc else pv-pg.uniform(.016,.022,2)
                    assert np.all((v>.014)&(v<.13)) and np.all(v!=pv)
                    mnew=float(pg.uniform(.18,.31) if not j else pg.uniform(.015,.070))
                    assert (mnew>own['before'])==(j==0)
                    B=((shk,shk,{}),(('tip-up','tip-down')[j],('tipUp','tipDown')[j],{'after':mnew}),
                       (('visc0','viscL')[j],'viscUp' if up_visc else 'viscDown',{'fr_after':v.tolist()}))
                    for d in (0,1,2):
                        for mode,plant,change in B:
                            X.append(own|change|dict(id=f'{base}-d{d}-{mode}',stream=f'fixed{d}',group=mode,plant=plant,
                                     schedule=[[0,d]],delay=d,control_id=f'{base}-d{d}-{shk}'))
    assert len(X)==N[stage]*72 and len({c['id'] for c in X})==len(X)
    assert len(physical_base)==len(seeds)//2==N[stage]*8
    assert set(Counter(c['pair'] for c in X).values())=={9}
    assert sorted({c['group'] for c in X})==sorted(GROUPS)
    if stage=='test':assert set(Counter((s['profile'],s['shape']) for s in routeqa.values()).values())=={2}
    return X,routeqa
