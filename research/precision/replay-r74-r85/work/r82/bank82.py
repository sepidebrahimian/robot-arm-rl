"""New matched route/stream blocks. Controller never receives the stream or class label."""
from collections import Counter
import numpy as np
from bank81 import Path81,exact_derivative_checks
from ref_and_cases import physical
STAGES=('fixture','fixed-dev','selector-dev','test')
ROUTE_N={'fixture':2,'fixed-dev':6,'selector-dev':4,'test':12}
RNG={'fixture':(82011339,82011357,82011397),'fixed-dev':(82023167,82023181,82023277),
     'selector-dev':(82037429,82037441,82037453),'test':(82049159,82049179,82049239)}
POSTURES=('gravity-loaded','near-vertical')
KINDS=('enveloped','waypoints','double-reach')
STREAMS=('fixed0','fixed1','fixed2','rise02','fall20','bounce101','bounce121')
NOISE=('mild','stress')
GROUPS=('fixed0','fixed1','fixed2','up','down','bounce','load-control','friction-control')

def waves(stage,g):
    xs=[]
    for j in range(ROUTE_N[stage]//2):
        for i,p in enumerate(POSTURES):
            # Reference shape, support, signs, amplitudes, waypoints and phases redrawn independently.
            kind=KINDS[(j+(2*i if stage=='fixture' else 0))%3]
            s=1. if g.integers(2) else -1.
            anchor=(np.array([-51.4,64.4])+g.uniform([-6.1,-5.1],[5.3,5.1])).tolist() if not i else (
                 np.array([-87.9,-1.7])+g.uniform([-2.8,-2.5],[3.1,3.8])).tolist()
            start=float(g.uniform(.420,.467));end=float(g.uniform(3.35,3.51))
            if kind=='enveloped':
                a=np.array([[9.0,-7.0],[1.68,1.43],[.81,-.77]])*g.uniform(.75,1.22,(3,2))*s
                dyn=dict(hold=start,end=end,amp=a.tolist(),freq=g.uniform([.96,1.65,2.50],[1.47,2.26,3.40]).tolist(),
                         phase=g.uniform(-2.2,2.2,(3,2)).tolist())
            elif kind=='waypoints':
                T=[start];T+=list((np.array([.994,1.563,2.14,2.78])+g.uniform(-.075,.075,4)));T+=[end]
                A=np.array([[4.2,-4.7],[-4.0,4.2],[4.4,-3.8],[-3.4,3.0]])*g.uniform(.72,1.22,(4,2))*s
                dyn=dict(knots=[float(x) for x in T],delta=[[0.,0.],*A.tolist(),[0.,0.]])
            else:
                z=s*np.array([[8.2,-7.4],[-7.8,6.1]])*g.uniform(.75,1.23,(2,2))
                mids=g.uniform([1.62,1.69],[1.79,1.92])
                dyn=dict(pulses=[[start,float(mids[0]),z[0].tolist()],[float(mids[1]),end,z[1].tolist()]])
            xs.append(dict(family=f'r82-{stage}-{i}-{j}-{kind}',kind=kind,posture=p,anchor=anchor,**dyn))
    return xs

def draw(stage):
    wg,pg,tg=(np.random.default_rng(s) for s in RNG[stage])
    X=[];routeqa={}
    for i,r in enumerate(waves(stage,wg)):
        routeqa[r['family']]=exact_derivative_checks(r)
        for j,k in enumerate(('sham0','shamL')):
            for m,noise in enumerate(NOISE if stage!='fixture' else (NOISE[(j+i)%2],)):
                base=f'{r["family"]}-{k}-{noise}'
                a,b=(int(x) for x in tg.integers(10**8,2*10**9,2))
                physical0=physical(pg,k,'familiar',i+j+m)
                assert physical0['before']==physical0['after'] and physical0['fr_after']==physical0['nuisance'][2:]
                s1=int(tg.integers(47,64));s2=int(tg.integers(105,120));assert s2-s1>=42
                fake=int(tg.integers(47,64))
                own=physical0|dict(pair=base,plant=k,route=r,regime='familiar',noise=noise,
                     cal_seed=a,test_seed=b,tier='moving',motion='moving',event_step=fake)
                streams={f'fixed{d}':[[0,d]] for d in (0,1,2)}
                streams|={'rise02':[[0,0],[s1,2]],'fall20':[[0,2],[s1,0]],
                          'bounce101':[[0,1],[s1,0],[s2,1]],'bounce121':[[0,1],[s1,2],[s2,1]]}
                group=['fixed0','fixed1','fixed2','up','down','bounce','bounce']
                for s,g in zip(STREAMS,group,strict=True):
                    X.append(own|dict(id=f'{base}-{s}',schedule=streams[s],stream=s,group=g,delayed_switch_truth=len(streams[s])>1))
                # Matched same motion/tape and starting parameters; fixed-latency paired placebo uses the same event time.
                d=(i+j+m)%3;label='load-control' if k=='sham0' else 'friction-control'
                if j==0:
                    modified=dict(plant='tipUp',after=float(pg.uniform(.18,.31)))
                else:
                    b0=np.asarray(own['nuisance'][2:])
                    bn=b0+pg.uniform(.023,.042,2) if (i+m)%2==0 else b0-pg.uniform(.015,.021,2)
                    assert np.all((bn>.014)&(bn<.13))
                    modified=dict(plant='viscUp' if np.all(bn>b0) else 'viscDown',fr_after=bn.tolist())
                X.append(own|modified|dict(id=f'{base}-{label}',schedule=[[0,d]],stream=label,group=label,
                        delayed_switch_truth=False,placebo_id=f'{base}-fixed{d}'))
    n=ROUTE_N[stage]*(16 if stage=='fixture' else 32)
    assert len(X)==len({r['id'] for r in X})==n
    pair={r['pair']:r for r in X}
    assert set(Counter(r['pair'] for r in X).values())=={8}
    assert len({r[k] for r in pair.values() for k in ('cal_seed','test_seed')})==2*len(pair)
    if stage=='test':assert set(Counter((s['profile'],s['shape']) for s in routeqa.values()).values())=={2}
    return X,routeqa

def expand(c):
    schedule=c['schedule'];assert schedule and schedule[0][0]==0
    edges=[k for k,_ in schedule]+[200]; assert all(a<b for a,b in zip(edges,edges[1:]))
    return tuple(d for (_,d),a,z in zip(schedule,edges[:-1],edges[1:],strict=True) for _ in range(a,z))
