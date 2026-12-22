"""R77c exogenous input generation only; no controller state or score is read."""
from collections import Counter
import numpy as np

CLASSES=('sham0','shamL','tipUp','tipDown','viscUp','viscDown','bothUp','bothDown')
REGIMES=('familiar','combined')
NOISE=('mild','stress')
TIMING=('rest','moving')
KIND=('waypoints','enveloped')
SPECS={
    'dev':(
      dict(kind='waypoints',anchor=[-50.12,64.71],knots=[.445,.97,1.49,2.01,2.63,3.54],
           delta=[[0,0],[6.8,-7.7],[10.5,-4.2],[1.3,-10.9],[-6.0,5.2],[0,0]]),
      dict(kind='enveloped',anchor=[-52.6,61.07],hold=.47,end=3.62,
           amp=[[8.9,-8.5],[3.3,1.7],[-.65,1.15]],freq=[1.29,1.91,2.91],
           phase=[[.45,-.2],[1.11,.78],[-.42,1.28]])),
    'test':(
      dict(kind='waypoints',anchor=[-47.62,65.83],knots=[.468,1.09,1.64,2.18,2.82,3.62],
           delta=[[0,0],[8.3,-8.6],[9.9,-2.5],[-2.8,-11.2],[4.3,3.7],[0,0]]),
      dict(kind='enveloped',anchor=[-51.2,59.48],hold=.49,end=3.61,
           amp=[[8.1,-9.6],[-3.4,1.3],[1.1,-.60]],freq=[1.44,2.03,3.19],
           phase=[[-.8,.51],[.80,-.31],[.92,1.33]]))
}

class Path2R:
    def __init__(self,r):
        self.kind=r['kind'];self.anchor=np.deg2rad(r['anchor'])
        if self.kind=='waypoints':
            self.knots=np.asarray(r['knots']);self.values=np.deg2rad(r['delta'])
        else:
            assert self.kind=='enveloped'
            self.start=r['hold'];self.duration=r['end']-r['hold']
            self.freq=2*np.pi*np.asarray(r['freq'])[:,None];self.phase=np.asarray(r['phase']);self.amp=np.deg2rad(r['amp'])
    def at(self,t):
        if self.kind=='waypoints':
            if t<=self.knots[0] or t>=self.knots[-1]:return self.anchor.copy(),np.zeros(2),np.zeros(2)
            j=int(np.searchsorted(self.knots,t,side='right')-1)
            h=float(self.knots[j+1]-self.knots[j]);u=(t-self.knots[j])/h
            d=self.values[j+1]-self.values[j]
            f=u**3*(10+u*(-15+6*u));fd=30*u*u*(1-u)**2/h;fdd=60*u*(1-u)*(1-2*u)/h**2
            return self.anchor+self.values[j]+d*f,d*fd,d*fdd
        s=(t-self.start)/self.duration
        if not 0.<s<1.:return self.anchor.copy(),np.zeros(2),np.zeros(2)
        r=s*(1-s);r1=1.-2*s
        env=64*r**3;de=192*r*r*r1;dde=384*r*(r1*r1-r)
        z=self.phase+s*self.freq
        co=np.cos(z);si=np.sin(z)
        v=np.sum(self.amp*co,axis=0)
        v1=-np.sum(self.amp*self.freq*si,axis=0)
        v2=-np.sum(self.amp*self.freq*self.freq*co,axis=0)
        return self.anchor+env*v,(de*v+env*v1)/self.duration,(dde*v+2*de*v1+env*v2)/self.duration**2

def path_audit():
    rows={}
    for phase,spec in SPECS.items():
        for r in spec:
            p=Path2R(r);t=np.linspace(0,4,4001)
            q,v,u=np.asarray([p.at(s) for s in t]).transpose(1,0,2)
            QA=float(np.max(np.abs(q)));V=float(np.max(np.linalg.norm(v,axis=1)));A=float(np.max(np.linalg.norm(u,axis=1)))
            assert np.isfinite(q).all() and QA<=np.deg2rad(95.) and V<=1.8 and A<=11.0
            assert np.array_equal(v[0],[0.,0.]) and np.array_equal(v[-1],[0.,0.])
            assert np.array_equal(q[0],q[-1]) and np.array_equal(u[0],u[-1])
            err1=err2=0.
            for x in np.linspace(.05,3.95,157):
                if r['kind']=='waypoints' and np.min(abs(x-np.asarray(r['knots'])))<3e-5:continue
                _,V0,A0=p.at(x);L=p.at(x-1e-5);H=p.at(x+1e-5)
                err1=max(err1,float(np.max(abs((H[0]-L[0])/2e-5-V0))))
                err2=max(err2,float(np.max(abs((H[1]-L[1])/2e-5-A0))))
            assert err1<3e-7 and err2<3e-6
            rows[phase+'-'+r['kind']]={'max_abs_angle_deg':float(np.rad2deg(QA)),
                'max_reference_speed_norm_rad_s':V,'max_reference_accel_norm_rad_s2':A,
                'central_difference_max_vel_residual':err1,'central_difference_max_accel_residual':err2}
    return rows

def physical(g,kind,regime,index):
    up=kind.endswith('Up')
    if regime=='familiar':
        if kind=='sham0':before=after=0.
        elif kind=='shamL' or kind.startswith('visc'):before=after=g.uniform(.13,.37)
        elif up:before=g.uniform(.01,.17);after=before+g.uniform(.17,.34)
        else:
            after=0. if kind=='bothDown' and index%2 else g.uniform(.025,.16)
            before=after+g.uniform(.16,.36)
        if kind.startswith(('visc','both')):
            if up:
                z=g.uniform(.028,.047,2);z2=z+g.uniform(.034,.064,2)
            else:
                z=g.uniform(.068,.095,2);z2=z-g.uniform(.027,.047,2)
        else:z=z2=g.uniform(.039,.065,2)
        ma=[g.uniform(.90,1.13),g.uniform(.90,1.12)]
        o=g.uniform(-1.25,1.25,2)
    else:
        if kind=='sham0':before=after=0.
        elif kind=='shamL' or kind.startswith('visc'):before=after=g.uniform(.37,.51)
        elif up:before=g.uniform(.055,.15);after=before+g.uniform(.30,.39)
        else:after=g.uniform(.01,.115);before=after+g.uniform(.29,.42)
        if kind.startswith(('visc','both')):
            if up:
                z=g.uniform(.027,.043,2);z2=z+g.uniform(.054,.075,2)
            else:
                z=g.uniform(.088,.115,2);z2=z-g.uniform(.050,.069,2)
        else:z=z2=g.uniform(.043,.079,2)
        ma=[g.uniform(.84,.92),g.uniform(1.13,1.20)]
        if g.integers(2):ma.reverse()
        o=g.uniform(-1.6,1.6,2)
    assert 0.<=before<=.55 and 0.<=after<=.55
    assert min(*z,*z2)>=.015 and max(*z,*z2)<=.125
    assert min(ma)>=.80 and max(ma)<=1.20
    if kind.startswith('sham'):assert before==after and np.array_equal(z,z2)
    if kind.startswith('tip'):assert (after>before)==up and np.array_equal(z,z2)
    if kind.startswith('visc'):assert before==after and np.all((z2>z)==up)
    if kind.startswith('both'):assert (after>before)==up and np.all((z2>z)==up)
    return dict(nuisance=ma+z.tolist(),before=before,after=after,fr_after=z2.tolist(),start_offset=o.tolist())

def draw(phase):
    seeds={'dev':(771713121,771713219,771713349),'test':(771799621,771799755,771799913)}[phase]
    g,t,evt=(np.random.default_rng(s) for s in seeds)
    rows=[]
    for i,proto in enumerate(SPECS[phase]):
        route=proto|{'family':f'r77c-{phase}-{proto["kind"]}'}
        for j,k in enumerate(CLASSES):
            for m,regime in enumerate(REGIMES):
                for noise in (NOISE if phase=='test' else (NOISE[(i+j+m)%2],)):
                    pair=f'r77c-{phase}-{proto["kind"]}-{k}-{regime}-{noise}'
                    static=physical(g,k,regime,i)
                    t1,t2=map(int,t.integers(10**8,2*10**9,2))
                    one=static|dict(pair=pair,route=route,plant=k,regime=regime,noise=noise,cal_seed=t1,test_seed=t2)
                    p=Path2R(route)
                    v={k:float(np.linalg.norm(p.at(k*.02)[1])) for k in range(46,79)}
                    aim=.365 if regime=='familiar' else .51
                    cand=[k for k in v if .28<=v[k]<=1.05]
                    assert cand,(phase,route,max(v.values()))
                    top=sorted(cand,key=lambda k:abs(v[k]-aim))[:min(5,len(cand))]
                    for tier,when in [('rest',int(evt.integers(15,21))),('moving',int(evt.choice(top)))]:
                        assert (np.linalg.norm(p.at(.02*when)[1])==0.)==(tier=='rest')
                        rows.append(one|dict(id=f'{pair}-{tier}',tier=tier,motion=tier,event_step=when))
    n=64 if phase=='dev' else 128
    assert len(rows)==len({r['id'] for r in rows})==n
    assert set(Counter(r['pair'] for r in rows).values())=={2}
    if phase=='test':
        assert len({(r['plant'],r['regime'],r['noise'],r['tier'],r['route']['kind']) for r in rows})==n
    assert len({r[k] for r in rows for k in ('cal_seed','test_seed')})==n
    return rows
