"""R44: factorial-style causal payload estimator diagnostic for the 2R bench."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from dataclasses import replace
import numpy as np
from robot_arm_rl.dynamics import model_terms, PhysicalParams
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.controllers import load_controller
from robot_arm_rl.reference import PeriodicReference
from identifier_source import History, coeff, params, NOM, SCALE, LO, HI

P = Path(__file__).resolve().parent
CFG = P.parent/'r42/pinned/configs/study.json'
LIMIT = np.array([20.,8.])
H,S,W = .02,200,5
RIDGE4=np.array([.0002,.0002,.00006,.00006])
HIW=np.array([1.4,2.8,.15,.15])
ARMS=('fixed','R14','R14wide','P5','P5ridge')
FAMILIES = {
 'Nominal': [(1,1,.05,.05,0)],
 'Friction': [(1,1,.036,.061,0),(1,1,.062,.037,0)],
 'LinkMass': [(.90,1.20,.05,.05,0),(1.15,.84,.05,.05,0)],
 'TipModerate': [(1,1,.05,.05,.267),(1,1,.05,.05,.397)],
 'TipHeavy': [(1,1,.042,.062,.477),(1,1,.058,.043,.527)],
 'Mixed': [(.89,1.19,.041,.060,.319),(1.12,.91,.059,.038,.503)]}
ROUTES={
 'Q1':dict(origin=[-57,71.5],amp=[[20.,-13.2],[1.91,-2.14],[-.65, .71]],cycles=[[1,1],[2,3],[4,2]],phase=[[0.,0.],[.13,.14],[.25,-.18]]),
 'Q2':dict(origin=[-44.8,60.9],amp=[[13.4,-9.6],[-2.2,2.7],[.52,-.65]],cycles=[[1,1],[3,2],[4,3]],phase=[[0.,0.],[-.22,.21],[.31,.10]])}
NOISE={'clean':[0,0,0,0],'mild':[.0005,.0005,.005,.005],'stress':[.002,.002,.025,.025]}

def coeff5(q,v):
    """The first four R14 columns unchanged; append point-payload basis."""
    M,V=coeff(q,v); x,y=q; a,b=v
    s,c=np.sin(y),np.cos(y); k=.25; j=.25
    m=np.array([(.25+j+2*k*c)*a +(j+k*c)*b,(j+k*c)*a+j*b])
    g=np.array([9.81*(.5*np.cos(x)+.5*np.cos(x+y)),9.81*.5*np.cos(x+y)+k*s*a*(a+b)])
    return np.column_stack((M,m)),np.column_stack((V,g))

class Estimator:
    def __init__(self,z,method):
        self.w=W
        self.method=method
        payload=method in ('P5','P5ridge')
        self.p=5 if payload else 4
        self.nom=np.r_[NOM,0.] if payload else NOM.copy()
        self.latest=self.nom.copy()
        self.lo=np.r_[LO,0.] if payload else LO.copy()
        self.hi=np.r_[HIW,1.] if payload else HIW.copy()
        self.scale=np.r_[SCALE,.30] if payload else SCALE.copy()
        self.ridge=np.r_[RIDGE4,.0002] if payload else RIDGE4.copy()
        if method=='P5ridge':
            # Pre-fixed review-inspired settings, with no case-specific tuning.
            self.ridge=np.array([.002,.002,.0002,.0002,.0002])
        self.gram=np.zeros((self.p,self.p)); self.rhs=np.zeros(self.p)
        self.states=[z.copy()]; self.torques=[]
    def physical(self):
        return params(self.latest) if self.p==4 else PhysicalParams(.5,.5,*self.latest[:4],9.81,self.latest[4])
    def push(self,u,z):
        self.states.append(z.copy()); self.torques.append(u.copy())
        if len(self.torques)%self.w: return self.latest
        co=coeff5 if self.p==5 else coeff
        aa=np.array([co(r[:2],r[2:]) for r in self.states[-self.w-1:]])
        Y=aa[-1,0]-aa[0,0]+H*(aa[1:-1,1].sum(axis=0)+(aa[0,1]+aa[-1,1])*.5)
        U=H*np.array(self.torques[-self.w:]).sum(axis=0)
        A=Y*self.scale
        self.gram+=A.T@A
        self.rhs+=A.T@(U-Y@self.nom)
        self.latest=np.clip(self.nom+self.scale*np.linalg.solve(self.gram+np.diag(self.ridge),self.rhs),self.lo,self.hi)
        return self.latest

class Route:
    def __init__(self,d):
        self.a=np.deg2rad(d['amp'])
        self.o=np.deg2rad(d['origin'])
        self.w=np.pi*.5*np.array(d['cycles'])
        self.p=np.array(d['phase'])
    def at(self,t):
        u=t*self.w+self.p
        return (self.o+np.sum(self.a*(np.cos(self.p)-np.cos(u)),axis=0),
                np.sum(self.a*self.w*np.sin(u),axis=0),
                np.sum(self.a*self.w**2*np.cos(u),axis=0))

def cases():
    rng=np.random.default_rng(44032965)
    a=[]
    for group,plant in FAMILIES.items():
        for pi,vals in enumerate(plant):
            for route in ROUTES:
                for start in range(2):
                    off=rng.uniform(-1.5,1.5,2).tolist()
                    base=int(rng.integers(10**8,2*10**9))
                    for noise in NOISE:
                        a.append(dict(id=f'{group}-{pi+1}-{route}-{start+1}-{noise}',
                                      group=group,vals=vals,route=route,noise=noise,
                                      start=start,offset=off,tape_seed=base))
    return a
def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def save(p,v):
    p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')

def run_roll(env,c,route,noise,method):
    phy=PhysicalParams(.5,.5,*c['vals'][:4],9.81,c['vals'][4])
    env.reset(options=dict(physical_params=phy,reference=route,start_offset_deg=c['offset'],case_id=c['id']))
    ctl=load_controller(CFG,env.nominal)
    h=History(env.state+noise[0]) if method=='R14' else Estimator(env.state+noise[0],method) if method in ARMS[2:] else None
    trace=[]
    for k in range(S):
        est=h.latest.copy() if h is not None else NOM.copy()
        if method=='R14': ctl.nominal=params(est)
        elif h is not None: ctl.nominal=h.physical()
        raw,_=ctl.command(env.state+noise[k],route.at(env.time_s))
        _,_,term,trunc,inf=env.step(raw/LIMIT)
        if h is not None: h.push(inf['torque_nm'],inf['state_after']+noise[k+1])
        new=h.latest if h is not None else est
        trace.append(dict(k=k+1,t=inf['time_s'],dt=inf['time_s']-inf['time_before_s'],u=inf['torque_nm'].tolist(),
                          raw=raw.tolist(),q=inf['q_error_rad'].tolist(),z=inf['state_after'].tolist(),
                          pre=est.tolist(),post=new.tolist(),end=inf['end_reason'],term=term,trunc=trunc))
        if term or trunc: break
    return trace
def score(tr,c,method):
    u=np.array([x['u'] for x in tr]); e=np.rad2deg(np.array([x['q'] for x in tr]))
    dt=np.array([x['dt'] for x in tr]); compare=np.array(c['vals'])
    latest=np.array(tr[-1]['post'])
    if len(latest)==4: latest=np.r_[latest,0.]
    last=np.array([np.pad(x['post'],(0,5-len(x['post']))) for x in tr if x['t']>=2.0])
    cap= np.array([x['post'][1] for x in tr])
    return dict(complete=len(tr)==S and tr[-1]['trunc'] and not tr[-1]['term'],
                end=tr[-1]['end'], steps=len(tr), rmse=np.sqrt(np.mean(e**2,axis=0)).tolist(),
                weighted_effort=(dt@(u**2)).tolist(), torque_peak=np.max(np.abs(u),axis=0).tolist(),
                near_limit=np.mean(np.abs(u)>=.99*LIMIT,axis=0).tolist(),
                m2_cap_fraction=float(np.mean(cap >= (1.4 if method=='R14' else 2.8)-1e-12)) if method!='fixed' else None,
                end_estimate=latest.tolist(), late_mae=np.mean(np.abs(last-compare),axis=0).tolist() if len(last) else None)
def preflight():
    rng=np.random.default_rng(4499); max_m,max_v=0.,0.; grav=[]
    for i in range(150):
        q=rng.uniform(-1,1,2); v=rng.uniform(-1,1,2)
        theta=rng.uniform([.7,.7,.01,.01,0],[1.4,1.4,.1,.1,.6])
        ph=PhysicalParams(.5,.5,*theta[:4],9.81,theta[4]); mom,vec=coeff5(q,v)
        oldm,oldv=coeff(q,v)
        assert np.array_equal(mom[:,:4],oldm) and np.array_equal(vec[:,:4],oldv)
        M,C,G,B=model_terms(q,v,ph)
        d=1e-5
        dm=(model_terms(q+d*v,v,ph)[0]-model_terms(q-d*v,v,ph)[0])/(2*d)
        max_m=max(max_m,float(np.max(np.abs(mom@theta-M@v))))
        max_v=max(max_v,float(np.max(np.abs(vec@theta-(C+G+B-dm@v)))))
        grav.extend(coeff5(q,np.zeros(2))[1][:,[0,1,4]])
    gr=np.array(grav)
    assert np.linalg.matrix_rank(gr)==2
    assert np.max(np.abs(gr@np.array([2,-2,1])))<1e-12
    assert max_m<1e-12 and max_v<2e-10
    # Compare against an independently called base implementation on two non-frozen fixtures.
    from run_map import rollout
    env=DirectTorqueEnv(CFG)
    ref=PeriodicReference([-55,70],[-15,40],4)
    for j in ('fixed','R14'):
        c=dict(vals=(.91,1.09,.043,.058,0),offset=(.41,-.57),id='fixture')
        tape=rng.normal(size=(201,4))*NOISE['mild']
        want=rollout(env,dict(values=c['vals'],offset=c['offset'],case=c['id']),ref,tape,'ct' if j=='fixed' else 'adaptive')
        got=run_roll(env,c,ref,tape,j)
        assert len(want)==len(got)==200
        assert [(a['z'],a['u']) for a in want]==[(a['z'],a['u']) for a in got]
    return dict(fixture_bit_exact_steps=400, n_regressor_draws=150, max_momentum_error=max_m,
                max_vector_error=max_v, static_singular_values=np.linalg.svd(gr,compute_uv=False).tolist())
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--freeze-only', action='store_true')
    ns=a.parse_args()
    o=P/'run'; o.mkdir(exist_ok=True)
    records=cases()
    freeze= dict(protocol_hash=hash_file(P/'PROTOCOL.md'),script_hash=hash_file(Path(__file__)),
                 native_config_hash=hash_file(CFG),implementation_hashes={p.name:hash_file(p) for p in (P.parent/'r42/identifier_source.py',*sorted((CFG.parent.parent/'src/robot_arm_rl').glob('*.py')))},
                 routes=ROUTES,noise=NOISE,cases=records,arms=list(ARMS))
    path=o/'lock.json'
    if ns.freeze_only:
        assert not path.exists();save(path,freeze);print(hash_file(path),flush=True);return
    assert json.dumps(freeze,sort_keys=True)==json.dumps(json.loads(path.read_text()),sort_keys=True)
    pf=preflight(); save(o/'preflight.json',pf); print('PREFLIGHT',pf,flush=True)
    env=DirectTorqueEnv(CFG); routes={r:Route(d) for r,d in ROUTES.items()}
    rows=[]
    with gzip.open(o/'traces.jsonl.gz','wt') as f:
        for i,c in enumerate(records,1):
            tape=np.random.default_rng(c['tape_seed']).normal(size=(S+1,4))*NOISE[c['noise']]
            for method in ARMS:
                tr=run_roll(env,c,routes[c['route']],tape,method)
                row=dict(case=c, method=method, metrics=score(tr,c,method))
                f.write(json.dumps(dict(**row,trace=tr),allow_nan=False,separators=(',',':'))+'\n')
                rows.append(row)
            if i%12==0 or i==len(records): print(f'{i}/{len(records)} settings',flush=True)
    save(o/'rows.json',rows)
if __name__=='__main__':main()

