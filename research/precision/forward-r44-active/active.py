"""Neon phase 1; R44 replay with a single lower-bound re-solve intervention."""
import argparse, csv, gzip, hashlib, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import r44 as base
from robot_arm_rl.env import DirectTorqueEnv

P=Path(__file__).resolve().parent
base.CFG=P/'repo/configs/study.json'
Old=base.Estimator
NEW={'P5_active':'P5','P5ridge_active':'P5ridge','P5symmetric_active':'P5'}
PRIMARY=('fixed','R14','R14wide','P5','P5ridge','P5_active','P5ridge_active')

def opt(gram,rhs,nom,scale,lo,hi,ridge):
    """Solve in relative coordinates x=(physical-prior)/scale."""
    M=gram+np.diag(ridge)
    x=np.linalg.solve(M,rhs)
    active=bool(nom[4]+scale[4]*x[4]<lo[4])
    if active:
        # Keep the explicit general offset, although the payload prior and lower bound are both zero.
        end=(lo[4]-nom[4])/scale[4]
        x=np.r_[np.linalg.solve(M[:4,:4],rhs[:4]-M[:4,4]*end),end]
    return np.clip(nom+scale*x,lo,hi),active

class Active(Old):
    def __init__(self,z,method):
        super().__init__(z,NEW.get(method,method))
        self.uses_active=method in NEW
        self.n_active=0
        if method=='P5symmetric_active':
            self.ridge=np.array([.002,.002,.0002,.0002,.002])
    def push(self,u,z):
        if not self.uses_active:
            return super().push(u,z)
        self.states.append(z.copy()); self.torques.append(u.copy())
        if len(self.torques)%self.w: return self.latest
        aa=np.array([base.coeff5(r[:2],r[2:]) for r in self.states[-self.w-1:]])
        Y=aa[-1,0]-aa[0,0]+base.H*(aa[1:-1,1].sum(axis=0)+(aa[0,1]+aa[-1,1])*.5)
        U=base.H*np.array(self.torques[-self.w:]).sum(axis=0)
        A=Y*self.scale
        self.gram+=A.T@A
        self.rhs+=A.T@(U-Y@self.nom)
        self.latest,on=opt(self.gram,self.rhs,self.nom,self.scale,self.lo,self.hi,self.ridge)
        self.n_active+=on
        return self.latest

def freeze(arms):
    cfgkeys=['active.py','r44.py','identifier_source.py','PROTOCOL.md','repo/configs/study.json']
    cfgkeys+=sorted(str(f.relative_to(P)) for f in (P/'repo/src/robot_arm_rl').glob('*.py'))
    return dict(hashes={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in cfgkeys}, cases=base.cases(),
       routes=base.ROUTES,noise=base.NOISE,arms=arms)

def checks():
    # Deliberately couple the first and fifth coordinates: clipping the fifth alone leaves a nonstationary first.
    M=np.eye(5);M[0,4]=M[4,0]=.5
    x,on=opt(M,np.array([0.,0.,0.,0.,-1.]),np.zeros(5),np.ones(5),np.array([-2.]*4+[0.]),np.ones(5)*2,np.zeros(5))
    assert on and np.array_equal(x,np.zeros(5))
    x,on=opt(M,np.array([0.,0.,0.,0.,1.]),np.zeros(5),np.ones(5),np.array([-2.]*4+[0.]),np.ones(5)*2,np.zeros(5))
    assert not on and np.array_equal(x,np.linalg.solve(M,np.array([0.,0.,0.,0.,1.])))
    assert np.array_equal(Active(np.zeros(4),'P5_active').ridge,Old(np.zeros(4),'P5').ridge)
    assert np.array_equal(Active(np.zeros(4),'P5ridge_active').ridge,Old(np.zeros(4),'P5ridge').ridge)
    ref=base.Route(base.ROUTES['Q1']);c=base.cases()[0];tape=np.zeros((201,4))
    env=DirectTorqueEnv(base.CFG)
    old={m:base.run_roll(env,c,ref,tape,m) for m in base.ARMS}
    base.ARMS=PRIMARY;base.Estimator=Active
    new={m:base.run_roll(env,c,ref,tape,m) for m in old}
    assert old==new
    return {'KKT_synthetic_boundary':True,'interior_exact':True,'archived_implementation_fixture_steps':sum(map(len,old.values())),
            'reference_initial_velocity_rad_s':{r:base.Route(d).at(0)[1].tolist() for r,d in base.ROUTES.items()}}

def rollout(arg):
    c,arms=arg
    tape=np.random.default_rng(c['tape_seed']).normal(size=(201,4))*base.NOISE[c['noise']]
    ref=base.Route(base.ROUTES[c['route']]);env=DirectTorqueEnv(base.CFG)
    rows=[]
    for m in arms:
        tr=base.run_roll(env,c,ref,tape,m);f=base.score(tr,c,m)
        vals=np.array([x['post'][0] for x in tr])
        f.update(m1_lo_cap_fraction=None if m=='fixed' else float(np.mean(vals<=.65+1e-12)),
                 m1_hi_cap_fraction=None if m=='fixed' else float(np.mean(vals>=1.4-1e-12)))
        rows.append(dict(case=c,method=m,metrics=f,trace=tr))
    return rows

def run(stage):
    arms=PRIMARY if stage=='primary' else ('P5symmetric_active',)
    where=P/stage;where.mkdir(exist_ok=False);lock=freeze(list(arms));base.save(where/'lock.json',lock)
    base.save(where/'preflight.json',checks());base.ARMS=(*PRIMARY,'P5symmetric_active');base.Estimator=Active
    print('LOCK',base.hash_file(where/'lock.json'),flush=True)
    records=[]
    with ProcessPoolExecutor(max_workers=4) as pool, gzip.open(where/'traces.jsonl.gz','wt') as f:
        for i,rs in enumerate(pool.map(rollout,[(c,arms) for c in lock['cases']]),1):
            for r in rs:
                f.write(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n')
                records.append({k:v for k,v in r.items() if k!='trace'})
            if i%12==0:print(stage,i,flush=True)
    base.save(where/'rows.json',records)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=('primary','sensitivity'));run(a.parse_args().stage)
