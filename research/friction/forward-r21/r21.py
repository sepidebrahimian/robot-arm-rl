import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys,json,csv,gzip,hashlib
from pathlib import Path
from dataclasses import asdict
import numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'forward-r18'))
from r18 import REPO, CFG, params,NOM,SCALE,MeasurementEnv,load_controller,episode_metrics,digest
from robot_arm_rl.reference import PeriodicReference
from robot_arm_rl.scenarios import reference_for
from robot_arm_rl.dynamics import model_terms
SEEDS=(71,72,73)
METHODS=('classic','adaptive','structured-nominal','structured-causal',*(f'hybrid-{s}' for s in SEEDS))
class Excite:
    def __init__(self,a,freq):self.a=np.deg2rad(a);self.s=np.pi/2*np.array(freq)
    def at(self,t):
        s=self.s
        return (np.deg2rad([-55.,70.])+(1-np.cos(s*t))@self.a/2,
                (s*np.sin(s*t))@self.a/2,(s*s*np.cos(s*t))@self.a/2)
def physical(r,g):
    m=np.ones(2) if g=='C' else r.uniform(.81,1.19,2)
    b=np.full(2,.05) if g=='B' else r.uniform(.031,.069,2)
    return np.r_[m,b]
def refs(test):
    return {'primary':reference_for('primary',CFG),'transfer':PeriodicReference([-55,70],[-23.8,29.4] if test else [-21,35],4),
      'excite':Excite([[15.7,-14.2],[3.6,4.1]] if test else [[18,-12],[3,3]],(1.75,2.25) if test else (2.,3.))}
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def physical_set(a):
    ks=('m1','m2','b1','b2') if 'm1' in a[0] else ('m1_kg','m2_kg','b1_nm_s_rad','b2_nm_s_rad')
    return {tuple(float(r[k]) for k in ks) for r in a}
def casegen(p,nonce):
    rng=np.random.default_rng(nonce)
    with p.open('x') as f:
        w=csv.writer(f);w.writerow('case start m1 m2 b1 b2 o1 o2'.split())
        for g in 'BCD':
            for j in (1,2):
                v=physical(rng,g)
                for k in (1,2):w.writerow([f'{g}{j}',k,*v,*rng.uniform(-1.7,1.7,2)])
def paircase(seed):
    rng=np.random.default_rng(2026124000+seed)
    for route in refs(False):
        for g in 'BCD':
            for n in ('clean','mild'):
                p=physical(rng,g)
                yield route,g,n,p,rng.uniform(-1.6,1.6,2)
def freeze():
    p=H/'frozen-cases.csv';casegen(p,2026122050)
    old=[REPO/'runs/guarded-r17'/f'{s}.csv' for s in ('train','tune','screen')]+[H.parent/'forward-r18/scenarios.csv',*[H.parent/f'forward-r{s}/frozen-cases.csv' for s in (19,20)]]
    test=physical_set(rows(p))
    for j in old:assert not test&physical_set(rows(j))
    for s in SEEDS:assert not test&{tuple(z[3]) for z in paircase(s)}
    for _,r in refs(True).items():
        q,dq,_=np.array([r.at(t) for t in np.linspace(0,4,4001)]).transpose(1,0,2)
        assert np.max(np.abs(q))<np.pi and np.max(np.abs(dq))<8
    manifest={x.name:digest(x) for x in (p,H/'R21_PROTOCOL.md',Path(__file__))}
    manifest['config']=digest(CFG)
    (H/'freeze.json').write_text(json.dumps(manifest,indent=2)+'\n')
def integrity():
    a=json.loads((H/'freeze.json').read_text())
    for k in ('frozen-cases.csv','R21_PROTOCOL.md','r21.py'):assert digest(H/k)==a[k]
    assert digest(CFG)==a['config']
def features(e):
    t=e.time_s/4
    h=(e.history.latest[2:]-NOM[2:])/SCALE[2:]
    g=np.log1p(10000*np.maximum(np.diagonal(e.history.gram)[2:],0))
    return np.stack([np.ones(2),h,g,np.full(2,t),h*t],axis=1)
def control(e,r,method,beta=None):
    k=e.limits_nm;q=e.measured[:2];v=e.measured[2:]; tar=r.at(e.time_s)
    ct=load_controller(CFG,e.nominal)
    if method in ('classic','adaptive'):
        if method=='adaptive':ct.nominal=params(e.history.latest)
        return ct.command(e.measured,tar)[1]/k
    M,C,G,B=model_terms(q,v,e.nominal if method=='structured-nominal' else params(e.history.latest))
    M0,*_=model_terms(q,v,e.nominal)
    qr,vr,ar=tar
    T=M@ar+C+G+B+np.diag(M0)*(ct.kp*(qr-q)+ct.kd*(vr-v))
    if beta is not None:T+=v*np.clip(np.sum(features(e)*beta,axis=1),-.020,.020)
    return np.clip(T,-k,k)/k
def train(seed):
    integrity();X=[[],[]];Y=[[],[]];desc=[];c=refs(False)
    for i,(path,g,n,p,offset) in enumerate(paircase(seed)):
        r=c[path];e=MeasurementEnv(n);e.noise_seed=seed*1000+i
        e.reset(options={'reference':r,'physical_params':params(p),'start_offset_deg':offset})
        for j in range(200):
            phi=features(e);v=e.measured[2:]
            target=v*(p[2:]-e.history.latest[2:])
            for k in (0,1):X[k].append(v[k]*phi[k]);Y[k].append(target[k])
            _,_,term,trunc,info=e.step(control(e,r,'structured-causal'))
            assert not term and trunc==(j==199),(i,j,info.get('end_reason'))
        desc.append({'path':path,'group':g,'noise':n,'params':p.tolist(),'offset_deg':offset.tolist(),'samples':200})
    X=np.asarray(X);Y=np.asarray(Y);assert X.shape==(2,3600,5) and Y.shape==(2,3600)
    beta=np.array([np.linalg.solve(x.T@x+.05*np.eye(5),x.T@y) for x,y in zip(X,Y)])
    np.savez_compressed(H/f'{seed}-fit-data.npz',X=X,Y=Y)
    info={'seed':seed,'beta':beta.tolist(),'samples_per_joint':3600,'training_plant_manifest':desc,'data_sha256':digest(H/f'{seed}-fit-data.npz')}
    (H/f'lock-{seed}.json').write_text(json.dumps(info,indent=2)+'\n')
    print(seed,np.round(beta,6).tolist(),flush=True)
def screen(path):
    integrity();r=refs(True)[path]
    locks={s:json.loads((H/f'lock-{s}.json').read_text()) for s in SEEDS}
    for s,lock in locks.items():
        p=H/f'{s}-fit-data.npz';assert digest(p)==lock['data_sha256']
        zz=np.load(p)
        beta=np.array([np.linalg.solve(x.T@x+.05*np.eye(5),x.T@y) for x,y in zip(zz['X'],zz['Y'])])
        assert np.allclose(beta,lock['beta'],rtol=0,atol=1e-12)
    cases=rows(H/'frozen-cases.csv');out=[]
    with gzip.open(H/f'{path}.csv.gz','wt',newline='') as f:
        w=csv.writer(f);w.writerow('noise case start method t err1_deg err2_deg u1 u2 term trunc'.split())
        for n in ('clean','mild'):
            e=MeasurementEnv(n)
            for s in cases:
                p=np.array([float(s[k]) for k in ('m1','m2','b1','b2')]);o=np.array([float(s[k]) for k in ('o1','o2')])
                e.noise_seed=int.from_bytes(hashlib.sha256(f'R21:{path}:{s["case"]}:{s["start"]}'.encode()).digest()[:8],'little')
                for k in METHODS:
                    beta=np.asarray(locks[int(k.split('-')[-1])]['beta']) if k.startswith('hybrid') else None
                    e.reset(options={'reference':r,'physical_params':params(p),'start_offset_deg':o});er=[];uu=[];dt=[];t0=0.
                    for _ in range(200):
                        _,_,term,trunc,info=e.step(control(e,r,k,beta))
                        et,ut=info['q_error_rad'],info['torque_nm']; t=e.time_s
                        er.append(et);uu.append(ut);dt.append(t-t0);t0=t
                        w.writerow([n,s['case'],s['start'],k,t,*np.rad2deg(et),*ut,int(term),int(trunc)])
                        if term or trunc:break
                    rr=episode_metrics(er,uu,dt,terminated=term,truncated=trunc,expected_count=200,reason=info['end_reason'],limits_nm=e.limits_nm)
                    out.append(dict(path=path,noise=n,method=k,case=s['case'],start=s['start'],peak_torque_Nm=np.abs(uu).max(axis=0).tolist(),**asdict(rr)))
            print(path,n,len(out),flush=True)
    (H/f'{path}.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='train':train(int(sys.argv[2]))
    elif sys.argv[1]=='screen':screen(sys.argv[2])
