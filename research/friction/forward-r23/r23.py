import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys,json,csv,gzip,hashlib,copy
from pathlib import Path
from dataclasses import asdict
import numpy as np
H=Path(__file__).resolve().parent
REPO=Path(os.environ.get('R23_REPO',str(H.parent/'research-r23'))).resolve()
sys.path.insert(0,str(REPO/'src'))
sys.path.insert(0,str(REPO/'research/context'))
from identifier_source import History,params
from robot_arm_rl.scenarios import reference_for
from robot_arm_rl.reference import PeriodicReference
from robot_arm_rl.dynamics import model_terms
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.controllers import load_controller
from robot_arm_rl.metrics import episode_metrics
CFG=REPO/'configs/study.json'
METHODS=('classic','adaptive','diag-nominal','half-nominal','full-nominal')
LAM={'diag-nominal':0.,'half-nominal':.5,'full-nominal':1.}
NOISES=('clean','mild','stress')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class Measured(DirectTorqueEnv):
 def __init__(self,mode):
    super().__init__(CFG)
    self.sigma=np.array({'clean':[0,0,0,0],'mild':[.0005,.0005,.005,.005],'stress':[.002,.002,.025,.025]}[mode])
 def reset(self, *, seed=None, options=None):
    obs, info=super().reset(seed=seed,options=options)
    self.rng=np.random.default_rng(self.noise_seed)
    self.measured=self.state+self.sigma*self.rng.standard_normal(4)
    self.history=History(self.measured)
    return obs,info
 def step(self,a):
    obs,r,term,trunc,info=super().step(a)
    self.measured=self.state+self.sigma*self.rng.standard_normal(4)
    self.history.push(info['torque_nm'],self.measured)
    return obs,r,term,trunc,info
class Multi:
 def __init__(self,base,amp,frequencies):
    self.base=np.deg2rad(base);self.a=np.deg2rad(amp);self.s=np.pi/2*np.array(frequencies)
 def at(self,t):
    s=self.s
    return (self.base+(1-np.cos(s*t))@self.a/2,(s*np.sin(s*t))@self.a/2,(s*s*np.cos(s*t))@self.a/2)
def refs(stage):
 if stage=='validation':
    slow=PeriodicReference([-54,65],[-24,32],4.35)
    quick=Multi([-52,62],[[14.,-10.],[3.5,4.2]],[1.35,2.4])
 else:
    slow=PeriodicReference([-56,67],[-20.,31.],4.45)
    quick=Multi([-48,65],[[12.,-12.],[-4.5,3.8]],[1.45,2.6])
 return {'periodic':slow,'harmonic':quick}
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def physical_set(a):
    ks=('m1','m2','b1','b2') if 'm1' in a[0] else ('m1_kg','m2_kg','b1_nm_s_rad','b2_nm_s_rad')
    return {tuple(float(r[k]) for k in ks) for r in a}
def casegen(p,nonce,N):
    rng=np.random.default_rng(nonce)
    with p.open('x') as f:
        w=csv.writer(f);w.writerow('case start m1 m2 b1 b2 o1 o2'.split())
        for g in 'BCD':
            for j in range(N):
                m=np.ones(2) if g=='C' else 1+rng.uniform(.06,.27,2)*np.array([1,-1])*(-1)**j
                b=np.full(2,.05) if g=='B' else rng.uniform(.020,.085,2)
                for k in (1,2):w.writerow([f'{g}{j+1}',k,*m,*b,*rng.uniform(-1.9,1.9,2)])
def freeze():
    p=H/'validation-cases.csv';q=H/'confirmation-cases.csv'
    casegen(p,2026122052,3);casegen(q,2026122053,4)
    past=[H.parent/'r23-recovery'/f'R{x}-frozen-cases.csv' for x in (21,22)]
    known={21:'e6a2863e40c921c59a273d123e5668bae9c030d4e01408301ec95e276f3d80f0',22:'fdc67f0ff3d36ec3b6c1159d24792ec062f1e20830cff86c8177bd2f19458280'}
    for d,i in zip(past,(21,22)):assert digest(d)==known[i],d
    u=physical_set(rows(p));v=physical_set(rows(q));assert len(u)==9 and len(v)==12 and not u&v
    for d in past:assert not (u|v)&physical_set(rows(d))
    for st in ('validation','confirmation'):
     for r in refs(st).values():
        Q,V,_=np.array([r.at(t) for t in np.linspace(0,4,4001)]).transpose(1,0,2)
        assert np.max(np.abs(Q))<np.pi and np.max(np.abs(V))<8
    manifest={x.name:digest(x) for x in (p,q,H/'R23_PROTOCOL.md',Path(__file__))}
    manifest['config']=digest(CFG)
    manifest['historical_case_sha256']={str(x):known[x] for x in known}
    (H/'freeze.json').write_text(json.dumps(manifest,indent=2)+'\n')
def integrity():
    a=json.loads((H/'freeze.json').read_text())
    for k in ('validation-cases.csv','confirmation-cases.csv','R23_PROTOCOL.md','r23.py'):assert digest(H/k)==a[k]
    assert digest(CFG)==a['config']
def control(e,tar,nominal,adaptive,method):
    q=e.measured[:2];v=e.measured[2:]; qr,vr,ar=tar;k=e.limits_nm
    if method=='classic':return nominal.command(e.measured,tar)[1]/k
    p=params(e.history.latest)
    M,C,G,B=model_terms(q,v,p)
    a=nominal.kp*(qr-q)+nominal.kd*(vr-v)
    if method=='adaptive':
        u=np.clip(M@ar+C+G+B+M@a,-k,k)/k
        adaptive.nominal=p; expected=adaptive.command(e.measured,tar)[1]/k
        assert np.max(np.abs(u-expected))<1e-12
        return expected
    M0,*_=model_terms(q,v,e.nominal);D=np.diag(np.diag(M0))
    u=M@ar+C+G+B+(D+LAM[method]*(M0-D))@a
    return np.clip(u,-k,k)/k
def screen(stage,path):
    integrity();method=METHODS
    if stage=='confirmation':
        lock=json.loads((H/'selection-lock.json').read_text())
        assert lock['selected'] in LAM and lock['freeze_sha256']==digest(H/'freeze.json')
        assert all(digest(H/f'validation-{k}.json')==v for k,v in lock['validation_sha256'].items())
        method=tuple(dict.fromkeys(('classic','adaptive',lock['selected'],'diag-nominal')))
    r=refs(stage)[path];case=rows(H/f'{stage}-cases.csv');out=[]
    with gzip.open(H/f'{stage}-{path}.csv.gz','wt',newline='') as f:
        w=csv.writer(f);w.writerow('noise case start method t err1_deg err2_deg u1 u2 term trunc'.split())
        for n in NOISES:
            e=Measured(n)
            classic=load_controller(CFG,e.nominal); adaptive=load_controller(CFG,e.nominal)
            for s in case:
                p=np.array([float(s[k]) for k in ('m1','m2','b1','b2')]);o=np.array([float(s[k]) for k in ('o1','o2')])
                e.noise_seed=int.from_bytes(hashlib.sha256(f'R23:{stage}:{path}:{s["case"]}:{s["start"]}'.encode()).digest()[:8],'little')
                for k in method:
                    e.reset(options={'reference':r,'physical_params':params(p),'start_offset_deg':o});er=[];uu=[];dt=[];t0=0.;peak=np.zeros(4)
                    for _ in range(200):
                        _,_,term,trunc,info=e.step(control(e,r.at(e.time_s),classic,adaptive,k))
                        et,ut=info['q_error_rad'],info['torque_nm']; t=e.time_s
                        er.append(et);uu.append(ut);dt.append(t-t0);t0=t;peak=np.maximum(peak,np.abs(e.state))
                        w.writerow([n,s['case'],s['start'],k,t,*np.rad2deg(et),*ut,int(term),int(trunc)])
                        if term or trunc:break
                    rr=episode_metrics(er,uu,dt,terminated=term,truncated=trunc,expected_count=200,reason=info['end_reason'],limits_nm=e.limits_nm)
                    out.append(dict(path=path,noise=n,method=k,case=s['case'],start=s['start'],peak_torque_Nm=np.abs(uu).max(axis=0).tolist(),
                                    peak_q_rad=float(peak[:2].max()),peak_dq_rad_s=float(peak[2:].max()),**asdict(rr)))
            print(stage,path,n,len(out),flush=True)
    (H/f'{stage}-{path}.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='screen':screen(sys.argv[2],sys.argv[3])
