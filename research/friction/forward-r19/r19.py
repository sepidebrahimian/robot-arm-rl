import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys,json,csv,gzip,hashlib
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
from torch import nn
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'forward-r18'))
from r18 import REPO, CFG, params,NOM,SCALE,MeasurementEnv,load_controller,episode_metrics,digest
from robot_arm_rl.reference import PeriodicReference
from robot_arm_rl.scenarios import reference_for
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
LIMIT=np.array([20.,8.])
SEEDS=(61,62,63)
def network():return nn.Sequential(nn.Linear(14,192),nn.ReLU(),nn.Linear(192,192),nn.ReLU(),nn.Linear(192,128),nn.ReLU(),nn.Linear(128,2),nn.Tanh())
class Excite:
    def __init__(self,a):self.a=np.deg2rad(a)
    def at(self,t):
        s=np.pi/2*np.array([2.,3.])
        return (np.deg2rad([-55.,70.])+(1-np.cos(s*t))@self.a/2,
                (s*np.sin(s*t))@self.a/2,(s*s*np.cos(s*t))@self.a/2)
def physical(r,g):
    if g=='A':return NOM.copy()
    m=np.ones(2) if g=='C' else r.uniform(.79,1.21,2)
    b=np.full(2,.05) if g=='B' else r.uniform(.027,.073,2)
    return np.r_[m,b]
def dataset(n,seed,arm,diagnostic=False):
    rng=np.random.default_rng(seed)
    var=rng.random((n,19))
    primary=reference_for('primary',CFG);ct=load_controller(CFG,params(NOM))
    X=np.zeros((n,14),np.float32);Y=np.zeros((n,2),np.float32);meta=[]
    for i,v in enumerate(var):
        if arm=='primary' and not diagnostic:
            mode='primary';ref=primary
            wide=.32 if v[1]>.8 else .08; vel=2. if wide>.1 else .55
            p=NOM.copy() if v[8]<.20 else np.r_[.79+v[6:8]*.42,.027+v[9:11]*.046]
            group='A' if v[8]<.20 else 'D'
        else:
            mode=('primary','transfer','excite')[i%3]
            group=('A','C','D')[(i//3)%3]
            if mode=='primary':ref=primary
            if mode=='transfer':ref=PeriodicReference([-55,70],[-25+8*v[11],32+6*v[12]],4)
            if mode=='excite':ref=Excite([[16+4*v[11],-14+4*v[12]],[2+2*v[13],2+2*v[14]]])
            wide=.32 if v[1]>.8 else .04;vel=2. if wide>.1 else .20
            if group=='A':p=NOM.copy()
            if group=='C':p=np.r_[1.,1.,.027+v[9:11]*.046]
            if group=='D':p=np.r_[.79+v[6:8]*.42,.027+v[9:11]*.046]
        q0,dq0,ddq0=ref.at(4*v[0])
        q=q0+(2*v[2:4]-1)*wide;dq=dq0+(2*v[4:6]-1)*vel
        X[i]=np.r_[q/np.pi,dq/8,(q0-q)/np.pi,(dq0-dq)/10,ddq0/2,(p-NOM)/SCALE]
        ct.nominal=params(p)
        Y[i]=ct.command(np.r_[q,dq],(q0,dq0,ddq0))[1]/LIMIT
        meta.append(f'{mode}-{group}')
    return torch.from_numpy(X),torch.from_numpy(Y),np.array(meta)
def refs():
    return {'primary':reference_for('primary',CFG),'transfer':PeriodicReference([-55,70],[-22.3,36.4],4),'excite':Excite([[17.1,-13.1],[2.7,3.8]])}
def freeze():
    p=H/'frozen-cases.csv';rng=np.random.default_rng(2026122048)
    with p.open('x') as f:
        w=csv.writer(f);w.writerow('case start m1 m2 b1 b2 o1 o2'.split())
        for g in 'BCD':
            for j in (1,2):
                v=physical(rng,g)
                for k in (1,2):w.writerow([f'{g}{j}',k,*v,*rng.uniform(-1.7,1.7,2)])
    for name,r in refs().items():
        q,dq,_=np.array([r.at(t) for t in np.linspace(0,4,4001)]).transpose(1,0,2)
        assert np.max(np.abs(q))<np.pi and np.max(np.abs(dq))<8
    for old in [REPO/'runs/guarded-r17'/f'{s}.csv' for s in ('train','tune','screen')]+[H.parent/'forward-r18/scenarios.csv']:
        with old.open() as f:
            a=list(csv.DictReader(f)); ks=('m1','m2','b1','b2') if 'm1' in a[0] else ('m1_kg','m2_kg','b1_nm_s_rad','b2_nm_s_rad')
        with p.open() as f:b=list(csv.DictReader(f))
        assert not {tuple(float(r[k]) for k in ks) for r in a}&{tuple(float(r[k]) for k in ('m1','m2','b1','b2')) for r in b}
    (H/'freeze.json').write_text(json.dumps({x.name:digest(x) for x in (p,H/'R19_PROTOCOL.md',Path(__file__))},indent=2)+'\n')
def train(seed):
    for k,v in json.loads((H/'freeze.json').read_text()).items():assert digest(H/k)==v
    XV,YV,labels=dataset(3600,30191,'coverage',True)
    rec={}
    for arm in ('primary','coverage'):
        torch.manual_seed(seed);m=network()
        X,Y,_=dataset(18000,2026122100+seed,arm)
        g=torch.Generator().manual_seed(seed+41);opt=torch.optim.Adam(m.parameters(),lr=.0007)
        for ep in range(25):
            for ix in torch.randperm(len(Y),generator=g).split(256):
                loss=(m(X[ix])-Y[ix]).square().mean();opt.zero_grad();loss.backward();opt.step()
        m.eval()
        with torch.no_grad():e=((m(XV)-YV).numpy()*LIMIT)**2
        d={k:np.sqrt(e[labels==k].mean(axis=0)).tolist() for k in sorted(set(labels))}
        p=H/f'{seed}-{arm}.pt';torch.save(m.state_dict(),p)
        rec[arm]={'sha256':digest(p),'torque_rmse_Nm':d}
        print(seed,arm,d,flush=True)
    (H/f'lock-{seed}.json').write_text(json.dumps(rec,indent=2)+'\n')
def fast(m):
    layers=[(a.weight.detach().numpy().copy(),a.bias.detach().numpy().copy()) for a in m if isinstance(a,nn.Linear)]
    def f(x):
        for j,(w,b) in enumerate(layers):
            z=w@x+b;x=np.tanh(z) if j==3 else np.maximum(z,0)
        return x
    x=np.random.default_rng(1919).uniform(-1,1,(200,14)).astype(np.float32)
    assert np.max(np.abs(m(torch.from_numpy(x)).detach().numpy()-np.stack([f(z) for z in x])))<2e-6
    return f
def screen(path):
    actors={}
    for s in SEEDS:
        lock=json.loads((H/f'lock-{s}.json').read_text())
        for arm in ('primary','coverage'):
            p=H/f'{s}-{arm}.pt';assert digest(p)==lock[arm]['sha256']
            a=network();a.load_state_dict(torch.load(p,weights_only=True));actors[f'{s}-{arm}']=fast(a.eval())
    with (H/'frozen-cases.csv').open() as f:cases=list(csv.DictReader(f))
    out=[];r=refs()[path]
    with gzip.open(H/f'{path}.csv.gz','wt',newline='') as f:
        w=csv.writer(f);w.writerow('noise case start method t err1_deg err2_deg u1 u2 term trunc'.split())
        for n in ('clean','mild'):
            e=MeasurementEnv(n)
            for s in cases:
                p=np.array([float(s[k]) for k in ('m1','m2','b1','b2')]);o=np.array([float(s[k]) for k in ('o1','o2')])
                e.noise_seed=int.from_bytes(hashlib.sha256(f'R19:{path}:{s["case"]}:{s["start"]}'.encode()).digest()[:8],'little')
                for k in ('classic','adaptive',*actors):
                    ct=load_controller(CFG,e.nominal);x,_=e.reset(options={'reference':r,'physical_params':params(p),'start_offset_deg':o});er=[];uu=[];dt=[];t0=0.
                    for _ in range(200):
                        if k in ('classic','adaptive'):
                            if k=='adaptive':ct.nominal=params(e.history.latest)
                            u=ct.command(e.measured,r.at(e.time_s))[1]/e.limits_nm
                        else:u=actors[k](x)
                        x,_,term,trunc,info=e.step(u)
                        et,ut=info['q_error_rad'],info['torque_nm']; t=e.time_s
                        er.append(et);uu.append(ut);dt.append(t-t0);t0=t
                        w.writerow([n,s['case'],s['start'],k,t,*np.rad2deg(et),*ut,int(term),int(trunc)])
                        if term or trunc:break
                    rr=episode_metrics(er,uu,dt,terminated=term,truncated=trunc,expected_count=200,reason=info['end_reason'],limits_nm=e.limits_nm)
                    out.append(dict(path=path,noise=n,method=k,case=s['case'],start=s['start'],**asdict(rr)))
            print(path,n,len(out),flush=True)
    (H/f'{path}.json').write_text(json.dumps(out,indent=2)+'\n')
if sys.argv[1]=='freeze':freeze()
elif sys.argv[1]=='train':train(int(sys.argv[2]))
elif sys.argv[1]=='screen':screen(sys.argv[2])
