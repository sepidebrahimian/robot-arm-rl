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
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
LIMIT=np.array([20.,8.]);SEEDS=(61,62,63)
def network():return nn.Sequential(nn.Linear(14,192),nn.ReLU(),nn.Linear(192,192),nn.ReLU(),nn.Linear(192,128),nn.ReLU(),nn.Linear(128,2),nn.Tanh())
class Excite:
    def __init__(self,a,freq):self.a=np.deg2rad(a);self.s=np.pi/2*np.array(freq)
    def at(self,t):
        s=self.s
        return (np.deg2rad([-55.,70.])+(1-np.cos(s*t))@self.a/2,
                (s*np.sin(s*t))@self.a/2,(s*s*np.cos(s*t))@self.a/2)
def physical(r,g):
    m=np.ones(2) if g=='C' else r.uniform(.81,1.19,2)
    b=np.full(2,.05) if g=='B' else r.uniform(.030,.070,2)
    return np.r_[m,b]
def refs(test):
    return {'primary':reference_for('primary',CFG),'transfer':PeriodicReference([-55,70],[-26,30] if test else [-21,35],4),
      'excite':Excite([[16.3,-13.7],[4.2,3.8]] if test else [[18,-12],[3,3]],(1.5,2.5) if test else (2.,3.))}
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
    rng=np.random.default_rng(2026123200+seed)
    for route in refs(False):
        for g in 'BCD':
            p=physical(rng,g)
            for n in ('clean','mild'):
                yield route,g,n,p,rng.uniform(-1.6,1.6,2)
def freeze():
    p=H/'frozen-cases.csv';casegen(p,2026122049)
    old=[REPO/'runs/guarded-r17'/f'{s}.csv' for s in ('train','tune','screen')]+[H.parent/'forward-r18/scenarios.csv',H.parent/'forward-r19/frozen-cases.csv']
    test=physical_set(rows(p))
    for j in old:assert not test&physical_set(rows(j))
    for s in SEEDS:assert not test&{tuple(z[3]) for z in paircase(s)}
    for _,r in refs(True).items():
        q,dq,_=np.array([r.at(t) for t in np.linspace(0,4,4001)]).transpose(1,0,2)
        assert np.max(np.abs(q))<np.pi and np.max(np.abs(dq))<8
    manifest={x.name:digest(x) for x in (p,H/'R20_PROTOCOL.md',Path(__file__))}
    manifest['initial_actors']={s:digest(H.parent/f'forward-r19/{s}-coverage.pt') for s in SEEDS}
    (H/'freeze.json').write_text(json.dumps(manifest,indent=2)+'\n')
def integrity():
    a=json.loads((H/'freeze.json').read_text())
    for k in ('frozen-cases.csv','R20_PROTOCOL.md','r20.py'):assert digest(H/k)==a[k]
    return a
def init(seed):
    p=H.parent/f'forward-r19/{seed}-coverage.pt'
    assert digest(p)==integrity()['initial_actors'][str(seed)]
    m=network();m.load_state_dict(torch.load(p,weights_only=True));return m
def fast(m):
    layers=[(a.weight.detach().numpy().copy(),a.bias.detach().numpy().copy()) for a in m if isinstance(a,nn.Linear)]
    def f(x):
        for j,(w,b) in enumerate(layers):
            z=w@x+b;x=np.tanh(z) if j==3 else np.maximum(z,0)
        return x
    x=np.random.default_rng(2019).uniform(-1,1,(200,14)).astype(np.float32)
    assert np.max(np.abs(m(torch.from_numpy(x)).detach().numpy()-np.stack([f(z) for z in x])))<2e-6
    return f
def teachset(seed,mode,nonce):
    c=refs(False); rng=np.random.default_rng(nonce); X=[];Y=[]; detail=[]
    a=fast(init(seed)) if mode=='visited' else None
    for i,(path,g,n,p,offset) in enumerate(paircase(seed)):
        r=c[path];e=MeasurementEnv(n);e.noise_seed=seed*1000+i+nonce
        teacher=load_controller(CFG,params(p))
        if mode=='visited':obs,_=e.reset(options={'reference':r,'physical_params':params(p),'start_offset_deg':offset})
        for j in range(200):
            if mode=='visited':
                state=e.measured.copy();tar=r.at(e.time_s);x=obs.copy()
            else:
                tar=r.at(.02*j);wide=rng.random()>.8
                q=tar[0]+rng.uniform(-1,1,2)*(.32 if wide else .04)
                dq=tar[1]+rng.uniform(-1,1,2)*(2. if wide else .20)
                if n=='mild':
                    q+=rng.normal(0,.0005,2);dq+=rng.normal(0,.005,2)
                state=np.r_[q,dq]
                x=np.r_[q/np.pi,dq/8,(tar[0]-q)/np.pi,(tar[1]-dq)/10,tar[2]/2,(p-NOM)/SCALE]
            X.append(x);Y.append(teacher.command(state,tar)[1]/LIMIT)
            if mode=='visited':
                obs,_,term,trunc,info=e.step(a(obs))
                assert not term and trunc==(j==199),(i,j,info.get('end_reason'))
        detail.append({'path':path,'group':g,'noise':n,'params':p.tolist(),'offset_deg':offset.tolist(),'samples':200})
    assert len(X)==len(Y)==3600
    return torch.tensor(np.asarray(X),dtype=torch.float32),torch.tensor(np.asarray(Y),dtype=torch.float32),detail
def train(seed):
    integrity()
    base,y0,d0=teachset(seed,'synthetic',2026122100+seed);res={}
    for arm in ('synthetic','visited'):
        X1,Y1,d1=teachset(seed,arm,2026123400+seed)
        X=torch.cat([base,X1]);Y=torch.cat([y0,Y1]);m=init(seed)
        g=torch.Generator().manual_seed(seed+21); opt=torch.optim.Adam(m.parameters(),lr=.00015)
        digest_np=hashlib.sha256(X.numpy().tobytes()+Y.numpy().tobytes()).hexdigest()
        np.savez_compressed(H/f'{seed}-{arm}-training.npz',X=X.numpy(),Y=Y.numpy())
        for i in range(12):
            for ix in torch.randperm(len(Y),generator=g).split(256):
                loss=(m(X[ix])-Y[ix]).square().mean();opt.zero_grad();loss.backward();opt.step()
        m.eval()
        p=H/f'{seed}-{arm}.pt';torch.save(m.state_dict(),p)
        res[arm]={'sha256':digest(p),'equally_weighted_examples':len(Y),'input_target_sha256':digest_np,'episodes_manifest':d1}
        print(seed,arm,res[arm]['input_target_sha256'],flush=True)
    (H/f'lock-{seed}.json').write_text(json.dumps(res,indent=2)+'\n')
def screen(path):
    integrity(); actors={}
    for s in SEEDS:
        lock=json.loads((H/f'lock-{s}.json').read_text())
        actors[f'{s}-frozen']=fast(init(s).eval())
        for arm in ('synthetic','visited'):
            p=H/f'{s}-{arm}.pt';assert digest(p)==lock[arm]['sha256']
            a=network();a.load_state_dict(torch.load(p,weights_only=True));actors[f'{s}-{arm}']=fast(a.eval())
    cases=rows(H/'frozen-cases.csv');out=[];r=refs(True)[path]
    with gzip.open(H/f'{path}.csv.gz','wt',newline='') as f:
        w=csv.writer(f);w.writerow('noise case start method t err1_deg err2_deg u1 u2 term trunc'.split())
        for n in ('clean','mild'):
            e=MeasurementEnv(n)
            for s in cases:
                p=np.array([float(s[k]) for k in ('m1','m2','b1','b2')]);o=np.array([float(s[k]) for k in ('o1','o2')])
                e.noise_seed=int.from_bytes(hashlib.sha256(f'R20:{path}:{s["case"]}:{s["start"]}'.encode()).digest()[:8],'little')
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
                    out.append(dict(path=path,noise=n,method=k,case=s['case'],start=s['start'],peak_torque_Nm=np.abs(uu).max(axis=0).tolist(),**asdict(rr)))
            print(path,n,len(out),flush=True)
    (H/f'{path}.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='train':train(int(sys.argv[2]))
    elif sys.argv[1]=='screen':screen(sys.argv[2])
