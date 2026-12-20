import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys,json,csv,gzip,hashlib
from pathlib import Path
from dataclasses import asdict
import numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'forward-r23'))
from r23 import CFG,Measured,params,load_controller,episode_metrics,digest,rows,physical_set,Multi,PeriodicReference,model_terms
TAU={'ema20':.02,'ema60':.06}
METHODS=('classic','adaptive',*TAU)
NOISES=('clean','mild','stress')
def refs(stage):
 if stage=='validation':
    slow=PeriodicReference([-53.,70.],[-25.,32.],4.55)
    quick=Multi([-48.,66.],[[14.,-10.],[3.1,-4.3]],[1.27,2.63])
 else:
    slow=PeriodicReference([-51.,68.],[-23.,35.],4.28)
    quick=Multi([-49.,63.],[[14.8,-10.2],[-3.2,4.4]],[1.43,2.43])
 return {'periodic':slow,'harmonic':quick}
def casegen(p,nonce,N):
    rng=np.random.default_rng(nonce)
    with p.open('x') as f:
        w=csv.writer(f);w.writerow('case start m1 m2 b1 b2 o1 o2'.split())
        for g in 'BCD':
            for j in range(N):
                m=np.ones(2) if g=='C' else 1+rng.uniform(.06,.27,2)*np.array([1,-1])*(-1)**j
                b=np.full(2,.05) if g=='B' else rng.uniform(.020,.087,2)
                for k in (1,2):w.writerow([f'{g}{j+1}',k,*m,*b,*rng.uniform(-1.9,1.9,2)])
def freeze():
    p=H/'validation-cases.csv';q=H/'confirmation-cases.csv'
    casegen(p,2026123001,3);casegen(q,2026123002,4)
    prior=[H.parent/'r23-recovery'/f'R{x}-frozen-cases.csv' for x in (21,22)]+[H.parent/f'forward-r{r}'/f'{x}-cases.csv' for r in (23,26,29) for x in ('validation','confirmation')]+[H.parent/f'r{r}'/'run'/f'{x}.csv' for r in (25,28) for x in ('tune','screen')]
    u=physical_set(rows(p));v=physical_set(rows(q));assert len(u)==9 and len(v)==12 and not u&v
    for d in prior:assert not (u|v)&physical_set(rows(d))
    for st in ('validation','confirmation'):
     for r in refs(st).values():
        Q,V,_=np.array([r.at(t) for t in np.linspace(0,4,4001)]).transpose(1,0,2)
        assert np.max(np.abs(Q))<np.pi and np.max(np.abs(V))<8
    manifest={x.name:digest(x) for x in (p,q,H/'R30_PROTOCOL.md',Path(__file__))}
    manifest['config']=digest(CFG)
    manifest['historical_case_sha256']={str(x.relative_to(H.parent)):digest(x) for x in prior}
    manifest['r23.py']=digest(H.parent/'forward-r23'/'r23.py')
    assert manifest['r23.py']==json.loads((H.parent/'forward-r23/freeze.json').read_text())['r23.py']
    (H/'freeze.json').write_text(json.dumps(manifest,indent=2)+'\n')
def integrity():
    a=json.loads((H/'freeze.json').read_text())
    for k in ('validation-cases.csv','confirmation-cases.csv','R30_PROTOCOL.md','r30.py'):assert digest(H/k)==a[k]
    assert digest(CFG)==a['config'] and digest(H.parent/'forward-r23'/'r23.py')==a['r23.py']
class EMA:
    def __init__(self,tau):self.a=float(np.exp(-.02/tau));self.f=None
    def push(self,v):
        self.f=np.asarray(v).copy() if self.f is None else self.a*self.f+(1.-self.a)*v
        return self.f
def control(e,tar,nominal,adaptive,k,vf):
    if k=='classic':return nominal.command(e.measured,tar)[1]/e.limits_nm,0.,0.,0.
    adaptive.nominal=params(e.history.latest)
    uraw,ua=adaptive.command(e.measured,tar)
    if k=='adaptive':return ua/e.limits_nm,0.,0.,0.
    un=nominal.command(e.measured,tar)[1]/e.limits_nm
    q,v=e.measured[:2],e.measured[2:]
    M,*_=model_terms(q,v,adaptive.nominal)
    dterm=M@(adaptive.kd*(v-vf))
    u=np.clip(uraw+dterm,-e.limits_nm,e.limits_nm)/e.limits_nm
    return u,float(np.mean((u-un)**2)),float(np.mean((u-ua/e.limits_nm)**2)),float(np.mean(dterm**2))
def screen(stage,path):
    integrity();method=METHODS
    if stage=='confirmation':
        lock=json.loads((H/'selection-lock.json').read_text())
        assert lock['selected'] in TAU and lock['freeze_sha256']==digest(H/'freeze.json')
        assert all(digest(H/f'validation-{k}.json')==v for k,v in lock['validation_sha256'].items())
        method=('classic','adaptive',lock['selected'])
    r=refs(stage)[path];case=rows(H/f'{stage}-cases.csv');out=[]
    with gzip.open(H/f'{stage}-{path}.csv.gz','wt',newline='') as f:
        w=csv.writer(f);w.writerow('noise case start method t err1_deg err2_deg u1 u2 term trunc v1 v2 vf1 vf2 delta_to_nominal_sq delta_to_adaptive_sq delta_derivative_Nm_sq'.split())
        for n in NOISES:
            e=Measured(n)
            classic=load_controller(CFG,e.nominal); adaptive=load_controller(CFG,e.nominal)
            for s in case:
                p=np.array([float(s[k]) for k in ('m1','m2','b1','b2')]);o=np.array([float(s[k]) for k in ('o1','o2')])
                e.noise_seed=int.from_bytes(hashlib.sha256(f'R30:{stage}:{path}:{s["case"]}:{s["start"]}'.encode()).digest()[:8],'little')
                for k in method:
                    e.reset(options={'reference':r,'physical_params':params(p),'start_offset_deg':o});er=[];uu=[];dt=[];dd=[];da=[];df=[];vr=[];t0=0.;peak=np.zeros(4)
                    ema=EMA(TAU[k]) if k in TAU else None
                    for _ in range(200):
                        v=e.measured[2:].copy();vf=ema.push(v) if ema else v
                        u,d,adr,fr=control(e,r.at(e.time_s),classic,adaptive,k,vf)
                        _,_,term,trunc,info=e.step(u)
                        et,ut=info['q_error_rad'],info['torque_nm']; t=e.time_s
                        er.append(et);uu.append(ut);dd.append(d);da.append(adr);df.append(fr);vr.append(np.mean((v-vf)**2));dt.append(t-t0);t0=t;peak=np.maximum(peak,np.abs(e.state))
                        w.writerow([n,s['case'],s['start'],k,t,*np.rad2deg(et),*ut,int(term),int(trunc),*v,*vf,d,adr,fr])
                        if term or trunc:break
                    rr=episode_metrics(er,uu,dt,terminated=term,truncated=trunc,expected_count=200,reason=info['end_reason'],limits_nm=e.limits_nm)
                    out.append(dict(path=path,noise=n,method=k,case=s['case'],start=s['start'],peak_torque_Nm=np.abs(uu).max(axis=0).tolist(),
                                    peak_q_rad=float(peak[:2].max()),peak_dq_rad_s=float(peak[2:].max()),rms_filter_shift_rads=float(np.sqrt(np.mean(vr))),
                                    rms_to_nominal=float(np.sqrt(np.mean(dd))),rms_to_adaptive=float(np.sqrt(np.mean(da))),rms_delta_derivative_Nm=float(np.sqrt(np.mean(df))),**asdict(rr)))
            print(stage,path,n,len(out),flush=True)
    (H/f'{stage}-{path}.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='screen':screen(sys.argv[2],sys.argv[3])
