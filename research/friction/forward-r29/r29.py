import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys,json,csv,gzip,hashlib
from pathlib import Path
from dataclasses import asdict
import numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'forward-r23'))
from r23 import CFG,Measured,params,load_controller,episode_metrics,digest,rows,physical_set,Multi,PeriodicReference
SHRINK={'shrink25':.25,'shrink50':.5,'shrink75':.75,'shrink100':1.}
METHODS=('classic','adaptive',*SHRINK)
NOISES=('clean','mild','stress')
def refs(stage):
 if stage=='validation':
    slow=PeriodicReference([-54.,71.],[-24.,34.],4.50)
    quick=Multi([-47.,67.],[[13.,-11.],[3.3,-4.2]],[1.25,2.65])
 else:
    slow=PeriodicReference([-52.,69.],[-22.,36.],4.25)
    quick=Multi([-50.,62.],[[15.,-10.],[-3.4,4.2]],[1.4,2.45])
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
    casegen(p,2026122901,3);casegen(q,2026122902,4)
    prior=[H.parent/'r23-recovery'/f'R{x}-frozen-cases.csv' for x in (21,22)]+[H.parent/f'forward-r{r}'/f'{x}-cases.csv' for r in (23,26) for x in ('validation','confirmation')]+[H.parent/f'r{r}'/'run'/f'{x}.csv' for r in (25,28) for x in ('tune','screen')]
    u=physical_set(rows(p));v=physical_set(rows(q));assert len(u)==9 and len(v)==12 and not u&v
    for d in prior:assert not (u|v)&physical_set(rows(d))
    for st in ('validation','confirmation'):
     for r in refs(st).values():
        Q,V,_=np.array([r.at(t) for t in np.linspace(0,4,4001)]).transpose(1,0,2)
        assert np.max(np.abs(Q))<np.pi and np.max(np.abs(V))<8
    manifest={x.name:digest(x) for x in (p,q,H/'R29_PROTOCOL.md',Path(__file__))}
    manifest['config']=digest(CFG)
    manifest['historical_case_sha256']={str(x.relative_to(H.parent)):digest(x) for x in prior}
    manifest['r23.py']=digest(H.parent/'forward-r23'/'r23.py')
    assert manifest['r23.py']==json.loads((H.parent/'forward-r23/freeze.json').read_text())['r23.py']
    (H/'freeze.json').write_text(json.dumps(manifest,indent=2)+'\n')
def integrity():
    a=json.loads((H/'freeze.json').read_text())
    for k in ('validation-cases.csv','confirmation-cases.csv','R29_PROTOCOL.md','r29.py'):assert digest(H/k)==a[k]
    assert digest(CFG)==a['config'] and digest(H.parent/'forward-r23'/'r23.py')==a['r23.py']
def control(e,tar,nominal,adaptive,k):
    if k=='classic':return nominal.command(e.measured,tar)[1]/e.limits_nm,-1.,0.,0.,0.
    adaptive.nominal=params(e.history.latest)
    uraw,ua=adaptive.command(e.measured,tar)
    if k=='adaptive':return ua/e.limits_nm,0.,0.,0.,0.
    un=nominal.command(e.measured,tar)[1]/e.limits_nm
    s=SHRINK[k]
    b0=np.array([e.nominal.b1,e.nominal.b2])
    bhat=e.history.latest[2:]
    df=s*(b0-bhat)*e.measured[2:]
    u=np.clip(uraw+df,-e.limits_nm,e.limits_nm)/e.limits_nm
    return u,s,float(np.mean((u-un)**2)),float(np.mean((u-ua/e.limits_nm)**2)),float(np.mean(df**2))
def screen(stage,path):
    integrity();method=METHODS
    if stage=='confirmation':
        lock=json.loads((H/'selection-lock.json').read_text())
        assert lock['selected'] in SHRINK and lock['freeze_sha256']==digest(H/'freeze.json')
        assert all(digest(H/f'validation-{k}.json')==v for k,v in lock['validation_sha256'].items())
        method=('classic','adaptive',lock['selected'])
    r=refs(stage)[path];case=rows(H/f'{stage}-cases.csv');out=[]
    with gzip.open(H/f'{stage}-{path}.csv.gz','wt',newline='') as f:
        w=csv.writer(f);w.writerow('noise case start method t err1_deg err2_deg u1 u2 term trunc shrink_s delta_to_nominal_sq delta_to_adaptive_sq delta_friction_Nm_sq'.split())
        for n in NOISES:
            e=Measured(n)
            classic=load_controller(CFG,e.nominal); adaptive=load_controller(CFG,e.nominal)
            for s in case:
                p=np.array([float(s[k]) for k in ('m1','m2','b1','b2')]);o=np.array([float(s[k]) for k in ('o1','o2')])
                e.noise_seed=int.from_bytes(hashlib.sha256(f'R29:{stage}:{path}:{s["case"]}:{s["start"]}'.encode()).digest()[:8],'little')
                for k in method:
                    e.reset(options={'reference':r,'physical_params':params(p),'start_offset_deg':o});er=[];uu=[];dt=[];ww=[];dd=[];da=[];df=[];t0=0.;peak=np.zeros(4)
                    for _ in range(200):
                        u,a,d,adr,fr=control(e,r.at(e.time_s),classic,adaptive,k)
                        _,_,term,trunc,info=e.step(u)
                        et,ut=info['q_error_rad'],info['torque_nm']; t=e.time_s
                        er.append(et);uu.append(ut);ww.append(a);dd.append(d);da.append(adr);df.append(fr);dt.append(t-t0);t0=t;peak=np.maximum(peak,np.abs(e.state))
                        w.writerow([n,s['case'],s['start'],k,t,*np.rad2deg(et),*ut,int(term),int(trunc),a,d,adr,fr])
                        if term or trunc:break
                    rr=episode_metrics(er,uu,dt,terminated=term,truncated=trunc,expected_count=200,reason=info['end_reason'],limits_nm=e.limits_nm)
                    out.append(dict(path=path,noise=n,method=k,case=s['case'],start=s['start'],peak_torque_Nm=np.abs(uu).max(axis=0).tolist(),
                                    peak_q_rad=float(peak[:2].max()),peak_dq_rad_s=float(peak[2:].max()),mean_weight=float(np.mean(ww)),rms_to_nominal=float(np.sqrt(np.mean(dd))),
                                    rms_to_adaptive=float(np.sqrt(np.mean(da))),rms_delta_friction_Nm=float(np.sqrt(np.mean(df))),**asdict(rr)))
            print(stage,path,n,len(out),flush=True)
    (H/f'{stage}-{path}.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='screen':screen(sys.argv[2],sys.argv[3])
