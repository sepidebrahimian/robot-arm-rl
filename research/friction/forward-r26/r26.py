import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys,json,csv,gzip,hashlib
from pathlib import Path
from dataclasses import asdict
import numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'forward-r23'))
from r23 import CFG,Measured,params,load_controller,episode_metrics,digest,rows,physical_set,Multi,PeriodicReference,control as endpoint
FIXED={'blend25':.25,'blend50':.5,'blend75':.75}
CAND=(*FIXED,'lagged')
METHODS=('classic','adaptive','half-nominal',*CAND)
NOISES=('clean','mild','stress')
def refs(stage):
 if stage=='validation':
    slow=PeriodicReference([-57.,64.],[-21.,33.],4.6)
    quick=Multi([-49.,64.],[[13.,-11.],[3.1,-3.6]],[1.30,2.50])
 else:
    slow=PeriodicReference([-55.,69.],[-23.,32.],4.2)
    quick=Multi([-51.,63.],[[14.,-10.],[-3.3,4.7]],[1.5,2.55])
 return {'periodic':slow,'harmonic':quick}
def casegen(p,nonce,N):
    rng=np.random.default_rng(nonce)
    with p.open('x') as f:
        w=csv.writer(f);w.writerow('case start m1 m2 b1 b2 o1 o2'.split())
        for g in 'BCD':
            for j in range(N):
                m=np.ones(2) if g=='C' else 1+rng.uniform(.055,.275,2)*np.array([1,-1])*(-1)**j
                b=np.full(2,.05) if g=='B' else rng.uniform(.020,.087,2)
                for k in (1,2):w.writerow([f'{g}{j+1}',k,*m,*b,*rng.uniform(-1.9,1.9,2)])
def freeze():
    p=H/'validation-cases.csv';q=H/'confirmation-cases.csv'
    casegen(p,2026122601,3);casegen(q,2026122602,5)
    prior=[H.parent/'r23-recovery'/f'R{x}-frozen-cases.csv' for x in (21,22)]+[H.parent/'forward-r23'/f'{x}-cases.csv' for x in ('validation','confirmation')]+[H.parent/'r25'/'run'/f'{x}.csv' for x in ('tune','screen')]
    u=physical_set(rows(p));v=physical_set(rows(q));assert len(u)==9 and len(v)==15 and not u&v
    for d in prior:assert not (u|v)&physical_set(rows(d))
    for st in ('validation','confirmation'):
     for r in refs(st).values():
        Q,V,_=np.array([r.at(t) for t in np.linspace(0,4,4001)]).transpose(1,0,2)
        assert np.max(np.abs(Q))<np.pi and np.max(np.abs(V))<8
    manifest={x.name:digest(x) for x in (p,q,H/'R26_PROTOCOL.md',Path(__file__))}
    manifest['config']=digest(CFG)
    manifest['historical_case_sha256']={str(x.relative_to(H.parent)):digest(x) for x in prior}
    manifest['r23.py']=digest(H.parent/'forward-r23'/'r23.py')
    assert manifest['r23.py']==json.loads((H.parent/'forward-r23/freeze.json').read_text())['r23.py']
    (H/'freeze.json').write_text(json.dumps(manifest,indent=2)+'\n')
def integrity():
    a=json.loads((H/'freeze.json').read_text())
    for k in ('validation-cases.csv','confirmation-cases.csv','R26_PROTOCOL.md','r26.py'):assert digest(H/k)==a[k]
    assert digest(CFG)==a['config'] and digest(H.parent/'forward-r23'/'r23.py')==a['r23.py']
class Schedule:
    def __init__(self):self.previous=[];self.ema=.60
    def weight(self):return .75*float(np.clip((2.50-self.ema)/(2.50-.60),0.,1.))
    def update(self,v):
        self.previous.append(np.asarray(v).copy())
        if len(self.previous)>3:self.previous.pop(0)
        if len(self.previous)==3:
            a,b,c=self.previous
            rough=float(np.sqrt(np.mean(((a-2*b+c)/.02)**2)))
            self.ema=.92*self.ema+.08*rough
def control(e,tar,nominal,adaptive,k,schedule):
    if k=='adaptive':return endpoint(e,tar,nominal,adaptive,k),-1.,0.
    ua=endpoint(e,tar,nominal,adaptive,'classic')
    if k=='classic':return ua,0.,0.
    ub=endpoint(e,tar,nominal,adaptive,'half-nominal')
    w=1. if k=='half-nominal' else schedule.weight() if k=='lagged' else FIXED[k]
    u=(1.-w)*ua+w*ub
    return u,w,float(np.mean((u-ua)**2))
def screen(stage,path):
    integrity();method=METHODS
    if stage=='confirmation':
        lock=json.loads((H/'selection-lock.json').read_text())
        assert lock['selected'] in CAND and lock['freeze_sha256']==digest(H/'freeze.json')
        assert all(digest(H/f'validation-{k}.json')==v for k,v in lock['validation_sha256'].items())
        method=('classic','adaptive','half-nominal',lock['selected'])
    r=refs(stage)[path];case=rows(H/f'{stage}-cases.csv');out=[]
    with gzip.open(H/f'{stage}-{path}.csv.gz','wt',newline='') as f:
        w=csv.writer(f);w.writerow('noise case start method t err1_deg err2_deg u1 u2 term trunc weight_half delta_to_nominal_sq'.split())
        for n in NOISES:
            e=Measured(n)
            classic=load_controller(CFG,e.nominal); adaptive=load_controller(CFG,e.nominal)
            for s in case:
                p=np.array([float(s[k]) for k in ('m1','m2','b1','b2')]);o=np.array([float(s[k]) for k in ('o1','o2')])
                e.noise_seed=int.from_bytes(hashlib.sha256(f'R26:{stage}:{path}:{s["case"]}:{s["start"]}'.encode()).digest()[:8],'little')
                for k in method:
                    e.reset(options={'reference':r,'physical_params':params(p),'start_offset_deg':o});er=[];uu=[];dt=[];ww=[];dd=[];t0=0.;peak=np.zeros(4);sched=Schedule()
                    for _ in range(200):
                        u,a,d=control(e,r.at(e.time_s),classic,adaptive,k,sched)
                        if k=='lagged':sched.update(e.measured[2:])
                        _,_,term,trunc,info=e.step(u)
                        et,ut=info['q_error_rad'],info['torque_nm']; t=e.time_s
                        er.append(et);uu.append(ut);ww.append(a);dd.append(d);dt.append(t-t0);t0=t;peak=np.maximum(peak,np.abs(e.state))
                        w.writerow([n,s['case'],s['start'],k,t,*np.rad2deg(et),*ut,int(term),int(trunc),a,d])
                        if term or trunc:break
                    rr=episode_metrics(er,uu,dt,terminated=term,truncated=trunc,expected_count=200,reason=info['end_reason'],limits_nm=e.limits_nm)
                    out.append(dict(path=path,noise=n,method=k,case=s['case'],start=s['start'],peak_torque_Nm=np.abs(uu).max(axis=0).tolist(),
                                    peak_q_rad=float(peak[:2].max()),peak_dq_rad_s=float(peak[2:].max()),mean_weight=float(np.mean(ww)),rms_to_nominal=float(np.sqrt(np.mean(dd))),**asdict(rr)))
            print(stage,path,n,len(out),flush=True)
    (H/f'{stage}-{path}.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='screen':screen(sys.argv[2],sys.argv[3])
