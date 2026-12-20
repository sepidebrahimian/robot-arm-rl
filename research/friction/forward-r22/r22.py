import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys,json,csv,gzip,hashlib
from pathlib import Path
from dataclasses import asdict
import numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'forward-r21'))
from r21 import REPO, CFG, params,MeasurementEnv,episode_metrics,digest,rows,physical_set,control
from robot_arm_rl.reference import PeriodicReference
METHODS=('classic','adaptive','structured-causal')
NOISES=('clean','mild','stress')
class Multi:
    def at(self,t):
        s=np.pi/2*np.array([1.2,2.7]);a=np.deg2rad([[13,-9],[-4,3]])
        return (np.deg2rad([-50.,61.])+(1-np.cos(s*t))@a/2,
                (s*np.sin(s*t))@a/2,(s*s*np.cos(s*t))@a/2)
def refs():
    return {'slow-holdout':PeriodicReference([-58,73],[-22,30],4.7),'multi-holdout':Multi()}
def freeze():
    p=H/'frozen-cases.csv';rng=np.random.default_rng(2026122051)
    with p.open('x') as f:
        w=csv.writer(f);w.writerow('case start m1 m2 b1 b2 o1 o2'.split())
        for g in 'BCD':
            for j in range(6):
                m=np.ones(2) if g=='C' else 1+rng.uniform(.06,.27,2)*np.array([1,-1])*(-1)**j
                b=np.full(2,.05) if g=='B' else rng.uniform(.020,.085,2)
                for k in (1,2,3):w.writerow([f'{g}{j+1}',k,*m,*b,*rng.uniform(-1.9,1.9,2)])
    old=[REPO/'runs/guarded-r17'/f'{s}.csv' for s in ('train','tune','screen')]+[H.parent/'forward-r18/scenarios.csv',*[H.parent/f'forward-r{s}/frozen-cases.csv' for s in (19,20,21)]]
    test=physical_set(rows(p));assert len(test)==18
    for j in old:assert not test&physical_set(rows(j))
    for _,r in refs().items():
        q,dq,_=np.array([r.at(t) for t in np.linspace(0,4,4001)]).transpose(1,0,2)
        assert np.max(np.abs(q))<np.pi and np.max(np.abs(dq))<8
    manifest={x.name:digest(x) for x in (p,H/'R22_PROTOCOL.md',Path(__file__))}
    manifest['config']=digest(CFG)
    manifest['r21.py']=digest(H.parent/'forward-r21/r21.py')
    assert manifest['r21.py']==json.loads((H.parent/'forward-r21/freeze.json').read_text())['r21.py']
    (H/'freeze.json').write_text(json.dumps(manifest,indent=2)+'\n')
def integrity():
    a=json.loads((H/'freeze.json').read_text())
    for k in ('frozen-cases.csv','R22_PROTOCOL.md','r22.py'):assert digest(H/k)==a[k]
    assert digest(CFG)==a['config'] and digest(H.parent/'forward-r21/r21.py')==a['r21.py']
def screen(path):
    integrity();r=refs()[path];cases=rows(H/'frozen-cases.csv');out=[]
    with gzip.open(H/f'{path}.csv.gz','wt',newline='') as f:
        w=csv.writer(f);w.writerow('noise case start method t err1_deg err2_deg u1 u2 term trunc'.split())
        for n in NOISES:
            e=MeasurementEnv(n)
            if n=='stress':e.sigma=np.array([.002,.002,.025,.025])
            for s in cases:
                p=np.array([float(s[k]) for k in ('m1','m2','b1','b2')]);o=np.array([float(s[k]) for k in ('o1','o2')])
                e.noise_seed=int.from_bytes(hashlib.sha256(f'R22:{path}:{s["case"]}:{s["start"]}'.encode()).digest()[:8],'little')
                for k in METHODS:
                    e.reset(options={'reference':r,'physical_params':params(p),'start_offset_deg':o});er=[];uu=[];dt=[];t0=0.
                    qpeak=dqpeak=0.
                    for _ in range(200):
                        _,_,term,trunc,info=e.step(control(e,r,k))
                        et,ut=info['q_error_rad'],info['torque_nm']; t=e.time_s
                        er.append(et);uu.append(ut);dt.append(t-t0);t0=t
                        st=e.state;qpeak=max(qpeak,float(np.abs(st[:2]).max()));dqpeak=max(dqpeak,float(np.abs(st[2:]).max()))
                        w.writerow([n,s['case'],s['start'],k,t,*np.rad2deg(et),*ut,int(term),int(trunc)])
                        if term or trunc:break
                    rr=episode_metrics(er,uu,dt,terminated=term,truncated=trunc,expected_count=200,reason=info['end_reason'],limits_nm=e.limits_nm)
                    out.append(dict(path=path,noise=n,method=k,case=s['case'],start=s['start'],peak_torque_Nm=np.abs(uu).max(axis=0).tolist(),peak_q_rad=qpeak,peak_dq_rad_s=dqpeak,**asdict(rr)))
            print(path,n,len(out),flush=True)
    (H/f'{path}.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='screen':screen(sys.argv[2])
