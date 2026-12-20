import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys
import csv,gzip,json,hashlib
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
REPO=Path(os.environ.get('R18_REPO',str(HERE.parent/'paper-repo'))).resolve()
os.chdir(REPO)
sys.path.insert(0,str(REPO/'research/guarded'))
from r17 import MeasurementEnv,model,CFG
from identifier_source import params,NOM,SCALE
from robot_arm_rl.scenarios import reference_for
from robot_arm_rl.controllers import load_controller
from robot_arm_rl.metrics import episode_metrics

class Excite:
    def at(self,t):
        w=np.pi/2
        a=np.deg2rad([[18.,-12.],[3.,3.]])
        s=w*np.array([2.,3.])
        return (np.deg2rad([-55.,70.])+(1-np.cos(s*t))@a/2,
                (s*np.sin(s*t))@a/2,(s*s*np.cos(s*t))@a/2)

def rows():
    p=HERE/'scenarios.csv'
    if p.exists():
        with p.open() as f:
            return [(r['case'],np.array([float(r[k]) for k in ('m1','m2','b1','b2')]),int(r['start']),np.array([float(r[k]) for k in ('offset1_deg','offset2_deg')])) for r in csv.DictReader(f)]
    rng=np.random.default_rng(2026122047)
    offsets=rng.uniform(-2,2,(3,2));data=[]
    for group in 'BCD':
        for i in range(2):
            masses=[1.,rng.uniform(.82,1.18)] if group=='B' else [1.,1.] if group=='C' else rng.uniform(.82,1.18,2)
            fr=[.05,.05] if group=='B' else [rng.uniform(.053,.065),rng.uniform(.035,.047)] if i==0 else [rng.uniform(.035,.047),rng.uniform(.053,.065)]
            for j,o in enumerate(offsets):data.append((f'{group}{i+1}',np.r_[masses,fr],j+1,o))
    with p.open('x') as f:
        w=csv.writer(f);w.writerow('case m1 m2 b1 b2 start offset1_deg offset2_deg'.split());w.writerows((c,*p,s,*o) for c,p,s,o in data)
    return data

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arch():
    torch.set_num_threads(1)
    result={}
    rng=np.random.default_rng(6542)
    for seed in (11,22,33):
        m,sha=model(seed)
        expected=json.loads((REPO/'runs/guarded-r17'/f'lock-{seed}.json').read_text())['model_sha256']
        assert expected==sha
        seq=[]
        for layer in m.policy.actor.mu:
            if isinstance(layer,torch.nn.Linear):seq.append((layer.weight.detach().numpy().copy(),layer.bias.detach().numpy().copy()))
            elif isinstance(layer,torch.nn.ReLU):seq.append('relu')
            elif isinstance(layer,torch.nn.Tanh):seq.append('tanh')
            else:raise TypeError(type(layer))
        def f(x,seq=seq):
            for a in seq:
                if isinstance(a,str):x=np.maximum(x,0) if a=='relu' else np.tanh(x)
                else:x=a[0]@x+a[1]
            return x
        x=rng.uniform(-1,1,(200,14)).astype(np.float32)
        y=m.predict(x,deterministic=True)[0]
        assert np.max(np.abs(y-np.stack([f(z) for z in x]))) < 2e-6
        result[seed]=(f,sha)
    return result

def freeze():
    rows()
    for path in ('primary','transfer','excite'):
        r=Excite() if path=='excite' else reference_for(path,CFG)
        qq,dq,_=np.array([r.at(t) for t in np.linspace(0,4,4001)]).transpose(1,0,2)
        assert np.abs(qq).max() < np.pi and np.abs(dq).max() < 8
    manifest={'source_sha256':digest(__file__),'protocol_sha256':digest(HERE/'R18_PROTOCOL.md'),'scenarios_sha256':digest(HERE/'scenarios.csv'),
              'config_sha256':digest(CFG),'trajectory_speed_cap_rad_s':8,'action_caps_Nm':[20,8],'model_sha256':{k:v[1] for k,v in arch().items()}}
    (HERE/'freeze.json').write_text(json.dumps(manifest,indent=2)+'\n')

def run(route):
    manifest=json.loads((HERE/'freeze.json').read_text())
    assert manifest['source_sha256']==digest(__file__) and manifest['scenarios_sha256']==digest(HERE/'scenarios.csv')
    actors=arch();r=Excite() if route=='excite' else reference_for(route,CFG)
    kinds=['classic','adaptive']+[f'{s}-{mode}' for s in actors for mode in ('causal','zero','oracle')]
    dest=HERE/f'{route}.csv.gz'; records=[]
    with gzip.open(dest,'wt',newline='') as f:
        w=csv.writer(f);w.writerow('route noise case start method t q1_deg q2_deg ref1_deg ref2_deg err1_deg err2_deg u1 u2 b1_est b2_est b1_true b2_true term trunc'.split())
        for noise in ('clean','mild'):
            e=MeasurementEnv(noise)
            for case,p,start,o in rows():
                e.noise_seed=int.from_bytes(hashlib.sha256(f'R18:{route}:{case}:{start}'.encode()).digest()[:8],'little')
                for k in kinds:
                    ct=load_controller(CFG,e.nominal)
                    x,_=e.reset(options={'reference':r,'physical_params':params(p),'start_offset_deg':o})
                    er=[];uu=[];dt=[];before=0.;peakq=peakv=0.
                    for i in range(200):
                        if k in ('classic','adaptive'):
                            if k=='adaptive':ct.nominal=params(e.history.latest)
                            u=ct.command(e.measured,r.at(e.time_s))[1]/e.limits_nm
                        else:
                            seed,mode=k.split('-'); obs=x.copy()
                            if mode=='zero':obs[-4:]=0
                            if mode=='oracle':obs[-2:]=(p[-2:]-NOM[-2:])/SCALE[-2:]
                            u=actors[int(seed)][0](obs)
                        x,_,term,trunc,info=e.step(u)
                        et=np.asarray(info['q_error_rad']);ut=np.asarray(info['torque_nm']);t=e.time_s
                        er.append(et);uu.append(ut);dt.append(t-before);before=t
                        z=info['state_after'];q=z[:2]
                        peakq=max(peakq,np.abs(q).max());peakv=max(peakv,np.abs(z[2:]).max())
                        w.writerow([route,noise,case,start,k,t,*np.rad2deg(q),*np.rad2deg(r.at(t)[0]),*np.rad2deg(et),*ut,*e.history.latest[2:],*p[2:],int(term),int(trunc)])
                        if term or trunc:break
                    out=asdict(episode_metrics(er,uu,dt,terminated=term,truncated=trunc,expected_count=200,reason=info['end_reason'],limits_nm=e.limits_nm))
                    G=e.history.gram.copy()
                    # Friction-only information remaining after allowing mass nuisance variation.
                    Schur=G[2:,2:]-G[2:,:2]@np.linalg.pinv(G[:2,:2],rcond=1e-12)@G[:2,2:]
                    records.append(dict(path=route,noise=noise,case=case,start=start,method=k,truth=p.tolist(),peak_q_rad=peakq,peak_dq_rad_s=peakv,peak_torque_Nm=np.abs(uu).max(axis=0).tolist(),est=e.history.latest.tolist(),gram=G.tolist(),friction_info_eigenvalue=np.linalg.eigvalsh(Schur).tolist(),**out))
            print(route,noise,len(records),flush=True)
    (HERE/(route+'.json')).write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:run(sys.argv[1])
