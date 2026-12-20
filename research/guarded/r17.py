"""Frozen R17 experiment; see R17_PROTOCOL.md."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import argparse, csv
import numpy as np
import torch
from torch.nn import functional as F
from guarded_pilot import DDPG,ContextEnv,CFG,FIELDS,CAP,atomic,read_scenarios,make_rows,load_controller,run_episode
from context_pilot import synthetic
from identifier_source import History
ROOT=Path('runs/guarded-r17')
SEEDS=(11,22,33)
NOISES=('clean','mild')
SPECS={'train':(2026122117,8),'tune':(2026122118,4),'screen':(2026122119,12)}

class MeasurementEnv(ContextEnv):
    def __init__(self,noise):
        super().__init__(CFG)
        self.sigma=np.array([.0005,.0005,.005,.005])*(noise=='mild')
    def target_observation(self,target):
        qr,dqr,ddqr=target; q,dq=np.split(self.measured,2)
        return self.add(np.r_[q/np.pi,dq/8,(qr-q)/np.pi,(dqr-dq)/10,ddqr/2])
    def reset(self,*,seed=None,options=None):
        _,info=super().reset(seed=seed,options=options)
        self.rng=np.random.default_rng(self.noise_seed)
        self.measured=self.state+self.sigma*self.rng.standard_normal(4)
        self.history=History(self.measured)
        return self.target_observation(self.reference.at(self.time_s)),info
    def step(self,a):
        # Skip the clean-history subclass method; update causal history using measured state only.
        _,r,term,trunc,info=super(ContextEnv,self).step(a)
        self.measured=self.state+self.sigma*self.rng.standard_normal(4)
        self.history.push(info['torque_nm'],self.measured)
        obs=self.target_observation(info['reference_after'])
        if term or trunc:info['terminal_observation']=obs.copy()
        return obs,r,term,trunc,info

def digest(p):return sha256(Path(p).read_bytes()).hexdigest()
def getcases(split):
    return read_scenarios(ROOT/f'{split}.csv')
def freeze():
    ROOT.mkdir(exist_ok=True,parents=True)
    physical=[]
    for split,(seed,n) in SPECS.items():
        p=ROOT/f'{split}.csv'
        with p.open('x',newline='') as f:
            w=csv.writer(f);w.writerow(FIELDS);w.writerows(make_rows(seed,n,split))
        with p.open() as f:
            physical.extend(tuple(row[3:]) for row in list(csv.reader(f))[1:])
    assert len(set(physical))==len(physical)
    atomic(ROOT/'freeze.json',{'cases':{s:digest(ROOT/f'{s}.csv') for s in SPECS},
                              'protocol':digest(Path(__file__).with_name('R17_PROTOCOL.md')),
                              'code':digest(__file__)})
def model(seed):
    p=Path(f'runs/context-r15/{seed}/teacher-only.zip')
    if seed==33:p=ROOT/'teacher-33.zip'
    return DDPG.load(p,device='cpu'),digest(p)
def make33():
    seed=33
    torch.use_deterministic_algorithms(True);torch.manual_seed(seed)
    m=DDPG('MlpPolicy',ContextEnv(CFG,seed),learning_rate=1e-4,policy_kwargs={'net_arch':[192,192,128],'n_critics':1},seed=seed,device='cpu')
    X,Y=synthetic(40000,seed+55012); xv,yv=synthetic(2000,seed+66201)
    opt=torch.optim.Adam(m.actor.parameters(),lr=7e-4);g=torch.Generator().manual_seed(seed+41)
    before=F.mse_loss(m.actor(xv),yv).item()
    for _ in range(45):
        for j in torch.randperm(len(X),generator=g).split(256):
            v=F.mse_loss(m.actor(X[j]),Y[j]);opt.zero_grad();v.backward();opt.step()
    after=F.mse_loss(m.actor(xv),yv).item()
    m.actor_target.load_state_dict(m.actor.state_dict())
    m.save(ROOT/'teacher-33')
    atomic(ROOT/'teacher-33.json',{'seed':seed,'synthetic_val_before':before,'synthetic_val_after':after,'model_sha256':digest(ROOT/'teacher-33.zip')})

def evaluate(m,cases,v=None,noise='clean',sink=None):
    e=MeasurementEnv(noise)
    if m is None:
        ct=load_controller(CFG,e.nominal)
        def f(o,h):return ct.command(h.measured,h.reference.at(h.time_s))[1]/h.limits_nm
    else:
        def f(o,h):
            a=m.predict(o,deterministic=True)[0]
            log=np.arctanh(np.clip(a,-.99999,.99999))
            return np.tanh(log*(1.+v[2:4])+v[:2]+v[4:6]*o[2:4])
    rec=[]
    for case in cases:
        e.noise_seed=int.from_bytes(sha256(f'{case.case_id}:{case.start_id}'.encode()).digest()[:8],'little')
        def trace(before,after,reward,term,trunc,i):
            sink.writerow([case.case_id,case.start_id,i['time_s'],*np.rad2deg(i['reference_after'][0]),*np.rad2deg(i['state_after'][:2]),*np.rad2deg(i['q_error_rad']),*i['torque_nm'],term,trunc])
        r=run_episode(e,CFG,case,f,on_step=trace if sink else None)
        rec.append({'case':case.case_id,'start':case.start_id,'stratum':case.case_id[-1],**asdict(r)})
    return rec
def obj(records):
    return np.array([r['joint_score_deg'] if r['complete'] else 100. for r in records])
def group(records,g):
    return [r for r in records if r['stratum']==g]

def train(seed):
    if seed==33:make33()
    m,mhash=model(seed); te=getcases('train'); va=getcases('tune')
    base_tr=evaluate(None,te)
    scales=np.maximum(.30,[obj(group(base_tr,g)).mean() for g in 'BCD'])
    baseline={n:evaluate(None,va,noise=n) for n in NOISES}
    cbase={n:obj(group(baseline[n],'C')).mean() for n in NOISES}
    result={}
    for arm in ('raw','balanced'):
        def score(rows):
            x=obj(rows);return (x/scales).mean() if arm=='balanced' else x.mean()
        rng=np.random.default_rng(2026122400+seed)
        center=np.zeros(6); history=[]
        for i in range(7):
            a={n:evaluate(m,va,center,n) for n in NOISES}
            comp=sum(r['complete'] for rows in a.values() for r in rows)
            cr={n:obj(group(a[n],'C')).mean()/cbase[n] for n in NOISES}
            history.append({'round':i,'v':center.tolist(),'completion':comp,'c_relative':cr,
                            'rmse_deg':np.mean([obj(x).mean() for x in a.values()]),
                            'eligible':bool(comp==2*len(va) and max(cr.values())<=1),
                            'tune_records':a})
            if i==6:break
            used=[te[k*8+rng.integers(8)] for k in range(3)]
            d=rng.normal(size=(3,6)); d/=np.linalg.norm(d,axis=1,keepdims=True)
            grad=np.zeros(6); radius=.55-.05*i
            for u in d:
                p=np.clip(center+radius*u*CAP,-CAP,CAP); q=np.clip(center-radius*u*CAP,-CAP,CAP)
                grad+=(score(evaluate(m,used,p))-score(evaluate(m,used,q)))*u
            if np.linalg.norm(grad)>1e-10:center=np.clip(center-.35*CAP*grad/np.linalg.norm(grad),-CAP,CAP)
        good=[h for h in history if h['eligible']]
        picked=min(good,key=lambda h:(h['rmse_deg'],h['round'])) if good else min(history,key=lambda h:(-h['completion'],max(h['c_relative'].values()),h['rmse_deg'],h['round']))
        result[arm]={'selected':{k:v for k,v in picked.items() if k!='tune_records'},'history':history}
        print(seed,arm,result[arm]['selected'],flush=True)
    atomic(ROOT/f'lock-{seed}.json',{'model_sha256':mhash,'scales':scales.tolist(),'arms':result,'tune_classic':baseline})

def screen():
    locks={s:ROOT/f'lock-{s}.json' for s in SEEDS}
    all_locks={s:__import__('json').loads(p.read_text()) for s,p in locks.items()}
    sc=getcases('screen')
    result={'frozen_lock_sha256':{s:digest(p) for s,p in locks.items()},'screen':{}}
    def run(m,v,n,label):
        p=ROOT/f'trace-{n}-{label}.csv'
        with p.open('x',newline='') as f:
            w=csv.writer(f)
            w.writerow('case start time_s ref1_deg ref2_deg q1_deg q2_deg error1_deg error2_deg torque1_nm torque2_nm terminated truncated'.split())
            return evaluate(m,sc,v,n,w)
    for n in NOISES:
        b=run(None,None,n,'classic')
        data={'classic':b,'policies':{}}
        for seed in SEEDS:
            m,h=model(seed);assert h==all_locks[seed]['model_sha256']
            un=run(m,np.zeros(6),n,f'{seed}-imitation')
            variants={'imitation':un}
            for arm in ('raw','balanced'):
                selected=all_locks[seed]['arms'][arm]['selected']
                rr=run(m,np.array(selected['v']),n,f'{seed}-{arm}')
                variants[arm]=rr
            summaries={}
            for arm,rr in variants.items():
                assert [(r['case'],r['start']) for r in rr]==[(r['case'],r['start']) for r in b]
                def matched(p,q):
                    return float(100*(1-obj(p).mean()/obj(q).mean())) if all(r['complete'] for r in p+q) else None
                scores={g:matched(group(rr,g),group(b,g)) for g in 'BCD'}
                overall=matched(rr,b); over_imitation=matched(rr,un)
                summaries[arm]={'completed':sum(r['complete'] for r in rr),'attempted':len(rr),
                    'rmse_deg':float(obj(rr).mean()) if all(r['complete'] for r in rr) else None,
                    'stratum_reduction_pct':scores,'reduction_pct':overall,'vs_imitation_pct':over_imitation,
                    'claim_gate':arm!='imitation' and all_locks[seed]['arms'][arm]['selected']['eligible'] and overall is not None and overall>=50 and scores['C']>=0 and over_imitation is not None and over_imitation>=5}
            im=str(seed);data['policies'][im]={'records':variants,'summary':summaries}
            print(n,seed,summaries,flush=True)
        result['screen'][n]=data
        atomic(ROOT/'result.json',result)
if __name__=='__main__':
    torch.set_num_threads(1)
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','train','screen']);p.add_argument('--seed',type=int,choices=SEEDS)
    a=p.parse_args()
    {'freeze':freeze,'train':lambda:train(a.seed),'screen':screen}[a.stage]()
