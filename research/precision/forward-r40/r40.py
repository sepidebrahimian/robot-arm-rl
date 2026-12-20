"""One-factor intervention in early TD3 behavior data, direct torque inference unchanged."""
import argparse,gzip,json,sys
from pathlib import Path
from dataclasses import asdict,replace
import numpy as np
import torch
from stable_baselines3 import TD3
from stable_baselines3.common.callbacks import BaseCallback
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'r37'))
from r37 import CFG,DirectTorqueEnv,Scenario,Route,NOISE,History,params,NOM,load_controller,metric,sha,dump,read_scenarios
from robot_arm_rl.dynamics import model_terms
from robot_arm_rl.train import IndependentNoise
SEEDS=(40101,40202,40303)
STAGES=(3000,6000,10000)
WARM=2000
MODES=('zero','gravity')
REF={
 'train':dict(origin=[-55,70],amplitude=[[19.0,-14.5],[1.30,1.3]],cycles=[[1,1],[2,3]]),
 'tune':dict(origin=[-54.5,68.2],amplitude=[[18.5,-13.5],[-1.85,1.9]],cycles=[[1,1],[3,2]]),
 'screen':dict(origin=[-58.2,71.5],amplitude=[[19.3,-13.8],[2.25,-2.35]],cycles=[[1,1],[2,3]])}
def lock(out):
    old=json.loads((P.parent/'r37/run/freeze.json').read_text())
    for name,value in old['digests'].items():assert sha(P.parent/name)==value
    files=[P/'r40.py',P/'PROTOCOL.md',P.parent/'r37/run/freeze.json',out/'tune.json',out/'screen.json',out/'routes.json']
    return {str(p.relative_to(P.parent)):sha(p) for p in files}
def draw(r,g,i):
    a=lambda:r.uniform(.837,.937);b=lambda:r.uniform(1.065,1.164)
    m=(1.,(a if i%2==0 else b)()) if g=='B' else (1.,1.) if g=='C' else tuple(f() for f in [(a,b),(b,a),(a,a),(b,b)][i%4])
    ff=(.05,.05) if g=='B' else (r.uniform(.053,.065),r.uniform(.035,.047))
    if i%2:ff=ff[::-1]
    return (*m,*ff,0.),tuple(r.uniform(-2,2,2))
def freeze(out):
    out.mkdir(exist_ok=False);prior=set()
    for path in ['r35/run/cases.json','r36/run/cases.json','r37/run/cases.json','r38/run/screen.json','r38/run/confirm.json','r39/run/cases.json']:
        prior|={tuple(z['values']) for z in json.loads((P.parent/path).read_text())}
    for path in (P.parent/'r31/run').glob('*/train_draws.json'):
        prior|={tuple(z['values']) for z in json.loads(path.read_text())}
    for name in ('tune','screen'):
        prior|={s.values for s in read_scenarios(P.parent/f'r31/run/{name}.csv')}
    for split,s in [('tune',400413),('screen',400983)]:
        rng=np.random.default_rng(s);cs=[]
        for g in 'BCD':
            for i in range(4):
                v,o=draw(rng,g,i)
                assert v not in prior;prior.add(v)
                cs.append(asdict(Scenario(f'R40{g}{i+1}-{split}','new',i+1,v,o)))
        dump(out/(split+'.json'),cs)
    dump(out/'routes.json',REF);dump(out/'freeze.json',lock(out))

class TrainingEnv(DirectTorqueEnv):
    def __init__(self,seed):
        super().__init__(CFG);self.r=np.random.default_rng(np.random.SeedSequence([seed,400113]));self.draws=[];self.ref=Route(REF['train'])
    def reset(self,*,seed=None,options=None):
        i=len(self.draws);group='BCD'[i%3]
        v,o=draw(self.r,group,i//3)
        self.draws.append(dict(group=group,values=v,offset=o))
        plant=replace(self.nominal,**dict(zip(('m1','m2','b1','b2','mp'),v,strict=True)))
        return super().reset(seed=seed,options=dict(physical_params=plant,start_offset_deg=o,reference=self.ref))

def warm(e,eps,mode):
    center=model_terms(e.state[:2],[0.,0.],e.nominal)[2]/e.limits_nm if mode=='gravity' else np.zeros(2)
    a=center+eps
    assert np.all(abs(a)<1)
    return a,center
class WarmTD3(TD3):
    mode='zero'
    def _sample_action(self,learning_starts,action_noise=None,n_envs=1):
        if self.num_timesteps>=learning_starts:return super()._sample_action(learning_starts,action_noise,n_envs)
        assert learning_starts==WARM and n_envs==1
        e=self.env.envs[0].unwrapped
        ep=self.warm_gen.uniform(-.35,.35,2);a,c=warm(e,ep,self.mode)
        self.behavior.append(dict(step=self.num_timesteps,perturb=ep.tolist(),center=c.tolist(),absolute_action=a.tolist()))
        return a[None,:],a[None,:]
class Trace(BaseCallback):
    def __init__(self):super().__init__();self.end=[]
    def _on_step(self):
        inf=self.locals['infos'][0]
        if self.locals['dones'][0]:
            self.end.append(dict(step=self.num_timesteps,reason=inf['end_reason'],episode_steps=inf['decision_count']))
        return True

def evaluate_episode(e,case,ref,tape,mode,model=None):
    e.reset(options=dict(physical_params=case.plant(e.nominal),start_offset_deg=case.offsets_deg,reference=ref,case_id=case.case_id))
    h=History(e.state+tape[0]);ct=load_controller(CFG,e.nominal);tr=[]
    for k in range(200):
        obs=e.state+tape[k]
        if mode in ('nominal','adaptive'):
            ct.nominal=params(h.latest if mode=='adaptive' else NOM)
            _,tau=ct.command(obs,ref.at(e.time_s));action=tau/e.limits_nm
        else:
            q,dq=obs[:2],obs[2:]; qr,dqr,ddqr=ref.at(e.time_s)
            o=np.r_[q/np.pi,dq/8,(qr-q)/np.pi,(dqr-dq)/10,ddqr/2].astype(np.float32)
            if np.array_equal(tape[k],np.zeros(4)):assert np.array_equal(o,e._obs((qr,dqr,ddqr)))
            action=model.predict(o,deterministic=True)[0]
        _,_,term,trunc,d=e.step(action)
        if mode=='adaptive':h.push(d['torque_nm'],d['state_after']+tape[k+1])
        tr.append(dict(k=k+1,t=d['time_s'],dt=d['time_s']-d['time_before_s'],u=d['torque_nm'].tolist(),q=d['q_error_rad'].tolist(),term=term,trunc=trunc,reason=d['end_reason']))
        if term or trunc:break
    return tr

def trials(out,split,mode,model=None,raw=None):
    e=DirectTorqueEnv(CFG);cs=[Scenario(**x) for x in json.loads((out/(split+'.json')).read_text())]
    ref=Route(REF[split]);rows=[]
    for n in ('clean','mild') if split=='screen' else ('clean',):
        for i,s in enumerate(cs):
            tap=np.random.default_rng(np.random.SeedSequence([400777,split=='screen',i])).normal(size=(201,4))*NOISE[n]
            tr=evaluate_episode(e,s,ref,tap,mode,model);row=dict(case=s.case_id,noise=n,mode=mode)
            if raw:raw.write(json.dumps(row|dict(trace=tr))+'\n')
            rows.append(row|metric(tr))
    return rows

def select(states):
    return min(states,key=lambda x:(-x['complete'],x['rmse'] if x['rmse'] is not None else float('inf'),x['step']))
def preflight(out):
    assert lock(out)==json.loads((out/'freeze.json').read_text())
    e=TrainingEnv(40001);e.reset()
    for delta in [np.array([.349,-.349]),np.array([-.349,.349])]:
        a,z=warm(e,delta,'zero');b,g=warm(e,delta,'gravity')
        assert np.allclose(b-g,a-z,atol=1e-14)
        _,_,_,_,d=e.step(b)
        assert np.allclose(d['torque_nm'],b*e.limits_nm,atol=1e-14)
    cs=lambda n:{tuple(x['values']) for x in json.loads((out/(n+'.json')).read_text())}
    assert len(cs('tune'))==len(cs('screen'))==12 and cs('tune').isdisjoint(cs('screen'))
    dump(out/'preflight.json',dict(equal_perturbations=True,unchanged_absolute_action=True,independent_cases=True))
def train(out,mode,seed):
    assert lock(out)==json.loads((out/'freeze.json').read_text()) and (out/'preflight.json').exists()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    p=out/f'{mode}-{seed}';p.mkdir(exist_ok=False)
    m=WarmTD3('MlpPolicy',TrainingEnv(seed),device='cpu',seed=seed,learning_rate=.0003,gamma=.99,tau=.005,buffer_size=100000,
        batch_size=128,learning_starts=WARM,train_freq=(1,'step'),gradient_steps=1,action_noise=IndependentNoise(.2,seed),
        policy_kwargs=dict(net_arch=[128,128],activation_fn=torch.nn.ReLU,n_critics=2),replay_buffer_kwargs={'handle_timeout_termination':True},
        policy_delay=2,target_policy_noise=.2,target_noise_clip=.5,verbose=0)
    m.mode=mode;m.warm_gen=np.random.default_rng(np.random.SeedSequence([seed,400991]));m.behavior=[]
    ini=[q.detach().cpu().clone() for q in m.actor.parameters()]
    cb=Trace();states=[];laststep=0
    for step in STAGES:
        m.learn(total_timesteps=step-laststep,reset_num_timesteps=False,callback=cb);laststep=step
        assert m.num_timesteps==step and m._n_updates==step-WARM and len(m.behavior)==WARM
        assert any(not torch.equal(q.detach().cpu(),x) for q,x in zip(m.actor.parameters(),ini))
        path=p/f'at{step}.zip'
        # Save deployment actor without the subclass-only warmup state.
        m.save(path,exclude=['behavior','warm_gen','mode'])
        native=TD3.load(path,device='cpu');assert native.policy.observation_space.shape==(10,)
        rr=trials(out,'tune',mode,native);scores=[float(np.mean(z['rmse'])) for z in rr if z['complete']]
        states.append(dict(step=step,complete=len(scores),rmse=float(np.mean(scores)) if scores else None,sha=sha(path),rows=rr))
        dump(p/'progress.json',states);dump(p/'endings.json',cb.end);dump(p/'behavior.json',m.behavior);dump(p/'training_draws.json',m.env.envs[0].unwrapped.draws)
        print(mode,seed,step,len(scores),states[-1]['rmse'],flush=True)
    s=select(states);dump(p/'selection.json',{k:v for k,v in s.items() if k!='rows'})

def screen(out):
    assert lock(out)==json.loads((out/'freeze.json').read_text())
    torch.set_num_threads(1)
    train_sets=[]
    for seed in SEEDS:
        z,g=[json.loads((out/f'{s}-{seed}/behavior.json').read_text()) for s in MODES]
        assert len(z)==len(g)==WARM
        assert all(x['step']==y['step']==k and x['perturb']==y['perturb'] for k,(x,y) in enumerate(zip(z,g)))
        for m in MODES:train_sets+=json.loads((out/f'{m}-{seed}/training_draws.json').read_text())
    trains={tuple(z['values']) for z in train_sets}
    ev={tuple(z['values']) for t in ('tune','screen') for z in json.loads((out/f'{t}.json').read_text())}
    assert trains.isdisjoint(ev)
    data={}
    with gzip.open(out/'screen-traces.jsonl.gz','xt') as raw:
        for a in ('nominal','adaptive'):data[a]=trials(out,'screen',a,raw=raw)
        for seed in SEEDS:
            for a in MODES:
                target=f'{a}-{seed}';p=out/target;s=json.loads((p/'selection.json').read_text())
                assert s=={k:v for k,v in select(json.loads((p/'progress.json').read_text())).items() if k!='rows'}
                path=p/f"at{s['step']}.zip";assert s['sha']==sha(path)
                data[target]=trials(out,'screen',target,TD3.load(path,device='cpu'),raw)
    groups={}
    for k,rows in data.items():
        by={}
        for n in ('clean','mild'):
            for g in ('all','B','C','D'):
                rs=[z for z in rows if z['noise']==n and (g=='all' or z['case'][3]==g)]
                ok=[z for z in rs if z['complete']]
                by[f'{n}-{g}']=dict(complete=len(ok),attempted=len(rs),**{p:np.mean([z[p] for z in ok],axis=0).tolist() if ok else None for p in ('rmse','effort')})
        groups[k]=by
    gates={}
    for seed in SEEDS:
        for n in ('clean','mild'):
            S=lambda a,g='all':groups[a][f'{n}-{g}']
            q,c,nom,ad=[S(x) for x in (f'gravity-{seed}',f'zero-{seed}','nominal','adaptive')]
            cs=[S(x,'C') for x in (f'gravity-{seed}','nominal','adaptive')]
            complete=q['complete']==12;paired=c['complete']==12
            pass_=complete and all(np.mean(q['rmse'])<=.75*np.mean(b['rmse']) and np.all(np.array(q['rmse'])<=b['rmse']) for b in (nom,ad)) and all(np.mean(cs[0]['rmse'])<=np.mean(d['rmse']) for d in cs[1:]) and np.all(np.array(q['effort'])<=1.01*np.array(ad['effort'])) and (not paired or np.mean(q['rmse'])<=.9*np.mean(c['rmse']))
            gates[f'{seed}-{n}']=dict(passed=bool(pass_),completed=complete,all_paired_warmup_control=paired)
    dump(out/'screen-episodes.json',data);dump(out/'screen-summary.json',dict(groups=groups,gates=gates,passed=all(q['passed'] for q in gates.values()),attempted=sum(len(z) for z in data.values()),completed=sum(y['complete'] for z in data.values() for y in z)))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=('freeze','preflight','train','screen'));a.add_argument('--out',type=Path,required=True);a.add_argument('--mode',choices=MODES);a.add_argument('--seed',type=int,choices=SEEDS)
    v=a.parse_args();p=v.out.resolve()
    train(p,v.mode,v.seed) if v.stage=='train' else globals()[v.stage](p)
