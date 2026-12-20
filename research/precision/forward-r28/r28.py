"""R28 terminal-only failure-penalty ablation."""
import argparse,csv,gzip,hashlib,io,json,os,platform,sys,time
from pathlib import Path
from dataclasses import asdict,replace
import numpy as np
import torch,gymnasium,stable_baselines3
from stable_baselines3 import DDPG,TD3
from stable_baselines3.common.logger import configure
from robot_arm_rl.scenarios import FIELDS,read_scenarios
from robot_arm_rl.train import StudyTrainingEnv,IndependentNoise,TrainingTrace,build_model,save_json
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.controllers import load_controller
from robot_arm_rl.evaluate import run_episode
HERE=Path(__file__).resolve().parent
SEEDS=(28101,28202,28303)
ARMS=('native','fixed')
GAMMA=.99
STEPS=15000

def penalty(reward,terminated,truncated,decision,arm):
    if not terminated or arm=='native':return reward
    assert not truncated and 1<=decision<=200
    return reward+10.-10.*GAMMA**(-(decision-1))

class CyclicEnv(DirectTorqueEnv):
    def __init__(self,cfg,seed,arm):
        super().__init__(cfg)
        self.rng=np.random.default_rng(np.random.SeedSequence([seed,280104]))
        self.slot=0;self.arm=arm;self.plantlog=[]
    def reset(self,*,seed=None,options=None):
        k='BCD'[self.slot%3];i=self.slot;self.slot+=1;g=self.rng
        m2=float(g.uniform(.82,1.18)) if k!='C' else 1.
        m1=float(g.uniform(.82,1.18)) if k=='D' else 1.
        f=(.05,.05) if k=='B' else (float(g.uniform(.053,.065)),float(g.uniform(.035,.047)))
        if k!='B' and (i//3)%2==1:f=f[::-1]
        plant=replace(self.nominal,m1=m1,m2=m2,b1=f[0],b2=f[1])
        delta=g.uniform(-2,2,2).tolist()
        self.plantlog.append(dict(ordinal=i,stratum=k,values=[m1,m2,*f,0.],offsets_deg=delta))
        opts={'physical_params':plant,'start_offset_deg':delta};opts.update(options or {})
        return super().reset(seed=seed,options=opts)
    def step(self,action):
        o,r,term,trunc,info=super().step(action)
        ans=penalty(r,term,trunc,info['decision_count'],self.arm)
        return o,ans,term,trunc,info

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def versions():return dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,gymnasium=gymnasium.__version__,sb3=stable_baselines3.__version__)
def make_rows(seed,n,rep):
    g=np.random.default_rng(seed)
    for k in 'BCD':
        for j in range(1,n+1):
            m=(1.,g.uniform(.82,1.18)) if k=='B' else (1.,1.) if k=='C' else tuple(g.uniform(.82,1.18,2))
            if k=='B': f=(.05,.05)
            else:
                f=(g.uniform(.053,.065),g.uniform(.035,.047))
                if j%2==0:f=f[::-1]
            yield (rep+k+str(j),'primary',j,*m,*f,0.,*g.uniform(-2,2,2))
def freeze(r,cfg):
    r.mkdir(parents=True,exist_ok=False)
    for s,seed,n in (('tune',280919,4),('screen',280920,8)):
        p=r/(s+'.csv')
        with p.open('x',newline='') as f:w=csv.writer(f);w.writerow(FIELDS);w.writerows(make_rows(seed,n,s))
    a,b=(read_scenarios(r/f'{n}.csv') for n in ('tune','screen'))
    assert len(a)==12 and len(b)==24
    assert {s.values for s in a}.isdisjoint({s.values for s in b})
    source=cfg.parent.parent
    files=[cfg,*sorted((source/'src/robot_arm_rl').glob('*.py')),source/'research/context/identifier_source.py',HERE/'r28.py',HERE/'R28_PROTOCOL.md',HERE/'test_penalty.py',r/'tune.csv',r/'screen.csv']
    save_json(r/'freeze.json',dict(versions=versions(),inputs={p.name:digest(p) for p in files}))
def check(r,cfg):
    old=json.loads((r/'freeze.json').read_text())
    source=cfg.parent.parent
    files=[cfg,*sorted((source/'src/robot_arm_rl').glob('*.py')),source/'research/context/identifier_source.py',HERE/'r28.py',HERE/'R28_PROTOCOL.md',HERE/'test_penalty.py',r/'tune.csv',r/'screen.csv']
    assert old['versions']==versions() and old['inputs']=={p.name:digest(p) for p in files}
def load(arm,p):return TD3.load(p,device='cpu')
def actor_sha(model):
    h=hashlib.sha256()
    for x in model.actor.parameters():h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def model(arm,cfg,seed,s,path):
    assert s['gamma']==GAMMA
    e=CyclicEnv(cfg,seed,arm)
    t=TD3(s['policy'],e,device='cpu',seed=seed,learning_rate=s['learning_rate'],gamma=s['gamma'],tau=s['tau'],buffer_size=s['buffer_size'],
          batch_size=s['batch_size'],learning_starts=s['learning_starts'],train_freq=(s['train_frequency'],'step'),gradient_steps=s['gradient_steps'],
          action_noise=IndependentNoise(s['exploration_std'],seed),policy_kwargs=dict(net_arch=s['hidden_layers'],activation_fn=torch.nn.ReLU,n_critics=2),
          replay_buffer_kwargs={'handle_timeout_termination':True},policy_delay=2,target_policy_noise=.2,target_noise_clip=.5,verbose=0)
    t.set_logger(configure(str(path),['csv']))
    assert t.critic.n_critics==2 and t.replay_buffer.handle_timeout_termination
    return t
def replay(cfg,cas,action,cb=None):
    e=DirectTorqueEnv(cfg)
    return [dict(case=s.case_id,stratum=s.case_id[-2],start=s.start_id,**asdict(run_episode(e,cfg,s,action,on_step=None if cb is None else cb(s)))) for s in cas]
def choose(h):
    h=[q for q in h if q['step'] in (10000,15000)];assert h
    ok=[r for r in h if r['count_complete']>0]
    return min(ok,key=lambda r:(-r['count_complete'],r['mean_complete'],r['step'])) if ok else h[-1]
def train(r,cfg,seed):
    check(r,cfg);torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    s=json.loads(cfg.read_text())['training']
    tune=read_scenarios(r/'tune.csv')
    initial={}
    for arm in ARMS:
        b=r/f'{seed}-{arm}'; b.mkdir(exist_ok=False)
        start=time.monotonic();m=model(arm,cfg,seed,s,b);h=[]
        initial[arm]=actor_sha(m);save_json(b/'status.json',dict(phase='training',initial_actor_sha256=initial[arm],elapsed_s=0,steps=0))
        if arm=='fixed':assert initial['native']==initial['fixed']
        cb=TrainingTrace(retain_audit=False)
        for k in (5000,10000,15000):
            m.learn(total_timesteps=5000,reset_num_timesteps=False,callback=cb,log_interval=1)
            assert m.num_timesteps==k and m._n_updates==max(0,k-5000)
            p=b/f'model-{k}.zip';m.save(p)
            a=load(arm,p)
            rr=replay(cfg,tune,lambda o,e:a.predict(o,deterministic=True)[0])
            errors=[z['joint_score_deg'] for z in rr if z['complete']]
            h.append(dict(step=k,count_complete=len(errors),mean_complete=None if not errors else float(np.mean(errors)),sha256=digest(p),tune_records=rr))
            save_json(b/'progress.json',h);save_json(b/'episodes_train.json',cb.episodes);save_json(b/'training_scenarios.json',m.env.envs[0].unwrapped.plantlog)
            save_json(b/'status.json',dict(phase='training' if k<STEPS else 'tune-complete',initial_actor_sha256=initial[arm],elapsed_s=time.monotonic()-start,steps=k,completed=len(errors)))
            print(seed,arm,k,len(errors),flush=True)
        a=choose(h)
        save_json(b/'lock.json',dict(pick={k:v for k,v in a.items() if k!='tune_records'},selection_eligible=a['count_complete']>0,initial_actor_sha256=initial[arm]))
def compare(left,right):
    assert [z['case'] for z in left]==[z['case'] for z in right]
    pairs=[(l,r) for l,r in zip(left,right) if l['complete'] and r['complete']]
    if not pairs:return dict(n_jointly_complete=0,rmse_left=None,rmse_right=None,improvement_pct=None,effort_left=None,effort_right=None)
    l,r=zip(*pairs);a,b=(np.mean([z['joint_score_deg'] for z in h]) for h in (l,r))
    return dict(n_jointly_complete=len(pairs),rmse_left=float(a),rmse_right=float(b),improvement_pct=float(100*(1-a/b)),effort_left=float(np.mean([z['effort_nm2_s'] for z in l])),effort_right=float(np.mean([z['effort_nm2_s'] for z in r])))
def screen(r,cfg):
    check(r,cfg);torch.set_num_threads(1)
    ss=read_scenarios(r/'screen.csv')
    sys.path.insert(0,str(cfg.parent.parent/'research/context'))
    from identifier_source import History, params
    decisions={}
    for seed in SEEDS:
        for arm in ARMS:
            b=r/f'{seed}-{arm}'
            lock=json.loads((b/'lock.json').read_text())
            checkpts=json.loads((b/'progress.json').read_text())
            assert lock['pick']=={k:v for k,v in choose(checkpts).items() if k!='tune_records'}
            p=b/f"model-{lock['pick']['step']}.zip";assert lock['pick']['sha256']==digest(p)
            decisions[f'{seed}-{arm}']=(p,lock)
    out={}
    with gzip.open(r/'traces.csv.gz','xt',newline='') as f:
        writer=csv.writer(f);writer.writerow('method case start t_s err1_deg err2_deg u1_Nm u2_Nm terminated truncated'.split())
        for label in ('classic','adaptive',*decisions):
            e=DirectTorqueEnv(cfg);ct=load_controller(cfg,e.nominal);state={}
            if label in decisions: mdl=load(label.split('-')[1],decisions[label][0])
            def get_action(o,e):
                if label in decisions:return mdl.predict(o,deterministic=True)[0]
                if state.get('hist') is None:state['hist']=History(e.state)
                if label=='adaptive':ct.nominal=params(state['hist'].latest)
                return ct.command(e.state,e.reference.at(e.time_s))[1]/e.limits_nm
            def setup(s):
                state['hist']=None
                def capture(_o,_n,_r,term,trunc,info):
                    assert np.all(np.abs(info['torque_nm'])<=[20,8])
                    if label=='adaptive':state['hist'].push(info['torque_nm'],info['state_after'])
                    writer.writerow([label,s.case_id,s.start_id,info['time_s'],*np.rad2deg(info['q_error_rad']),*info['torque_nm'],int(term),int(trunc)])
                return capture
            out[label]=replay(cfg,ss,get_action,setup)
            print('screen',label,sum(z['complete'] for z in out[label]),flush=True)
    summ={}
    for k,v in out.items():
        cc=[z for z in v if z['complete']]
        row={'completed':len(cc),'attempted':len(v),'mean_rmse_completed_deg':None if not cc else float(np.mean([z['joint_score_deg'] for z in cc])),
             'mean_effort_completed_Nm2_s':None if not cc else float(np.mean([z['effort_nm2_s'] for z in cc])),'pair':{}}
        comps=['classic','adaptive']
        if k.endswith('-fixed'):comps.append(k.replace('fixed','native'))
        for m in comps:
            if k==m:continue
            row['pair'][m]={'all':compare(v,out[m]),**{g:compare([z for z in v if z['stratum']==g],[z for z in out[m] if z['stratum']==g]) for g in 'BCD'}}
        if k.endswith('-fixed'):
            def pass_comparator(x):
                a=x['all'];b=x['C']
                return a['n_jointly_complete']==len(v) and b['n_jointly_complete']==len(v)//3 and a['improvement_pct']>=10 and b['improvement_pct']>=0 and a['effort_left']<=a['effort_right']
            row['nomination']=len(cc)==len(v) and decisions[k][1]['selection_eligible'] and all(pass_comparator(q) for q in row['pair'].values())
        summ[k]=row
    for seed in SEEDS:
        a,b=[json.loads((r/f'{seed}-{m}'/'training_scenarios.json').read_text()) for m in ARMS]
        count=min(len(a),len(b));assert a[:count]==b[:count]
        for rows in (a,b): assert {tuple(o['values']) for o in rows}.isdisjoint({t.values for t in ss+read_scenarios(r/'tune.csv')})
    save_json(r/'screen_results.json',out);save_json(r/'summary.json',summ)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('freeze','train','screen'));p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS)
    a=p.parse_args()
    {'freeze':lambda:freeze(a.out,a.config),'train':lambda:train(a.out,a.config,a.seed),'screen':lambda:screen(a.out,a.config)}[a.stage]()
