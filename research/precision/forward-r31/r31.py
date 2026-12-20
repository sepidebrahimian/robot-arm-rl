"""R31 simulated residual TD3 with locked tiny torque authority."""
import argparse,csv,gzip,hashlib,json,sys,time,platform
from pathlib import Path
from dataclasses import asdict,replace
import numpy as np
import torch,gymnasium,stable_baselines3
from stable_baselines3 import TD3
from stable_baselines3.common.callbacks import BaseCallback
from robot_arm_rl.scenarios import FIELDS,read_scenarios
from robot_arm_rl.train import IndependentNoise,save_json
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.controllers import load_controller
from robot_arm_rl.metrics import episode_metrics
HERE=Path(__file__).resolve().parent
SEEDS=(31101,31202,31303)
BOUND=np.array([.25,.125])
SIG=np.array([.0005,.0005,.005,.005])
SHOTS=(5000,10000,15000)

def module(cfg):
    sys.path.insert(0,str(cfg.parent.parent/'research/context'))
    import identifier_source as ident
    return ident
def sdraw(g,k,i):
    m=(1.,g.uniform(.82,1.18)) if k=='B' else (1.,1.) if k=='C' else tuple(g.uniform(.82,1.18,2))
    if k=='B': f=(.05,.05)
    else:
        f=(g.uniform(.053,.065),g.uniform(.035,.047))
        if i%2:f=f[::-1]
    return tuple(map(float,(*m,*f,0.))),tuple(map(float,g.uniform(-2,2,2)))
def lockfiles(r,cfg):
    source=cfg.parent.parent
    files=[cfg,*sorted((source/'src/robot_arm_rl').glob('*.py')),source/'research/context/identifier_source.py',HERE/'r31.py',HERE/'preflight.py',HERE/'R31_PROTOCOL.md',r/'tune.csv',r/'screen.csv']
    return dict(versions=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,gymnasium=gymnasium.__version__,sb3=stable_baselines3.__version__),sha256={p.name:digest(p) for p in files})
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def freeze(r,cfg):
    r.mkdir(parents=True,exist_ok=False)
    for name,seed,n in (('tune',310919,4),('screen',310920,8)):
        g=np.random.default_rng(seed)
        with (r/(name+'.csv')).open('x',newline='') as f:
            w=csv.writer(f);w.writerow(FIELDS)
            for k in 'BCD':
                for i in range(n):
                    v,d=sdraw(g,k,i)
                    w.writerow((f'{name}{k}{i+1}','primary',i+1,*v,*d))
    a,b=[read_scenarios(r/f'{m}.csv') for m in ('tune','screen')]
    assert len(a)==12 and len(b)==24 and {s.values for s in a}.isdisjoint({s.values for s in b})
    save_json(r/'freeze.json',lockfiles(r,cfg))
def check(r,cfg): assert json.loads((r/'freeze.json').read_text())==lockfiles(r,cfg)
def tape(seed,mild,n=201):
    return np.random.default_rng(seed).standard_normal((n,4))*SIG if mild else np.zeros((n,4))
class Residual(DirectTorqueEnv):
    def __init__(self,cfg,seed=0,mode='adaptive'):
        super().__init__(cfg)
        self.ident=module(cfg);self.ct=load_controller(cfg,self.nominal)
        self.mode=mode;self.train_seed=seed;self.index=0;self.train_draws=[]
        self.g=np.random.default_rng(np.random.SeedSequence([seed,310104]))
        self.observation_space=gymnasium.spaces.Box(-np.inf,np.inf,shape=(14,),dtype=np.float32)
        assert np.array_equal(self.limits_nm,[20,8]) and self._max_decisions==200
    def observe(self):
        q,dq=np.split(self.measured,2)
        qr,dqr,ddqr=self.reference.at(self.time_s)
        return np.concatenate((q/np.pi,dq/8,(qr-q)/np.pi,(dqr-dq)/10,ddqr/2,(self.hist.latest-self.ident.NOM)/self.ident.SCALE)).astype(np.float32)
    def reset(self,*,seed=None,options=None):
        opts=dict(options or {})
        ns=opts.pop('noise_seed',None);mild=opts.pop('mild',False)
        if not opts:
            i=self.index;self.index+=1;k='BCD'[i%3]
            v,d=sdraw(self.g,k,i//3)
            opts=dict(physical_params=replace(self.nominal,**dict(zip(('m1','m2','b1','b2','mp'),v,strict=True))),start_offset_deg=d)
            ns=np.random.SeedSequence([self.train_seed,i,310105]);mild=bool(i//3%2)
            self.train_draws.append(dict(ordinal=i,stratum=k,values=v,offsets_deg=d,mild=mild))
        _,info=super().reset(seed=seed,options=opts)
        self.errors=tape(ns,mild)
        self.measured=self.state+self.errors[0];self.hist=self.ident.History(self.measured)
        self.ct.nominal=self.nominal
        return self.observe(),info
    def step(self,action):
        a=np.clip(np.asarray(action,dtype=np.float64),-1,1)
        if self.mode!='nominal':self.ct.nominal=self.ident.params(self.hist.latest)
        anchor=self.ct.command(self.measured,self.reference.at(self.time_s))[1]
        proposed=a*BOUND
        request=anchor+proposed
        final=np.clip(request,-self.limits_nm,self.limits_nm)
        _,_,term,trunc,info=super().step(final/self.limits_nm)
        self.measured=self.state+self.errors[info['decision_count']]
        if self.mode!='nominal':self.hist.push(info['torque_nm'],self.measured)
        re=float(-np.mean(np.rad2deg(info['q_error_rad'])**2)-.002*np.mean(a*a)-10*term)
        info.update(anchor=anchor,residual=proposed,residual_effective=final-anchor,extra_clip=(request!=final),measured=self.measured.copy())
        obs=self.observe()
        if term or trunc:info['terminal_observation']=obs.copy()
        return obs,re,term,trunc,info
def rollout(e,case,mild,split,idx,actor=None,record=None):
    seed=np.random.SeedSequence([314277,split,idx])
    o,_=e.reset(options=dict(physical_params=case.plant(e.nominal),start_offset_deg=case.offsets_deg,case_id=case.case_id,noise_seed=seed,mild=mild))
    errs=[];tqs=[];dts=[];props=[];effs=[];clips=[]
    for i in range(200):
        a=np.zeros(2) if actor is None else actor.predict(o,deterministic=True)[0]
        o,re,term,trunc,d=e.step(a)
        errs.append(d['q_error_rad']);tqs.append(d['torque_nm']);dts.append(d['time_s']-d['time_before_s'])
        props.append(d['residual']);effs.append(d['residual_effective']);clips.append(d['extra_clip'])
        if record:record.writerow([case.case_id,int(mild),i+1,d['time_s'],*np.rad2deg(d['q_error_rad']),*d['torque_nm'],*d['anchor'],*d['residual'],*d['residual_effective'],*map(int,d['extra_clip']),*d['measured'],re,int(term),int(trunc)])
        if term or trunc:break
    z=episode_metrics(errs,tqs,dts,terminated=term,truncated=trunc,expected_count=200,reason=d['end_reason'],limits_nm=e.limits_nm)
    return dict(case=case.case_id,stratum=case.case_id[-2],noise='mild' if mild else 'clean',proposed_residual_rms_Nm=np.sqrt(np.mean(np.square(props),axis=0)).tolist(),applied_residual_rms_Nm=np.sqrt(np.mean(np.square(effs),axis=0)).tolist(),extra_clip_count=np.sum(clips,axis=0).tolist(),**asdict(z))
def make_model(cfg,seed):
    m=TD3('MlpPolicy',Residual(cfg,seed),device='cpu',seed=seed,learning_rate=.0003,gamma=.99,tau=.005,buffer_size=100000,
        batch_size=128,learning_starts=2000,train_freq=(1,'step'),gradient_steps=1,action_noise=IndependentNoise(.2,seed),
        policy_kwargs=dict(net_arch=[128,128],activation_fn=torch.nn.ReLU,n_critics=2),replay_buffer_kwargs={'handle_timeout_termination':True},
        policy_delay=2,target_policy_noise=.2,target_noise_clip=.5,verbose=0)
    with torch.no_grad():
        for pi in (m.actor,m.actor_target):
            final=pi.mu[-2]
            assert isinstance(final,torch.nn.Linear)
            final.weight.zero_();final.bias.zero_()
    assert np.array_equal(m.predict(np.zeros(14,dtype='float32'),deterministic=True)[0],[0.,0.])
    return m
class Eplog(BaseCallback):
    def __init__(self):
        super().__init__();self.rows=[]
    def _on_step(self):
        info=self.locals['infos'][0]
        if self.locals['dones'][0]:
            self.rows.append(dict(step=self.num_timesteps,episode=info['episode'],reason=info['end_reason']))
        return True
def key(rr):return -rr['complete'],float('inf') if rr['score'] is None else rr['score'],rr['step']
def train(r,cfg,seed):
    check(r,cfg);torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    p=r/str(seed);p.mkdir(exist_ok=False);t=time.monotonic()
    m=make_model(cfg,seed);m.save(p/'initial.zip')
    ev=Residual(cfg);cases=read_scenarios(r/'tune.csv');states=[];ep=Eplog()
    for total in SHOTS:
        m.learn(total_timesteps=5000,reset_num_timesteps=False,callback=ep)
        assert m.num_timesteps==total and m._n_updates==total-2000
        path=p/f'r{total}.zip';m.save(path)
        # Re-open checkpoints before tune; attest real actor updates.
        actor=TD3.load(path,device='cpu')
        assert any(not np.array_equal(w.detach().numpy(),np.zeros_like(w.detach().numpy())) for w in actor.actor.mu[-2].parameters())
        rows=[rollout(ev,s,n,1,i,actor) for i,s in enumerate(cases) for n in (False,True)]
        complete=[z['joint_score_deg'] for z in rows if z['complete']]
        states.append(dict(step=total,complete=len(complete),score=float(np.mean(complete)) if complete else None,sha256=digest(path),rows=rows,elapsed_s=time.monotonic()-t))
        save_json(p/'progress.json',states);save_json(p/'train_rollouts.json',ep.rows);save_json(p/'train_draws.json',m.env.envs[0].unwrapped.train_draws)
        print(seed,total,len(complete),states[-1]['score'],time.monotonic()-t,flush=True)
    save_json(p/'lock.json',{k:v for k,v in min(states,key=key).items() if k!='rows'})
def pair(a,b):
    assert [(x['case'],x['noise']) for x in a]==[(x['case'],x['noise']) for x in b]
    both=[(x,y) for x,y in zip(a,b) if x['complete'] and y['complete']]
    row=dict(attempted=len(a),paired=len(both))
    if not both:return row
    l,r=zip(*both)
    for fld,metric in [('joint_score_deg','score'),('rmse_deg','joint'),('effort_nm2_s','effort')]:
        u,v=(np.mean([z[fld] for z in seq],axis=0) for seq in (l,r))
        row.update({metric+'_added':u.tolist(), metric+'_baseline':v.tolist(),metric+'_reduction_pct':(100*(1-u/v)).tolist()})
    row['n_wins']=sum(x['joint_score_deg']<y['joint_score_deg'] for x,y in both)
    row['pair_score_delta_deg']=[float(x['joint_score_deg']-y['joint_score_deg']) for x,y in both]
    return row
def screen(r,cfg):
    check(r,cfg);torch.set_num_threads(1)
    cases=read_scenarios(r/'screen.csv');testvals={s.values for s in cases+read_scenarios(r/'tune.csv')}
    models={}
    for seed in SEEDS:
        p=r/str(seed);lock=json.loads((p/'lock.json').read_text())
        assert lock=={k:v for k,v in min(json.loads((p/'progress.json').read_text()),key=key).items() if k!='rows'}
        assert testvals.isdisjoint({tuple(s['values']) for s in json.loads((p/'train_draws.json').read_text())})
        path=p/f"r{lock['step']}.zip";assert digest(path)==lock['sha256']
        models[str(seed)]=TD3.load(path,device='cpu')
    out={}
    for label in ('nominal','zero',*models):
        ev=Residual(cfg,mode='nominal' if label=='nominal' else 'adaptive')
        with gzip.open(r/f'trace-{label}.csv.gz','xt',newline='') as f:
            w=csv.writer(f);w.writerow('case mild decision t_s e1deg e2deg tau1_Nm tau2_Nm anchor1 anchor2 residual1 residual2 effective1 effective2 extra_clip1 extra_clip2 measured_q1 measured_q2 measured_dq1 measured_dq2 reward terminated truncated'.split())
            out[label]=[rollout(ev,s,n,2,i,models.get(label),w) for i,s in enumerate(cases) for n in (False,True)]
        print('screen',label,sum(z['complete'] for z in out[label]),flush=True)
    summary={}
    for k,data in out.items():
        row=dict(comp=sum(z['complete'] for z in data),attempted=len(data),failure_reasons=[z['reason'] for z in data if not z['complete']],extra_clip_counts=np.sum([z['extra_clip_count'] for z in data],axis=0).tolist(),mean_proposed_episode_residual_rms_Nm=np.mean([z['proposed_residual_rms_Nm'] for z in data],axis=0).tolist(),mean_applied_episode_residual_rms_Nm=np.mean([z['applied_residual_rms_Nm'] for z in data],axis=0).tolist())
        if k not in ('nominal','zero'):
            row['compares']={}
            passes=[]
            for base in ('nominal','zero'):
                row['compares'][base]={}
                for n in ('clean','mild'):
                    l,h=[[z for z in y if z['noise']==n] for y in (data,out[base])]
                    cell={'all':pair(l,h),**{g:pair([z for z in l if z['stratum']==g],[z for z in h if z['stratum']==g]) for g in 'BCD'}}
                    row['compares'][base][n]=cell
                    a,c=cell['all'],cell['C']
                    passes.append(a['paired']==24 and a['effort_reduction_pct']>=-1 and a['score_reduction_pct']>=(10 if base=='zero' else 0) and (base!='zero' or (min(a['joint_reduction_pct'])>=0 and c['paired']==8 and c['score_reduction_pct']>=0)))
            row['promoted']=all(passes)
        summary[k]=row
    save_json(r/'episodes.json',out);save_json(r/'summary.json',summary)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=('freeze','train','screen'));a.add_argument('--config',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--seed',type=int,choices=SEEDS)
    v=a.parse_args()
    {'freeze':lambda:freeze(v.out,v.config),'train':lambda:train(v.out,v.config,v.seed),'screen':lambda:screen(v.out,v.config)}[v.stage]()
