from __future__ import annotations
from copy import deepcopy
from dataclasses import asdict,replace
import argparse, csv, hashlib, io, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import gymnasium as gym
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.utils import polyak_update
from robot_arm_rl.scenarios import TrainingSampler,read_design,read_scenarios,FIELDS
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.controllers import load_controller
from robot_arm_rl.evaluate import run_episode
from identifier_source import History,NOM,SCALE,params
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"precision"))
from pilot import make_rows,atomic,CFG

ROOT=Path("runs/context-r15")
ANCHOR=20.
class ContextEnv(DirectTorqueEnv):
    def __init__(self,path,train_seed=None):
        super().__init__(path)
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,shape=(14,),dtype=np.float32)
        self.sampler=None if train_seed is None else TrainingSampler(read_design(path),self.nominal,train_seed,randomized=True)
    def add(self,o):
        return np.r_[o,(self.history.latest-NOM)/SCALE].astype(np.float32)
    def reset(self,*,seed=None,options=None):
        defaults={} if self.sampler is None else self.sampler.options()
        options=defaults|dict(options or {})
        o, info=super().reset(seed=seed,options=options)
        self.history=History(self.state)
        return self.add(o),info
    def step(self,a):
        o,r,term,trunc,info=super().step(a)
        self.history.push(info["torque_nm"],info["state_after"])
        o=self.add(o)
        if term or trunc:info["terminal_observation"]=o.copy()
        return o,r,term,trunc,info

def synthetic(n,seed):
    e=ContextEnv(CFG); rng=np.random.default_rng(seed)
    sample=rng.random((n,9))
    limits=e.limits_nm; ct=load_controller(CFG,e.nominal)
    ox,oy=[],[]
    for v in sample:
        target=e.default_reference.at(4*v[0])
        wide=.32 if v[1]>.8 else .08
        q=target[0]+(v[2:4]*2-1)*wide
        dq=target[1]+(v[4:6]*2-1)*(2. if wide>.1 else .55)
        # Mass and friction are randomized training context; these aren't
        # actual rollout parameters fed to the policy.
        p=np.r_[.79+v[6:8]*.42,.05,.05]
        p[2:]=rng.uniform(.027,.073,2)
        if v[8]<.20:p=NOM.copy()
        ct.nominal=params(p)
        o=np.r_[q/np.pi,dq/8,(target[0]-q)/np.pi,(target[1]-dq)/10,target[2]/2,(p-NOM)/SCALE]
        _,a=ct.command(np.r_[q,dq],target);ox.append(o);oy.append(a/limits)
    return torch.tensor(np.asarray(ox),dtype=torch.float32),torch.tensor(np.asarray(oy),dtype=torch.float32)

class AnchoredDDPG(DDPG):
    """Single-critic DDPG plus fixed offline actor agreement."""
    def train(self, gradient_steps, batch_size=100):
        if self.num_timesteps<=1000:return
        self.policy.set_training_mode(True)
        for _ in range(gradient_steps):
            self._n_updates+=1
            r=self.replay_buffer.sample(batch_size,env=self._vec_normalize_env)
            with torch.no_grad(): y=r.rewards+(1-r.dones)*self.gamma*self.critic_target(r.next_observations,self.actor_target(r.next_observations))[0]
            q=self.critic(r.observations,r.actions)[0]
            loss=F.mse_loss(q,y)
            self.critic.optimizer.zero_grad(); loss.backward();self.critic.optimizer.step()
            if self._n_updates>500:
                a=self.actor(r.observations)
                with torch.no_grad(): prior=self.anchor(r.observations)
                actor_loss=-self.critic.q1_forward(r.observations,a).mean()+ANCHOR*F.mse_loss(a,prior)
                self.actor.optimizer.zero_grad();actor_loss.backward();self.actor.optimizer.step()
                self.actor_updates+=1
            polyak_update(self.critic.parameters(),self.critic_target.parameters(),self.tau)
            polyak_update(self.actor.parameters(),self.actor_target.parameters(),self.tau)
    def _excluded_save_params(self):
        return super()._excluded_save_params()+["anchor"]

def scenarios():
    ROOT.mkdir(parents=True,exist_ok=True)
    b=io.StringIO(newline="");w=csv.writer(b,lineterminator="\n");w.writerow(FIELDS)
    w.writerows(make_rows(2026122073,5,"x"))
    p=ROOT/"scenarios.csv"; text=b.getvalue()
    if p.exists() and p.read_text()!=text:raise ValueError("scenario drift")
    tmp=p.with_suffix(f".{os.getpid()}.tmp");tmp.write_text(text);os.replace(tmp,p)
    return read_scenarios(p)

def evaluate(cases,actor=None):
    e=ContextEnv(CFG);ctl=load_controller(CFG,e.nominal)
    fn=(lambda o,h:actor.predict(o,deterministic=True)[0]) if actor is not None else (lambda o,h:ctl.command(h.state,h.reference.at(h.time_s))[1]/h.limits_nm)
    return [{"case":x.case_id,"start":x.start_id,**asdict(run_episode(e,CFG,x,fn))} for x in cases]

def start(seed):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed)
    cases=scenarios();path=ROOT/str(seed);path.mkdir(exist_ok=False)
    m=AnchoredDDPG("MlpPolicy",ContextEnv(CFG,seed),learning_rate=1e-4,policy_kwargs={"net_arch":[192,192,128],"n_critics":1},
          replay_buffer_kwargs={"handle_timeout_termination":True},learning_starts=0,train_freq=1,gradient_steps=1,buffer_size=30000,batch_size=128,
          action_noise=NormalActionNoise(np.zeros(2),np.full(2,.025)),seed=seed,device="cpu",verbose=0)
    X,Y=synthetic(40000,seed+55012)
    xv,yv=synthetic(2000,seed+66201)
    opt=torch.optim.Adam(m.actor.parameters(),lr=7e-4)
    gen=torch.Generator().manual_seed(seed+41)
    before=F.mse_loss(m.actor(xv),yv).item()
    for ep in range(45):
        for j in torch.randperm(len(X),generator=gen).split(256):
            v=F.mse_loss(m.actor(X[j]),Y[j]);opt.zero_grad();v.backward();opt.step()
    after=F.mse_loss(m.actor(xv),yv).item()
    m.actor_target.load_state_dict(m.actor.state_dict())
    m.anchor=deepcopy(m.actor).eval().requires_grad_(False)
    m.actor_updates=0
    m.actor.optimizer=torch.optim.Adam(m.actor.parameters(),lr=3e-6)
    m.save(path/"teacher-only")
    print(f"seed {seed}: offline synthetic MSE {before:.8f} -> {after:.8f}",flush=True)
    m.learn(total_timesteps=4000)
    assert m._n_updates==3000 and m.actor_updates==2500
    m.save(path/"refined")
    orig=DDPG.load(path/"teacher-only.zip",device="cpu")
    reloaded=DDPG.load(path/"refined.zip",device="cpu")
    c,a,b=evaluate(cases),evaluate(cases,orig),evaluate(cases,reloaded)
    def compare(other):
       matched=[(x["joint_score_deg"],y["joint_score_deg"]) for x,y in zip(other,c) if x["complete"] and y["complete"]]
       v={"n":len(other),"completed":sum(x["complete"] for x in other),"pairs":len(matched)}
       if matched:
          p,q=np.mean(matched,axis=0);v.update(joint_RMSE=float(p),classic_paired=float(q),improvement_pct=float(100*(1-p/q)))
       return v
    result={"seed":seed,"synthetic_mse_before":before,"synthetic_mse_after":after,"critic_updates":m._n_updates,"actor_updates":m.actor_updates,
          "classical":compare(c),"imitation":compare(a),"refined_RL":compare(b),"cases_sha256":hashlib.sha256((ROOT/"scenarios.csv").read_bytes()).hexdigest(),
          "data":{"classical":c,"imitation":a,"refined_RL":b}}
    atomic(path/"result.json",result)
    print(json.dumps({k:v for k,v in result.items() if k!="data"}),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True,choices=(11,22));start(p.parse_args().seed)
