from __future__ import annotations
import argparse, csv, hashlib, io, json, os, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
from stable_baselines3 import DDPG
from robot_arm_rl.scenarios import FIELDS, read_scenarios
from robot_arm_rl.train import StudyTrainingEnv, build_model, select_checkpoint
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.controllers import load_controller
from robot_arm_rl.evaluate import run_episode

CFG = Path("configs/study.json").resolve()
ROOT = Path("runs/precision-r12")
VARIANTS = ("control", "precision", "progress")
SEEDS = (11,22,33)

def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = path.with_suffix(path.suffix+f".{os.getpid()}.tmp")
    t.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    os.replace(t,path)

def make_rows(seed, n, prefix):
    rng = np.random.default_rng(seed)
    for group in "BCD":
        for i in range(1,n+1):
            if group=="B":
                p=(1.,rng.uniform(1.05,1.20),.05,.05)
            elif group=="C":
                p=(1.,1.,rng.uniform(.054,.065),rng.uniform(.035,.046))
            else:
                p=(rng.uniform(.81,.98),rng.uniform(1.02,1.20),rng.uniform(.053,.065),rng.uniform(.035,.047))
            yield (prefix+group,"primary",i,*p,0.,*rng.uniform(-2,2,2))

def freeze():
    ROOT.mkdir(parents=True,exist_ok=True)
    answer={}
    for label,seed,n in (("tune",2026122041,4),("screen",2026122042,8)):
        p=ROOT/f"{label}.csv"
        b=io.StringIO(newline="")
        w=csv.writer(b,lineterminator="\n"); w.writerow(FIELDS); w.writerows(make_rows(seed,n,label[0]))
        v=b.getvalue().encode()
        if p.exists() and p.read_bytes()!=v: raise ValueError(f"{label} scenario drift")
        if not p.exists():
            t=p.with_suffix(f".{os.getpid()}.tmp");t.write_bytes(v);os.replace(t,p)
        answer[label]={"n":n*3,"seed":seed,"sha256":hashlib.sha256(v).hexdigest()}
    atomic(ROOT/"freeze.json",answer)
    return answer

def huber(z):
    m=np.abs(np.asarray(z,dtype=float))
    return np.where(m<=1,.5*m*m,m-.5).mean()

def phi(q,dq):
    return float(-.35*np.log1p((np.asarray(q)/.115)**2).mean()-.06*np.log1p((np.asarray(dq)/1.5)**2).mean())

def shaped(arm, nominal, info, terminal, gamma=.99):
    if arm=="control": return float(nominal)
    qe=info["q_error_rad"];dqe=info["dq_error_rad_s"]
    if arm=="precision":
        c=huber(qe/.10)+.1*huber(dqe/1.5)
        return float(.15+.85/(1+c)-.005*info["reward_terms"]["U"]-10*terminal)
    state=info["state_before"]
    prev_q,prev_dq,_=info["reference_before"]
    old=phi(prev_q-state[:2],prev_dq-state[2:])
    new=0. if terminal else phi(qe,dqe)
    return float(nominal+gamma*new-old)

class RewardEnv(StudyTrainingEnv):
    def __init__(self,path,seed,arm):
        super().__init__(path,"randomized",seed)
        self.arm=arm
    def step(self,action):
        o,r,term,trunc,info=super().step(action)
        return o,shaped(self.arm,r,info,term),term,trunc,info

def roll(action, rows):
    result=[]
    env=DirectTorqueEnv(CFG)
    ctrl=load_controller(CFG,env.nominal)
    if action is None:
        action=lambda obs,e: ctrl.command(e.state,e.reference.at(e.time_s))[1]/e.limits_nm
    for s in rows:
        rec=asdict(run_episode(env,CFG,s,action))
        result.append({"case":s.case_id,"start":s.start_id,**rec})
    return result

def apply(model):
    return lambda obs,e:model.predict(obs,deterministic=True)[0]

def train(arm,seed):
    hashes=freeze()
    path=ROOT/f"{arm}-{seed}";path.mkdir(exist_ok=False)
    tune=read_scenarios(ROOT/"tune.csv")
    settings=json.loads(CFG.read_text())["training"]
    atomic(path/"state.json",{"status":"running","impl":fresh_id(),"seed":seed,"arm":arm,"started":time.time(),"tune":hashes["tune"],"screen":hashes["screen"]})
    m=build_model(CFG,"randomized",seed,settings,path)
    from stable_baselines3.common.vec_env import DummyVecEnv
    new=DummyVecEnv([lambda:RewardEnv(CFG,seed,arm)])
    new.seed(seed); new.action_space.seed(seed)
    m.set_env(new)
    hist=[]
    for step in (5000,10000):
        m.learn(total_timesteps=5000,reset_num_timesteps=False,log_interval=None)
        assert m.num_timesteps==step and m._n_updates==max(0,step-settings["learning_starts"])
        cp=path/f"{step:06}.zip"; m.save(cp)
        results=roll(apply(m),tune)
        e=[i["joint_score_deg"] for i in results if i["complete"]]
        h={"model":cp.name,"step":step,"failure_count":len(results)-len(e),
           "complete_mean_error_deg":float(np.mean(e)) if e else None,"updates":m._n_updates,"rows":results,"sha256":hashlib.sha256(cp.read_bytes()).hexdigest()}
        hist.append(h);atomic(path/"tune.json",hist)
        print(f"{arm} {seed} step={step} tune={len(e)}/{len(results)} mean={h['complete_mean_error_deg']}",flush=True)
    selected=select_checkpoint(hist)
    diag=not selected
    if diag: selected=hist[-1]
    atomic(path/"selection.json",{"diagnostic_only":diag,"step":selected["step"],"model":selected["model"],"sha256":selected["sha256"]})
    atomic(path/"state.json",{"status":"complete","impl":fresh_id(),"arm":arm,"seed":seed,"ended":time.time(),"tune":hashes["tune"],"screen":hashes["screen"]})

def fresh_id():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

def evaluate():
    freeze()
    import torch
    torch.set_num_threads(1)
    rows=read_scenarios(ROOT/"screen.csv")
    result={"classic":roll(None,rows)}
    archived=json.loads(Path("reports/models.json").read_text())["models"]
    for entry in archived:
        if entry["group"]=="randomized":
            p=Path(entry["path"]); assert hashlib.sha256(p.read_bytes()).hexdigest()==entry["model_sha256"]
            result[f"archived-{entry['seed']}"]=roll(apply(DDPG.load(p,device="cpu")),rows)
    for arm in VARIANTS:
      for seed in SEEDS:
        path=ROOT/f"{arm}-{seed}";p=path/"selection.json"
        if not p.exists():continue
        s=json.loads(p.read_text());cp=path/s["model"]
        assert hashlib.sha256(cp.read_bytes()).hexdigest()==s["sha256"]
        result[f"{arm}-{seed}"]=roll(apply(DDPG.load(cp,device="cpu")),rows)
    atomic(ROOT/"screen-results.json",result)
    classic=result["classic"]
    summary={}
    for key,rs in result.items():
        def paired(ref):
            p=[(x["joint_score_deg"],y["joint_score_deg"]) for x,y in zip(rs,ref) if x["complete"] and y["complete"]]
            if not p:return {"paired_n":0,"rmse":None,"ref":None,"improvement_pct":None}
            aa,bb=np.mean(p,axis=0);return {"paired_n":len(p),"rmse":float(aa),"ref":float(bb),"improvement_pct":float((1-aa/bb)*100) if bb else None}
        e=[x["joint_score_deg"] for x in rs if x["complete"]]
        med=[x["effort_nm2_s"] for x in rs if x["complete"]]
        row={"completed":len(e),"attempts":len(rs),"mean_complete":float(np.mean(e)) if e else None,"effort_complete":float(np.mean(med)) if med else None,"vs_classic":paired(classic)}
        if "-" in key:
            name,seed=key.rsplit("-",1);ctrl=result.get(f"control-{seed}")
            if ctrl:row["vs_control"]=paired(ctrl);row["control_completed"]=sum(s["complete"] for s in ctrl)
        strata={}
        for g in "BCD":
            xy=[(x["joint_score_deg"],y["joint_score_deg"]) for x,y in zip(rs,classic) if x["case"][-1]==g and x["complete"] and y["complete"]]
            if xy: aa,bb=np.mean(xy,axis=0);strata[g]=float((1-aa/bb)*100)
        row["strata_improvement_pct"]=strata
        summary[key]=row
    atomic(ROOT/"screen-summary.json",summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("op",choices=("freeze","train","screen"))
    p.add_argument("--arm",choices=VARIANTS)
    p.add_argument("--seed",type=int,choices=SEEDS)
    a=p.parse_args()
    if a.op=="freeze": print(freeze())
    elif a.op=="train":p.exit(2,"arm and seed required") if (a.arm is None or a.seed is None) else train(a.arm,a.seed)
    else:evaluate()
