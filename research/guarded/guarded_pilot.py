"""Model-free episode-return parameter search for a full torque network."""
import hashlib,io,csv,sys
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import DDPG
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"context"))
from context_pilot import ContextEnv,make_rows,read_scenarios,FIELDS,CFG,atomic,load_controller,run_episode
ROOT=Path("runs/guarded-r16")
CAP=np.array([.008,.008,.018,.018,.025,.025])
def rows(which,seed,n):
    p=ROOT/f"{which}.csv"
    b=io.StringIO(newline="");w=csv.writer(b,lineterminator="\n");w.writerow(FIELDS)
    w.writerows(make_rows(seed,n,which))
    data=b.getvalue()
    if p.exists() and p.read_text()!=data:raise ValueError("case drift")
    p.write_text(data)
    return read_scenarios(p)

def evaluate(actor,cases,v=None):
    e=ContextEnv(CFG)
    if actor is None:
        ct=load_controller(CFG,e.nominal)
        f=lambda o,h:ct.command(h.state,h.reference.at(h.time_s))[1]/h.limits_nm
    else:
        def f(o,h):
            a=actor.predict(o,deterministic=True)[0]
            log=np.arctanh(np.clip(a,-.99999,.99999))
            return np.tanh(log*(1.+v[2:4])+v[:2]+v[4:6]*o[2:4])
    rec=[run_episode(e,CFG,s,f) for s in cases]
    return np.array([s.joint_score_deg if s.complete else 100. for s in rec]),sum(s.complete for s in rec)
def execute():
    torch.set_num_threads(1)
    ROOT.mkdir(exist_ok=False,parents=True)
    from collections import defaultdict
    te=rows("train",2026122084,8);va=rows("tune",2026122085,3);sc=rows("screen",2026122086,8)
    base,ccomp=evaluate(None,sc)
    result={"classic":{"completion":ccomp,"mean":float(base.mean()),"screen_per_case":base.tolist()},"models":{}}
    for model_seed in (11,22):
        path=Path(f"runs/context-r15/{model_seed}/teacher-only.zip")
        m=DDPG.load(path,device="cpu");rng=np.random.default_rng(19061965+model_seed)
        center=np.zeros(6); history=[]
        for i in range(7):
            a,ac=evaluate(m,va,center)
            history.append({"round":i,"tune_completion":ac,"tune_penalized_mean":float(a.mean()),"v":center.tolist()})
            if i==6:break
            used=[te[k*8+rng.integers(8)] for k in range(3)]
            d=rng.normal(size=(3,6)); d/=np.linalg.norm(d,axis=1,keepdims=True)
            grad=np.zeros(6);radius=.55-.05*i
            for u in d:
                p=np.clip(center+radius*u*CAP,-CAP,CAP); q=np.clip(center-radius*u*CAP,-CAP,CAP)
                # Same three physical plants on the two rollouts; no gradients of the simulator.
                ap,_=evaluate(m,used,p); aq,_=evaluate(m,used,q)
                grad+=(ap.mean()-aq.mean())*u
            if np.linalg.norm(grad)>1e-10:
                center=np.clip(center-.35*CAP*grad/np.linalg.norm(grad),-CAP,CAP)
            print(model_seed,i,[round(x,3) for x in center],flush=True)
        picked=min(history,key=lambda h:(-h["tune_completion"],h["tune_penalized_mean"],h["round"]))
        zero,za=evaluate(m,sc,np.zeros(6)); improved,ia=evaluate(m,sc,np.asarray(picked["v"]))
        # Retain row vectors so failures cannot hide behind averages; 100 is a
        # training/ranking penalty not a claimed measured RMSE.
        data={"selected":picked,"history":history,"imitation_completion":za,"RL_completion":ia,
          "imitation_mean_RMSE":float(zero.mean()) if za==len(sc) else None,
          "RL_mean_RMSE":float(improved.mean()) if ia==len(sc) else None,
          "vs_classic_improvement_pct":float(100*(1-improved.mean()/base.mean())) if ia==ccomp==len(sc) else None,
          "strata_improvement_pct":{g:float(100*(1-improved[k*8:(k+1)*8].mean()/base[k*8:(k+1)*8].mean())) for k,g in enumerate("BCD")} if ia==ccomp==len(sc) else None,
          "init_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"screen_per_case_RL":improved.tolist(),
          "screen_per_case_imitation":zero.tolist()}
        result["models"][str(model_seed)]=data
        atomic(ROOT/"result.json",result)
        print(model_seed,picked, {k:v for k,v in data.items() if k not in ('history','selected','screen_per_case_RL','screen_per_case_imitation')},flush=True)
if __name__=="__main__":execute()
