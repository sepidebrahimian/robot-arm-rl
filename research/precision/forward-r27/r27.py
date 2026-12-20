"""Frozen offline forensic replay of R25, preserves original learned actions and reward."""
from pathlib import Path
import argparse, csv, gzip, hashlib, json, math, sys
from dataclasses import asdict
import numpy as np
import torch
from stable_baselines3 import DDPG, TD3
from robot_arm_rl.scenarios import read_scenarios
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.evaluate import run_episode
from robot_arm_rl.controllers import load_controller
HERE=Path(__file__).resolve().parent
GAMMA=.99
H=200
SEEDS=(101,202,303)
LABELS=('classic','adaptive',*[f'{s}-{a}' for s in SEEDS for a in ('ddpg','td3')],'303-td3-final-diagnostic')
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def inputs(repo,p):
    q=[HERE/'R27_PROTOCOL.md',HERE/'r27.py',repo/'configs/study.json',repo/'src/robot_arm_rl/env.py',
       repo/'src/robot_arm_rl/dynamics.py',repo/'src/robot_arm_rl/evaluate.py',repo/'research/context/identifier_source.py',
       p/'screen.csv',p/'screen_results.json',p/'freeze.json']
    for seed in SEEDS:
        for alg in ('ddpg','td3'):
            arm=p/f'{seed}-{alg}'; l=read(arm/'lock.json'); w=arm/f"model-{l['pick']['step']}.zip"
            assert sha(w)==l['pick']['sha256']
            q.extend([arm/'lock.json',w])
    q.append(p/'303-td3/model-10000.zip')
    return {str(f.parent.name)+'/'+f.name:sha(f) for f in q}
def freeze(repo,p,out):
    out.mkdir(exist_ok=False,parents=True)
    write(out/'freeze.json',inputs(repo,p))
def cmp(a,b):
    if isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):cmp(x,y)
    elif isinstance(a,(int,float)) and not isinstance(a,bool): np.testing.assert_allclose(a,b,rtol=0,atol=1e-10)
    else: assert a==b,(a,b)
def compare(a,b):
    z=[(x,y) for x,y in zip(a,b) if x['complete'] and y['complete']]
    diff=[]
    for x,y in z:
        assert x['case']==y['case'] and x['start']==y['start']
        d=x['joint_score_deg']-y['joint_score_deg']
        ru=x['return']-y['return'];rd=x['discounted_return']-y['discounted_return']
        diff.append([x['case'], x['stratum'],d,ru,rd,x['undiscounted_effort']-y['undiscounted_effort'],x['discounted_effort']-y['discounted_effort']])
    def discord(i):return sum(r[2]*r[i]>0 and abs(r[2])>1e-10 and abs(r[i])>1e-10 for r in diff)
    return dict(n=len(z),rmse_lower_left=sum(t[2]<-1e-10 for t in diff),undiscounted_higher_left=sum(t[3]>1e-10 for t in diff),
                discounted_higher_left=sum(t[4]>1e-10 for t in diff),undiscounted_discordant=discord(3),discounted_discordant=discord(4),
                mean_rmse_difference=float(np.mean([t[2] for t in diff])) if diff else None,
                mean_undiscounted_return_difference=float(np.mean([t[3] for t in diff])) if diff else None,
                mean_discounted_return_difference=float(np.mean([t[4] for t in diff])) if diff else None,
                rows=diff)
def run(repo,p,out):
    assert read(out/'freeze.json')==inputs(repo,p)
    torch.set_num_threads(1)
    cfg=repo/'configs/study.json'; source=read(p/'screen_results.json');sc=read_scenarios(p/'screen.csv')
    assert len(sc)==24 and json.loads(cfg.read_text())['training']['gamma']==GAMMA
    sys.path.insert(0,str(repo/'research/context'))
    from identifier_source import History,params
    records={}
    with gzip.open(out/'forensic-steps.csv.gz','xt',newline='') as f:
        w=csv.writer(f);w.writerow('method case start step t_s E V U qerr1_deg qerr2_deg dqerr1_rad_s dqerr2_rad_s u1_Nm u2_Nm track effort penalty native_reward discount terminated truncated horizon_left'.split())
        for label in LABELS:
            model=None;e=DirectTorqueEnv(cfg);ct=load_controller(cfg,e.nominal);records[label]=[]
            if label not in ('classic','adaptive'):
                seed,algo,*opts=label.split('-');b=p/f'{seed}-{algo}'
                ckpt=10000 if opts else read(b/'lock.json')['pick']['step']
                model=(TD3 if algo=='td3' else DDPG).load(b/f'model-{ckpt}.zip',device='cpu')
            for i,s in enumerate(sc):
                hist=None; stepdata=[]
                def act(o,h):
                    nonlocal hist
                    if model is not None:return model.predict(o,deterministic=True)[0]
                    if label=='adaptive':
                        if hist is None:hist=History(h.state)
                        ct.nominal=params(hist.latest)
                    return ct.command(h.state,h.reference.at(h.time_s))[1]/h.limits_nm
                def catch(_o,_n,reward,term,trunc,info):
                    j=info['decision_count'];parts=info['reward_terms'];qv=np.asarray(info['q_error_rad']);v=np.asarray(info['dq_error_rad_s']);u=info['action_applied']
                    E,V,U=[parts[k] for k in ('E','V','U')]
                    cmp([E,V,U],[float(np.mean((qv/.35)**2)),float(np.mean((v/2)**2)),float(np.mean(u**2))])
                    track=math.exp(-E-.1*V);cost=.02*U;pen=10.*float(term);disc=GAMMA**(j-1)
                    assert math.isclose(track-cost-pen,reward,rel_tol=0,abs_tol=1e-13)
                    assert np.all(np.abs(info['torque_nm'])<=[20,8])
                    if label=='adaptive':hist.push(info['torque_nm'],info['state_after'])
                    stepdata.append([track,cost,pen,reward,disc,E,V,U])
                    w.writerow([label,s.case_id,s.start_id,j,info['time_s'],E,V,U,*np.rad2deg(qv),*v,*info['torque_nm'],track,cost,pen,reward,disc,int(term),int(trunc),H-j])
                ep=asdict(run_episode(e,cfg,s,act,on_step=catch))
                row=dict(case=s.case_id,stratum=s.case_id[-2],start=s.start_id,**ep)
                if label in source:
                    assert row.keys()==source[label][i].keys()
                    for k,v in row.items():cmp(v,source[label][i][k])
                z=np.asarray(stepdata); plain=z[:,:4].sum(0); discounted=(z[:,:4]*z[:,4,None]).sum(0)
                assert ep['n']==len(z) and np.allclose(plain[0]-plain[1]-plain[2],plain[3],rtol=0,atol=1e-11)
                assert np.allclose(discounted[0]-discounted[1]-discounted[2],discounted[3],rtol=0,atol=1e-11)
                for k,v in zip(('undiscounted_track','undiscounted_effort','undiscounted_penalty','return'),plain):row[k]=float(v)
                for k,v in zip(('discounted_track','discounted_effort','discounted_penalty','discounted_return'),discounted):row[k]=float(v)
                row['fixed_horizon_mean_reward']=float(plain[3]/H)
                row['steps_remaining']=H-ep['n'];row['mean_E'],row['mean_V'],row['mean_U']=map(float,z[:,5:].mean(0))
                records[label].append(row)
            print(label,'matched R25' if label in source else 'diagnostic','completed',sum(v['complete'] for v in records[label]),flush=True)
    write(out/'episodes.json',records)
    summ={}
    for k,v in records.items():
        cc=[z for z in v if z['complete']]
        ff=[z for z in v if not z['complete']]
        bench=[]
        if k not in ('classic','adaptive'):bench=['classic','adaptive']
        if k=='adaptive':bench=['classic']
        if k in [f'{s}-td3' for s in SEEDS]:bench.append(k.replace('td3','ddpg'))
        pairs={l:compare(v,records[l]) for l in bench}
        def stats(rows):
            return {key:float(np.mean([x[key] for x in rows])) for key in ('return','discounted_return','discounted_track','discounted_effort','discounted_penalty','fixed_horizon_mean_reward','steps_remaining','mean_E','mean_V','mean_U')} if rows else None
        summ[k]=dict(completed=len(cc),failures=len(ff),complete_rmse_deg=float(np.mean([z['joint_score_deg'] for z in cc])) if cc else None,
                     all_returns=stats(v),complete_returns=stats(cc),failure_returns=stats(ff),pairs=pairs)
    write(out/'summary.json',summ)
    analytic=[{'delta_U':u,'delta_native_reward':.02*u,'equal_axis_threshold_deg':math.degrees(.35*math.sqrt(-math.log1p(-.02*u))),
               'one_axis_threshold_deg':math.degrees(.35*math.sqrt(-2*math.log1p(-.02*u)))} for u in (.001,.01,.05,.1,.25)]
    write(out/'local_sensitivity.json',analytic)
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('stage',choices=['freeze','run']);a.add_argument('--repo',type=Path,required=True);a.add_argument('--r25',type=Path,required=True);a.add_argument('--out',type=Path,required=True);s=a.parse_args()
    globals()[s.stage](s.repo,s.r25,s.out)
