"""Fixed scalar residual ablation, no training or change to frozen R31."""
import argparse,csv,gzip,json,sys
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import TD3
P=Path(__file__).resolve().parent
R31=P.parent/'r31'
sys.path.insert(0,str(R31))
from r31 import Residual,BOUND,SEEDS,sdraw,digest,lockfiles,tape
from robot_arm_rl.scenarios import Scenario,read_scenarios
from robot_arm_rl.reference import PeriodicReference
from robot_arm_rl.metrics import episode_metrics
ALPHAS=(.25,.5,1.0)
ROUTES={'A':([-49.3,62.4],[-18.7,33.2]),'B':([-58.6,73.1],[-11.2,46.2])}
STAGE='r35train'
def dump(p,value):Path(p).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def base_paths(cfg):
    files=lockfiles(R31/'run',cfg)
    assert files==json.loads((R31/'run/freeze.json').read_text())
    out={}
    for s in SEEDS:
        d=R31/'run'/str(s);lock=json.loads((d/'lock.json').read_text())
        path=d/f"r{lock['step']}.zip"
        assert lock['step']==15000
        assert digest(path)==lock['sha256']
        out[str(s)]=path
    return files,out
def freeze(r,cfg):
    old,models=base_paths(cfg)
    banned={s.values for f in ('tune','screen') for s in read_scenarios(R31/'run'/f'{f}.csv')}
    for s in SEEDS:
        banned|={tuple(z['values']) for z in json.loads((R31/'run'/str(s)/'train_draws.json').read_text())}
    g=np.random.default_rng(350919);sc=[]
    for k in 'BCD':
        for i in range(3):
            values,offset=sdraw(g,k,i);assert values not in banned
            sc.append(asdict(Scenario(f'R35{k}{i+1}','new',i+1,values,offset)))
    assert len({tuple(a['values']) for a in sc})==9
    r.mkdir(parents=True,exist_ok=False)
    dump(r/'cases.json',sc);dump(r/'routes.json',ROUTES)
    dump(r/'freeze.json',dict(r31=old,models={s:digest(p) for s,p in models.items()},script=digest(P/'r35.py'),protocol=digest(P/'PROTOCOL.md'),cases=digest(r/'cases.json'),routes=digest(r/'routes.json'),r31_physical_tuples_excluded=len(banned),alphas=ALPHAS))
def lockcheck(r,cfg):
    a=json.loads((r/'freeze.json').read_text());old,paths=base_paths(cfg)
    assert a['r31']==old and a['models']=={s:digest(p) for s,p in paths.items()}
    for k,p in dict(script=P/'r35.py',protocol=P/'PROTOCOL.md',cases=r/'cases.json',routes=r/'routes.json').items():assert a[k]==digest(p)
    assert tuple(a['alphas'])==ALPHAS and json.loads((r/'routes.json').read_text())=={k:list(v) for k,v in ROUTES.items()}
    return paths
def reset(e,s,route,mild,noise):
    return e.reset(options=dict(physical_params=s.plant(e.nominal),start_offset_deg=s.offsets_deg,case_id=s.case_id,reference=PeriodicReference(*ROUTES[route],4),noise_seed=noise,mild=mild))[0]
def preflight(r,cfg):
    models=lockcheck(r,cfg);torch.set_num_threads(1)
    actor=TD3.load(models[str(SEEDS[0])],device='cpu')
    e0=Residual(cfg);e1=Residual(cfg);gen=np.random.default_rng(350818)
    n=0
    for k in 'BCD':
        v,d=sdraw(gen,k,n);s=Scenario('test'+k,'primary',1,v,d)
        hold=json.loads((r/'cases.json').read_text());assert v not in {tuple(z['values']) for z in hold}
        for mild in (False,True):
            # For fixtures only use R31 reference, not either new held-out route.
            tape_seed=np.random.SeedSequence([350576,n])
            z0=e0.reset(options=dict(physical_params=s.plant(e0.nominal),start_offset_deg=d,noise_seed=tape_seed,mild=mild))[0]
            z1=e1.reset(options=dict(physical_params=s.plant(e1.nominal),start_offset_deg=d,noise_seed=tape_seed,mild=mild))[0]
            assert np.array_equal(z0,z1)
            for _ in range(200):
                z0,r0,t0,u0,d0=e0.step(np.zeros(2))
                z1,r1,t1,u1,d1=e1.step(0*actor.predict(z1,deterministic=True)[0])
                assert (r0,t0,u0)==(r1,t1,u1) and np.array_equal(z0,z1)
                for key in ('anchor','residual','residual_effective','torque_nm','state_after','measured'):
                    assert np.array_equal(d0[key],d1[key])
                n+=1
                if t0 or u0:break
            assert u0 and not t0
    assert n==1200
    dump(r/'preflight.json',dict(zero_exact_decisions=n,distinct_fixture_sets=6,model_hashes={s:digest(p) for s,p in models.items()}))
def run(e,s,idx,route,mild,actor,alpha,w):
    noise=np.random.SeedSequence([350277,'AB'.index(route),idx])
    o=reset(e,s,route,mild,noise);err=[];tau=[];dur=[];pr=[];ef=[];cl=[];ae=[];raw=[]
    for i in range(200):
        a=np.zeros(2) if actor is None else actor.predict(o,deterministic=True)[0].astype(np.float64)
        angle=e.reference.at(e.time_s)[0]-e.measured[:2]
        o,_,te,tr,z=e.step(alpha*a)
        err.append(z['q_error_rad']);tau.append(z['torque_nm']);dur.append(z['time_s']-z['time_before_s'])
        pr.append(z['residual']);ef.append(z['residual_effective']);ae.append(angle);cl.append(z['extra_clip']);raw.append(a)
        w.writerow([s.case_id,route,int(mild),i+1,z['time_s'],*np.rad2deg(err[-1]),*tau[-1],*z['anchor'],*a,*pr[-1],*ef[-1],*angle,*z['measured'],*map(int,cl[-1]),int(te),int(tr)])
        if te or tr:break
    ef=np.array(ef);pr=np.array(pr);ae=np.array(ae)
    active=np.abs(ef)>1e-12
    z=episode_metrics(err,tau,dur,terminated=te,truncated=tr,expected_count=200,reason=z['end_reason'],limits_nm=e.limits_nm)
    return dict(case=s.case_id,group=s.case_id[-2],route=route,noise='mild' if mild else 'clean',eff_active_steps=active.sum(axis=0).tolist(),
        eff_positive_steps=(ef>1e-12).sum(axis=0).tolist(),eff_agreement_steps=((ef*ae>0)&active).sum(axis=0).tolist(),
        eff_signed_mean_Nm=ef.mean(axis=0).tolist(),eff_peak_Nm=np.max(np.abs(ef),axis=0).tolist(),req_peak_Nm=np.max(np.abs(pr),axis=0).tolist(),
        eff_rms_Nm=np.sqrt(np.mean(ef**2,axis=0)).tolist(),extra_clip_count=np.sum(cl,axis=0).tolist(),**asdict(z))
def pair(l,h):
    assert [(z['case'],z['route'],z['noise']) for z in l]==[(z['case'],z['route'],z['noise']) for z in h]
    both=[(a,b) for a,b in zip(l,h) if a['complete'] and b['complete']]
    row=dict(attempted=len(l),paired=len(both),wins=sum(a['joint_score_deg']<b['joint_score_deg'] for a,b in both))
    if both:
        a,b=zip(*both)
        for k,f in [('score','joint_score_deg'),('joint','rmse_deg'),('effort','effort_nm2_s')]:
            x,y=[np.mean([z[f] for z in j],axis=0) for j in (a,b)]
            row.update({k+'_left':x.tolist(),k+'_right':y.tolist(),k+'_reduction_pct':(100*(1-x/y)).tolist()})
    return row
def subset(z,r=None,n=None,g=None):return [a for a in z if (r is None or a['route']==r) and (n is None or a['noise']==n) and (g is None or a['group']==g)]
def vector(z,f,op=np.sum):return op([a[f] for a in z],axis=0).tolist()
def direction(z):
    return dict(active=vector(z,'eff_active_steps'),positive=vector(z,'eff_positive_steps'),sign_agrees_with_measured_angle_error=vector(z,'eff_agreement_steps'),
        signed_mean_Nm=vector(z,'eff_signed_mean_Nm',np.mean),max_abs_effective_Nm=vector(z,'eff_peak_Nm',np.max),max_abs_requested_Nm=vector(z,'req_peak_Nm',np.max),
        mean_episode_rms_Nm=vector(z,'eff_rms_Nm',np.mean),clipped=vector(z,'extra_clip_count'))
def summary(out):
    result={}
    for k,v in out.items():
        e=dict(complete=sum(a['complete'] for a in v),attempted=len(v),failure_reasons=[a['reason'] for a in v if not a['complete']],directions={r+n+g:direction(subset(v,r,n,g)) for r in ROUTES for n in ('clean','mild') for g in 'BCD'})
        if k not in ('nominal','zero'):
            compare={};passed=[]
            for base in ('nominal','zero'):
                h=out[base];compare[base]={'all':pair(v,h)}
                for r in ROUTES:
                    for n in ('clean','mild'):
                        q={g:pair(subset(v,r,n,g),subset(h,r,n,g)) for g in (None,*'BCD')}
                        q['all']=q.pop(None);a,c=q['all'],q['C']
                        compare[base][r+n]=q
                        passed.append(a['paired']==9 and a['effort_reduction_pct']>=-1 and a['score_reduction_pct']>=(10 if base=='zero' else 0)
                            and (base!='zero' or (min(a['joint_reduction_pct'])>=0 and c['paired']==3 and c['score_reduction_pct']>=0)))
            e.update(compares=compare,passes=all(passed))
        result[k]=e
    return dict(methods=result,gates={str(alpha):all(result[f'{s}-{alpha:.2f}']['passes'] for s in SEEDS) for alpha in ALPHAS})
def screen(r,cfg):
    paths=lockcheck(r,cfg);assert json.loads((r/'preflight.json').read_text())['zero_exact_decisions']==1200
    torch.set_num_threads(1)
    cases=[Scenario(**x) for x in json.loads((r/'cases.json').read_text())]
    models={s:TD3.load(p,device='cpu') for s,p in paths.items()}
    methods=[('nominal',None,0.),('zero',None,0.)]+[(f'{s}-{a:.2f}',models[str(s)],a) for s in SEEDS for a in ALPHAS]
    out={}
    for label,model,alpha in methods:
        env=Residual(cfg,mode='nominal' if label=='nominal' else 'adaptive')
        with gzip.open(r/f'trace-{label}.csv.gz','xt',newline='') as f:
            w=csv.writer(f);w.writerow('case route mild decision t_s e1deg e2deg tau1_Nm tau2_Nm anchor1 anchor2 raw1 raw2 proposed1 proposed2 effective1 effective2 pre_e1rad pre_e2rad measured_q1 measured_q2 measured_dq1 measured_dq2 extra_clip1 extra_clip2 terminated truncated'.split())
            out[label]=[run(env,s,i,route,n,model,alpha,w) for route in ROUTES for n in (False,True) for i,s in enumerate(cases)]
        dump(r/f'episodes-{label}.json',out[label]);print(label,sum(z['complete'] for z in out[label]),flush=True)
    dump(r/'summary.json',summary(out))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=('freeze','preflight','screen'));a.add_argument('--config',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    v=a.parse_args();globals()[v.stage](v.out,v.config)
