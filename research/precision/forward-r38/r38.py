"""One fixed causal prequential mass gate, independent screen and sealed confirmation."""
import argparse,gzip,json,sys
from pathlib import Path
from dataclasses import asdict
import numpy as np
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'r37'))
from r37 import CFG, DirectTorqueEnv, N, NOM, NOISE, History, Route, Scenario, params, metric, sha, dump, load_controller, read_scenarios
from identifier_source import coeff
ARMS=('nominal','adaptive','freeze_mass','gate')
R={
'screen': {'A':dict(origin=[-51.2,63.4],amplitude=[[16.9,-12.1],[2.5,2.2]],cycles=[[1,1],[3,2]]),
           'B':dict(origin=[-60.3,69.7],amplitude=[[20.6,-14.9],[-2.25,1.8]],cycles=[[1,1],[2,3]])},
'confirm':{'K':dict(origin=[-57.5,72.7],amplitude=[[20.8,-12.8],[1.75,-1.7]],cycles=[[1,1],[3,2]]),
           'L':dict(origin=[-52.6,64.9],amplitude=[[17.9,-11.2],[2.6,2.15]],cycles=[[1,1],[2,3]])},
}
def lock(out):
    old=json.loads((P.parent/'r37/run/freeze.json').read_text())
    for name,value in old['digests'].items():assert sha(P.parent/name)==value
    files=[P/'r38.py',P/'PROTOCOL.md',P.parent/'r37/run/freeze.json',out/'screen.json',out/'confirm.json',out/'routes.json']
    return {str(p.relative_to(P.parent)):sha(p) for p in files}
def freeze(out):
    out.mkdir(exist_ok=False)
    denied=set()
    for path in ['r35/run/cases.json','r36/run/cases.json','r37/run/cases.json']:
        denied|={tuple(z['values']) for z in json.loads((P.parent/path).read_text())}
    for path in (P.parent/'r31/run').glob('*/train_draws.json'):
        denied|={tuple(z['values']) for z in json.loads(path.read_text())}
    for name in ('tune','screen'):
        denied|={s.values for s in read_scenarios(P.parent/f'r31/run/{name}.csv')}
    for split,seed in [('screen',380111),('confirm',380888)]:
        rng=np.random.default_rng(seed);a=[]
        for g in 'BCD':
            for i in range(4):
                lo=lambda:rng.uniform(.835,.935);hi=lambda:rng.uniform(1.065,1.165)
                m=(1.,(lo if i%2==0 else hi)()) if g=='B' else (1.,1.) if g=='C' else tuple(f() for f in [(lo,hi),(hi,lo),(lo,lo),(hi,hi)][i])
                b=(.05,.05) if g=='B' else (rng.uniform(.053,.065),rng.uniform(.035,.047))
                if i%2:b=b[::-1]
                v=(*m,*b,0.)
                assert v not in denied
                denied.add(v)
                a.append(asdict(Scenario(f'R38{g}{i+1}-{split}','new',i+1,v,tuple(rng.uniform(-2,2,2)))))
        dump(out/(split+'.json'),a)
    dump(out/'routes.json',R);dump(out/'freeze.json',lock(out))

def parameters(p,arm,votes):
    if arm=='nominal':return NOM.copy()
    p=p.copy()
    if arm=='freeze_mass' or (arm=='gate' and (len(votes)<3 or sum(votes[-3:])<2)):p[:2]=NOM[:2]
    return p

def score_window(z,u,previous):
    arr=np.array([coeff(x[:2],x[2:]) for x in z])
    W=arr[-1,0]-arr[0,0]+.02*(arr[1:-1,1].sum(axis=0)+(arr[0,1]+arr[-1,1])*.5)
    y=.02*np.sum(u,axis=0)
    fixed=np.r_[NOM[:2],previous[2:]]
    e=y-W@fixed;f=y-W@previous
    ef=float(e@e);ea=float(f@f)
    return dict(pass_vote=bool(ef>1e-14 and ea<=.8*ef),adapted_sse=ea,nominal_mass_sse=ef)

def run(e,s,ref,tape,a):
    e.reset(options=dict(physical_params=s.plant(e.nominal),start_offset_deg=s.offsets_deg,case_id=s.case_id,reference=ref))
    ct=load_controller(CFG,e.nominal);h=History(e.state+tape[0]);votes=[];trace=[]
    pre=h.latest.copy()
    for k in range(N):
        est=h.latest.copy()
        p=parameters(est,a,votes)
        active=a=='gate' and len(votes)>=3 and sum(votes[-3:])>=2
        ct.nominal=params(p)
        _,u=ct.command(e.state+tape[k],ref.at(e.time_s))
        _,_,term,trunc,d=e.step(u/e.limits_nm)
        vote=None
        if a!='nominal':
            h.push(d['torque_nm'],d['state_after']+tape[k+1])
            if a=='gate' and (k+1)%5==0:
                vote=score_window(h.states[-6:],h.torques[-5:],pre)
                votes.append(vote['pass_vote'])
                vote['frozen_pre_window_estimate']=pre.tolist()
                pre=h.latest.copy()
        trace.append(dict(k=k+1,t=d['time_s'],dt=d['time_s']-d['time_before_s'],sub=d['substeps'],est=est.tolist(),p=p.tolist(),u=d['torque_nm'].tolist(),z=d['state_after'].tolist(),n=tape[k].tolist(),q=d['q_error_rad'].tolist(),term=term,trunc=trunc,reason=d['end_reason'],active=active,vote=vote))
        if term or trunc:break
    return trace

def summarize(rows):
    cells={};checks={};rmean=lambda v:float(np.mean(v))
    for g in 'BCD':
        for nl in NOISE:
            z=[a for a in rows if a['plant'][3]==g and a['noise']==nl]; assert len(z)==8
            cell={}
            for arm in ARMS:
                mm=[x['arms'][arm] for x in z];cc=[x for x in mm if x['complete']]
                cell[arm]=dict(completed=len(cc),attempted=len(mm),
                    **{k:np.mean([m[k] for m in cc],axis=0).tolist() if cc else None for k in ('rmse','early_rmse','late_rmse','effort','active_fraction')})
            key=g+'-'+nl;cells[key]=cell
            c={k:bool(v['completed']==8) for k,v in cell.items()}
            if not all(c.values()):
                checks[key]=dict(complete=False,passed=False);continue
            u,b,a,f=[cell[k] for k in ('gate','adaptive','nominal','freeze_mass')]
            score=rmean(u['rmse']);fdelta=rmean(f['rmse'])-score;bdelta=rmean(b['rmse'])-score;adelta=rmean(a['rmse'])-score
            c=dict(complete=True,joint_vs_adaptive=bool(np.all(np.array(u['rmse'])<=np.array(b['rmse'])+.02)),
                effort_vs_adaptive=bool(np.all(np.array(u['effort'])<=1.01*np.array(b['effort']))))
            if g=='D' and nl!='clean':c.update(D_vs_freeze=fdelta>=.03 and fdelta/rmean(f['rmse'])>=.10,D_vs_adaptive=bdelta>=-.01)
            if g=='C' and nl=='stress':c.update(C_vs_adaptive=bdelta>=.02 and bdelta/rmean(b['rmse'])>=.10,
                C_vs_nominal=adelta>=-.01,C_vs_freeze=fdelta>=-.01,C_joints_vs_nominal=bool(np.all(np.array(u['rmse'])<=np.array(a['rmse'])+.02)))
            checks[key]=c|dict(passed=bool(all(c.values())),gain_vs_adaptive_deg=bdelta,gain_vs_nominal_deg=adelta,gain_vs_mass_freeze_deg=fdelta)
    return dict(cells=cells,checks=checks,passed=all(k['passed'] for k in checks.values()),rollouts=4*len(rows),
         steps=sum(m['count'] for a in rows for m in a['arms'].values()),complete=sum(m['complete'] for a in rows for m in a['arms'].values()))

def evaluate(out,split):
    assert lock(out)==json.loads((out/'freeze.json').read_text())
    if split=='confirm':assert json.loads((out/'summary-screen.json').read_text())['passed']
    cases=[Scenario(**x) for x in json.loads((out/(split+'.json')).read_text())]
    routes=json.loads((out/'routes.json').read_text())[split]
    rows=[];e=DirectTorqueEnv(CFG)
    with gzip.open(out/(f'traces-{split}.jsonl.gz'),'xt') as raw:
        for i,s in enumerate(cases):
            for j,(rn,r) in enumerate(routes.items()):
                z0=np.random.default_rng(np.random.SeedSequence([380519,split=='confirm',i,j])).normal(size=(201,4))
                ref=Route(r)
                for nl,sig in NOISE.items():
                    tap=z0*sig;arms={};meta=dict(plant=s.case_id,route=rn,noise=nl)
                    for a in ARMS:
                        tr=run(e,s,ref,tap,a)
                        arms[a]=metric(tr)|dict(active_fraction=float(np.mean([t['active'] for t in tr])))
                        raw.write(json.dumps(meta|dict(arm=a,steps=tr),allow_nan=False)+'\n')
                    rows.append(meta|dict(arms=arms))
            print(s.case_id,flush=True)
    dump(out/(f'episodes-{split}.json'),rows);dump(out/(f'summary-{split}.json'),summarize(rows))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=('freeze','screen','confirm'));a.add_argument('--out',type=Path,required=True)
    v=a.parse_args();u=v.out.resolve();freeze(u) if v.stage=='freeze' else evaluate(u,v.stage)
