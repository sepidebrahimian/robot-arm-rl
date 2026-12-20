"""R37 profile of privileged plant parameter substitution in actual native simulator."""
import argparse,gzip,hashlib,json,sys,platform
from pathlib import Path
import numpy as np
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.controllers import load_controller
from robot_arm_rl.dynamics import load_nominal
from robot_arm_rl.scenarios import Scenario,read_scenarios
from dataclasses import asdict
P=Path(__file__).resolve().parent
SRC=P.parent/'r24-src'
sys.path.insert(0,str(SRC/'research/context'))
from identifier_source import History,NOM,params
CFG=SRC/'configs/study.json'
N=200
ARMS=('nominal','adaptive','true_mass','true_friction','true_both')
NOISE={'clean':[0]*4,'mild':[.0005,.0005,.005,.005],'stress':[.002,.002,.025,.025]}
ROUTES={'R1':dict(origin=[-52.9,65.6],amplitude=[[16.2,-11.2],[1.75,2.4]],cycles=[[1,1],[2,3]]),
        'R2':dict(origin=[-59.1,72.2],amplitude=[[20.1,-13.7],[-2.8,-1.7]],cycles=[[1,1],[3,2]])}
def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Route:
    def __init__(self,r):
        self.q0=np.deg2rad(r['origin'])
        self.amp=np.deg2rad(r['amplitude'])
        self.w=np.pi/2*np.array(r['cycles'])
    def at(self,t):
        u=self.w*t
        return (self.q0+np.sum(self.amp*(1-np.cos(u)),axis=0),
            np.sum(self.amp*self.w*np.sin(u),axis=0),np.sum(self.amp*self.w**2*np.cos(u),axis=0))
def lock(out):
    files=[P/'r37.py',P/'PROTOCOL.md',CFG,SRC/'research/context/identifier_source.py',
           *sorted((SRC/'src/robot_arm_rl').glob('*.py')),out/'cases.json',out/'routes.json']
    return dict(python=platform.python_version(),numpy=np.__version__,digests={str(p.relative_to(P.parent)):sha(p) for p in files})
def freeze(out):
    rng=np.random.default_rng(370913)
    denied=set()
    for p in [P.parent/'r35/run/cases.json',P.parent/'r36/run/cases.json',*sorted((P.parent/'r31/run').glob('*/train_draws.json'))]:
        denied.update(tuple(z['values']) for z in json.loads(p.read_text()))
    for p in ['tune','screen']:
        denied.update(s.values for s in read_scenarios(P.parent/f'r31/run/{p}.csv'))
    a=[]
    for group in 'BCD':
        for i in range(4):
            low=lambda:rng.uniform(.835,.935)
            high=lambda:rng.uniform(1.065,1.165)
            f=(rng.uniform(.053,.065),rng.uniform(.035,.047))
            if i%2:f=f[::-1]
            m=(1.,low() if i%2==0 else high()) if group=='B' else (1.,1.) if group=='C' else tuple(
                f() for f in [(low,high),(high,low),(low,low),(high,high)][i])
            v=tuple(map(float,(*m,*(f if group!='B' else (.05,.05)),0.)))
            assert v not in denied
            denied.add(v)
            a.append(asdict(Scenario(f'R37{group}{i+1}','new',i+1,v,tuple(rng.uniform(-2,2,2)))))
    out.mkdir(exist_ok=False);dump(out/'cases.json',a);dump(out/'routes.json',ROUTES);dump(out/'freeze.json',lock(out))
def run(e,s,ref,noise,label):
    truth=np.array(s.values[:4]); e.reset(options=dict(physical_params=s.plant(e.nominal),start_offset_deg=s.offsets_deg,case_id=s.case_id,reference=ref))
    ct=load_controller(CFG,e.nominal); h=History(e.state+noise[0]);rows=[]
    for k in range(N):
        measured=e.state+noise[k]
        estimated=h.latest.copy()
        p=NOM.copy() if label=='nominal' else estimated.copy()
        if label in ('true_mass','true_both'):p[:2]=truth[:2]
        if label in ('true_friction','true_both'):p[2:]=truth[2:]
        ct.nominal=params(p)
        _,u=ct.command(measured,ref.at(e.time_s))
        _,_,term,trunc,d=e.step(u/e.limits_nm)
        if label!='nominal':h.push(d['torque_nm'],d['state_after']+noise[k+1])
        rows.append(dict(k=k+1,t=d['time_s'],dt=d['time_s']-d['time_before_s'],sub=d['substeps'],est=estimated.tolist(),p=p.tolist(),u=d['torque_nm'].tolist(),z=d['state_after'].tolist(),n=noise[k].tolist(),q=d['q_error_rad'].tolist(),term=term,trunc=trunc,reason=d['end_reason']))
        if term or trunc:break
    return rows
def metric(tr):
    q=np.rad2deg([a['q'] for a in tr]); u=np.array([a['u'] for a in tr]);dt=np.array([a['dt'] for a in tr])
    assert np.all(np.abs(u)<=[20,8])
    rmse=lambda q:np.sqrt(np.mean(q*q,axis=0)).tolist() if len(q) else None
    return dict(complete=len(tr)==N and tr[-1]['trunc'] and not any(a['term'] for a in tr),count=len(tr),
        reason=tr[-1]['reason'],rmse=rmse(q),early_rmse=rmse(q[:50]),late_rmse=rmse(q[50:]),effort=(dt@(u*u)).tolist(),peak=np.abs(u).max(axis=0).tolist())
def summarize(rows):
    out={}; primary={}
    for b in 'BCD':
        for nl in NOISE:
            z=[a for a in rows if a['plant'][3]==b and a['noise']==nl]
            assert len(z)==8
            out[b+'-'+nl]={}
            for h in ARMS:
                mm=[a['arms'][h] for a in z if a['arms'][h]['complete']]
                out[b+'-'+nl][h]=dict(completed=len(mm),attempted=8,**{j:np.mean([m[j] for m in mm],axis=0).tolist() if mm else None for j in ('rmse','early_rmse','late_rmse','effort')})
            if b=='D' and nl!='clean':
                if any(not a['arms'][m]['complete'] for a in z for m in ARMS):
                    primary[nl]={'passed':False,'reason':'incomplete'}
                    continue
                a,m,f=(np.array([x['arms'][i]['rmse'] for x in z]) for i in ('adaptive','true_mass','true_friction'))
                gains=a-m;plant_gains=gains.reshape(4,2,2).mean(axis=1)
                effort=np.array([np.array(x['arms']['true_mass']['effort'])/x['arms']['adaptive']['effort']-1 for x in z])
                delta=gains.mean().item();relative=(delta/a.mean()).item();count=int(np.sum(np.all(plant_gains>0,axis=1)))
                diff=(f-m).mean().item();mx=effort.max().item()
                primary[nl]=dict(delta_deg=delta,relative_gain=relative,both_joint_plants=count,plant_gain_deg=plant_gains.tolist(),
                    advantage_over_true_friction_deg=diff,max_effort_increase=mx,paired=8,passed=bool(delta>=.03 and relative>=.15 and count>=3 and mx<=.01 and diff>=.02))
    return dict(cells=out,primary=primary,primary_passed=all(x['passed'] for x in primary.values()),rollouts=5*len(rows),
         steps=sum(m['count'] for a in rows for m in a['arms'].values()),complete=sum(m['complete'] for a in rows for m in a['arms'].values()))
def screen(out):
    assert lock(out)==json.loads((out/'freeze.json').read_text())
    e=DirectTorqueEnv(CFG)
    cases=[Scenario(**x) for x in json.loads((out/'cases.json').read_text())]
    routes=json.loads((out/'routes.json').read_text()); assert len(cases)==12 and len(routes)==2
    data=[]
    with gzip.open(out/'traces.jsonl.gz','xt') as raw:
        for i,s in enumerate(cases):
            for j,(rn,r) in enumerate(routes.items()):
                z0=np.random.default_rng(np.random.SeedSequence([370105,i,j])).normal(size=(201,4))
                ref=Route(r)
                for nl,sig in NOISE.items():
                    tap=z0*sig
                    names=dict(plant=s.case_id,route=rn,noise=nl)
                    arms={}
                    for typ in ARMS:
                        tr=run(e,s,ref,tap,typ); arms[typ]=metric(tr)
                        raw.write(json.dumps(names|dict(arm=typ,steps=tr),allow_nan=False)+'\n')
                    data.append(names|dict(arms=arms))
            print(s.case_id,flush=True)
    dump(out/'episodes.json',data);dump(out/'summary.json',summarize(data))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=('freeze','screen'));a.add_argument('--out',type=Path,required=True)
    ar=a.parse_args();globals()[ar.stage](ar.out.resolve())
