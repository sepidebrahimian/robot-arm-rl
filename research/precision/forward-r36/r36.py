"""Frozen offline torque-box opportunity diagnostic; unchanged R31 environment."""
import argparse,csv,gzip,itertools,json,sys
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
R31=P.parent/'r31';R35=P.parent/'r35'
sys.path.insert(0,str(R31))
from r31 import Residual,BOUND,SEEDS,sdraw,digest,lockfiles,tape
from robot_arm_rl.scenarios import Scenario,read_scenarios
from robot_arm_rl.reference import PeriodicReference
HORIZON=10
AT=(40,125)
ROUTES={'A':([-53.6,64.7],[-20.3,36.1]),'B':([-56.2,68.3],[-9.7,43.6])}
GRID=tuple(itertools.product((-1,0,1),repeat=2))
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def pkey(v):return ','.join(map(str,v))
def lock(r,cfg):
    prior=lockfiles(R31/'run',cfg)
    assert prior==json.loads((R31/'run/freeze.json').read_text())
    old35=R35/'run/cases.json';f35=json.loads((R35/'run/freeze.json').read_text());assert f35['cases']==digest(old35)
    return dict(r31=prior,r35_cases=digest(old35),script=digest(P/'r36.py'),protocol=digest(P/'PROTOCOL.md'),
                cases=digest(r/'cases.json'),routes=digest(r/'routes.json'),decision_counts=AT,horizon=HORIZON,grid=GRID)
def check(r,cfg):
    assert json.dumps(lock(r,cfg),sort_keys=True)==json.dumps(json.loads((r/'freeze.json').read_text()),sort_keys=True)
def freeze(r,cfg):
    g=np.random.default_rng(360919)
    denied={tuple(x['values']) for x in json.loads((R35/'run/cases.json').read_text())}
    denied|={s.values for f in ('tune','screen') for s in read_scenarios(R31/'run'/f'{f}.csv')}
    for s in SEEDS:denied|={tuple(z['values']) for z in json.loads((R31/'run'/str(s)/'train_draws.json').read_text())}
    a=[]
    for k in 'BCD':
        for i in range(2):
            v,d=sdraw(g,k,i);assert v not in denied
            a.append(asdict(Scenario(f'R36{k}{i+1}','new',i+1,v,d)))
    assert len({tuple(z['values']) for z in a})==6
    r.mkdir(parents=True,exist_ok=False);dump(r/'cases.json',a);dump(r/'routes.json',ROUTES);dump(r/'freeze.json',lock(r,cfg))
def clone(e):
    c=deepcopy(e,{id(e.ident):e.ident})
    assert c is not e and c.ct is not e.ct and c.hist is not e.hist and c.errors is not e.errors
    assert np.array_equal(c.errors,e.errors)
    return c
def record(e,sign):
    _,_,t,u,d=e.step(np.asarray(sign,dtype=float))
    return dict(time_s=d['time_s'],dt=d['time_s']-d['time_before_s'],state_after=d['state_after'].tolist(),measured=d['measured'].tolist(),
        estimate=e.hist.latest.tolist(),gram=e.hist.gram.tolist(),rhs=e.hist.rhs.tolist(),q_error_rad=d['q_error_rad'].tolist(),
        command=d['torque_nm'].tolist(),anchor=d['anchor'].tolist(),residual=d['residual'].tolist(),effective=d['residual_effective'].tolist(),
        clip=d['extra_clip'].tolist(),terminated=t,truncated=u,reason=d['end_reason'])
def reset(e,s,route,mild,idx):
    e.reset(options=dict(physical_params=s.plant(e.nominal),start_offset_deg=s.offsets_deg,case_id=s.case_id,
            reference=PeriodicReference(*ROUTES[route],4),noise_seed=np.random.SeedSequence([360277,'AB'.index(route),idx]),mild=mild))
def evaluate(tr):
    torque=np.array([v['command'] for v in tr]);error=np.array([v['q_error_rad'] for v in tr]);dt=np.array([v['dt'] for v in tr])
    assert np.all(np.abs(torque)<=[20,8])
    effort=dt@(torque**2)
    return dict(complete=len(tr)==HORIZON and not any(v['terminated'] or v['truncated'] for v in tr),
        rmse_deg=np.sqrt(np.mean(np.rad2deg(error)**2,axis=0)).tolist(),effort_nm2_s=effort.tolist(),
        extra_clip_counts=np.sum([v['clip'] for v in tr],axis=0).tolist(),end_reason=tr[-1]['reason'])
def preflight(r,cfg):
    check(r,cfg);g=np.random.default_rng(360818);v,d=sdraw(g,'D',1)
    assert v not in {tuple(c['values']) for c in json.loads((r/'cases.json').read_text())}
    s=Scenario('fixture','not-held-out',1,v,d)
    e=Residual(cfg)
    # Use R31 default path for independent fixtures, not the locked R36 paths.
    e.reset(options=dict(physical_params=s.plant(e.nominal),start_offset_deg=d,noise_seed=360919,mild=True))
    for _ in range(17):record(e,(0,0))
    c=clone(e);p=clone(e)
    before=e.state.copy();p0=p.state.copy();rr=record(p,(1,-1))
    assert np.array_equal(before,e.state) and np.array_equal(p0,before)
    assert rr['residual']==[.25,-.125] and not np.array_equal(p.state,e.state)
    q=[record(c,(0,0)) for _ in range(HORIZON)]
    control=[record(e,(0,0)) for _ in range(HORIZON)]
    assert q==control and evaluate(q)['complete']
    dump(r/'preflight.json',dict(exact_independent_fixture=HORIZON,clone_mutation_isolated=True,bound_fixture_Nm=rr['residual'],mild=True))
def choose(rows):
    z=rows['0,0'];assert z['complete'];zscore=z['score']
    for k,p in rows.items():
        p['eligible']=bool(p['complete'] and np.all(np.array(p['effort_nm2_s'])<=1.01*np.asarray(z['effort_nm2_s'])+1e-14))
        p['gain_deg']=zscore-p['score'] if p['complete'] else None
        p['gain_pct']=100*(1-p['score']/zscore) if p['complete'] else None
    rank=lambda p:(p['score'],sum(abs(v) for v in p['grid']),p['grid'])
    w=min((p for p in rows.values() if p['eligible']),key=rank)
    return dict(zero_score=zscore,best_grid=w['grid'],best_score=w['score'],gain_deg=w['gain_deg'],gain_pct=w['gain_pct'],
        improved=w['gain_deg']>1e-10,at_least_5pct=w['gain_pct']>=5,effort_delta_pct=(100*(np.array(w['effort_nm2_s'])/np.asarray(z['effort_nm2_s'])-1)).tolist())
def stats(data):
    def group(rows):
        if not rows:return None
        gains=[v['best']['gain_pct'] for v in rows];dg=[v['best']['gain_deg'] for v in rows]
        return dict(n=len(rows),improved=sum(v['best']['improved'] for v in rows),at_least_5pct=sum(v['best']['at_least_5pct'] for v in rows),mean_gain_pct=np.mean(gains).item(),
            median_gain_pct=np.median(gains).item(),min_gain_pct=min(gains),max_gain_pct=max(gains),mean_gain_deg=np.mean(dg).item(),
            median_gain_deg=np.median(dg).item(),max_gain_deg=max(dg),median_zero_deg=np.median([v['best']['zero_score'] for v in rows]).item(),
            best_sign_counts={pkey(g):sum(tuple(v['best']['best_grid'])==g and v['best']['improved'] for v in rows) for g in GRID})
    return dict(overall=group(data),per_plant={c:group([v for v in data if v['case']==c]) for c in sorted({v['case'] for v in data})},
        per_block={r+n+g:group([v for v in data if v['route']==r and v['noise']==n and v['case'][-2]==g]) for r in ROUTES for n in ('clean','mild') for g in 'BCD'},
        signs={pkey(g):dict(complete=sum(v['probes'][pkey(g)]['complete'] for v in data),eligible=sum(v['probes'][pkey(g)]['eligible'] for v in data),wins=sum(v['probes'][pkey(g)]['eligible'] and v['probes'][pkey(g)]['gain_deg']>1e-10 for v in data)) for g in GRID})
def screen(r,cfg):
    check(r,cfg);assert json.loads((r/'preflight.json').read_text())['clone_mutation_isolated']
    cases=[Scenario(**z) for z in json.loads((r/'cases.json').read_text())]
    data=[];anchor_count=0;zero_exact=0;traj_coords=0
    with gzip.open(r/'traces.jsonl.gz','wt') as f:
        for i,s in enumerate(cases):
            for route in ROUTES:
                for mild in (False,True):
                    e=Residual(cfg);reset(e,s,route,mild,i);anchors={};unbroken=[]
                    for j in range(200):
                        if j in AT:anchors[j]=clone(e)
                        unbroken.append(record(e,(0,0)))
                        if unbroken[-1]['terminated'] or unbroken[-1]['truncated']:break
                    assert len(unbroken)==200 and unbroken[-1]['truncated']
                    traj_coords+=len(unbroken)
                    ecase=dict(case=s.case_id,route=route,noise='mild' if mild else 'clean')
                    f.write(json.dumps(ecase|dict(kind='anchor',records=unbroken))+'\n')
                    for j in AT:
                        anchor=anchors[j];before=anchor.state.copy();rows={}
                        for g in GRID:
                            c=clone(anchor);tr=[]
                            for _ in range(HORIZON):
                                tr.append(record(c,g))
                                if tr[-1]['terminated'] or tr[-1]['truncated']:break
                            assert np.array_equal(anchor.state,before)
                            if g==(0,0):
                                assert tr==unbroken[j:j+HORIZON]
                                zero_exact+=len(tr)
                            score=evaluate(tr)
                            rows[pkey(g)]=score|dict(grid=list(g),score=float(np.mean(score['rmse_deg'])))
                            f.write(json.dumps(ecase|dict(kind='probe',at=j,grid=g,records=tr))+'\n')
                        data.append(ecase|dict(at=j,probes=rows,best=choose(rows)));anchor_count+=1
                    print(s.case_id,route,mild,anchor_count,flush=True)
    assert len(data)==48 and zero_exact==480 and traj_coords==4800
    dump(r/'windows.json',data)
    dump(r/'summary.json',dict(windows=len(data),probes=sum(len(v['probes']) for v in data),zero_audit_exact=zero_exact,anchor_steps=traj_coords,**stats(data)))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=('freeze','preflight','screen'));a.add_argument('--config',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    v=a.parse_args();globals()[v.stage](v.out,v.config)
