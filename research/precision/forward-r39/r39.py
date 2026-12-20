"""Mechanistic 2x2 intervention in native simulation (simulation only)."""
import argparse,gzip,json,sys
from pathlib import Path
from dataclasses import asdict
import numpy as np
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'r38'))
import r38 as base
from r38 import CFG,N,NOM,NOISE,History,Route,Scenario,DirectTorqueEnv,load_controller,params,dump,sha,metric,score_window
ARMS=('00','10','01','11')
ROUTES={'X':dict(origin=[-54.3,67.1],amplitude=[[18.4,-12.4],[-1.85,2.1]],cycles=[[1,1],[2,3]]),
        'Y':dict(origin=[-61.1,74.5],amplitude=[[21.2,-15.0],[2.5,-1.9]],cycles=[[1,1],[3,2]])}
def lock(out):
    dep=P.parent/'r38/run'
    assert base.lock(dep)==json.loads((dep/'freeze.json').read_text())
    files=[P/'r39.py',P/'PROTOCOL.md',dep/'freeze.json',out/'cases.json',out/'routes.json']
    return {str(p.relative_to(P.parent)):sha(p) for p in files}
def freeze(out):
    out.mkdir(exist_ok=False)
    denied=set()
    for path in ['r35/run/cases.json','r36/run/cases.json','r37/run/cases.json','r38/run/screen.json','r38/run/confirm.json']:
        denied|={tuple(z['values']) for z in json.loads((P.parent/path).read_text())}
    g=np.random.default_rng(390085);a=[]
    for group in 'BCD':
        for i in range(4):
            lm=lambda:g.uniform(.838,.936);hm=lambda:g.uniform(1.069,1.161)
            m=(1.,(lm if i%2==0 else hm)()) if group=='B' else (1.,1.) if group=='C' else tuple(f() for f in [(lm,hm),(hm,lm),(lm,lm),(hm,hm)][i])
            b=(.05,.05) if group=='B' else (g.uniform(.052,.064),g.uniform(.036,.047))
            if i%2:b=b[::-1]
            v=(*m,*b,0.)
            assert v not in denied;denied.add(v)
            a.append(asdict(Scenario(f'R39{group}{i+1}','new',i+1,v,tuple(g.uniform(-2,2,2)))))
    dump(out/'cases.json',a);dump(out/'routes.json',ROUTES);dump(out/'freeze.json',lock(out))

def run(e,s,ref,tape,a):
    e.reset(options=dict(physical_params=s.plant(e.nominal),start_offset_deg=s.offsets_deg,case_id=s.case_id,reference=ref))
    ct=load_controller(CFG,e.nominal);h=History(e.state+tape[0]);votes=[];trace=[];pre=h.latest.copy()
    for k in range(N):
        est=h.latest.copy();p=est.copy();endorsed=len(votes)>=3 and sum(votes[-3:])>=2
        frozen=a[0]=='1' if k<15 else a[1]=='1' and not endorsed
        if frozen:p[:2]=NOM[:2]
        ct.nominal=params(p)
        _,u=ct.command(e.state+tape[k],ref.at(e.time_s))
        _,_,term,trunc,d=e.step(u/e.limits_nm)
        vote=None;h.push(d['torque_nm'],d['state_after']+tape[k+1])
        if (k+1)%5==0:
            vote=score_window(h.states[-6:],h.torques[-5:],pre)
            votes.append(vote['pass_vote']);pre=h.latest.copy()
        trace.append(dict(k=k+1,t=d['time_s'],dt=d['time_s']-d['time_before_s'],sub=d['substeps'],est=est.tolist(),p=p.tolist(),u=d['torque_nm'].tolist(),z=d['state_after'].tolist(),n=tape[k].tolist(),q=d['q_error_rad'].tolist(),term=term,trunc=trunc,reason=d['end_reason'],frozen=frozen,vote=vote))
        if term or trunc:break
    return trace
def paths(tr):
    z=np.rad2deg([r['q'] for r in tr]);m=metric(tr)
    return m|dict(mse=np.mean(z*z,axis=0).tolist(),frozen_frac=float(np.mean([r['frozen'] for r in tr])))
def summarize(data):
    out={}
    for g in 'BCD':
        for n in NOISE:
            c=[v for v in data if v['case'][3]==g and v['noise']==n];assert len(c)==8
            x={}
            for a in ARMS:
                q=[v['arms'][a] for v in c];valid=[v for v in q if v['complete']]
                x[a]=dict(completed=len(valid),attempted=8,**{k:np.mean([w[k] for w in valid],axis=0).tolist() if valid else None for k in ('mse','rmse','early_rmse','late_rmse','effort','frozen_frac')})
            paired=[v for v in c if all(v['arms'][a]['complete'] for a in ARMS)]
            per={}
            for v in paired:
                aa,ba,ab,bb=[np.array(v['arms'][a]['mse']) for a in ARMS]
                per[v['case']+v['route']]=dict(prefix=(ba-aa).tolist(),vote=(ab-aa).tolist(),interaction=(bb-ba-ab+aa).tolist(),total=(bb-aa).tolist())
            contrast={k:np.mean([p[k] for p in per.values()],axis=0).tolist() for k in ('prefix','vote','interaction','total')} if per else {}
            if contrast:assert np.allclose(sum(np.array(contrast[k]) for k in ('prefix','vote','interaction')),contrast['total'],atol=1e-13)
            out[g+'-'+n]=dict(arms=x,paired=len(paired),contrasts=contrast,paired_by_plant_route=per)
    return dict(cells=out,rollouts=len(data)*4,completed=sum(m['complete'] for z in data for m in z['arms'].values()),steps=sum(m['count'] for z in data for m in z['arms'].values()))
def preflight(out):
    assert lock(out)==json.loads((out/'freeze.json').read_text())
    from robot_arm_rl.reference import PeriodicReference
    s=Scenario('fixture','separate',1,(.945,1.056,.059,.046,0.),(.85,-.65));q=PeriodicReference([-54,65],[-11,38],4)
    t=np.random.default_rng(39).normal(size=(201,4))*NOISE['stress'];e=DirectTorqueEnv(CFG)
    names=('adaptive','gate')
    for a,n in zip(('00','11'),names):
        lhs=run(e,s,q,t,a);rhs=base.run(e,s,q,t,n)
        fields=('k','u','q','z','p','n','est','term','trunc')
        assert len(lhs)==len(rhs)==200
        assert all(all(x[k]==y[k] for k in fields) for x,y in zip(lhs,rhs))
    dump(out/'preflight.json',dict(bit_exact_decisions=400,fixture='separate, stress',locked=True))
def screen(out):
    assert lock(out)==json.loads((out/'freeze.json').read_text())
    assert json.loads((out/'preflight.json').read_text())['bit_exact_decisions']==400
    data=[];e=DirectTorqueEnv(CFG);cs=[Scenario(**x) for x in json.loads((out/'cases.json').read_text())]
    with gzip.open(out/'traces.jsonl.gz','xt') as raw:
        for i,s in enumerate(cs):
            for j,(rn,r) in enumerate(ROUTES.items()):
                z0=np.random.default_rng(np.random.SeedSequence([390707,i,j])).normal(size=(201,4))
                ref=Route(r)
                for n,sig in NOISE.items():
                    tap=z0*sig;meta=dict(case=s.case_id,route=rn,noise=n)
                    tr={a:run(e,s,ref,tap,a) for a in ARMS}
                    for a,b in [('00','01'),('10','11')]:
                        assert tr[a][:15]==tr[b][:15] and len(tr[a][:15])==15
                    arms={}
                    for a,v in tr.items():
                        assert all(abs(u)<=b for rr in v for u,b in zip(rr['u'],[20,8]))
                        arms[a]=paths(v);raw.write(json.dumps(meta|dict(arm=a,steps=v),allow_nan=False)+'\n')
                    data.append(meta|dict(arms=arms))
            print(s.case_id,flush=True)
    dump(out/'episodes.json',data);dump(out/'summary.json',summarize(data))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=('freeze','preflight','screen'));a.add_argument('--out',type=Path,required=True)
    v=a.parse_args();globals()[v.stage](v.out.resolve())
