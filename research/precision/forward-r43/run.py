"""Model-knowledge × output-cap factorial diagnostic for simplified 2R simulation."""
import argparse,gzip,json,sys
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
from stable_baselines3 import DDPG
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'r42'))
import run_map as base
from run_map import CFG,NOISE,LIMIT,DirectTorqueEnv,History,load_controller,Route,params,obs,sha,save,models
LOADS=(.235,.282,.388,.552)
ROUTES={
 'G':dict(origin=[-55.4,66.8],amplitude=[[17.2,-12.1],[-2.65,2.4]],cycles=[[1,1],[2,3]]),
 'H':dict(origin=[-61.6,72.7],amplitude=[[21.9,-14.5],[1.82,-2.14]],cycles=[[1,1],[3,2]])}
ARMS=('K0H0','K1H0','K0H1','K1H1','adaptive','nominal11','randomized22')
def lock(o):
    d=P.parent/'r42/run'
    assert base.locked(d)==json.loads((d/'freeze.json').read_text())
    files=[P/'run.py',P/'PROTOCOL.md',d/'freeze.json',o/'cases.json',o/'routes.json']
    return {str(p.relative_to(P.parent)):sha(p) for p in files}
def freeze(o):
    o.mkdir(exist_ok=False)
    g=np.random.default_rng(430889);ofs={r:g.uniform(-1.5,1.5,(2,2)).tolist() for r in ROUTES}
    cases=[]
    for i,mp in enumerate(LOADS):
     for f,fr in enumerate(((.05,.05),(.041,.061))):
      for j,r in enumerate(ROUTES):
       for s,z in enumerate(ofs[r]):
        cases.append(dict(case=f'P{i}F{f}{r}{s+1}',payload=mp,friction=f,route=r,offset=z,values=[1.,1.,*fr,mp],noise_seed=[430227,j,s+1]))
    save(o/'cases.json',cases);save(o/'routes.json',ROUTES);save(o/'freeze.json',lock(o))
def run(e,c,ref,tape,m,net=None):
    v=c['values'];phy=replace(e.nominal,**dict(zip(('m1','m2','b1','b2','mp'),v)))
    e.limits_nm=LIMIT*(1.5 if m.endswith('H1') else 1)
    e.reset(options=dict(physical_params=phy,reference=ref,start_offset_deg=c['offset'],case_id=c['case']))
    h=History(e.state+tape[0]);ctl=load_controller(CFG,e.nominal);z=[]
    ctl.nominal=replace(e.nominal,mp=v[-1]) if m.startswith('K1') else e.nominal
    for i in range(200):
     measured=e.state+tape[i];target=ref.at(e.time_s)
     if net is not None:
      a=net.predict(obs(measured,target),deterministic=True)[0];tau=np.asarray(a)*e.limits_nm
     else:
      if m=='adaptive':ctl.nominal=params(h.latest)
      tau=ctl.command(measured,target)[0];a=tau/e.limits_nm
     _,_,t,u,inf=e.step(a)
     if m=='adaptive':h.push(inf['torque_nm'],inf['state_after']+tape[i+1])
     z.append(dict(k=i+1,t=inf['time_s'],dt=inf['time_s']-inf['time_before_s'],u=inf['torque_nm'].tolist(),q=inf['q_error_rad'].tolist(),z=inf['state_after'].tolist(),n=tape[i].tolist(),
      torque_requested=tau.tolist(),limit=e.limits_nm.tolist(),term=t,trunc=u,reason=inf['end_reason']))
     if t or u:break
    return z
def score(z):
    tau=np.array([r['u'] for r in z]);q=np.rad2deg([r['q'] for r in z]);rt=np.array([r['torque_requested'] for r in z]);dt=np.array([r['dt'] for r in z])
    assert np.all(abs(tau)<=np.array(z[0]['limit'])) and np.allclose(tau,np.clip(rt,-np.array(z[0]['limit']),np.array(z[0]['limit'])),atol=1e-12,rtol=0)
    mse=np.mean(q*q,axis=0);rmse=np.sqrt(mse)
    return dict(complete=len(z)==200 and z[-1]['trunc'] and not any(r['term'] for r in z),steps=len(z),reason=z[-1]['reason'],rmse=rmse.tolist(),mse=mse.tolist(),effort=(dt@(tau*tau)).tolist(),morethan_original=np.sum(abs(rt)>LIMIT,axis=0).tolist(),applied_peak=abs(tau).max(axis=0).tolist())
def preflight(o):
    assert lock(o)==json.loads((o/'freeze.json').read_text())
    c=dict(values=[1.,1.,.049,.058,.264],offset=[.13,-1.02],case='offscreen')
    e=DirectTorqueEnv(CFG);ref=Route(ROUTES['G']);tap=np.random.default_rng(431).normal(size=(201,4))*NOISE
    for a,b in [('K0H0','ct'),('adaptive','adaptive')]:
     e.limits_nm=LIMIT.copy();q=base.rollout(e,c,ref,tap,b)
     r=run(e,c,ref,tap,a)
     assert len(q)==len(r)==200
     for x,y in zip(q,r):
      assert all(x[k]==y[k] for k in ('u','q','z','n','t'))
    save(o/'preflight.json',dict(bit_exact_decisions=400,original_caps=LIMIT.tolist(),hypothetical_caps=(LIMIT*1.5).tolist()))
def summarize(data):
    sums={}
    for mp in LOADS:
     g=[x for x in data if x['payload']==mp];assert len(g)==8
     cc={}
     for a in ARMS:
      rows=[z['arms'][a] for z in g];v=[x for x in rows if x['complete']]
      cc[a]=dict(completed=len(v),attempted=len(rows),**{k:np.mean([m[k] for m in v],axis=0).tolist() if v else None for k in ('rmse','mse','effort','applied_peak','morethan_original')},
                 all_requested_above_original=np.sum([m['morethan_original'] for m in rows],axis=0).tolist())
     h=[z for z in g if all(z['arms'][a]['complete'] for a in ARMS[:4])]
     effects=None
     if h:
      nom,known,relaxed,both=[np.mean([z['arms'][a]['mse'] for z in h],axis=0) for a in ARMS[:4]]
      effects=dict(payload=(nom-known).tolist(),cap=(nom-relaxed).tolist(),interaction=(known+relaxed-nom-both).tolist(),total=(nom-both).tolist())
     sums[f'{mp:g}']=dict(arms=cc,factorial_paired=len(h),effects_deg2=effects)
    return dict(attempted=len(data)*len(ARMS),completed=sum(v['complete'] for row in data for v in row['arms'].values()),steps=sum(v['steps'] for row in data for v in row['arms'].values()),loads=sums)
def screen(o):
    assert lock(o)==json.loads((o/'freeze.json').read_text())
    assert json.loads((o/'preflight.json').read_text())['bit_exact_decisions']==400
    torch.set_num_threads(1);md={k:DDPG.load(models()[k],device='cpu') for k in ARMS[-2:]}
    cs=json.loads((o/'cases.json').read_text());rr=json.loads((o/'routes.json').read_text());d=[];e=DirectTorqueEnv(CFG)
    with gzip.open(o/'traces.jsonl.gz','xt') as raw:
     for c in cs:
      ref=Route(rr[c['route']]);tap=np.random.default_rng(np.random.SeedSequence(c['noise_seed'])).normal(size=(201,4))*NOISE
      m={}
      for a in ARMS:
       z=run(e,c,ref,tap,a,md.get(a));m[a]=score(z)
       raw.write(json.dumps(dict(case=c['case'],arm=a,steps=z),allow_nan=False)+'\n')
      d.append(c|dict(arms=m))
      if len(d)%8==0:print(len(d),flush=True)
    save(o/'episodes.json',d);save(o/'summary.json',summarize(d))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=('freeze','preflight','screen'));a.add_argument('--out',type=Path,required=True)
    v=a.parse_args();globals()[v.stage](v.out.resolve())
