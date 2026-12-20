"""Fresh fixed-policy confirmation; zero training and no alternate models."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
from pathlib import Path
import argparse,gzip,json,multiprocessing
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import r44,r49,r54,r55,r58,r60,r65,r72
P=Path(__file__).resolve().parent
D=P/'run'; S=P.parent/'r65'/'run'; DT=.02; W=5
NGRID=[.5,1,1.5,2,3,4,6,9,13,20,30,45,65,90,120,180,260,400,None]
SGRID=[0,.25,.5,.75,1,1.5,2,2.5,3,4,5,6,8,12,16,24,None]
PGRID={'norm':NGRID,'signed':SGRID}
CLASSES=('sham0','shamL','tipUp','tipDown','viscUp','viscDown','bothUp','bothDown')
NEG=('sham0','shamL','tipUp','tipDown','viscUp')
GATES={'sham0':.10,'shamL':.10,'tipUp':.15,'tipDown':.15,'viscUp':.15,'premature':.10}
SPECS={
 'cal':[(8.94,-6.51,5.84,-4.62,-45.9,65.1,.46),(6.63,-7.41,-3.35,5.81,-53.1,57.6,.47),(8.11,-6.62,5.42,-4.12,-48.3,64.7,.45)],
 'test':[(8.65,-7.02,5.69,-4.31,-44.1,66.1,.47),(6.42,-7.18,-3.58,5.94,-51.8,58.4,.45),(8.07,-6.79,4.87,-4.63,-48.1,63.8,.46)]}
def js(p):return json.loads(Path(p).read_text())
def shape(split,i):
 a,b,c,d,qa,qb,h=SPECS[split][i]
 return dict(family=f'{split}-r73-{i}',anchor=[qa,qb],amp=[[a,b],[c,d],[.72+.12*i,-.69+.06*i]],freq=[1,2,5-i%2],hold=h,duration=4-h,
         blend=dict(amp=[[-4.31,2.93],[3.17 if i!=1 else 2.45,-1.89 if i!=1 else -1.60],[.49,-.41]],freq=[1,3-i%2,4+i%2],hold=h,duration=4-h))
def cases(sp):
 rng=np.random.default_rng({'cal':731564,'test':732991}[sp]);out=[]
 for p in CLASSES:
  for i in range(3):
   rt=shape(sp,i);ref=r58.ref_of(rt)
   mv=[k for k in range(53,83) if np.linalg.norm(ref.at(.02*k)[1])>=.21]
   assert len(mv)>=8
   for n in r49.SENSOR:
    for tier in ('rest','moving'):
     if p=='sham0':b=a=0.
     elif p=='shamL' or p.startswith('visc'):b=a=rng.uniform(.15,.43)
     elif p.endswith('Up'):
      b=rng.uniform(.02,.18);a=b+rng.uniform(.14,.34)
     else:
      a=0. if i==2 and p=='bothDown' else rng.uniform(.03,.16);b=a+rng.uniform(.17,.35)
     if p.startswith(('visc','both')):
      if p.endswith('Up'):
       fr=rng.uniform(.028,.048,2);fa=fr+rng.uniform(.025,.065,2)
      else:
       fr=rng.uniform(.067,.105,2);fa=fr-rng.uniform(.023,.055,2)
     else:fr=fa=rng.uniform(.039,.065,2)
     k=int(rng.integers(13,int(rt['hold']/DT)-2)) if tier=='rest' else int(rng.choice(mv))
     out.append(dict(id=f'r73-{sp}-{p}-{i}-{n}-{tier}',plant=p,route=rt,noise=n,nuisance=[float(rng.uniform(.90,1.13)),float(rng.uniform(.90,1.12)),*fr.tolist()],
      before=b,after=a,fr_after=fa.tolist(),start_offset=rng.uniform(-1.25,1.25,2).tolist(),cal_seed=int(rng.integers(10**8,2*10**9)),test_seed=int(rng.integers(10**8,2*10**9)),
      tier=tier,motion=tier,event_step=k))
 return out
def freeze():
 old=js(S/'lock.json');assets=old['sha'].copy()
 for j in ('r65','r72'):
  q=P.parent/j
  for f in (q/f'{j}.py',q/'run'/'lock.json',q/'PROTOCOL.md'):
   assets[str(f.relative_to(P.parent))]=r49.sha(f)
 for f in (P/'r73.py',P/'PROTOCOL.md'):assets[str(f.relative_to(P.parent))]=r49.sha(f)
 assert all(r49.sha(P.parent/p)==v for p,v in assets.items())
 x={a:cases(a) for a in ('cal','test')};u={c['test_seed'] for c in x['cal']};v={c['test_seed'] for c in x['test']}
 assert len(u)==len(v)==96 and not u&v
 assert all(0<=c['before']<=.55 and 0<=c['after']<=.55 and min(c['fr_after'])>=0 for rows in x.values() for c in rows)
 return dict(splits=x,sha=assets,thresholds=PGRID,false_alarm_limits=GATES,window=5,short_blocks=3,long_blocks=7,signed_blocks=8,first_knot=50,
         speed_floor=.18,sv_min=5,condition_max=20,ridge=2,deadline_s=.8)
def obs_blocks(y,u):
 if len(y)!=len(u)+1:raise ValueError('only arrived position/velocity plus corresponding applied torque')
 A=[];U=[];speed=[]
 for k in range(W,len(y),W):
  co=np.array([r44.coeff5(x[:2],x[2:]) for x in y[k-W:k+1]])
  a=(co[-1,0]-co[0,0])/(DT*W)+(.5*co[0,1]+co[1:-1,1].sum(axis=0)+.5*co[-1,1])/W
  A.append(a);U.append(np.asarray(u[k-W:k]).mean(axis=0));speed.append(np.sqrt(np.mean(np.asarray(y[k-W+1:k+1])[:,2:]**2,axis=0)))
 return np.asarray(A),np.asarray(U),np.asarray(speed)
def residualized(A,U,sigma):
 X=(A/sigma[None,:,None]).reshape(-1,5); Y=(U/sigma[None,:]).ravel()
 N=X[:,[0,1,4]];F=X[:,[2,3]]
 uu,sv,_=np.linalg.svd(N,full_matrices=False)
 Z=uu[:,sv>max(1e-10,1e-8*sv[0])]
 F=F-Z@(Z.T@F); Y=Y-Z@(Z.T@Y)
 singular=np.linalg.svd(F,compute_uv=False)
 G=F.T@F+2.*np.eye(2); fit=np.linalg.solve(G,F.T@Y+2.*np.array([.05,.05]))
 return fit,np.diag(np.linalg.inv(G)),float(singular[-1]),float(singular[0]/max(singular[-1],1e-12))
def calibrate_detector(y,u):
 A,U,_=obs_blocks(y,u)
 if len(A)<10:return None
 X=A.reshape(-1,5);n=U.ravel();theta=np.linalg.solve(X.T@X+np.diag([.01,.01,.04,.04,.02]),X.T@n+np.array([.01,.01,.002,.002,0.]))
 residual=U-A@theta; center=np.median(residual,axis=0)
 sig=np.maximum(np.array([.015,.010]),1.4826*np.median(abs(residual-center),axis=0))
 b,var,sm,cond=residualized(A,U,sig)
 return theta,sig,b,var,sm,cond
def detector(y,u,qcal,ucal):
 ca=calibrate_detector(qcal,ucal)
 A,U,speed=obs_blocks(y,u);out=[]
 if ca is None:return [],None
 theta,sig,b0,var0,s0,d0=ca; innovation=(U-A@theta)/sig; acc=0.
 for j in range(len(A)):
  k=(j+1)*W
  info=bool(np.all(speed[j]>=.18))
  if k<50:
   out.append(dict(k=k,info=info,norm=None,signed=None,delta=None,sv=None,cond=None));continue
  norm=np.linalg.norm(innovation[j-2:j+1].mean(axis=0)-innovation[j-9:j-2].mean(axis=0))
  acc=max(0.,acc+norm-.75)
  b,var,sm,cond=residualized(A[j-7:j+1],U[j-7:j+1],sig)
  eligible=np.all(np.sqrt(np.mean(speed[j-7:j+1]**2,axis=0))>=.18) and sm>=5. and cond<=20. and s0>=5. and d0<=20.
  delta=b-b0; z=float(np.min(-delta/np.sqrt(var+var0))) if eligible else None
  out.append(dict(k=k,info=info,norm=float(acc),signed=z,delta=delta.tolist() if eligible else None,sv=sm,cond=cond))
 return out,dict(theta=theta.tolist(),sigma=sig.tolist(),baseline=b0.tolist(),baseline_var=var0.tolist(),sv=s0,cond=d0)
def determine_alarm(trace,method,threshold):
 if threshold is None:return None
 hits=0
 for n in trace:
  v=n[method];hits=hits+1 if v is not None and v>=threshold else 0
  if hits==2:return n['k']
 return None
def judge(c,features,th):
 onset=c['event_step']; info=next((x['k'] for x in features if x['k']>onset and x['info']),None)
 sign=next((f['delta'] for f in features if info is not None and info+20<=f['k']<=info+40 and f['delta'] is not None),None)
 out={}
 for m,t in th.items():
  alarm=determine_alarm(features,m,t)
  is_timed=alarm is not None and info is not None and info<=alarm<=info+40
  out[m]=dict(alarm=alarm,first_information=info,delay=(alarm-info)*DT if is_timed else None,timed=is_timed,
        premature=alarm is not None and (info is None or alarm<info),pre_event=alarm is not None and alarm<=onset,
        sign_correct=bool(sign is not None and all(x<0. for x in sign)),sign_available=sign is not None,
        eligible=sum(x[m] is not None for x in features),alarm_any=alarm is not None)
 return out
def select(cal):
 out={}
 for m,grid in PGRID.items():
  rr=[]
  for t in grid:
   by={x:[] for x in CLASSES}
   for r in cal: by[r['case']['plant']].append(judge(r['case'],r['features'],{m:t})[m])
   neg={x:float(np.mean([v['alarm_any'] for v in by[x]])) for x in NEG}
   pos=by['viscDown'];pre=float(np.mean([z['premature'] for z in pos]));tim=[v['delay'] for v in pos if v['timed']]
   valid=all(neg[g]<=GATES[g] for g in NEG) and pre<=GATES['premature']
   rr.append(dict(threshold=t,valid=valid,negative=neg,premature=pre,hits=len(tim),median=float(np.median(tim)) if tim else None,n=len(pos)))
  k=min((z for z in rr if z['valid']),key=lambda z:(-z['hits'],z['median'] if z['median'] is not None else float('inf'),-(float('inf') if z['threshold'] is None else z['threshold'])))
  out[m]=dict(selected=k,grid=rr)
 return out
def run_case(c):
 ph,tr,x,n,_=r54.calibrate(c,r54.CALS['Standard'],c['cal_seed'])
 cal_y=np.r_[np.array([x]),[r['z'] for r in tr]]+n[:len(tr)+1];cal_u=np.asarray([r['u'] for r in tr])
 fs={c['id']:dict(fit=ph[:2].tolist(),complete=len(tr)==200 and tr[-1]['trunc'] and not tr[-1]['term'])}
 e=r65.Task([c],fs,capture=True);e.mode='dob';z=r60.score(e,c,r55.zero)
 y=np.asarray([*e.ys]);u=np.asarray(e.us)
 f,b=detector(y,u,cal_y,cal_u)
 return dict(case=c,features=f,cal=b,cal_complete=fs[c['id']]['complete'],complete=z['complete'],steps=z['steps']),dict(case_id=c['id'],cal_y=cal_y.tolist(),
   cal_u=cal_u.tolist(),y=y.tolist(),u=u.tolist(),init=e.x.tolist(),switch=e.ev,cal_trace=tr,trace=e.trace)
def fixture(L):
 old=js(S/'lock.json')['cases'];fs=js(S/'fits.json'); ids=[next(c['id'] for c in old if c['tier']==t and c['plant']==p and c['noise']=='stress') for t,p in (('rest','viscUp'),('moving','bothDown'))]
 n=0
 for tier in ('rest','moving'):
  with gzip.open(S/f'traces-{tier}.jsonl.gz','rt') as f:
   prior=next(x for line in f if (x:=json.loads(line))['id'] in ids and x['arm']=='dob')
  c=next(x for x in old if x['id']==prior['id']); row,e=run_case(c)
  assert e['trace']==prior['tr'] and e['switch']==prior['ev'] and e['init']==prior['x'];n+=len(e['trace'])
  assert row['features'][:20]==detector(np.asarray(e['y'][:101]),np.asarray(e['u'][:100]),np.asarray(e['cal_y']),np.asarray(e['cal_u']))[0]
 for rows in L['splits'].values():
  for c in rows:
   speed=np.linalg.norm(r58.ref_of(c['route']).at(c['event_step']*.02)[1]);assert speed==0 if c['tier']=='rest' else speed>=.21
 return dict(unchanged_DOB_native_steps=n,exact_prefix_causality_fixtures=2,prospective_cases={k:len(v) for k,v in L['splits'].items()})
def series(sp,L):
 O=[]
 with gzip.open(D/f'{sp}-raw.jsonl.gz','wt',compresslevel=3) as f:
  with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork')) as pool:
   for i,(r,raw) in enumerate(pool.map(run_case,L['splits'][sp]),1):
    O.append(r);f.write(json.dumps(raw,allow_nan=False,separators=(',',':'))+'\n')
    if i%16==0:print(sp,i,len(L['splits'][sp]),flush=True)
 r49.save(D/f'{sp}-features.json',O);return O
def main():
 t=argparse.ArgumentParser();t.add_argument('stage',choices=['freeze','preflight','calibrate','test']);a=t.parse_args();D.mkdir(exist_ok=True)
 p=D/'lock.json'
 if a.stage=='freeze':
  assert not p.exists()
  r49.save(p,freeze());print('FROZEN',r49.sha(p),flush=True);return
 L=js(p);assert L==json.loads(json.dumps(freeze()))
 if a.stage=='preflight':
  pr=fixture(L);r49.save(D/'preflight.json',pr);print('PREFLIGHT',pr,flush=True)
 elif a.stage=='calibrate':
  assert not (D/'threshold-contract.json').exists()
  x=series('cal',L);s=select(x)
  o=dict(lock_sha=r49.sha(p),cal_features_sha=r49.sha(D/'cal-features.json'),cal_raw_sha=r49.sha(D/'cal-raw.jsonl.gz'),
      selected={k:w['selected']['threshold'] for k,w in s.items()},calibration=s)
  r49.save(D/'threshold-contract.json',o);print('CONTRACT',r49.sha(D/'threshold-contract.json'),o['selected'],flush=True)
 else:
  o=js(D/'threshold-contract.json')
  assert o['lock_sha']==r49.sha(p) and o['cal_features_sha']==r49.sha(D/'cal-features.json') and o['cal_raw_sha']==r49.sha(D/'cal-raw.jsonl.gz')
  assert select(js(D/'cal-features.json'))==o['calibration']
  x=series('test',L)
  r49.save(D/'scores.json',[dict(**r,judgment=judge(r['case'],r['features'],o['selected'])) for r in x]);print('TEST',len(x),flush=True)
if __name__=='__main__':main()
