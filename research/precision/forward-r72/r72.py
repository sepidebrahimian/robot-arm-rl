"""Fresh fixed-policy confirmation; zero training and no alternate models."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
from pathlib import Path
import argparse,gzip,json,multiprocessing
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import r49,r55,r56,r58,r70,r71
P=Path(__file__).resolve().parent
D=P/'run'; S=P.parent/'r71'/'run'; SEEDS=r71.SEEDS
TYPES=('sham0','shamL','tipUp','tipDown','viscUp','viscDown','bothUp','bothDown')
# Independent split templates around the same dynamics distribution. Position/derivatives generated analytically.
SPECS={
 'train':[(8.31,-6.81,5.17,-4.61,-44.1,64.1,.45),(7.08,-7.07,-3.96,5.61,-52.3,59.9,.45)],
 'val':[(8.07,-6.63,5.36,-4.62,-46.1,66.4,.48),(6.92,-7.30,-3.66,5.48,-55.1,57.9,.44)],
 'test':[(8.42,-7.12,5.44,-4.62,-44.3,65.6,.47),(6.73,-7.31,-3.67,5.51,-52.7,57.1,.43)]}
def shape(split,i):
 a,b,c,d,qa,qb,h=SPECS[split][i]
 return dict(family=f'{split}-r70-{i}',anchor=[qa,qb],amp=[[a,b],[c,d],[.73+.16*i,-.64-.19*i]],freq=[1,2,5-i],hold=h,duration=4-h,
         blend=dict(amp=[[-4.3,3.04],[3.22 if i==0 else 2.40,-1.80 if i==0 else -1.60],[.47,-.39]],freq=[1,3-i,4+i],hold=h,duration=4-h))
def cases(split):
 g=np.random.default_rng(dict(train=711881,val=712879,test=724577)[split]);out=[]
 for j,p in enumerate(TYPES):
  for i in range(2):
   rt=shape(split,i);ref=r58.ref_of(rt)
   v={k:float(np.linalg.norm(ref.at(.02*k)[1])) for k in range(52,80)}
   moved=min((k for k in v if v[k]>=.2),key=lambda k:abs(v[k]-.32))
   for n in r49.SENSOR:
    for m in range(4 if split=='train' else 1):
     if p=='sham0':b=a=0.
     elif p=='shamL' or p.startswith('visc'):b=a=g.uniform(.13,.37)
     elif p.endswith('Up'):
      b=g.uniform(.01,.17);a=b+g.uniform(.17,.34)
     else:
      a=0. if i and p=='bothDown' else g.uniform(.025,.16);b=a+g.uniform(.16,.36)
     if p.startswith(('visc','both')):
      if p.endswith('Up'):
       fr=g.uniform(.028,.047,2);fa=fr+g.uniform(.034,.064,2)
      else:
       fr=g.uniform(.068,.095,2);fa=fr-g.uniform(.027,.047,2)
     else:fr=fa=g.uniform(.039,.065,2)
     z=dict(pair=f'{split}-{p}-{i}-{n}-{m}',plant=p,route=rt,noise=n,nuisance=[float(g.uniform(.90,1.13)),float(g.uniform(.90,1.12)),*fr.tolist()],
       before=b,after=a,fr_after=fa.tolist(),start_offset=g.uniform(-1.25,1.25,2).tolist(),cal_seed=int(g.integers(10**8,2*10**9)),test_seed=int(g.integers(10**8,2*10**9)))
     for tier,k in (('rest',17+3*i),('moving',moved)):
      if split=='val' and ((tier=='moving')!=(i==j%2)):continue
      out.append(dict(z,id=f'r72-{tier}-{z["pair"]}',tier=tier,motion=tier,event_step=k,cohort='primary'))
 return sorted(out,key=lambda q:(q['tier']=='moving',q['id']))
def focus():
 rng=np.random.default_rng(726977);out=[]
 rt=[
  dict(family='focus-r72-a',anchor=[-46.1,62.9],amp=[[8.33,-6.78],[5.60,-4.37],[1.03,-.52]],freq=[1,2,6],hold=.47,duration=3.53,
       blend=dict(amp=[[-4.67,3.37],[2.98,-1.69],[.51,-.39]],freq=[1,3,4],hold=.47,duration=3.53)),
  dict(family='focus-r72-b',anchor=[-54.3,59.7],amp=[[6.93,-6.99],[-3.72,5.64],[.77,-.80]],freq=[1,2,4],hold=.44,duration=3.56,
       blend=dict(amp=[[-4.18,2.93],[2.51,-1.45],[.56,-.30]],freq=[1,2,5],hold=.44,duration=3.56))]
 for p in ('sham0','shamL','viscDown'):
  for i,s in enumerate(rt):
   ref=r58.ref_of(s);speed={k:float(np.linalg.norm(ref.at(.02*k)[1])) for k in range(52,80)}
   moved=min((k for k in speed if speed[k]>=.2),key=lambda k:abs(speed[k]-.32))
   for n in r49.SENSOR:
    b=0. if p=='sham0' else float(rng.uniform(.22,.43))
    if p=='viscDown':
     fr=rng.uniform(.083,.108,2);fa=rng.uniform(.025,.046,2)
    else:fr=fa=rng.uniform(.038,.065,2)
    z=dict(pair=f'focus-{p}-{i}-{n}',plant=p,route=s,noise=n,nuisance=[float(rng.uniform(.90,1.13)),float(rng.uniform(.90,1.12)),*fr.tolist()],
      before=b,after=b,fr_after=fa.tolist(),start_offset=rng.uniform(-1.25,1.25,2).tolist(),cal_seed=int(rng.integers(10**8,2*10**9)),test_seed=int(rng.integers(10**8,2*10**9)))
    for tier,k in (('rest',17+3*i),('moving',moved)):
     out.append(dict(z,id=f'r72-{tier}-{z["pair"]}',cohort='focus',tier=tier,motion=tier,event_step=k))
 return sorted(out,key=lambda q:(q['tier']=='moving',q['id']))
def js(p):return json.loads(Path(p).read_text())
def freeze():
 old=js(S/'lock.json');assets=old['sha'].copy()
 for f in (S/'lock.json',P/'r72.py',P/'PROTOCOL.md'):
  assets[str(f.relative_to(P.parent))]=r49.sha(f)
 assert all(r49.sha(P.parent/p)==v for p,v in assets.items())
 x=cases('test');f=focus();assert len(x)==64 and len(f)==24 and all(c['cohort']=='primary' for c in x)
 y={r['test_seed'] for r in x};z={r['test_seed'] for r in f}
 assert len(y)==32 and len(z)==12 and not y&z
 seen={c['test_seed'] for _,rows in old['splits'].items() for c in rows}
 assert not seen&(y|z)
 return dict(cases=x+f,sha=assets,checkpoints=old['checkpoints'],prior=old['prior'],seeds=SEEDS,lim=old['lim'],cap=old['cap'],delay_steps=0)
def setup(L,fs):
 r71.GF=fs;r71.GEX=r56.policy(min(r55.SEEDS),L)
 r71.GDIR={s:r71.load_model(P.parent/info['file']) for s,info in L['prior'].items()}
 r71.GM={}
def fixture(L):
 old=js(S/'lock.json');cs=[next(c for c in old['splits']['test'] if c['tier']==t and c['plant']==p and c['noise']=='stress') for t,p in (('rest','viscDown'),('moving','bothUp'))]
 setup(L,js(S/'test-fits.json'))
 wanted={c['id'] for c in cs};prior={}
 with gzip.open(S/'traces.jsonl.gz','rt') as f:
  for line in f:
   row=json.loads(line)
   if row['id'] in wanted and row['arm'] not in {str(s) for s in SEEDS}:prior[row['id'],row['arm']]=row
   if len(prior)==28:break
 steps=0
 for c in cs:
  s,lines=r71.trial(c)
  for line in lines:
   row=json.loads(line);assert row==prior[row['id'],row['arm']];steps+=len(row['tr'])
 return dict(archived_R71_exact_comparator_and_frozen_episodes=len(prior),native_steps=steps,primary_cases=64,additional_focus_cases=24)
def main():
 t=argparse.ArgumentParser();t.add_argument('stage',choices=['freeze','prepare','run']);a=t.parse_args();D.mkdir(exist_ok=True)
 p=D/'lock.json'
 if a.stage=='freeze':
  assert not p.exists()
  r49.save(p,freeze());print('FROZEN',r49.sha(p),flush=True);return
 L=js(p);assert L==json.loads(json.dumps(freeze()))
 if a.stage=='prepare':
  pr=fixture(L);r49.save(D/'preflight.json',pr);print('PREFLIGHT',pr,flush=True)
  cache={};fits={}
  for c in L['cases']:
   if c['pair'] not in cache:cache[c['pair']]=r55.calibrate([c])[c['id']]
   fits[c['id']]=cache[c['pair']]
  r49.save(D/'fits.json',fits)
  return
 import torch
 torch.set_num_threads(1);setup(L,js(D/'fits.json'))
 out=[]
 with gzip.open(D/'traces.jsonl.gz','wt',compresslevel=3) as f:
  with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork')) as pool:
   for idx,(s,lines) in enumerate(pool.map(r71.trial,L['cases']),1):
    out.extend(s);f.writelines(lines)
    if idx%8==0:print('settings',idx,'/',len(L['cases']),s[0]['case']['cohort'],s[0]['case']['tier'],flush=True)
 r49.save(D/'scores.json',out);print('TEST',len(out),flush=True)
if __name__=='__main__':main()
