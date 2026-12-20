import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys,json,csv,gzip,hashlib
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H.parent/'forward-r30'),str(H.parent/'forward-r23')]
from r23 import CFG,REPO,Measured,params,load_controller,digest,rows,physical_set,Multi,PeriodicReference,control as r23_control
from r30 import control as r30_control
from identifier_source import coeff,SCALE,NOM
NAMES=('m1','m2','b1','b2'); NOISES=('clean','mild','stress')
REFS={'periodic':PeriodicReference([-50.8,66.4],[-22.4,34.2],4.62),
      'harmonic':Multi([-47.1,64.3],[[13.2,-11.4],[4.4,-3.3]],[1.21,2.77])}
DEPS={p.name:p for p in (H.parent/'forward-r23/r23.py',H.parent/'forward-r30/r30.py',CFG,REPO/'research/context/identifier_source.py')}
DEPS.update({p.name:p for p in (REPO/'src/robot_arm_rl').glob('*.py')})
def freeze():
 rng=np.random.default_rng(2026123201)
 with (H/'cases.csv').open('x') as f:
  w=csv.writer(f);w.writerow('case start m1 m2 b1 b2 o1 o2'.split())
  for g in 'BCD':
   for j in range(6):
    m=np.ones(2) if g=='C' else 1+rng.uniform(.065,.265,2)*np.array([1,-1])*(-1)**j
    b=np.full(2,.05) if g=='B' else rng.uniform(.020,.087,2)
    for k in (1,2):w.writerow([f'{g}{j+1}',k,*m,*b,*rng.uniform(-1.9,1.9,2)])
 prior=[H.parent/'r23-recovery'/f'R{x}-frozen-cases.csv' for x in (21,22)]
 prior += [H.parent/f'forward-r{r}'/f'{x}-cases.csv' for r in (23,26,29,30) for x in ('validation','confirmation')]
 prior += [H.parent/f'r{r}'/'run'/f'{x}.csv' for r in (25,28,31) for x in ('tune','screen')]
 u=physical_set(rows(H/'cases.csv')); assert len(u)==18
 for p in prior: assert not u&physical_set(rows(p)),p
 for r in REFS.values():
  q,v,_=np.array([r.at(t) for t in np.linspace(0,4,4001)]).transpose(1,0,2)
  assert abs(q).max()<np.pi and abs(v).max()<8
 a={p.name:digest(p) for p in [H/'cases.csv',H/'R32_PROTOCOL.md',H/'r32.py',H/'audit.py',H/'plot.py']}
 a['deps']={k:digest(p) for k,p in DEPS.items()}
 a['past_cases']={str(p.relative_to(H.parent)):digest(p) for p in prior}
 (H/'freeze.json').write_text(json.dumps(a,indent=2)+'\n')
def integrity():
 a=json.loads((H/'freeze.json').read_text())
 assert all(digest(H/k)==v for k,v in a.items() if isinstance(v,str))
 assert {k:digest(p) for k,p in DEPS.items()}==a['deps']
def reg(z):
 x=np.array([coeff(a[:2],a[2:]) for a in z])
 return x[-1,0]-x[0,0]+.02*(x[1:-1,1].sum(axis=0)+(x[0,1]+x[-1,1])*.5)
def replay(route):
 integrity(); r=REFS[route]; cases=rows(H/'cases.csv')
 with gzip.open(H/f'raw-{route}.csv.gz','wt',newline='') as f:
  w=csv.writer(f); w.writerow('route noise case start step t end_t term trunc em1 em2 eb1 eb2 q1 q2 v1 v2 qm1 qm2 vm1 vm2 u1 u2 err1 err2'.split())
  for n in NOISES:
   e=Measured(n)
   ct=load_controller(CFG,e.nominal); ct2=load_controller(CFG,e.nominal); nom=load_controller(CFG,e.nominal)
   for s in cases:
    e.noise_seed=int.from_bytes(hashlib.sha256(f'R32:{route}:{s["case"]}:{s["start"]}'.encode()).digest()[:8],'little')
    p=[float(s[k]) for k in NAMES]; o=[float(s[k]) for k in ('o1','o2')]
    e.reset(options={'reference':r,'physical_params':params(p),'start_offset_deg':o}); gram=np.zeros((4,4))
    for k in range(200):
     t=e.time_s; est=e.history.latest.copy(); measured=e.measured.copy()
     target=r.at(t)
     u=r30_control(e,target,nom,ct,'adaptive',measured[2:])[0]
     oracle_free_reference=r23_control(e,target,nom,ct2,'adaptive')
     assert np.array_equal(u,oracle_free_reference)
     state=e.state
     _,_,term,trunc,info=e.step(u)
     if (k+1)%5==0:
      A=reg(e.history.states[-6:])*SCALE; gram+=A.T@A
      np.testing.assert_array_equal(e.history.gram,gram)
     w.writerow([route,n,s['case'],s['start'],k,t,e.time_s,int(term),int(trunc),*est,*state,*measured,*info['torque_nm'],*np.rad2deg(info['q_error_rad'])])
     if term or trunc: break
    w.writerow([route,n,s['case'],s['start'],k+1,e.time_s,e.time_s,int(term),int(trunc),*e.history.latest,*e.state,*e.measured,0,0,*np.rad2deg(info['q_error_rad'])])
   print(route,n, len(cases),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='freeze':freeze()
 elif sys.argv[1]=='replay':replay(sys.argv[2])
