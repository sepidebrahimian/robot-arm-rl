import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys,json,csv,gzip,hashlib
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'forward-r32'))
import r32 as r
sys.path.insert(0,str(H.parent/'forward-r33'))
from r33 import offline,check_normalization
import r33 as old
from r32 import params,rows,digest,physical_set,Multi,PeriodicReference,NOISES,NAMES,NOM,SCALE,reg
from identifier_source import LO,HI
REFS={'periodic':PeriodicReference([-52.6,72.4],[-20.8,32.1],4.18),
      'harmonic':Multi([-46.2,62.9],[[13.1,-13.7],[3.3,4.7]],[1.53,2.39])}
RIDGE=np.diag([.0002,.0002,.00006,.00006])
DEPS={'r33.py':Path(old.__file__),'r32.py':Path(r.__file__),**r.DEPS}
def freeze():
 rng=np.random.default_rng(2026123401)
 with (H/'cases.csv').open('x') as f:
  w=csv.writer(f);w.writerow('case start m1 m2 b1 b2 o1 o2'.split())
  for g in 'BCD':
   for j in range(6):
    m=np.ones(2) if g=='C' else 1+rng.uniform(.065,.265,2)*np.array([1,-1])*(-1)**j
    b=np.full(2,.05) if g=='B' else rng.uniform(.020,.087,2)
    for k in (1,2):w.writerow([f'{g}{j+1}',k,*m,*b,*rng.uniform(-1.9,1.9,2)])
 p=[H.parent/f'forward-r{j}/cases.csv' for j in (32,33)]
 p += [H.parent/'r23-recovery'/f'R{x}-frozen-cases.csv' for x in (21,22)]
 p += [H.parent/f'forward-r{r}'/f'{x}-cases.csv' for r in (23,26,29,30) for x in ('validation','confirmation')]
 p += [H.parent/f'r{r}'/'run'/f'{x}.csv' for r in (25,28,31) for x in ('tune','screen')]
 u=physical_set(rows(H/'cases.csv')); assert len(u)==18
 for x in p: assert not u&physical_set(rows(x)),x
 for route in REFS.values():
  q,v,_=np.array([route.at(t) for t in np.linspace(0,4,4001)]).transpose(1,0,2)
  assert abs(q).max()<np.pi and abs(v).max()<8
 a={n:digest(H/n) for n in ('r34.py','audit_r34.py','cases.csv','R34_PROTOCOL.md')}
 a['deps']={k:digest(f) for k,f in DEPS.items()}
 a['past_cases']={str(x.relative_to(H.parent)):digest(x) for x in p}
 (H/'freeze.json').write_text(json.dumps(a,indent=2)+'\n')
def integrity():
 a=json.loads((H/'freeze.json').read_text())
 assert all(digest(H/k)==v for k,v in a.items() if isinstance(v,str))
 assert {k:digest(f) for k,f in DEPS.items()}==a['deps']
def replay(route):
 integrity()
 # Reuse R32's exact capture algorithm, with distinct frozen cases/references and
 # RNG namespace substituted below. Unchanged control actions, not R33 arms.
 # Independent CSV replay auditor tests identity against History.
 target=REFS[route]; cases=rows(H/'cases.csv')
 with gzip.open(H/f'raw-{route}.csv.gz','wt',newline='') as f:
  w=csv.writer(f);w.writerow('route noise case start step t end_t term trunc em1 em2 eb1 eb2 q1 q2 v1 v2 qm1 qm2 vm1 vm2 u1 u2 err1 err2'.split())
  for n in NOISES:
   e=r.Measured(n);ct=r.load_controller(r.CFG,e.nominal);ct2=r.load_controller(r.CFG,e.nominal);nom=r.load_controller(r.CFG,e.nominal)
   for s in cases:
    e.noise_seed=int.from_bytes(hashlib.sha256(f'R34:{route}:{s["case"]}:{s["start"]}'.encode()).digest()[:8],'little')
    p=[float(s[k]) for k in NAMES];o=[float(s[k]) for k in ('o1','o2')]
    e.reset(options={'reference':target,'physical_params':params(p),'start_offset_deg':o})
    for k in range(200):
     t=e.time_s; est=e.history.latest.copy(); measured=e.measured.copy()
     u=r.r30_control(e,target.at(t),nom,ct,'adaptive',measured[2:])[0]
     assert np.array_equal(u,r.r23_control(e,target.at(t),nom,ct2,'adaptive'))
     z=e.state
     _,_,term,trunc,info=e.step(u)
     w.writerow([route,n,s['case'],s['start'],k,t,e.time_s,int(term),int(trunc),*est,*z,*measured,*info['torque_nm'],*np.rad2deg(info['q_error_rad'])])
     if term or trunc: break
    w.writerow([route,n,s['case'],s['start'],k+1,e.time_s,e.time_s,int(term),int(trunc),*e.history.latest,*e.state,*e.measured,0,0,*np.rad2deg(info['q_error_rad'])])
   print(route,n,len(cases),flush=True)
def hybrid(x,y):
 assert x.shape==y.shape
 z=x.copy(); z[10:,:2]=y[10:,:2]
 return z
if __name__=='__main__':
 if sys.argv[1]=='freeze':freeze()
 elif sys.argv[1]=='checks':integrity();check_normalization();print('constant-regressor equivalence; 16 exact causal-prefix assertions PASS')
 elif sys.argv[1]=='replay':replay(sys.argv[2])
