"""Recompute R73 detector channels from independent physical coefficients and audit every episode."""
import gzip,json
from pathlib import Path
import numpy as np
from robot_arm_rl.dynamics import PhysicalParams,model_terms,rk4_step
import r49,r50,r58,r73
P=Path(__file__).parent;D=P/'run'
def js(p):return json.loads(Path(p).read_text())
L=js(D/'lock.json')
assert all(r49.sha(P.parent/p)==v for p,v in L['sha'].items())
assert js(D/'preflight.json')=={'unchanged_DOB_native_steps':400,'exact_prefix_causality_fixtures':2,'prospective_cases':{'cal':96,'test':96}}
a={c['test_seed'] for c in L['splits']['cal']};b={c['test_seed'] for c in L['splits']['test']};old={c['test_seed'] for c in js(P.parent/'r72/run/lock.json')['cases']}
assert len(a)==len(b)==96 and not a&b and not (a|b)&old
O=js(D/'threshold-contract.json')
assert r49.sha(D/'lock.json')==O['lock_sha'] and r49.sha(D/'cal-features.json')==O['cal_features_sha'] and r49.sha(D/'cal-raw.jsonl.gz')==O['cal_raw_sha']
cap=np.array([1.2,.60]);limit=np.array([20.,8.])
def eq(a,b,t=1e-9):np.testing.assert_allclose(a,b,rtol=0,atol=t)
def coeff(y):
 # Independent analytic linear basis from the plant Lagrangian: Mv and C+G+B-Mdot*v.
 q1,q2,v1,v2=np.asarray(y).T
 s=np.sin(q2);c=np.cos(q2);ca=np.cos(q1);cb=np.cos(q1+q2)
 mom=[];non=[]
 for m1,m2,b1,b2,tip in np.eye(5):
  j=m2/12+tip/4; a=m2/8+tip/4; M12=j+a*c;M11=m1/12+(m2+tip)/4+j+2*a*c
  mom.append(np.c_[M11*v1+M12*v2,M12*v1+j*v2])
  g2=9.81*(.25*m2+.5*tip)*cb;g1=9.81*(.25*m1+.5*(m2+tip))*ca+g2
  non.append(np.c_[g1+b1*v1,g2+b2*v2+a*s*v1*(v1+v2)])
 return np.stack(mom,axis=-1),np.stack(non,axis=-1)
def macro(y,u):
 M,V=coeff(y);A=[];U=[];speed=[]
 for k in range(5,len(y),5):
  A.append((M[k]-M[k-5])/.10+(.5*(V[k]+V[k-5])+V[k-4:k].sum(axis=0))/5)
  U.append(u[k-5:k].sum(axis=0)/5)
  speed.append(np.sqrt(np.sum(y[k-4:k+1,2:]**2,axis=0)/5))
 return np.array(A),np.array(U),np.array(speed)
def stats(A,U,sigma):
 X=(A/sigma[None,:,None]).reshape(-1,5);Z=(U/sigma[None,:]).ravel();N=X[:,[0,1,4]]
 nn=np.linalg.pinv(N,rcond=max(1e-8,1e-10/np.linalg.norm(N,2)))
 F=X[:,[2,3]]-N@(nn@X[:,[2,3]]);Y=Z-N@(nn@Z)
 sing=np.linalg.svd(F,compute_uv=False)
 G=F.T@F+2*np.eye(2);IV=np.linalg.inv(G)
 return IV@(F.T@Y+.1),np.diag(IV),float(sing[-1]),float(sing[0]/max(1e-12,sing[-1]))
def audit_features(raw,sc):
 ca,cu,_=macro(np.asarray(raw['cal_y']),np.asarray(raw['cal_u']))
 X=ca.reshape(-1,5);U=cu.ravel()
 th=np.linalg.solve(X.T@X+np.diag([.01,.01,.04,.04,.02]),X.T@U+[.01,.01,.002,.002,0.])
 E=cu-ca@th
 sig=np.maximum([.015,.010],1.4826*np.median(abs(E-np.median(E,axis=0)),axis=0))
 b0,iv0,sm0,d0=stats(ca,cu,sig)
 eq(th,sc['cal']['theta']);eq(sig,sc['cal']['sigma']);eq(b0,sc['cal']['baseline']);eq(iv0,sc['cal']['baseline_var']);eq(sm0,sc['cal']['sv']);eq(d0,sc['cal']['cond'],1e-7)
 A,U,S=macro(np.asarray(raw['y']),np.asarray(raw['u']))
 Z=(U-A@th)/sig;N=0.
 tt=sc['features'];assert len(tt)==len(A)
 for j,r in enumerate(tt):
  k=5*(j+1);assert r['k']==k and r['info']==bool(np.all(S[j]>=.18))
  if k<50:assert all(r[x] is None for x in ('norm','signed','delta','sv','cond'));continue
  N=max(0.,N+np.linalg.norm(Z[j-2:j+1].mean(axis=0)-Z[j-9:j-2].mean(axis=0))-.75)
  eq(N,r['norm'],2e-7)
  bb,iv,sm,c=stats(A[j-7:j+1],U[j-7:j+1],sig)
  eq(sm,r['sv']);eq(c,r['cond'],1e-6)
  ok=np.all(np.sqrt(np.mean(S[j-7:j+1]**2,axis=0))>=.18) and sm>=5 and c<=20 and sm0>=5 and d0<=20
  if ok:
   eq(bb-b0,r['delta']);eq(np.min(-(bb-b0)/np.sqrt(iv+iv0)),r['signed'])
  else:assert r['signed'] is None and r['delta'] is None
 return len(tt)
def direct_alarm(features,m,t):
 if t is None:return None
 for a,b in zip(features,features[1:]):
  p,q=a[m],b[m]
  if p is not None and q is not None and min(p,q)>=t:return b['k']
 return None
def judge(c,f,m,t):
 inf=next((x['k'] for x in f if x['k']>c['event_step'] and x['info']),None)
 a=direct_alarm(f,m,t)
 timely=inf is not None and a is not None and inf<=a<=inf+40
 z=next((x['delta'] for x in f if inf is not None and inf+20<=x['k']<=inf+40 and x['delta'] is not None),None)
 return dict(alarm=a,first_information=inf,delay=(a-inf)*.02 if timely else None,timed=timely,premature=a is not None and (inf is None or a<inf),
  pre_event=a is not None and a<=c['event_step'],sign_correct=bool(z is not None and all(x<0. for x in z)),sign_available=z is not None,
  eligible=sum(x[m] is not None for x in f),alarm_any=a is not None)
def threshold_check(cal):
 for m,gg in L['thresholds'].items():
  z=[]
  for t in gg:
   p={g:[] for g in r73.CLASSES}
   for r in cal:p[r['case']['plant']].append(judge(r['case'],r['features'],m,t))
   neg={a:np.mean([v['alarm_any'] for v in p[a]]) for a in r73.NEG};prem=np.mean([v['premature'] for v in p['viscDown']])
   hit=[r['delay'] for r in p['viscDown'] if r['timed']]
   valid=all(neg[g]<=L['false_alarm_limits'][g] for g in neg) and prem<=L['false_alarm_limits']['premature']
   z.append(dict(threshold=t,valid=bool(valid),negative={k:float(v)for k,v in neg.items()},premature=float(prem),hits=len(hit),median=float(np.median(hit)) if hit else None,n=len(p['viscDown'])))
  assert z==O['calibration'][m]['grid']
  chosen=sorted((r for r in z if r['valid']),key=lambda r:(-r['hits'],r['median'] if r['median'] is not None else float('inf'),-(float('inf') if r['threshold'] is None else r['threshold'])))[0]
  assert chosen==O['calibration'][m]['selected'] and chosen['threshold']==O['selected'][m]
def act_check(c,raw):
 tr=raw['trace']; cal=raw['cal_trace'];y=np.array(raw['y']); u=np.array(raw['u']);x=np.array(raw['init'])
 tape=r49.tape(c['test_seed'],c['noise'])
 eq(y,np.r_[np.array([x]),[r['z'] for r in tr]]+tape[:len(tr)+1])
 eq(u,[r['u'] for r in tr]); eq(raw['cal_u'],[r['u'] for r in cal])
 cnoise=r49.tape(c['cal_seed'],c['noise'])
 from r54 import start,Ref,CALS
 ca0=start(c,Ref(CALS['Standard']))
 eq(raw['cal_y'],np.r_[np.array([ca0]),[r['z'] for r in cal]]+cnoise[:len(cal)+1])
 h=r49.Memory(y[0]);h.latest[:2]=cal[-1]['post'][:2];s=r50.Scalar(h)
 ref=r58.ref_of(c['route']);moms,offs=coeff(y);n=0
 for k,r in enumerate(tr):
  p=s.physical();q,dq,ddq=ref.at(k*.02);M,C,G,B=model_terms(y[k,:2],y[k,2:],p);base=M@(ddq+64*(q-y[k,:2])+16*(dq-y[k,2:]))+C+G+B
  miss=np.zeros(2)
  if k>=5:
   co=moms[k]-moms[k-5]+.02*(.5*(offs[k]+offs[k-5])+offs[k-4:k].sum(axis=0))
   miss=(.02*u[k-5:k].sum(axis=0)-co@np.array([p.m1,p.m2,p.b1,p.b2,p.mp]))/.10
  eq(miss,r['observed_missing'])
  req=.60*miss;anc=np.clip(base,-limit,limit); v=np.abs(req); hr=np.where(req>=0,limit-anc,limit+anc)
  fac=min(1.,*np.divide(np.minimum(cap,hr),v,out=np.ones(2),where=v>0));qcmd=anc+fac*req
  eq(base,r['base']);eq(qcmd,r['raw']);eq(u[k],np.clip(qcmd/limit,-1.,1.)*limit);s.push(u[k],y[k+1]);eq(s.latest,r['post'])
  if k in (0,1,20,50,100,150,199,c['event_step']-1,c['event_step'],c['event_step']+1) or r['term']:
   post=k>=c['event_step'];tp=PhysicalParams(.5,.5,*c['nuisance'][:2],*(c['fr_after'] if post else c['nuisance'][2:]),9.81,c['after'] if post else c['before'])
   zz=np.asarray(r['z_pre'])
   for _ in range(round(r['dt']/.002)):zz=rk4_step(zz,u[k],tp,.002)
   eq(zz,r['z']);n+=1
 return n
def main():
 cal=js(D/'cal-features.json');test=js(D/'scores.json')
 assert len(cal)==len(test)==96
 threshold_check(cal);nk=ns=rb=0
 for sp,scores in [('cal',cal),('test',test)]:
  idx={c['id']:c for c in L['splits'][sp]};lookup={r['case']['id']:r for r in scores};seen=set()
  for line in gzip.open(D/f'{sp}-raw.jsonl.gz','rt'):
   raw=json.loads(line);i=raw['case_id'];assert i not in seen;seen.add(i);c=idx[i];r=lookup[i];assert c==r['case']
   nk+=audit_features(raw,r);rb+=act_check(c,raw);ns+=len(raw['trace'])
   if sp=='test':
    for m,t in O['selected'].items():assert judge(c,r['features'],m,t)==r['judgment'][m]
   if len(seen)%24==0:print('AUDIT',sp,len(seen),flush=True)
  assert len(seen)==96
 print('VERIFIED',192,'passive unchanged-controller runs,',nk,'causal knots,',ns,'native decisions,',rb,'physical substep cross-check points, threshold selection and all sealed outcomes')
if __name__=='__main__':main()
