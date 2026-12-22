import os,sys,types
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'r74'))
import r74 as b
from r74 import np,json,gzip
g=b.g
T=.40; H=.02
t=np.arange(21)*H
phi=1-np.cos(2*np.pi*t/T); pd=2*np.pi/T*np.sin(2*np.pi*t/T)
phi[[0,-1]]=pd[[0,-1]]=0
p=t-T/(2*np.pi)*np.sin(2*np.pi*t/T)
wt=np.diff(p)/T
tr=np.r_[.5,np.ones(19),.5]*H/T
def hann(y,u):
 if len(y)!=len(u)+1:raise ValueError('unaligned')
 v=np.asarray([g['coeff5'](x[:2],x[2:]) for x in y])
 k=np.arange(20,len(y),5); idx=k[:,None]-20+np.arange(21)
 return np.einsum('t,wtij->wij',tr*phi,v[idx,1])-np.einsum('t,wtij->wij',tr*pd,v[idx,0]),np.einsum('t,wti->wi',wt,u[idx[:,:-1]])
def mats(A,U):
 X=A.reshape(-1,5); Y=U.ravel()
 th=np.linalg.solve(X.T@X+np.diag([.01,.01,.04,.04,.02]),X.T@Y+np.array([.01,.01,.002,.002,0.]))
 e=U-A@th; e-=np.median(e,axis=0)
 return np.maximum([.015,.010],1.4826*np.median(abs(e),axis=0)),e
def estimate(records):
 z=[]
 for A,U in records:
  sig,e=mats(A,U);e=np.clip(e/sig,-3,3)
  z.append([[np.sum(e[l:]*e[:-l],axis=0),.5*np.sum(e[l:]**2+e[:-l]**2,axis=0)] for l in (1,2,3)])
 s=np.sum(z,axis=0);return s[:,0]/s[:,1]
def setup(r):
 cache={}
 def ls(A,U,sig):
  n=len(A)
  if n not in cache:
   mm=[]
   for rr in r.T:
    K=np.eye(n)
    for lag,x in enumerate(rr,1):K+=.90*x*(np.eye(n,k=lag)+np.eye(n,k=-lag))
    a,V=np.linalg.eigh(K);K=(V*np.maximum(a,.05))@V.T
    d=np.sqrt(K.diagonal());K=K/d[:,None]/d[None,:]
    mm.append(np.linalg.solve(np.linalg.cholesky(K),np.eye(n)))
   cache[n]=mm
  X=np.stack([m@A[:,j,:]/sig[j] for j,m in enumerate(cache[n])],axis=1).reshape(-1,5)
  Y=np.stack([m@U[:,j]/sig[j] for j,m in enumerate(cache[n])],axis=1).ravel()
  N=X[:,[0,1,4]];F=X[:,[2,3]]
  Q,s,_=np.linalg.svd(N,full_matrices=False);Q=Q[:,s>max(1e-10,1e-8*s[0])]
  F-=Q@(Q.T@F);Y-=Q@(Q.T@Y)
  s=np.linalg.svd(F,compute_uv=False); G=F.T@F+2*np.eye(2)
  return np.linalg.solve(G,F.T@Y+.1),np.diag(np.linalg.inv(G)),float(s[-1]),float(s[0]/max(s[-1],1e-12))
 return ls
def traces(y,u,pre,ls,arm):
 A,U,spd=b.block(y,u)
 if arm=='raw': B,V=A,U
 else:B,V=hann(y,u)
 A0,U0=pre
 if arm=='raw':
  sig,b0,var0,s0,d0=U0
 else:
  sig,_=mats(A0,U0);b0,var0,s0,d0=ls(A0,U0,sig)
 out=[[],[]]
 for j,v in enumerate(spd):
  k=5*(j+1); o=dict(k=k,info=bool(np.all(v>=.18)),signed=None,delta=None,sv=None,cond=None)
  z=None
  if k>=50:
   i,n=(j,8) if arm=='raw' else (j-3,5)
   f,var,sm,cond=ls(B[i-n+1:i+1],V[i-n+1:i+1],sig);o.update(sv=sm,cond=cond)
   if np.all(np.sqrt(np.mean(spd[j-7:j+1]**2,axis=0))>=.18) and sm>=5 and cond<=20 and s0>=5 and d0<=20:
    delta=f-b0;z=-delta/np.sqrt(var+var0);o.update(signed=float(min(z)),delta=delta.tolist())
  out[0].append(o);out[1].append(dict(o,signed=float(z[1]) if z is not None else None))
 return out
def run():
 assert abs(wt.sum()-1)<1e-14 and abs(np.sum(tr*phi)-1)<1e-14 and abs(np.sum(tr*pd))<1e-14
 # Linear momentum identity with analytic derivative; numerical integration error under one percent.
 assert abs(-np.sum(tr*pd*t)-1)<.01
 Z=b.Z
 raw=[json.loads(l) for l in gzip.GzipFile(fileobj=Z.open('r73/run/cal-raw.jsonl.gz'))]
 arch={x['case']['id']:x for x in json.load(gzip.open(P.parent/'r74/R74-cal-GLS-features.json.gz','rt'))}
 b.R=np.array(json.load(open(P.parent/'r74/R74-selection.json'))['rho']);g['residualized']=b.gls
 Q=[b.inputs(x) for x in raw]; A0=[hann(q,v) for y,u,q,v in Q];r=estimate(A0); ls=setup(r)
 rows={k:[] for k in ('raw-Both','raw-J2','hann-Both','hann-J2')}
 for rr,(y,u,q,v),hh in zip(raw,Q,A0):
  a=arch[rr['case_id']]; orig=b.cal(q,v); pre=(None,orig[1:])
  for arm,pr,L in [('raw',pre,b.gls),('hann',hh,ls)]:
   fs=traces(y,u,pr,L,arm)
   if arm=='raw':
    assert all(all(x[k]==z[k] for k in x) for x,z in zip(fs[0],a['features']))
   for k in (50,105,155):
    p=traces(y[:k+1],u[:k],pr,L,arm);assert all(p[i]==fs[i][:k//5] for i in range(2))
   for m,f in zip(('Both','J2'),fs):rows[f'{arm}-{m}'].append(dict(case=a['case'],features=f))
 g['PGRID']={'signed':g['SGRID']}
 summary={}
 for a,rs in rows.items():
  sel=g['select'](rs)['signed']; ts=sel['selected']['threshold']; groups={}
  for n in ('all','mild','stress'):
   for t0 in ('all','rest','moving'):
    for c in g['CLASSES']:
     ff=[g['judge'](x['case'],x['features'],{'signed':ts})['signed'] for x in rs if x['case']['plant']==c and n in ('all',x['case']['noise']) and t0 in ('all',x['case']['tier'])]
     signs=[]
     for x in rs:
      cc=x['case']
      if cc['plant']!=c or n not in ('all',cc['noise']) or t0 not in ('all',cc['tier']):continue
      f=x['features'];info=next((k['k'] for k in f if k['k']>cc['event_step'] and k['info']),None)
      s=next((k['delta'] for k in f if info is not None and info+20<=k['k']<=info+40 and k['delta'] is not None),None)
      signs.append(s is not None and s[1]<0)
     groups['/'.join((c,n,t0))]=dict(n=len(ff),j2_correct=sum(signs),**{k:sum(z[k] for z in ff) for k in ('timed','alarm_any','premature','sign_correct','sign_available')})
  summary[a]=dict(**sel,groups=groups)
 eligible=[a for a,s in summary.items() if s['selected']['threshold'] is not None and s['selected']['hits']>=8]
 selection=min(eligible,key=lambda a:(-summary[a]['selected']['hits'],summary[a]['selected']['median'],list(rows).index(a))) if eligible else None
 (P/'R75A-summary.json').write_text(json.dumps(dict(lags=r.tolist(),candidate=selection,audit=dict(episodes=96,raw_exact=96,prefix_checks=1152),arms=summary),indent=2))
 with gzip.open(P/'R75A-features.json.gz','wt') as f:json.dump(rows,f)
if __name__=='__main__':run()
