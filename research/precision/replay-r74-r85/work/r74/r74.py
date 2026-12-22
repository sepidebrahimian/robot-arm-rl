import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import ast,gzip,json,sys,types,zipfile,collections
from pathlib import Path
import numpy as np
P=Path(__file__).parent
Z=zipfile.ZipFile(P/'input/contract.zip')
g=dict(np=np)
def exact(path,names):
 s=Z.read(path).decode(); a=ast.parse(s)
 for n in a.body:
  if isinstance(n,ast.FunctionDef) and n.name in names or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in n.targets):
   exec(compile(ast.Module(body=[n],type_ignores=[]),path,'exec'),g)
exact('r44a-restored/identifier_source.py',{'coeff'})
exact('r44a-restored/r44.py',{'coeff5'})
g['r44']=types.SimpleNamespace(coeff5=g['coeff5'])
exact('r73/r73.py',set('DT W NGRID SGRID PGRID CLASSES NEG GATES obs_blocks residualized calibrate_detector detector determine_alarm judge select'.split()))
original=g['residualized']; block=g['obs_blocks']; detect=g['detector']; cal=g['calibrate_detector']
R=np.zeros(2); Wcache={}
def gls(A,U,sigma):
 if not np.any(R):return original(A,U,sigma)
 n=len(A)
 key=(n,*R)
 if key not in Wcache:
  K=np.eye(n,k=1)+np.eye(n,k=-1)
  Wcache[key]=[np.linalg.solve(np.linalg.cholesky(np.eye(n)+r*K),np.eye(n)) for r in R]
 X=np.stack([m@A[:,j,:]/sigma[j] for j,m in enumerate(Wcache[key])],axis=1).reshape(-1,5)
 Y=np.stack([m@U[:,j]/sigma[j] for j,m in enumerate(Wcache[key])],axis=1).ravel()
 N=X[:,[0,1,4]];F=X[:,[2,3]]
 uu,sv,_=np.linalg.svd(N,full_matrices=False)
 Z=uu[:,sv>max(1e-10,1e-8*sv[0])]
 F=F-Z@(Z.T@F); Y=Y-Z@(Z.T@Y)
 singular=np.linalg.svd(F,compute_uv=False)
 G=F.T@F+2.*np.eye(2); fit=np.linalg.solve(G,F.T@Y+2.*np.array([.05,.05]))
 return fit,np.diag(np.linalg.inv(G)),float(singular[-1]),float(singular[0]/max(singular[-1],1e-12))
def inputs(r):return [np.asarray(r[k]) for k in ('y','u','cal_y','cal_u')]
def run():
 global R
 raw=[json.loads(l) for l in gzip.GzipFile(fileobj=Z.open('r73/run/cal-raw.jsonl.gz'))]
 ar=json.loads(Z.read('r73/run/cal-features.json'))
 assert len(raw)==len(ar)==96
 byid={r['case']['id']:r for r in ar}; obs=[]; ps=[]
 for r in raw:
  y,u,q,v=inputs(r); f,b=detect(y,u,q,v); rec=byid[r['case_id']]
  assert f==rec['features'] and b==rec['cal']; assert rec['complete'] and rec['cal_complete']
  theta,sig,*_=cal(q,v); A,U,_=block(q,v); E=U-A@theta
  e=np.clip((E-np.median(E,axis=0))/sig,-3,3)
  a,c=e[:-1],e[1:]
  ps.append([np.sum(a*c,axis=0),.5*np.sum(a*a+c*c,axis=0)])
  obs.append((y,u,q,v,rec))
 g['residualized']=gls
 assert all(detect(y,u,q,v)==(rec['features'],rec['cal']) for y,u,q,v,rec in obs)
 ps=np.array(ps); f=lambda z:z[0]/z[1]
 rho=f(ps.sum(axis=0)); R=np.clip(.90*rho,-.48,.48)
 boot=np.random.default_rng(740891).integers(0,96,(2000,96))
 z=ps[boot].sum(axis=1); ci=np.percentile(z[:,0]/z[:,1],[2.5,97.5],axis=0)
 alt=[]
 for y,u,q,v,rec in obs:
  f,b=detect(y,u,q,v)
  assert b['sigma']==rec['cal']['sigma']
  for k in (50,105,155): assert detect(y[:k+1],u[:k],q,v)[0]==f[:k//5]
  assert all(x['norm']==z['norm'] and x['info']==z['info'] for x,z in zip(f,rec['features']))
  alt.append(dict(rec,features=f,cal=b))
 out=dict(empirical=rho.tolist(),ci=ci.tolist(),rho=R.tolist(),selected={},groups={},grid={},fixtures={'exact':96,'prefix':288,'episodes':96})
 for name,rows in [('diagonal',ar),('gls',alt)]:
  sel=g['select'](rows)['signed']; t=sel['selected']['threshold'];out['selected'][name]=sel['selected'];out['grid'][name]=sel['grid']
  gr=collections.defaultdict(list)
  for r in rows:
   c,tr=r['case'],r['features']; j=g['judge'](c,tr,{'signed':t})['signed']
   n=j['first_information']; w=[x for x in tr if n is not None and n<=x['k']<=n+40 and x['sv'] is not None]
   j.update(window_elig=any(x['signed'] is not None for x in w),smax=max((x['sv'] for x in w),default=None))
   for key in ((c['plant'],),(c['plant'],c['noise']),(c['plant'],c['tier']),(c['plant'],c['noise'],c['tier'])):gr['/'.join(key)].append(j)
  out['groups'][name]={key:dict(n=len(rr),information=sum(v['first_information'] is not None for v in rr),smin_med=float(np.median([v['smax'] for v in rr if v['smax'] is not None])) if any(v['smax'] is not None for v in rr) else None,delays=[v['delay'] for v in rr if v['timed']],**{k:sum(v[k] for v in rr) for k in ('timed','premature','pre_event','sign_available','sign_correct','alarm_any','window_elig')}) for key,rr in gr.items()}
 (P/'R74-selection.json').write_text(json.dumps(out,indent=2))
 with gzip.open(P/'R74-cal-GLS-features.json.gz','wt') as f:json.dump(alt,f)
if __name__=='__main__':run()
