"""Independent R60 arithmetic, causal/noise assertions, trace/metric completeness."""
from pathlib import Path
import gzip,json,hashlib
import numpy as np
P=Path(__file__).parent;D=P/'run'
def js(p):return json.loads(Path(p).read_text())
L=js(D/'lock.json');limit=np.array([20.,8.])
assert all(hashlib.sha256((P.parent/f).read_bytes()).hexdigest()==v for f,v in L['sha'].items())
assert js(D/'preflight.json')=={'0-rest':200,'0-moving':200,'2-rest':200,'2-moving':200,'age1':200}
assert tuple(len(L['splits'][q]) for q in ('train','val','test'))==(96,48,48)
definition={c['id']:c for c in L['splits']['test']}
fits=js(D/'test-fits.json')
assert len(fits)==48 and all(x['complete'] for x in fits.values())
out=[z for p in range(8) for z in js(D/f'scores-{p}.json')]
def key(o):return (o['id'],o['name'],o['age'])
lookup={key(r):r for r in out};assert len(lookup)==len(out)==1632
def inertia(q2, m1, m2, payload):
 # Uniform links both .50 m: I_cm + m L²/4 = m/12 ; independent analytic expression.
 j2=m2/12+payload/4
 a=(m2/8+payload/4)*np.cos(q2)
 out=np.zeros((len(q2),2,2))
 out[:,0,0]=m1/12+(m2+payload)/4+j2+2*a;out[:,0,1]=out[:,1,0]=j2+a;out[:,1,1]=j2
 return out
def solve(a,b):return np.linalg.solve(a,b[:,:,None])[:,:,0]
def close(a,b,tol=1e-10):assert np.allclose(a,b,rtol=0,atol=tol),(a,b)
done=set();decisions=0
from stable_baselines3 import DDPG
import torch
torch.set_num_threads(1)
actor_models={}
for seed in L['seeds']:
 for arm in ('blind','aware'):
  lab=f'{seed}-{arm}'; folder=D/lab; selected=js(folder/'selected.json')
  f=folder/f"{selected['step']}.zip"
  assert hashlib.sha256(f.read_bytes()).hexdigest()==selected['sha']
  actor_models[lab]=DDPG.load(f,device='cpu')
actor_decisions=0

from itertools import chain
files=[D/f'raw-{p}.jsonl.gz' for p in range(8)]
def read_lines(f):
 with gzip.open(f,'rt') as z:yield from z
for ln in chain.from_iterable(map(read_lines,files)):
 r=json.loads(ln);k=key(r);assert k not in done;done.add(k);s=lookup[k];c=definition[k[0]];t=r['tr'];steps=len(t);decisions+=steps;mode=r['mode'];assert mode==s['mode']
 def field(f):return np.array([a[f] for a in t])
 z=field('z_pre'); ep=field('measured_error2'); eb=field('integral_before'); ea=field('integral_after')
 delta=field('delta');req=field('request');alpha=field('scale');raw=field('raw');base=field('base');u=field('u')
 d=c['event_step']; ev=r['ev']; assert bool(ev)==bool(d<steps)
 if ev:
  assert ev['before']==c['before'] and ev['after']==c['after'] and ev['k']==d and ev['z']==t[d]['z_pre']
  assert (np.linalg.norm(ev['ref_qdot'])==0. if c['motion']=='rest' else np.linalg.norm(ev['ref_qdot'])>=.20)
  close(s['score']['event_ref_speed'],np.linalg.norm(ev['ref_qdot']))
  close(s['score']['event_actual_speed'],np.linalg.norm(ev['z'][2:]))
 close(z[0],r['x']);close(z[1:],field('z')[:-1])
 nh=np.random.default_rng(c['test_seed']).normal(size=(201,4))*({'mild':[.0005,.0005,.005,.005],'stress':[.002,.002,.025,.025]}[c['noise']])
 available=z+nh[:steps];lag=r['age'];assert lag in (0,2); obs_index=np.maximum(0,np.arange(steps)-lag); rec=np.arange(steps)-lag
 assert np.array_equal(obs_index,field('obs_i'));assert np.array_equal(rec,field('est_i'))
 Y=available[obs_index].copy();close(Y,field('raw_sample'))
 F=field('features');assert F.shape==(steps,13)
 close(F[:,-1],(np.arange(steps)-obs_index)/2 if r['name'].endswith('-aware') else 0.)
 close(F[:,9],np.clip(base[:,1]/8,-10,10),1e-6)
 close(F[:,10],np.clip(np.r_[0.,u[:-1,1]]/8,-10,10),1e-6)
 close(F[:,11],np.clip(eb/.20,-10,10),1e-6)
 if r['name'] in actor_models:
  a=actor_models[r['name']].predict(F.astype(np.float32),deterministic=True)[0][:,0]
  aa=.60*np.clip(a,-1.,1.)
  close(aa,delta,3e-6)
  actor_decisions+=steps

 Y[:,:2]+=(np.arange(steps)-obs_index)[:,None]*.02*Y[:,2:]
 close(Y[:,:2],field('q_meas'));close(Y,field('pred'))
 
 for h in range(steps):
  if rec[h]<0:assert t[h]['est_u'] is None
  else:close(t[h]['est_u'],u[rec[h]],1e-14)

 post=field('post'); links=fits[c['id']]['fit'];close(post[:,:2],np.repeat([links],steps,axis=0));assert np.all(post[:lag,4]==0.)
 tip=np.r_[0.,post[:-1,4]]
 est=inertia(Y[:,1],*links,tip);close(est,field('inertia_hat'))
 true=inertia(z[:,1],*c['nuisance'][:2],np.where(np.arange(steps)<d,c['before'],c['after']))
 desired=solve(est,np.c_[np.zeros(steps),delta]);close(desired,field('a_original_hat'))
 close(u,np.clip(raw,-limit,limit));actual=u-np.clip(base,-limit,limit);close(actual,field('actual'))
 pred=solve(est,actual);close(pred,field('a_delta_hat'));close(solve(true,actual),field('a_delta_true'))
 assert max(abs(delta))<=.60+1e-12
 if mode in ('sym','asym'):
  expected=est[:,:,1]*desired[:,1,None]
  budget=np.array([.60,.60] if mode=='sym' else [1.20,.60])
  close(req,expected)
  a=np.clip(base,-limit,limit);ab=abs(expected)
  ax=np.minimum(1.,np.min(np.divide(budget,ab,out=np.ones_like(ab),where=ab>0),axis=1))
  rx=np.minimum(1.,np.min(np.divide(np.where(expected>=0,limit-a,limit+a),ab,out=np.ones_like(ab),where=ab>0),axis=1))
  close(ax,field('res_limit_scaling'));close(rx,field('headroom_scaling'));close(np.minimum(ax,rx),alpha)
  close(a+alpha[:,None]*expected,raw)
  assert np.all(abs(actual)<=budget+1e-10)
  close(pred[:,0],0.);close(pred[:,1],alpha*desired[:,1])
  aw=actual[:,1]
 else:
  close(req,np.c_[np.zeros(steps),delta]);close(raw,base+req);close(alpha,1.)
  aw=delta
 if mode=='zero':close(delta,0.)
 if mode=='integral':close(delta,np.clip(24*eb,-.60,.60))
 close(eb[1:],ea[:-1]);assert eb[0]==0.
 hold=(((raw[:,1]>=8)|(aw>=.6-1e-10))&(ep>0)) | (((raw[:,1]<=-8)|(aw<=-.6+1e-10))&(ep<0))
 close(np.where(hold,eb,np.clip(eb+.02*ep,-.2,.2)),ea)
 sc=s['score'];assert sc['steps']==steps;assert sc['complete']==(steps==200 and t[-1]['trunc'] and not t[-1]['term'])
 tt=field('t')-d*.02; ang=np.rad2deg(field('q')); good=np.max(abs(ang),axis=1)<=.75+1e-12
 late=(tt>1+1e-9)&(tt<=2.4+1e-9);end=(tt>=2.2-1e-10)&(tt<=2.4+1e-10)
 if np.any(late):close(np.sqrt(np.mean(ang[late]**2,axis=0)),sc['late'])
 close(np.sum(field('dt')[:,None]*u**2,axis=0),sc['effort'])
 assert sc['sustained']==(np.sum(end)==11 and all(good[end]))
 end2=field('t')>=3.80-1e-10
 assert sc['finish_band']==(end2.sum()==11 and all(good[end2]))
 close(sc['torque_rms'],np.sqrt(np.mean(u**2,axis=0)))
 if end2.any():
  close(sc['finish_rms_speed'],np.sqrt(np.mean(field('z')[end2,2:]**2,axis=0)))
  close(sc['finish_rmse'],np.sqrt(np.mean(ang[end2]**2,axis=0)))
 else:assert sc['finish_rms_speed'] is None and sc['finish_rmse'] is None
assert set(lookup)==done
assert actor_decisions==sum(row['score']['steps'] for row in out if row['name'] in actor_models)
print('INDEPENDENT_ACTOR_DECISIONS',actor_decisions,flush=True)
SEEDS=tuple(L['seeds']); B=L['budgets']
validation={}
for seed in SEEDS:
 for arm in ('blind','aware'):
  n=f'{seed}-{arm}';p=D/n
  vs=js(p/'validation.json')
  assert [b['step'] for b in vs]==B
  for b in vs:
   assert hashlib.sha256((p/f"{b['step']}.zip").read_bytes()).hexdigest()==b['sha']
   assert len(b['scores'])==96
   assert b['failed']==sum(not x['score']['complete'] for x in b['scores'])
   y=[x['score'] for x in b['scores'] if not x['plant'].startswith('sham')]
   close(b['obj'],np.mean([(v['late'][1] if v['late'] is not None else 20.)+20*(not v['complete']) for v in y]))
  a=min(vs,key=lambda b:(b['failed'],b['obj'],b['step']))
  assert js(p/'selected.json')=={k:a[k] for k in ('step','failed','obj','sha')}
  validation[n]=[dict(step=b['step'],failed=b['failed'],objective=b['obj'],updates=b['updates'],selected=b['step']==a['step']) for b in vs]
def is_sham(c):return c['plant'].startswith('sham')
arm_names=['zero','integral',*[f'R57-{s}' for s in js(P.parent/'r55/run/lock.json')['seeds']],*[f'{s}-{a}' for s in SEEDS for a in ('blind','aware')]]
def choose(age,tier,names,m):
 return [lookup[c['id'],n,age]['score'] for c in definition.values() if c['tier']==tier and m(c) for n in names]
all_cases=lambda c:True
changed=lambda c:not is_sham(c)
def describe(v):
 assert v
 ok=[a for a in v if a['complete'] and a['late'] is not None]
 return dict(attempted=len(v),complete=sum(x['complete'] for x in v),usable=len(ok),sustained=sum(x['sustained'] for x in v),finish=sum(x['finish_band'] for x in v),
     late=np.mean([x['late'] for x in ok],axis=0).tolist() if ok else None,
     effort=np.mean([x['effort'] for x in ok],axis=0).tolist() if ok else None)
def view(age,tier,ns):
 return dict(all=describe(choose(age,tier,ns,all_cases)),changed=describe(choose(age,tier,ns,changed)),sham=describe(choose(age,tier,ns,is_sham)),
  strata={f'{u}-{n}':describe(choose(age,tier,ns,lambda c:c['plant'].startswith(u) and c['noise']==n)) for u in ('up','dn') for n in ('mild','stress')})
def pair(r,b,tol,rel=None):
 if r['late'] is None or b['late'] is None:return False
 d=np.array(r['late'])-b['late']; return bool(np.all(d<=tol) and (rel is None or d[1]<=-rel*b['late'][1]))
def effort(r,b):
 return r['effort'] is not None and b['effort'] is not None and bool(np.all(np.array(r['effort'])<=1.05*np.array(b['effort'])))
def bands(r,b):
 # Comparator may have one seed while treatment is pooled: compare fractions.
 return all(r[k]/r['attempted']+1e-12>=b[k]/b['attempted'] for k in ('sustained','finish'))
groups={f'{age}-{tier}':{n:view(age,tier,[n]) for n in arm_names}|{a:view(age,tier,[f'{s}-{a}' for s in SEEDS]) for a in ('blind','aware')} for age in (0,2) for tier in ('rest','moving')}
def paired_rows(age,tier,a,b):
 out=[]
 for c in definition.values():
  if c['tier']!=tier or is_sham(c):continue
  x,y=lookup[c['id'],a,age]['score'],lookup[c['id'],b,age]['score']
  if x['complete'] and y['complete'] and x['late'] is not None and y['late'] is not None:out.append((x,y))
 if not out:return dict(count=0,aware=None,blind=None)
 x,y=zip(*out)
 return dict(count=len(out),aware=describe(x),blind=describe(y))
def pooled_pair(rows):
 counts=[v['count'] for v in rows]
 if not min(counts):return dict(count=sum(counts),aware=None,blind=None)
 def comb(k):
  return {f:np.mean([v[k][f] for v in rows],axis=0).tolist() for f in ('late','effort')}
 return dict(count=sum(counts),aware=comb('aware'),blind=comb('blind'))
paired={}
for age in (0,2):
 for tier in ('rest','moving'):
  a=paired[f'{age}-{tier}']={str(s):paired_rows(age,tier,f'{s}-aware',f'{s}-blind') for s in SEEDS}
  a['pooled']=pooled_pair([a[str(s)] for s in SEEDS])
gates={}
for tier in ('rest','moving'):
 g=groups[f'2-{tier}']; nd=groups[f'0-{tier}']; gates[tier]={}
 for s in (*SEEDS,None):
  a,b=(f'{s}-aware',f'{s}-blind') if s is not None else ('aware','blind')
  q=g[a]; r=q['changed']; bp=g[b]['changed']; z=g['zero']; it=g['integral']
  u=nd[a]['changed']; v=nd[b]['changed']
  matched=paired[f'2-{tier}'][str(s) if s is not None else 'pooled']
  px,py=matched['aware'],matched['blind']
  details=dict(complete=q['all']['attempted']==q['all']['complete'],sustained=r['sustained']>=.75*r['attempted'],finish=r['finish']>=.75*r['attempted'],
      baseline_accuracy=all(pair(r,t['changed'],[.10,-.10],.10) for t in (z,it)),baseline_effort=all(effort(r,t['changed']) for t in (z,it)),
      baseline_bands=all(bands(r,t['changed']) for t in (z,it)),
      sham=pair(q['sham'],z['sham'],[.15,.15]) and effort(q['sham'],z['sham']),
      strata=all(pair(q['strata'][k],t['strata'][k],[.10,.10]) for t in (z,it) for k in q['strata']),
      paired=px is not None and pair(px,py,[.10,-.05],.05) and bands(r,bp) and effort(px,py),
      zero_guard=pair(u,v,[.10,.10]) and bands(u,v))
  gates[tier][str(s)]=dict(pass_all=all(details.values()),detail=details)
 gates[tier]['promotion']=sum(gates[tier][str(s)]['pass_all'] for s in SEEDS)>=4 and gates[tier]['None']['pass_all']
with (P/'R62-summary.json').open('w') as f:json.dump(dict(episodes=len(out),completed=sum(x['score']['complete'] for x in out),decisions=decisions,groups=groups,paired=paired,gates=gates,validation=validation),f,indent=2,allow_nan=False)
print('AUDITED',len(out),decisions,'gates',gates,flush=True)
