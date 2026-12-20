"""Independent R60 arithmetic, causal/noise assertions, trace/metric completeness."""
from pathlib import Path
import gzip,json,hashlib
import numpy as np
P=Path(__file__).parent;D=P/'run'
def js(p):return json.loads(Path(p).read_text())
L=js(D/'lock.json');limit=np.array([20.,8.])
assert all(hashlib.sha256((P.parent/f).read_bytes()).hexdigest()==v for f,v in L['sha'].items())
old=js(P.parent/'r55/run/lock.json')
assert not ({c['test_seed'] for s in old['splits'].values() for c in s}&{c['test_seed'] for c in L['cases']})
prior=js(P.parent/'r56/run/lock.json')
assert not ({c['test_seed'] for c in prior['cases']}&{c['test_seed'] for c in L['cases']})
prev=js(P.parent/'r57/run/lock.json')
assert not ({c['test_seed'] for c in prev['cases']}&{c['test_seed'] for c in L['cases']})
for j in ('r58','r59'):
 prior=js(P.parent/j/'run/lock.json')
 assert not ({c['test_seed'] for c in prior['cases']}&{c['test_seed'] for c in L['cases']})
assert len({c['test_seed'] for c in L['cases']})==24 and len(L['cases'])==48
pairs={}
for c in L['cases']:
 stable={k:v for k,v in c.items() if k not in ('id','tier','motion','event_step')}
 assert pairs.setdefault(c['pair'],stable)==stable
assert len(pairs)==24
assert js(D/'preflight.json')=={'exact_trace_steps':{'guard':600,'stale':600,'native_cv':400},'motion_cases_checked':48,'zero_age_CV_equals_identity':True}
fits=js(D/'fits.json'); out=js(D/'scores.json')
def key(o):return (o.get('id',o.get('case',{}).get('id')),o['arm'],o['seed'],o['interface'])
lookup={key(r):r for r in out};assert len(lookup)==len(out)==1008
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
for ln in gzip.open(D/'traces.jsonl.gz','rt'):
 r=json.loads(ln);k=key(r);assert k not in done;done.add(k);s=lookup[k];c=s['case'];t=r['tr'];steps=len(t);decisions+=steps;mode=k[1]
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
 available=z+nh[:steps];lag=0 if r['interface']=='guard' else 2; obs_index=np.maximum(0,np.arange(steps)-lag); rec=np.arange(steps)-lag
 assert np.array_equal(obs_index,field('obs_i'));assert np.array_equal(rec,field('est_i'))
 Y=available[obs_index].copy();close(Y,field('raw_sample'))
 if r['interface']=='cv':Y[:,:2]+=(np.arange(steps)-obs_index)[:,None]*.02*Y[:,2:]
 close(Y[:,:2],field('q_meas'));close(Y,field('pred'))
 close(s['score']['prediction_q_rmse'],np.sqrt(np.mean(np.rad2deg(Y[:,:2]-z[:,:2])**2,axis=0)))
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
 early=(tt>1e-9)&(tt<=.5+1e-9)
 if np.any(early):close(np.max(abs(ang[early]),axis=0),sc['early_error_peak'])
 else:assert sc['early_error_peak'] is None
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
print('AUDITED',len(done),'episodes',decisions,'native decisions',len(L['checkpoints']),'frozen policies')
