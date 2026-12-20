"""R64 paired age-tier screens and reproducible plots; never pool age or motion."""
import csv,json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
D=P/'run'
A=(0,1,2)
SEEDS=(55101,55202,55303,55404,55505)
J=('rest','moving')
CATS=('zero','integral',*SEEDS,'pooled')
def write_json(p,k):p.write_text(json.dumps(k,indent=2,allow_nan=False)+'\n')
def collect():
 rows=json.loads((D/'scores.json').read_text())
 assert len(rows)==1008
 data={(x['case']['id'],x['age'],x['seed'] if x['arm']=='asym' else x['arm']):x['score'] for x in rows}
 cal={x['case']['id']:x['cal']['complete'] for x in rows}
 cases={x['case']['id']:x['case'] for x in rows}
 def keys(cs,s):
  return [(c,a) for c in cs for a in (SEEDS if s=='pooled' else (s,))]
 def scores(cs,age,s,baseline=None):
  ans=[]
  for c,k in keys(cs,s):ans.append((data[c,age,k],data[c,age,baseline] if baseline is not None else None,cal[c]))
  return ans
 def arr(x,k):
  return np.mean([w[k] for w in x],axis=0).tolist() if x else None
 def agg(rr):
  ok=[a for a,_,c in rr if a['complete'] and c]
  return dict(n=len(rr),complete=len(ok),all_physical_complete=sum(a['complete'] for a,_,_ in rr),sustained=sum(a['sustained'] for a in ok),
     finish=sum(a['finish_band'] for a in ok),brief=sum(a['recovery'] is not None for a in ok),early=arr(ok,'early'),
     early_peak=arr(ok,'early_error_peak'),late=arr(ok,'late'),full=arr(ok,'rmse'),effort=arr(ok,'effort'),
     torque_rms=arr(ok,'torque_rms'),peak=np.max([a['peak'] for a in ok],axis=0).tolist() if ok else None,
     near_caps=arr(ok,'near'),finish_speed=arr(ok,'finish_rms_speed'),finish_angle=arr(ok,'finish_rmse'),
     measurement_error=arr(ok,'prediction_q_rmse'),event_actual_speed=arr(ok,'event_actual_speed'),
     event_ref_speed=arr(ok,'event_ref_speed'),failure_reasons={k:sum(not a['complete'] and a['end']==k for a,_,_ in rr) for k in ('angle_limit','speed_limit')})
 def diff(rr):
  ok=[(a,b) for a,b,v in rr if a['complete'] and b['complete'] and v]
  left=[x for x,y in ok];right=[y for x,y in ok]
  if not ok:return dict(attempted=len(rr),paired=0)
  a,b=(np.asarray(arr(l,'late')) for l in (left,right))
  e,f=(np.asarray(arr(l,'effort')) for l in (left,right))
  u,v=(np.asarray(arr(l,'early_peak') if False else arr(l,'early_error_peak')) for l in (left,right))
  return dict(attempted=len(rr),paired=len(ok),actor_late=a.tolist(),baseline_late=b.tolist(),joints=(a-b).tolist(),
     elbow_deg=float(b[1]-a[1]),elbow_rel=float(1-a[1]/b[1]),effort_ratio=(e/f).tolist(),
     early_peak_delta=(u-v).tolist(),sustained_delta=sum(x['sustained'] for x in left)-sum(x['sustained'] for x in right),
     finish_delta=sum(x['finish_band'] for x in left)-sum(x['finish_band'] for x in right))
 summary={}
 for tier in J:
  cases_t={c:v for c,v in cases.items() if v['tier']==tier}
  chg=[c for c,v in cases_t.items() if v['before']!=v['after']]
  sham=[c for c,v in cases_t.items() if v['before']==v['after']]
  bins={f'{g}/{n}':[c for c in chg if cases[c]['noise']==n and cases[c]['plant'].startswith(g)] for g in ('up','dn') for n in ('mild','stress')}
  assert len(chg)==16 and len(sham)==8 and all(len(p)==4 for p in bins.values())
  summary[tier]={}
  for age in A:
   changed={str(s):agg(scores(chg,age,s)) for s in CATS};shams={str(s):agg(scores(sham,age,s)) for s in CATS}
   strata={b:{str(s):agg(scores(cc,age,s)) for s in CATS} for b,cc in bins.items()}
   criteria={}
   for s in (*SEEDS,'pooled'):
    v=changed[str(s)]
    gg={};dd={}
    r=v['n']
    gg['absolute_sustained']=v['sustained']*4>=3*r
    gg['absolute_finish']=v['finish']*4>=3*r
    gg['complete_sham']=shams[str(s)]['complete']==shams[str(s)]['n']
    gg['complete_changed']=v['complete']==r
    for b in ('zero','integral'):
     q=dd['changed/'+b]=diff(scores(chg,age,s,b));g=q['paired']==q['attempted']
     gg['elbow/'+b]=bool(g and q['elbow_deg']>=.10 and q['elbow_rel']>=.10)
     gg['shoulder/'+b]=bool(g and q['joints'][0]<=.10)
     gg['effort/'+b]=bool(g and max(q['effort_ratio'])<=1.05)
     gg['relative_sustained/'+b]=bool(g and q['sustained_delta']>=0)
     gg['relative_finish/'+b]=bool(g and q['finish_delta']>=0)
     for label,bcs in bins.items():
      qq=dd[label+'/'+b]=diff(scores(bcs,age,s,b))
      gg[label+'/'+b]=bool(qq['paired']==qq['attempted'] and max(qq['joints'])<=.10)
    q=dd['sham/zero']=diff(scores(sham,age,s,'zero'))
    gg['sham']=bool(q['paired']==q['attempted'] and max(q['joints'])<=.15 and max(q['effort_ratio'])<=1.05)
    criteria[str(s)]=dict(pass_all=all(gg.values()),checks=gg,paired=dd,
                          failed=[k for k,v in gg.items() if not v])
   ns=sum(criteria[str(s)]['pass_all'] for s in SEEDS)
   summary[tier][str(age)]=dict(changed=changed,sham=shams,strata=strata,criteria=criteria,
                                seeds_passed=ns,pooled_passed=criteria['pooled']['pass_all'],
                                passed=bool(ns>=4 and criteria['pooled']['pass_all']))
  age_changes={}
  for low,high in [(0,1),(1,2)]:
   age_changes[f'{low}->{high}']={}
   for s in CATS:
    rr=[(data[c,high,k],data[c,low,k],cal[c]) for c,k in keys(chg,s)]
    q=diff(rr)
    ok=[(a,b) for a,b,v in rr if a['complete'] and b['complete'] and v]
    if ok:q['late_elbow_more_often_worse']=sum(a['late'][1]>b['late'][1] for a,b in ok)
    age_changes[f'{low}->{high}'][str(s)]=q
  summary[tier]['age_changes']=age_changes
 write_json(P/'R64-summary.json',summary)
 with (P/'R64-by-tier.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['tier','age_ms','group','method','attempted','complete','sustained','finish','brief','early_J1_deg','early_J2_deg','early_peak_J1_deg','early_peak_J2_deg','late_J1_deg','late_J2_deg','full_J1_deg','full_J2_deg','J1_effort','J2_effort','J1_near_cap','J2_near_cap','angle_fail','speed_fail'])
  for j in J:
   for age in A:
    v=summary[j][str(age)]
    for g,d in {'changed':v['changed'],'sham':v['sham'],**v['strata']}.items():
     for a,p in d.items():
      w.writerow([j,age*20,g,a,p['n'],p['complete'],p['sustained'],p['finish'],p['brief'],*(p['early'] or [None]*2),*(p['early_peak'] or [None]*2),*(p['late'] or [None]*2),*(p['full'] or [None]*2),*(p['effort'] or [None]*2),*(p['near_caps'] or [None]*2),p['failure_reasons']['angle_limit'],p['failure_reasons']['speed_limit']])
 with (P/'R64-cases.csv').open('w',newline='') as f:
  w=csv.writer(f)
  w.writerow(['id','tier','motion','age_ms','arm','seed','plant','noise','before_kg','after_kg','complete','reason','late_J1_deg','late_J2_deg','early_peak_J1_deg','early_peak_J2_deg','J1_effort','J2_effort','sustained','finish','actual_event_speed','reference_event_speed'])
  for x in rows:
   c=x['case'];v=x['score'];w.writerow([c['id'],c['tier'],c['motion'],x['age']*20,x['arm'],x['seed'],c['plant'],c['noise'],c['before'],c['after'],v['complete'],v['end'],
       *(v['late'] or [None]*2),*(v['early_error_peak'] or [None]*2),*v['effort'],v['sustained'],v['finish_band'],v['event_actual_speed'],v['event_ref_speed']])
 return summary
def figures(summary):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 colors=['#153852','#b56142','#327767'];methods=['zero','integral','pooled']; lab=['Adaptive zero','Integral 24','Frozen R57 pooled']
 fig,axs=plt.subplots(2,3,figsize=(11.8,7.2),layout='constrained')
 for j,tier in enumerate(J):
  for k,key in enumerate(['late','sustained','finish']):
   ax=axs[j,k]
   for i,a in enumerate(methods):
    z=[summary[tier][str(v)]['changed'][a] for v in A]
    y=[x['late'][1] if x['late'] is not None else np.nan for x in z] if key=='late' else [100*x[key]/x['n'] for x in z]
    ax.scatter(np.array(A)*20+(i-1)*1.25,y,color=colors[i],s=28,label=lab[i])
    if key=='late':
     for px,py,v in zip(np.array(A)*20+(i-1)*1.25,y,z):
      if np.isfinite(py) and v['complete']!=v['n']:ax.annotate(f"{v['complete']}/{v['n']}",(px,py),xytext=(2,4),textcoords='offset points',fontsize=7)
   ax.set_xticks(np.array(A)*20);ax.set_xlabel('Known sensor age (ms)');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
   if key!='late':ax.axhline(75,color='#8b9196',ls='--',lw=1);ax.set_ylim(-4,104)
   ax.set_ylabel({'late':'Late elbow RMSE (deg)','sustained':'Sustained / all attempts (%)','finish':'Episode finish / all attempts (%)'}[key])
   if k==0:ax.set_title(tier.capitalize()+' event',loc='left')
 fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside upper center',ncols=3,frameon=False)
 fig.suptitle('R64 — Seven fixed controllers across measured age settings')
 for ext in ('svg','png','pdf'):fig.savefig(P/f'R64-age.{ext}',dpi=180)
 for g,v in summary.items():print(g,[(a,v[str(a)]['seeds_passed'],v[str(a)]['pooled_passed']) for a in A])
if __name__=='__main__':figures(collect())

