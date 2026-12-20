"""Independent R50 audit: plant state transitions, past-only param recursions, RMSE and recovery."""
import csv,gzip,json
from pathlib import Path
import numpy as np
from r50 import P,CFG,LIMIT,ARMS as METHODS,FORGET,Ref,freeze
from r49 import save,phys,tape
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.dynamics import rk4_step,PhysicalParams,model_terms
from dataclasses import replace
import r44
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D=P/'run'; lock=json.loads((D/'lock.json').read_text());assert lock==json.loads(json.dumps(freeze()))
cases={c['id']:c for c in lock['cases']}
def key(r):
 return (r['case_id'],r.get('method','calibration'))
records={key(r):r for f in ('calibration.json','tests.json') for r in json.loads((D/f).read_text())}
assert len(records)==144
hist={};seen={}; max_command=0.; max_transition=0.; steps=0;event_rates=[];abs_curves={}
N=np.r_[r44.NOM,0.];S=np.r_[r44.SCALE,.30];L=np.r_[r44.LO,0.];H=np.r_[r44.HIW,1.];REG=np.r_[r44.RIDGE4,.0002]
def update(history,measured,u,lam,fixed=None):
 gram,rhs,prior,zs,us=history
 zs.append(measured);us.append(u)
 if len(us)%5==0:
  rows=[r44.coeff5(x[:2],x[2:]) for x in zs[-6:]]
  X=(rows[-1][0]-rows[0][0]+.02*(sum((v[1] for v in rows[1:-1]))+.5*(rows[0][1]+rows[-1][1])))*S
  target=.02*np.sum(us[-5:],axis=0)-(X/S)@N
  gram=lam*gram+X.T@X;rhs=lam*rhs+X.T@target
  if fixed is not None:
   x=(fixed-N[:4])/S[:4]; den=gram[4,4]+REG[4]
   payload=np.clip(N[4]+S[4]*(rhs[4]-gram[4,:4]@x)/den,L[4],H[4])
   prior=np.r_[fixed,payload]
  else:
   M=gram+np.diag(REG);y=np.linalg.solve(M,rhs)
   if y[4]<0:
    y=np.r_[np.linalg.solve(M[:4,:4],rhs[:4]),0.]
   prior=np.clip(N+S*y,L,H)
 return gram,rhs,prior,zs,us
def direction(c):
 return 'no_change' if c['before']==c['after'] else 'increase' if c['after']>c['before'] else 'decrease'
def recalc(rows,reference,start,tau0):
 e=np.rad2deg(np.array([reference.at(r['t'])[0]-np.asarray(r['z'][:2]) for r in rows]))
 q=np.rad2deg(np.array([r['q'] for r in rows]));np.testing.assert_allclose(q,e,atol=1e-12,rtol=0.)
 t=np.array([r['t'] for r in rows])-tau0;u=np.array([r['u'] for r in rows]);dt=np.diff(np.r_[0.,[r['t'] for r in rows]])
 np.testing.assert_allclose(dt,[r['dt'] for r in rows],atol=1e-15,rtol=0.)
 assert np.all(abs(u)<=LIMIT)
 def rm(mask):
  return np.sqrt(np.mean(e[mask]**2,axis=0)).tolist() if np.any(mask) else None
 recovery=None
 for i in range(len(t)):
  if t[i]<.25 or t[i]>2.4:continue
  block=(t>=t[i]-1e-12)&(t<=t[i]+.2+1e-12)
  if t[block][-1]>=t[i]+.2-1e-12 and t[block][-1]<=2.4+1e-12 and np.all(abs(e[block])<=.75+1e-12):
   recovery=float(t[i]);break
 return dict(complete=len(rows)==200 and rows[-1]['trunc'] and not rows[-1]['term'],
             pre=rm(t<=1e-9),early=rm((t>1e-9)&(t<=.5+1e-9)),late=rm((t>1.0+1e-9)&(t<=2.4+1e-9)),
             rmse=rm(np.ones(len(t),dtype=bool)),effort=np.sum(dt[:,None]*u**2,axis=0).tolist(),
             near=np.mean(abs(u)>=.99*LIMIT,axis=0).tolist(),peak=np.max(abs(u),axis=0).tolist(),
             recovery=recovery,recovery_censored=recovery is None,last_tip=rows[-1]['post'][-1],steps=len(rows),end=rows[-1]['end'])

with gzip.open(D/'traces.jsonl.gz','rt') as f:
 for line in f:
  rec=json.loads(line);k=key(rec);assert k not in seen;assert {a:v for a,v in rec.items() if a!='trace'}==records[k]
  rows=rec['trace'];c=cases[rec['case_id']];cal=rec['kind']=='calibration';ref=Ref(cal)
  sensor=tape(c['cal_seed' if cal else 'test_seed'],c['noise'])
  event_time=0. if cal else c['event_step']*.02
  old=rec['metrics'];new=recalc(rows,ref,None,event_time)
  for n,m in new.items():
   if n in ('pre','early','late','rmse','effort','near','peak','last_tip'):
    if m is None:assert old[n] is None
    else:np.testing.assert_allclose(old[n],m,atol=1e-10,rtol=0.)
   else:assert old[n]==m,(k,n,old[n],m)
  if cal:
   e=DirectTorqueEnv(CFG);e.reset(options=dict(physical_params=phys(c),reference=ref,start_offset_deg=c['start_offset']))
   z0=e.state.copy(); history=(np.zeros((5,5)),np.zeros(5),N.copy(),[z0+sensor[0]],[])
  else:
   hh,cl=hist[c['id']]
   history=(hh[0].copy(),hh[1].copy(),hh[2].copy(),list(hh[3]),list(hh[4]))
   z0=np.asarray(rec['cal_state'])
   np.testing.assert_allclose(z0,cl,atol=0.,rtol=0.)
   np.testing.assert_allclose(rec['cal_estimate'],history[2],atol=2e-10,rtol=0.)
  for i,r in enumerate(rows):
   true=phys(c)
   if not cal and i>=c['event_step']:true=replace(true,mp=c['after'])
   if not cal and i==c['event_step']:
    e=rec['event'];assert e['t']==event_time and np.array_equal(e['state'],z0) and e['load_before']==c['before'] and e['load_after']==c['after']
    assert np.array_equal(e['ref_qdot'],np.zeros(2)) and np.array_equal(e['ref_qddot'],np.zeros(2))
    np.testing.assert_allclose(e['estimate_before'],history[2],atol=2e-10,rtol=0.)
    event_rates.append(dict(plant=c['plant'],method=k[1],t=event_time,actual_speed=z0[2:].tolist()))
   prior=history[2];q,dq=np.split(z0+sensor[i],2);goal,gv,ga=ref.at(0. if i==0 else rows[i-1]['t'])
   M,C,G,B=model_terms(q,dq,PhysicalParams(.5,.5,*prior[:4],9.81,prior[4]))
   raw=M@(ga+64*(goal-q)+16*(gv-dq))+C+G+B
   max_command=max(max_command,float(np.max(abs(raw-r['raw']))));np.testing.assert_allclose(raw,r['raw'],atol=2e-8,rtol=0.)
   applied=np.clip(np.array(r['raw'])/LIMIT,-1.,1.)*LIMIT
   np.testing.assert_array_equal(applied,r['u'])
   nxt=z0
   for _ in range(round(r['dt']/.002)):nxt=rk4_step(nxt,applied,true,.002)
   max_transition=max(max_transition,float(np.max(abs(nxt-r['z']))));np.testing.assert_allclose(nxt,r['z'],atol=1e-12,rtol=0.)
   if cal or k[1]!='Frozen':history=update(history,nxt+sensor[i+1],applied,FORGET if k[1] in ('Forget','TipOnly') else 1.,np.asarray(rec['cal_estimate'][:4]) if k[1]=='TipOnly' else None)
   if k[1]=='TipOnly':assert np.array_equal(r['post'][:4],rec['cal_estimate'][:4])
   np.testing.assert_allclose(history[2],r['post'],atol=2e-10,rtol=0.)
   z0=nxt
  steps+=len(rows)
  if cal:
   np.testing.assert_allclose(rec['estimate'],history[2],atol=2e-10,rtol=0.)
   assert np.array_equal(rec['state'],z0)
   hist[c['id']]=(history,z0)
  else:
   # Each condition/arm has 200 fixed decision positions unless failed.
   tc=np.arange(1,len(rows)+1)-c['event_step']
   abs_curves[k]={int(i):np.rad2deg(np.abs(r['q'])) for i,r in zip(tc,rows)}
  seen[k]=new
assert seen.keys()==records.keys()
def stats(rows):
 if not rows:return None
 out={}
 for name in ('early','late','pre','effort','near','peak'):
  out[name]=np.mean([r[name] for r in rows],axis=0).tolist()
  if name in ('early','late','pre'):out[name+'_mean']=float(np.mean(out[name]))
 x=[r['recovery'] for r in rows if r['recovery'] is not None]
 out['recovered']=len(x);out['censored']=len(rows)-len(x);out['recovery_median_uncensored']=None if not x else float(np.median(x))
 return out

groups={'changed':[k for k,c in cases.items() if direction(c)!='no_change']}
groups.update({n:[k for k,c in cases.items() if direction(c)==n] for n in ('no_change','increase','decrease')})
groups.update({p:[k for k,c in cases.items() if c['plant']==p] for p in dict.fromkeys(c['plant'] for c in cases.values())})
subs={}
for name,ids in groups.items():
 s={m:{'attempted':len(ids),'complete':sum(seen[k,m]['complete'] for k in ids),
              'values':stats([seen[k,m] for k in ids if seen[k,m]['complete']])} for m in METHODS}
 comps={}
 for target,base in [('TipOnly','Forget'),('TipOnly','Frozen'),('Forget','Frozen')]:
  common=[k for k in ids if seen[k,target]['complete'] and seen[k,base]['complete']]
  t=stats([seen[k,target] for k in common]);b=stats([seen[k,base] for k in common])
  comps[target+'_vs_'+base]=dict(count=len(common),target=t,base=b,new_failures=sum(not(seen[k,target]['complete']) and seen[k,base]['complete'] for k in ids))
 s['paired']=comps;subs[name]=s
p=subs['changed']['paired']['TipOnly_vs_Forget'];a,b=p['target'],p['base']
sg={name:subs[name]['paired']['TipOnly_vs_Forget']['target']['late_mean']-subs[name]['paired']['TipOnly_vs_Forget']['base']['late_mean']<.10 and subs[name]['paired']['TipOnly_vs_Forget']['new_failures']==0 for name in ('none_zero','none_tip')}
gate=dict(recovery_delta=a['recovered']-b['recovered']>=6,recovery_floor=a['recovered']>=18,
          early_not_worse=a['early_mean']<=b['early_mean']+.10,
          both_late_joints=bool(np.all(np.array(a['late'])<=np.array(b['late'])+1e-10)),
          late_material=b['late_mean']-a['late_mean']>=max(.15*b['late_mean'],.10),
          all_changed_complete=p['count']==24,no_new_failure=p['new_failures']==0,
          effort_both=bool(np.all(np.array(a['effort'])<=1.05*np.array(b['effort'])+1e-10)))
vmax=np.max(np.abs([x['actual_speed'] for x in event_rates]),axis=0)
summary=dict(total_rolls=144,decisions=steps,calibrations=len(hist),tests_complete=sum(v['complete'] for k,v in seen.items() if k[1]!='calibration'),
             max_switch_actual_speed_rad_s=vmax.tolist(),max_independent_command_difference_Nm=max_command,max_step_state_difference=max_transition,
             gates=gate,sham_gates=sg,subsets=subs)
save(D/'summary.json',summary)
def wr(name,header,rows):
 with (P/name).open('w',newline='') as f:
  w=csv.writer(f);w.writerow(header);w.writerows(rows)
wr('R50-comparison.csv',['subset','method','attempted','complete','early1','early2','late1','late2','effort1','effort2','near1','near2','recovered','recovery_median_s'],
 ((name,m,v['attempted'],v['complete'],*v['values']['early'],*v['values']['late'],*v['values']['effort'],*v['values']['near'],
   v['values']['recovered'],v['values']['recovery_median_uncensored']) for name,s in subs.items() for m,v in s.items() if m in METHODS and v['values']))
wr('R50-paired.csv',['subset','contrast','common_complete','new_failures','early1_candidate','early2_candidate','late1_candidate','late2_candidate',
 'early1_base','early2_base','late1_base','late2_base','target_recovered','base_recovered'],
 ((name,m,v['count'],v['new_failures'],*v['target']['early'],*v['target']['late'],*v['base']['early'],*v['base']['late'],
  v['target']['recovered'],v['base']['recovered']) for name,s in subs.items() for m,v in s['paired'].items() if v['count']))
wr('R50-switch-velocity.csv',['plant','method','t_s','qdot1_rad_s','qdot2_rad_s'],
 ((s['plant'],s['method'],s['t'],*s['actual_speed']) for s in event_rates))
wr('R50-recovery.csv',['case','method','tip_before','tip_after','cal_tip','final_tip','recovery_s','censored'],
 ((k,m,c['before'],c['after'],hist[k][0][2][-1],seen[k,m]['last_tip'],seen[k,m]['recovery'],seen[k,m]['recovery_censored'])
   for k,c in cases.items() for m in METHODS))
fig,axs=plt.subplots(2,2,figsize=(10.7,6.1),sharex=True,layout='constrained')
common_t=np.arange(-25,121);colors={'Frozen':'#6b7686','Forget':'#377bb1','TipOnly':'#ba5f22'}
for j,direction_name in enumerate(['increase','decrease']):
 for joint in range(2):
  ax=axs[joint,j];ax.set_title(f'Load {direction_name} / joint {joint+1}')
  for m in METHODS:
   pairs=[abs_curves[k,m] for k in groups[direction_name] if seen[k,m]['complete']]
   ax.plot(common_t*.02,[np.mean([t[i][joint] for t in pairs if i in t]) for i in common_t],label=m,color=colors[m])
  ax.axvline(0,color='#202930',linestyle=':',lw=1);ax.axvspan(1.,2.4,color='#768aa6',alpha=.09);ax.grid(alpha=.22);ax.set_ylabel('Mean absolute error (deg)')
axs[0,0].legend(loc='upper left');axs[1,0].set_xlabel('Seconds from plant switch');axs[1,1].set_xlabel('Seconds from plant switch')
fig.suptitle('R50 · Updating only tip mass after a hidden simulated payload step')
for ext in ('png','svg','pdf'):fig.savefig(P/f'R50-tip-only.{ext}',dpi=150)
report=f"""# R50 | پس از تغییر بار، فقط جرم نوک را به‌روز کنیم؟

## روش
روی ۳۶ شرایط کاملاً تازه، بازو اول ۴ ثانیه با یک تخمین‌گر مشترک کالیبره شد. سه آزمون جفت‌شده از همان وضعیت و تخمین شروع شدند: تخمین ثابت، فراموشی پنج‌پارامتری دقیقاً مانند R49، و فراموشی فقط برای جرم نوک. روش سوم چهار جرم بند/اصطکاک کالیبره‌شده را ثابت نگه می‌دارد و از همان ماتریس و همان ضریب ۰٫۸۸ در پنجرهٔ ۱۰۰ میلی‌ثانیه، فقط معادلهٔ بار نوک را به‌صورت تک‌ستونی حل می‌کند. کنترل‌گر زمان تغییر یا جرم واقعی را نمی‌گیرد و در لحظهٔ تغییر فقط جرم نقطه‌ای شبیه‌ساز عوض می‌شود. در لحظهٔ رخداد، سرعت و شتاب مرجع صفر و بیشینهٔ قدرمطلق سرعت واقعی مفصل‌ها {vmax[0]:.4f} / {vmax[1]:.4f} رادیان بر ثانیه بود. هیچ پرش قهری یا ضربهٔ تماس مدل نشده است.

۳۶ کالیبراسیون، **{summary['tests_complete']} از ۱۰۸ آزمون کامل** و {steps} تصمیم، همه مستقل از دادهٔ خام ممیزی شدند. ۱۰۰ آزمون درست‌بودن حل تک‌ستونی در داخل و روی کران، و ۴۰۰ گام تطابق دقیق دو کنترل مرجع R49 از قبل پاس شد.

## نتیجهٔ مقایسه
بازهٔ زود از تغییر تا ۰٫۵ ثانیه، بازهٔ دیر از ۱٫۰ تا ۲٫۴ ثانیه. بازیابی یعنی خطای هر دو مفصل از ۰٫۲۵ ثانیه پس از تغییر، به مدت حداقل ۰٫۲۰ ثانیه، زیر ۰٫۷۵ درجه بماند و این بازه تا ۲٫۴ ثانیه تمام شود. بقیه برای این افق بازیابی‌شده نیستند.

| حالت | روش | کامل | زود | دیر | خطای دیر مفصل ۱ / ۲ | بازیابی |
|---|---|---:|---:|---:|---:|---:|
"""
for subset in ('changed','increase','decrease','no_change'):
 for meth in METHODS:
  o=subs[subset][meth];v=o['values']
  report+=f"| {subset} | {meth} | {o['complete']}/{o['attempted']} | {v['early_mean']:.3f}° | {v['late_mean']:.3f}° | {v['late'][0]:.3f}° / {v['late'][1]:.3f}° | {v['recovered']}/{o['complete']} |\n"
passed=all(gate.values()) and all(sg.values())
failed=[k for k,v in {**gate,**sg}.items() if not v]
report+=f"""
**نتیجه بر اساس طرح قفل‌شده:** روش فقط جرم نوک {'پاس کرد' if passed else 'همهٔ معیارها را پاس نکرد'}. در {p['count']} جفت کاملِ بار متغیر، دیرِ پنج‌پارامتری → تک‌پارامتری **{b['late_mean']:.3f}° → {a['late_mean']:.3f}°**، بازیابی **{b['recovered']} → {a['recovered']} از ۲۴**، و تلاش گشتاور مفصل‌ها **{b['effort'][0]:.2f}/{b['effort'][1]:.2f} → {a['effort'][0]:.2f}/{a['effort'][1]:.2f}** نیوتن‌متر²×ثانیه. معیارهای پاس‌نشده: {', '.join(failed) if failed else 'هیچ‌کدام'} (نام شاخص‌ها در JSON). این آزمون، تغییر جرم ایده‌آل با پارامترهای ثابت بند/اصطکاک در همان اپیزود را دنبال می‌کند. تغییر هم‌زمان پارامترهای دیگر، تماس واقعی، پایداری سخت‌افزاری یا برتری یادگیری تقویتی آزمون نشده‌اند. همهٔ شکست‌ها و موارد سانسوری در فایل‌ها نگه داشته شده‌اند.
"""
(P/'R50-گزارش.md').write_text(report)
print(json.dumps({k:v for k,v in summary.items() if k!='subsets'},indent=2))
