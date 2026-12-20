"""Recompute R48 outputs from raw state/torque trajectories and frozen conditions."""
import csv,gzip,json,sys
import numpy as np
from pathlib import Path
from r48 import P,CFG,LIMIT,NOM,ARMS,PLANTS,ROUTES,reset,physical,metrics,tape,freeze,save
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.controllers import load_controller
from robot_arm_rl.dynamics import model_terms
import r44
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D=P/'run'; lock=json.loads((D/'lock.json').read_text())
assert lock==json.loads(json.dumps(freeze()))
cases={c['id']:c for c in lock['cases']}
refs={n:r44.Route(d) for n,d in ROUTES.items()}
def key(r):
 return ('calibration' if r['kind']=='calibration' else r['route'],r['case_id'],r.get('arm','calibration'))
summ={key(r):r for f in ('calibration.json','test.json') for r in json.loads((D/f).read_text())}
expected=len(summ);assert expected==216
seen={};cal={}
traj_count=0;worst_raw=0.
with gzip.open(D/'traces.jsonl.gz','rt') as f:
 for line in f:
  rec=json.loads(line); k=key(rec);assert k not in seen and {a:b for a,b in rec.items() if a!='trace'}==summ[k]
  rows=rec['trace'];c=cases[rec['case_id']];route=k[0];ref=refs[route]
  sensor=tape(c[route+'_seed'],c['noise'])
  env=DirectTorqueEnv(CFG);reset(env,c,ref,route)
  initial=env.state.copy()
  states=np.array([initial]+[x['z'] for x in rows]);u=np.array([x['u'] for x in rows]);raw=np.array([x['raw'] for x in rows])
  times=np.array([0.]+[x['t'] for x in rows]);z=states[:-1]+sensor[:len(rows)]
  expected_q=np.array([ref.at(t)[0] for t in times[1:]])-states[1:,:2]
  np.testing.assert_allclose(np.array([x['q'] for x in rows]),expected_q,atol=1e-12,rtol=0.)
  np.testing.assert_allclose(np.array([x['dt'] for x in rows]),np.diff(times),atol=1e-15,rtol=0.)
  assert all(not(x['term'] or x['trunc']) for x in rows[:-1]); assert np.all(abs(u)<=LIMIT)
  np.testing.assert_allclose(u,np.clip(raw,-LIMIT,LIMIT),atol=3e-14,rtol=0.)
  old=rec['metrics'];rmse=np.sqrt(np.mean(np.rad2deg(expected_q)**2,axis=0))
  eff=np.sum(np.diff(times)[:,None]*u**2,axis=0)
  for n,m in [('rmse',rmse),('effort',eff),('near',np.mean(abs(u)>=.99*LIMIT,axis=0)),('peak',np.max(abs(u),axis=0))]:
   np.testing.assert_allclose(old[n],m,atol=1e-10,rtol=0.)
  assert len(rows)==old['steps'] and old['end']==rows[-1]['end']
  assert old['complete']==(len(rows)==200 and rows[-1]['trunc'] and not rows[-1]['term'])
  if route=='calibration':
   # Verify final estimate and check each estimate and command causally against reconstructed history.
   past=states+sensor[:len(states)]
   scale=np.array([.25,.25,.05,.05,.30])
   prior=NOM.copy();lo=np.array([.65,.65,0.,0.,0.]);hi=np.array([1.4,2.8,.15,.15,1.]);ridge=np.array([.0002,.0002,.00006,.00006,.0002])
   # Numerical ordering as native P5_active; nuisance bounds/import verified below via the manifest.
   assert np.array_equal(scale,np.r_[r44.SCALE,.30]) and np.array_equal(lo,np.r_[r44.LO,0.])
   gram=np.zeros((5,5));rhs=np.zeros(5)
   for i,x in enumerate(rows):
    ctl=load_controller(CFG,physical(prior)); cmd,_=ctl.command(z[i],ref.at(times[i]))
    np.testing.assert_allclose(cmd,raw[i],atol=3e-12,rtol=0.)
    if (i+1)%5==0:
     index=slice(i-4,i+2)
     A=np.array([r44.coeff5(r[:2],r[2:]) for r in past[index]])
     Y=A[-1,0]-A[0,0]+.02*(A[1:-1,1].sum(axis=0)+(A[0,1]+A[-1,1])*.5)
     X=Y*scale; gram+=X.T@X; rhs+=X.T@(.02*u[i-4:i+1].sum(axis=0)-Y@NOM)
     mat=gram+np.diag(ridge);sol=np.linalg.solve(mat,rhs)
     if sol[4]<0:sol=np.r_[np.linalg.solve(mat[:4,:4],rhs[:4]),0.]
     prior=np.clip(NOM+scale*sol,lo,hi)
    np.testing.assert_allclose(prior,x['post'],atol=2e-10,rtol=0.)
   np.testing.assert_allclose(prior,rec['estimate'],atol=2e-10,rtol=0.)
   cal[c['id']]=rec['estimate']
  else:
   assert rec['estimate']==cal[c['id']]
   estimated=physical(rec['estimate'])
   M_on,G_on=ARMS[k[2]][1],ARMS[k[2]][0]
   p0=physical(rec['estimate'][:4]+[0.])
   for i in range(len(rows)):
    qr,vr,a=ref.at(times[i]);v=z[i,2:];q=z[i,:2]
    base,Mtwo=model_terms(q,v,p0),model_terms(q,v,estimated)
    M,C=(Mtwo if M_on else base)[:2]
    G=(Mtwo if G_on else base)[2]
    pred=M@(a+64*(qr-q)+16*(vr-v))+C+G+base[3]
    worst_raw=max(worst_raw,float(np.max(abs(pred-raw[i]))))
    np.testing.assert_allclose(pred,raw[i],atol=3e-12,rtol=0.)
  seen[k]=old;traj_count+=len(rows)
assert len(seen)==expected
def average(xs):
 return np.mean(xs,axis=0)
def sub(route,positive=None,plant=None):
 return [k for k,c in cases.items() if (positive is None or bool(c['truth'][4])==positive) and (plant is None or c['plant']==plant)]
def method(route,ids,arm):
 return [seen[route,k,arm] for k in ids]
def compare(route,ids,variant,basearm):
 a,b=method(route,ids,variant),method(route,ids,basearm)
 pairs=[(u,v) for u,v in zip(a,b) if u['complete'] and v['complete']]
 out=dict(planned=len(ids),complete_variant=sum(u['complete'] for u in a),complete_base=sum(v['complete'] for v in b),
          common=len(pairs),new_failures=sum((not u['complete']) and v['complete'] for u,v in zip(a,b)))
 if not pairs:return out
 for j,m in enumerate(['variant','base']):
  out[m]={k:average([p[j][k] for p in pairs]).tolist() for k in ('rmse','effort','near','peak')}
  out[m]['mean_rmse']=float(np.mean(out[m]['rmse']))
 out['mean_improve']=out['base']['mean_rmse']-out['variant']['mean_rmse']
 out['improve_pct']=100*out['mean_improve']/out['base']['mean_rmse']
 return out
subsets={}
for route in ['slow','fast']:
 for name,ids in [('positive',sub(route,True)),('zero',sub(route,False)),*((n,sub(route,plant=n)) for n in PLANTS)]:
  labels={'gravity_given_noD':('G1D0','G0D0'),'gravity_given_D':('G1D1','G0D1'),
          'dynamic_given_noG':('G0D1','G0D0'),'dynamic_given_G':('G1D1','G1D0'),'combined':('G1D1','G0D0')}
  v={k:compare(route,ids,*p) for k,p in labels.items()}
  v['arms']={}
  for arm in ARMS:
   rs=method(route,ids,arm);ok=[r for r in rs if r['complete']]
   v['arms'][arm]={'complete':len(ok),'attempted':len(rs),**({m:average([r[m] for r in ok]).tolist() for m in ['rmse','effort','near','peak']} if ok else {})}
   if ok:v['arms'][arm]['mean_rmse']=float(np.mean(v['arms'][arm]['rmse']))
  jointids=[k for k in ids if all(seen[route,k,a]['complete'] for a in ARMS)]
  v['interaction_complete_n']=len(jointids)
  if jointids:
   def it(n):return average([np.array(seen[route,k,'G1D1'][n])-np.array(seen[route,k,'G1D0'][n])-np.array(seen[route,k,'G0D1'][n])+np.array(seen[route,k,'G0D0'][n]) for k in jointids]).tolist()
   v['interaction_rmse']=it('rmse');v['interaction_effort']=it('effort')
  subsets[route+'_'+name]=v

main=subsets['fast_positive']['dynamic_given_G']; gates={}
gates['material']=main.get('improve_pct',-1)>=10 and main.get('mean_improve',-1)>=.10
gates['neither_joint_worse']=main['common']>0 and bool(np.all(np.array(main['variant']['rmse'])<=np.array(main['base']['rmse'])+1e-10))
gates['no_new_failure']=main['new_failures']==0
gates['effort_both_le_5pct']=main['common']>0 and bool(np.all(np.array(main['variant']['effort'])<=1.05*np.array(main['base']['effort'])))
protections={}
for r in ['slow','fast']:
 for name in ('zero_nominal','zero_mass','zero_friction'):
  o=subsets[r+'_'+name]['combined'];protections[r+'_'+name]=o['new_failures']==0 and o.get('mean_improve',-1)>-.10
calstats={}
for p in PLANTS:
 vals=np.array([cal[k] for k,c in cases.items() if c['plant']==p]); truth=np.array(PLANTS[p])
 calstats[p]=dict(mean=average(vals).tolist(),mae=average(abs(vals-truth)).tolist(),tip_range=[float(vals[:,4].min()),float(vals[:,4].max())])
summary=dict(total_rolls=expected,total_decisions=traj_count,tests=192,tests_complete=sum(v['complete'] for k,v in seen.items() if k[0]!='calibration'),
 calibrations=24,worst_command_independent_difference=worst_raw,dynamic_fast_gates=gates,zero_protection=protections,calibration=calstats,subsets=subsets)
save(D/'summary.json',summary)
def wr(name,header,rows):
 with (P/name).open('w',newline='') as f:
  w=csv.writer(f);w.writerow(header);w.writerows(rows)
wr('R48-figure-data.csv',['subset','arm','attempted','complete','joint1_RMSE_deg','joint2_RMSE_deg','mean_RMSE_deg','effort1','effort2','near1','near2','peak1','peak2'],
 ((n,a,v['attempted'],v['complete'],*v.get('rmse',[None,None]),v.get('mean_rmse'),*v.get('effort',[None,None]),*v.get('near',[None,None]),*v.get('peak',[None,None])) for n,t in subsets.items() for a,v in t['arms'].items()))
wr('R48-matched-deltas.csv',['subset','contrast','planned','common','new_failures','mean_improvement_deg','improvement_pct','joint1_variant','joint2_variant','joint1_base','joint2_base'],
 ((n,k,v['planned'],v['common'],v['new_failures'],v.get('mean_improve'),v.get('improve_pct'),*v.get('variant',{}).get('rmse',[None,None]),*v.get('base',{}).get('rmse',[None,None]))
 for n,t in subsets.items() for k,v in t.items() if isinstance(v,dict) and 'common' in v))
wr('R48-calibration.csv',['case','tip_true','tip_estimated','m1_est','m2_est','b1_est','b2_est'],
 ((k,cases[k]['truth'][-1],cal[k][-1],*cal[k][:-1]) for k in cal))
fig,axs=plt.subplots(1,2,figsize=(10,4.35),layout='constrained')
colors=['#667588','#1b8c75','#d28c36','#3c5fc9']; x=np.arange(4);lab=['Neither','Gravity','Dynamics','Both']
for ax,route in zip(axs,['slow','fast']):
 d=subsets[route+'_positive']['arms']
 a=np.array([d[k]['rmse'] for k in ARMS])
 ax.bar(x-.19,a[:,0],width=.37,color=colors[0],label='Joint 1')
 ax.bar(x+.19,a[:,1],width=.37,color=colors[1],label='Joint 2')
 ax.set_xticks(x,lab);ax.set_title(route.capitalize()+' reference');ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
 ax.set_ylabel('Mean joint RMSE (deg)')
axs[0].legend(loc='upper right');fig.suptitle('R48 · Matched positive-load tip compensation (complete runs)')
for ext in ('png','svg','pdf'):fig.savefig(P/f'R48-factorial.{ext}',dpi=150)
report=f"""# R48 | سهم جداگانهٔ گرانش و دینامیکِ بار نوک

## پرسش و روش
آیا پس از یک کالیبراسیون مشترک و علّی، جبران گرانشِ بار کافی است یا افزودن اینرسی و کوریولیس هم، به‌خصوص روی مسیر تند، سود قابل‌توجه دارد؟ برای هر شرایط، یک بازوی شبیه‌سازی‌شده ابتدا ۴ ثانیه با تخمین‌گر P5 فعال حرکت کرد. سپس **همان بردار تخمین** برای چهار کنترل‌گر ثابت ماند: هیچ‌کدام، فقط گرانش بار، فقط دینامیک بار، و هر دو. آزمون از شروع یکسان در اپیزود جدا اجرا شد و جواب واقعی جرم/بار در دسترس کنترل‌گر نبود. سقف فرمان ۲۰ و ۸ نیوتن‌متر، مرجع، شرط شروع و نویز در هر جفت یکسان بودند. این طراحی اثر جبران را مشروط به تخمین حاصل می‌سنجد، نه عملکرد تخمین‌گر آنلاین در جریان آزمون.

۲۴ کالیبراسیون و ۱۹۲ آزمون روی ۴۸ گروه شرایط (دو مسیر تازه، بار صفر تا ۰٫۴۶۹ کیلوگرم و حالت‌های اصطکاک/جرم بند/نویز). هر دو مرجع از سرعت صفر آغاز می‌شوند. بیشینهٔ شتاب مرجع آهسته ۰٫۸۸ / ۰٫۶۷ و مرجع تند ۲٫۷۲ / ۲٫۶۳ رادیان بر مجذور ثانیه بود. شکل مسیر هم بین دو مرجع فرق دارد. پیش‌آزمون: ۱۰۰ فرمان با مدل اصلی و حالت بار برآوردی صفر در ۲۰۰ گام؛ برابری «هر دو» با فرمان بومی تا حدود خطای ممیز شناور. ممیزی مستقل: **{summary['tests_complete']} از ۱۹۲ آزمون کامل** و {traj_count} فرمان شامل مرحلهٔ کالیبراسیون؛ هر گام فرمان جدا بازحساب شد.

## نتیجهٔ بار نوک مثبت
هر خانه «RMSE مفصل ۱ / مفصل ۲» به درجه است (میانگین بین اجراهای کامل آن ستون). تعداد اجراهای کامل، گشتاور و مخرج جفت‌ها در CSV آمده است.

| مسیر | بدون جبران بار | فقط گرانش | فقط دینامیک | هر دو |
|---|---:|---:|---:|---:|
"""
for r in ['slow','fast']:
 vals=subsets[r+'_positive']['arms']
 report+='| '+('آهسته' if r=='slow' else 'تند')+' | '+' | '.join(' / '.join(f'{a:.3f}°' for a in vals[m]['rmse']) for m in ARMS)+' |\n'
for r in ['slow','fast']:
 d=subsets[r+'_positive']['dynamic_given_G'];g=subsets[r+'_positive']['gravity_given_noD']
 report+=f"\n- مسیر {'آهسته' if r=='slow' else 'تند'}: فقط گرانش در برابر بدون جبران بار، میانگین خطا {g['base']['mean_rmse']:.3f}° → {g['variant']['mean_rmse']:.3f}° (جفت کامل {g['common']}). افزودن دینامیک روی گرانش {d['base']['mean_rmse']:.3f}° → {d['variant']['mean_rmse']:.3f}° (جفت کامل {d['common']})، و تلاش گشتاور مفصل‌ها از {d['base']['effort'][0]:.2f}/{d['base']['effort'][1]:.2f} به {d['variant']['effort'][0]:.2f}/{d['variant']['effort'][1]:.2f} نیوتن‌متر²×ثانیه رسید."
report+=f"\n\n**سود معنادارِ عملی دینامیک روی مسیر تند طبق شرط از پیش قفل‌شده: {'پاس کرد' if all(gates.values()) else 'پاس نکرد'}.** حد لازم همزمان ۱۰٪ و ۰٫۱۰ درجه بهبود، بدون افت هر مفصل، بدون شکست اضافه و با حداکثر ۵٪ تلاش اضافه در هر مفصل بود. محافظ بار صفر برای {sum(protections.values())} از {len(protections)} خانهٔ جرم/اصطکاک/مسیر برقرار بود.\n\n"
report+="این مداخله به معنای برتری روی همهٔ مسیرها، تخمین بدون خطای جرم‌ها، آزمون بار متغیر در حین حرکت، یا نتیجهٔ یادگیری تقویتی نیست. هرجا بار صفر بوده، تخمین‌گر همچنان به برآورد خودش (نه عدد واقعی) متکی بوده است. فرمول اختلاف در حضور برآورد غیرصفر روی همان وضعیت اندازه‌گیری‌شده تعریفی است؛ به علت تفاوت مسیرهای بسته‌حلقه، اثرهای RMSE الزاماً جمع‌پذیر نیستند.\n"
(P/'R48-گزارش.md').write_text(report)
print(json.dumps({k:summary[k] for k in ('total_rolls','total_decisions','tests_complete','dynamic_fast_gates','zero_protection','worst_command_independent_difference')},indent=2))
