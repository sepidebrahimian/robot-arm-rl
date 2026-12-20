from pathlib import Path
import csv,gzip,json,hashlib,zipfile,sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
routes=('periodic','harmonic');noises=('clean','mild','stress')
from r30 import TAU as LAM
def digest(q):return hashlib.sha256(Path(q).read_bytes()).hexdigest()
def audit(stage, method, N):
 all_rows=[];ntrace=0
 for route in routes:
  rr=json.loads((p/f'{stage}-{route}.json').read_text())
  assert len(rr)==len(method)*3*3*N*2
  t=defaultdict(list)
  with gzip.open(p/f'{stage}-{route}.csv.gz','rt') as f:
   for a in csv.DictReader(f):
    x=[float(a[k]) for k in ('t','err1_deg','err2_deg','u1','u2','term','trunc','v1','v2','vf1','vf2','delta_to_nominal_sq','delta_to_adaptive_sq','delta_derivative_Nm_sq')]
    assert np.isfinite(x).all() and abs(x[3])<=20.000001 and abs(x[4])<=8.000001
    t[a['noise'],a['case'],a['start'],a['method']].append(x)
  expected={(n,g+str(i),str(j),m) for n in noises for g in 'BCD' for i in range(1,N+1) for j in (1,2) for m in method}
  assert t.keys()==expected and {(x['noise'],x['case'],x['start'],x['method']) for x in rr}==expected
  for r in rr:
   x=np.array(t[r['noise'],r['case'],r['start'],r['method']]);ntrace+=len(x)
   assert len(x)==r['n'] and abs(r['duration_s']-x[-1,0])<1e-10
   assert np.all(np.diff(x[:,0])>0) and bool(x[-1,6])==r['complete'] and bool(x[-1,5])!=r['complete']
   assert np.all(x[:-1,5:7]==0) and np.allclose(np.abs(x[:,3:5]).max(axis=0),r['peak_torque_Nm'])
   v=x[:,7:9];vf=x[:,9:11]
   assert np.allclose(vf[0],v[0],rtol=0,atol=1e-12)
   if r['method'] in LAM:
    a=np.exp(-.02/LAM[r['method']])
    assert np.allclose(vf[1:],a*vf[:-1]+(1-a)*v[1:],rtol=0,atol=1e-12)
   else:assert np.allclose(vf,v,rtol=0,atol=1e-12)
   assert np.all(x[:,11:]>=0) and np.isclose(np.sqrt(x[:,11].mean()),r['rms_to_nominal'],rtol=0,atol=1e-12)
   assert np.isclose(np.sqrt(x[:,12].mean()),r['rms_to_adaptive'],rtol=0,atol=1e-12) and np.isclose(np.sqrt(x[:,13].mean()),r['rms_delta_derivative_Nm'],rtol=0,atol=1e-12)
   assert np.isclose(np.sqrt(np.mean((v-vf)**2)),r['rms_filter_shift_rads'],rtol=0,atol=1e-12)
   if r['complete']:
    assert len(x)==200 and np.allclose(np.sqrt(np.mean(x[:,1:3]**2,axis=0)),r['rmse_deg'],rtol=0,atol=1e-10)
    assert np.isclose(np.sum(np.diff(np.r_[0,x[:,0]])*np.sum(x[:,3:5]**2,axis=1)),r['effort_nm2_s'],rtol=0,atol=1e-10)
    assert r['peak_q_rad']<np.pi and r['peak_dq_rad_s']<8.
   else:assert r['joint_score_deg'] is None
  all_rows.extend(rr)
 D={}
 for path in routes:
  for n in noises:
   for g in ('ALL',*'BCD'):
    for m in method:
     a=[r for r in all_rows if r['path']==path and r['noise']==n and r['method']==m and (g=='ALL' or r['case'][0]==g)]
     b=[r for r in a if r['complete']]
     D[path,n,g,m]={'path':path,'noise':n,'stratum':g,'method':m,'attempted':len(a),'completed':len(b),'rmse_deg':float(np.mean([r['joint_score_deg'] for r in b])) if b else None,
         'effort_nm2_s':float(np.mean([r['effort_nm2_s'] for r in b])) if b else None,'rms_filter_shift_rads':float(np.sqrt(np.mean([r['rms_filter_shift_rads']**2 for r in a]))),'rms_to_nominal':float(np.sqrt(np.mean([r['rms_to_nominal']**2 for r in a]))),'rms_to_adaptive':float(np.sqrt(np.mean([r['rms_to_adaptive']**2 for r in a]))),'rms_delta_derivative_Nm':float(np.sqrt(np.mean([r['rms_delta_derivative_Nm']**2 for r in a]))),'peak_joint1_nm':max(r['peak_torque_Nm'][0] for r in a),'peak_joint2_nm':max(r['peak_torque_Nm'][1] for r in a)}
 candidates=[m for m in method if m in LAM]
 effects=[]
 for j,path in enumerate(routes):
  for i,n in enumerate(noises):
   for g in 'BCD':
    for m in candidates:
     for comp in ('classic','adaptive'):
      a={ (r['case'],r['start']):r for r in all_rows if (r['path'],r['noise'],r['case'][0],r['method'])==(path,n,g,comp) }
      b={ (r['case'],r['start']):r for r in all_rows if (r['path'],r['noise'],r['case'][0],r['method'])==(path,n,g,m) }
      assert a.keys()==b.keys()
      good=all(a[k]['complete'] and b[k]['complete'] for k in a)
      if not good:
       effects.append(dict(path=path,noise=n,stratum=g,method=m,comparator=comp,n_physical=N,all_complete=False,rmse_delta_deg=None,rmse_pct_reduction=None,delta95_deg=None,effort_ratio=None))
       continue
      ids=sorted({k[0] for k in a});assert len(ids)==N
      cl=np.array([np.mean([a[k]['joint_score_deg']-b[k]['joint_score_deg'] for k in a if k[0]==c]) for c in ids])
      rg=np.random.default_rng((2026123060 if stage=='validation' else 2026123070)+10*j+i)
      boot=cl[rg.integers(0,N,(6000,N))].mean(axis=1)
      c=np.mean([r['joint_score_deg'] for r in a.values()])
      ea=np.mean([r['effort_nm2_s'] for r in a.values()]);eb=np.mean([r['effort_nm2_s'] for r in b.values()])
      effects.append(dict(path=path,noise=n,stratum=g,method=m,comparator=comp,n_physical=N,all_complete=True,rmse_delta_deg=float(cl.mean()),
       rmse_pct_reduction=float(100*cl.mean()/c),delta95_deg=np.quantile(boot,[.025,.975]).tolist(),effort_ratio=float(eb/ea)))
 complete=sum(x['complete'] for x in all_rows); goal={}
 for m in candidates:
    C=[x for x in effects if x['method']==m and x['stratum']=='C']
    B=[x for x in effects if x['method']==m and x['stratum'] in 'BD' and x['comparator']=='adaptive']
    cg=all(x['all_complete'] and x['rmse_delta_deg']>=0 and x['effort_ratio']<=1.05 for x in C)
    bg=all(x['all_complete'] and x['rmse_delta_deg']>=0 for x in B)
    all_c=all(x['complete'] for x in all_rows if x['method']==m)
    cel=[D[r,n,'ALL',m]['rmse_deg'] for r in routes for n in noises]
    nonalias=any(x['all_complete'] and x['rmse_delta_deg']>=.0001 for x in C if x['comparator']=='classic') and any(D[r,n,'C',m]['rms_to_nominal']>1e-5 for r in routes for n in noises) and any(D[r,n,'C',m]['rms_to_adaptive']>1e-5 for r in routes for n in noises)
    effort=[D[r,n,'ALL',m]['effort_nm2_s'] for r in routes for n in noises]
    goal[m]={'C_no_regression_and_effort':cg,'BD_no_regression':bg,'all_complete':all_c,'nonalias_C':nonalias,
      'overall_effort_nm2_s':float(np.mean(effort)) if all_c else None,
      'eligible':cg and bg and all_c and nonalias,'overall_rmse_deg':float(np.mean(cel)) if all_c else None,
      'C_passing_pairs':sum(x['all_complete'] and x['rmse_delta_deg']>=0 and x['effort_ratio']<=1.05 for x in C),
      'BD_passing_pairs':sum(x['all_complete'] and x['rmse_delta_deg']>=0 for x in B)}
 out={'rollouts':len(all_rows),'completions':complete,'trace_samples':ntrace,'paired':effects,'gates':goal,
      'summary':{f'{r}-{n}-{g}':{m:D[r,n,g,m] for m in method} for r in routes for n in noises for g in ('ALL',*'BCD')}}
 for fname,aa in ((f'R30-{stage}-summary.csv',list(D.values())),(f'R30-{stage}-paired-effects.csv',effects)):
    with (p/fname).open('w',newline='') as f:
       w=csv.DictWriter(f,fieldnames=aa[0].keys());w.writeheader();w.writerows(aa)
 (p/f'R30-{stage}-summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 return out
def load_lock():return json.loads((p/'selection-lock.json').read_text())
if sys.argv[1]=='select':
    val=audit('validation',('classic','adaptive',*LAM),3)
    ok=[m for m,v in val['gates'].items() if v['eligible']]
    selected=min(ok,key=lambda m:(val['gates'][m]['overall_rmse_deg'],val['gates'][m]['overall_effort_nm2_s'],LAM[m])) if ok else None
    lock={'selected':selected,'freeze_sha256':digest(p/'freeze.json'),'validation_sha256':{k:digest(p/f'validation-{k}.json') for k in routes},'gates':val['gates']}
    with (p/'selection-lock.json').open('x') as f:f.write(json.dumps(lock,indent=2)+'\n')
    print(json.dumps(lock,indent=2))
    sys.exit(0)
lock=load_lock();sel=lock['selected'];conf=None
val=json.loads((p/'R30-validation-summary.json').read_text())
if sel:
    conf=audit('confirmation',('classic','adaptive',sel),4)
stages={'validation':val}
if conf:stages['confirmation']=conf
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
for stage,res in stages.items():
 fig,axs=plt.subplots(2,3,figsize=(11,6),layout='constrained')
 for j,n in enumerate(noises):
  for i,r in enumerate(routes):
   a=axs[i,j]
   for k,g in enumerate('BCD'):
    for l,m in enumerate(res['gates']):
     q=next(z for z in res['paired'] if (z['path'],z['noise'],z['stratum'],z['method'],z['comparator'])==(r,n,g,m,'adaptive'))
     if q['delta95_deg'] is not None:
      v=q['rmse_delta_deg'];lo,hi=q['delta95_deg']
      a.errorbar(k+(l-1.5)*.15,v,yerr=[[max(0.,v-lo)],[max(0.,hi-v)]],fmt='o',label=m if i==0 and j==0 and k==0 else None,color=['#2d4262','#24867d','#b77137','#785b99'][l],capsize=3)
   a.axhline(0,color='#29415b',lw=.8);a.set_xlim(-.45,2.45);a.set_xticks(range(3),('Mass','Friction','Combined'))
   if i==0:a.set_title(n.capitalize()+' noise',loc='left',weight='bold')
   if j==0:a.set_ylabel(('Periodic' if i==0 else 'Harmonic')+'\nRMSE reduction (deg)')
   a.grid(axis='y',alpha=.25);a.set_axisbelow(True)
 axs[0,0].legend(frameon=False,fontsize=7)
 fig.suptitle(f'R30 {stage} | Causal EMA only in derivative feedback',weight='bold')
 for ext in ('png','svg','pdf'):fig.savefig(p/f'R30-{stage}-derivative-filter.{ext}',dpi=300)
 plt.close(fig)
def fmt(x):return '—' if x is None else f'{x:.3f}'
text=['آزمایش ۵۹ (R30): فقط فیلتر علّی سرعت در بازخورد مشتق','',
'هدف: در R30 کاهش جبران اصطکاک از کنترل تطبیقی بهتر نشد. این آزمایش می‌سنجد آیا فیلتر سرعتِ اندازه‌گیری‌شده فقط در بازخورد مشتق، شکاف دقت در نویز شدید را کم می‌کند.',
'روش: دو فیلتر نمایی علّی ۲۰ و ۶۰ میلی‌ثانیه با اولین سرعت اندازه‌گیری‌شده شروع شدند و تنها سرعتِ بازخورد مشتق را عوض کردند؛ فیلتر از سرعت اندازه‌گیری‌شدهٔ همین گام استفاده می‌کند و تأخیر یک گام جداگانه اضافه نشده، ولی خود فیلتر تأخیر فازی دارد. تخمین‌گر، ترم‌های پیش‌خور، گرانش، اصطکاک، بازخورد موقعیت و حدود گشتاور در معادلات بدون تغییر ماندند. تغییر مسیر می‌تواند تاریخچهٔ تخمین را هم در هر روش عوض کند. اسمی و تطبیقیِ بدون فیلتر مرجع‌اند. این آزمایش شبیه‌سازی مدل‌مبناست، نه یادگیری تقویتی یا آزمایش سخت‌افزاری.',
'پشتوانه: Slotine و Li، DOI: 10.1177/027836498700600303، برای پیشینهٔ جبران دینامیکی تطبیقی؛ Huang، Tateo، Liu و Peters، https://arxiv.org/abs/2409.05054v2، برای پیشینهٔ شناسایی اصطکاک و آزمون مسیرهای فوریه‌ای با بازوی واقعی. آزمایش حاضر بازتولید این مقالات یا ادعای نوآوری نیست.',
'','اعتبارسنجی:']
for stage,res in stages.items():
 text.append(f'{stage}: {res["completions"]}/{res["rollouts"]} اجرا کامل و {res["trace_samples"]} نمونهٔ زمانی دوباره بررسی شد.')
 for m,v in res['gates'].items():
    text.append(f'{m}: آزمون اصطکاک و تلاش گشتاور {v["C_passing_pairs"]}/۱۲؛ آزمون عدم افت B/D نسبت به تطبیقی {v["BD_passing_pairs"]}/۱۲؛ میانگین کل {fmt(v["overall_rmse_deg"])} درجه.')
 text+=['مقایسهٔ فقط اصطکاک در درجه: مسیر | نویز | اسمی | تطبیقی | '+ ' | '.join(res['gates'])]
 for r in routes:
  for n in noises:
    d=res['summary'][f'{r}-{n}-C']
    text.append(' | '.join([r,n,*[fmt(d[m]['rmse_deg']) for m in ('classic','adaptive',*res['gates'])]]))
text+=['',f"مدل انتخاب‌شده: {sel or 'هیچ‌کدام'}.",
 'مجموعهٔ تأیید جداگانه طبق قاعده اجرا نشد، چون هیچ ثابت زمانی از همهٔ شرط‌های اعتبارسنجی نگذشت؛ تأیید دست‌نخورده باقی ماند.' if not sel else 'تأیید تنها پس از ثبت انتخاب و هش نتایج اعتبارسنجی اجرا شد.',
 'حدود عدم قطعیت با بازنمونه‌گیری سامانه فیزیکی محاسبه شده‌اند، نه با شمارش نقاط زمانی به‌عنوان داده‌های مستقل.']
(p/'R30-گزارش-فیلتر-سرعت.txt').write_text('\n'.join(text)+'\n')
out={'selection':lock,'validation_rollouts':val['rollouts'],'validation_completions':val['completions'],'validation_trace_samples':val['trace_samples'],
     'confirmation':None if not conf else {k:v for k,v in conf.items() if k!='summary'}}
(p/'R30-summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
files=['audit-repair.txt','selection-pre-audit-repair.log','controller-unit-verification.txt','R30_PROTOCOL.md','R30_RUN.md','r30.py','run.sh','finish.py','freeze.json','selection-lock.json','validation-cases.csv','confirmation-cases.csv','R30-summary.json','R30-گزارش-فیلتر-سرعت.txt',
       *[f'{st}-{r}.{x}' for st in stages for r in routes for x in ('csv.gz','json','log')],
       *[f'R30-{st}-summary.{x}' for st in stages for x in ('json','csv')],
       *[f'R30-{st}-paired-effects.csv' for st in stages],*[f'R30-{st}-derivative-filter.{x}' for st in stages for x in ('png','svg','pdf')]]
with zipfile.ZipFile(p/'R30-evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(p/f,f)
 z.writestr('SHA256SUMS.txt',''.join(f'{digest(p/f)}  {f}\n' for f in files))
with zipfile.ZipFile(p/'R30-evidence.zip') as z:assert z.testzip() is None
print(json.dumps(out,indent=2))
