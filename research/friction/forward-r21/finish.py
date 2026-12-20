from pathlib import Path
import csv,gzip,json,hashlib,zipfile
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
routes=('primary','transfer','excite');noises=('clean','mild')
seeds=(71,72,73)
methods=('classic','adaptive','structured-nominal','structured-causal',*(f'hybrid-{s}' for s in seeds))
all_rows=[];ntrace=0
for route in routes:
 rr=json.loads((p/f'{route}.json').read_text())
 assert len(rr)==168
 t=defaultdict(list)
 with gzip.open(p/f'{route}.csv.gz','rt') as f:
  for a in csv.DictReader(f):
   x=[float(a[k]) for k in ('t','err1_deg','err2_deg','u1','u2','term','trunc')]
   assert np.isfinite(x).all() and abs(x[3])<=20.000001 and abs(x[4])<=8.000001
   t[a['noise'],a['case'],a['start'],a['method']].append(x)
 expected={(n,g+str(i),str(j),m) for n in noises for g in 'BCD' for i in (1,2) for j in (1,2) for m in methods}
 assert t.keys()==expected and {(x['noise'],x['case'],x['start'],x['method']) for x in rr}==expected
 for r in rr:
  x=np.array(t[r['noise'],r['case'],r['start'],r['method']]);ntrace+=len(x)
  assert len(x)==r['n'] and abs(r['duration_s']-x[-1,0])<1e-10
  assert np.all(np.diff(x[:,0])>0) and bool(x[-1,6])==r['complete'] and bool(x[-1,5])!=r['complete']
  assert np.all(x[:-1,5:]==0) and np.allclose(np.abs(x[:,3:5]).max(axis=0),r['peak_torque_Nm'])
  if r['complete']:
   assert len(x)==200 and np.allclose(np.sqrt(np.mean(x[:,1:3]**2,axis=0)),r['rmse_deg'],rtol=0,atol=1e-10)
   assert np.isclose(np.sum(np.diff(np.r_[0,x[:,0]])*np.sum(x[:,3:5]**2,axis=1)),r['effort_nm2_s'],rtol=0,atol=1e-10)
  else:assert r['joint_score_deg'] is None
 all_rows.extend(rr)
D={}
for path in routes:
 for n in noises:
  for g in ('ALL',*'BCD'):
   for m in methods:
    a=[r for r in all_rows if r['path']==path and r['noise']==n and r['method']==m and (g=='ALL' or r['case'][0]==g)]
    b=[r for r in a if r['complete']]
    D[path,n,g,m]={'path':path,'noise':n,'stratum':g,'method':m,'attempted':len(a),'completed':len(b),'rmse_deg':float(np.mean([r['joint_score_deg'] for r in b])) if b else None,
        'effort_nm2_s':float(np.mean([r['effort_nm2_s'] for r in b])) if b else None,'peak_joint1_nm':max(r['peak_torque_Nm'][0] for r in a),'peak_joint2_nm':max(r['peak_torque_Nm'][1] for r in a)}
with (p/'R21-summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=next(iter(D.values())).keys());w.writeheader();w.writerows(D.values())
def get(path,n,g,m,key='rmse_deg'):
 a=D[path,n,g,m]
 return a[key] if a['attempted']==a['completed'] else None
def mean(path,n,g):
 v=[get(path,n,g,f'hybrid-{s}') for s in seeds]
 return float(np.mean(v)) if None not in v else None
table={f'{path}-{n}-{g}':{m:(get(path,n,g,m) if m!='hybrid' else mean(path,n,g)) for m in ('classic','adaptive','structured-nominal','structured-causal','hybrid')} for path in routes for n in noises for g in ('ALL',*'BCD')}
gate=[]
for path in routes:
 for n in noises:
  for m in methods[2:]:
   q=get(path,n,'C',m); a=get(path,n,'C','classic'); b=get(path,n,'C','adaptive')
   e=get(path,n,'C',m,'effort_nm2_s'); e1=get(path,n,'C','classic','effort_nm2_s');e2=get(path,n,'C','adaptive','effort_nm2_s')
   broad=[]
   for g in ('B','D'):
    aa=get(path,n,g,m);bb=get(path,n,g,'adaptive');broad.append(aa is not None and bb is not None and aa<=bb)
   gate.append({'path':path,'noise':n,'method':m,'C_rmse_no_regression':None not in (q,a,b) and q<=min(a,b),
      'C_effort_max_5pct':None not in (e,e1,e2) and e<=1.05*min(e1,e2),'B_and_D_no_regression':all(broad)})
for s in seeds:
 d=json.loads((p/f'lock-{s}.json').read_text())
 assert hashlib.sha256((p/f'{s}-fit-data.npz').read_bytes()).hexdigest()==d['data_sha256']
 z=np.load(p/f'{s}-fit-data.npz')
 assert z['X'].shape==(2,3600,5) and z['Y'].shape==(2,3600)
 beta=np.array([np.linalg.solve(x.T@x+.05*np.eye(5),x.T@y) for x,y in zip(z['X'],z['Y'])])
 assert np.allclose(beta,d['beta'],rtol=0,atol=1e-12)
count={}
for g in ('ALL','C'):
 for arm_ in methods[2:]:
  for b in ('classic','adaptive','structured-causal'):
   wins=0
   for r in routes:
    for n in noises:
     a1=get(r,n,g,arm_);b1=get(r,n,g,b)
     wins+=None not in (a1,b1) and a1<b1
   count[f'{g}-{arm_}-vs-{b}']=[wins,6]
complete=sum(r['complete'] for r in all_rows)
out={'rollouts':len(all_rows),'completions':complete,'trace_samples':ntrace,'results':table,'wins':count,'gates':gate,
     'C_claim_gate':{m:all(x['C_rmse_no_regression'] and x['C_effort_max_5pct'] for x in gate if x['method']==m) and all(r['complete'] for r in all_rows if r['method']==m) for m in methods[2:]},
     'broad_claim_gate':{m:all(x['C_rmse_no_regression'] and x['C_effort_max_5pct'] and x['B_and_D_no_regression'] for x in gate if x['method']==m) and all(r['complete'] for r in all_rows if r['method']==m) for m in methods[2:]}}
(p/'R21-summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axs=plt.subplots(2,3,figsize=(11,6),layout='constrained')
for j,path in enumerate(routes):
 for i,g in enumerate(('ALL','C')):
  ax=axs[i,j]
  for k,m in enumerate(('classic','adaptive','structured-nominal','structured-causal','hybrid')):
   v=[table[f'{path}-{n}-{g}'][m] for n in noises]
   ax.bar(np.arange(2)+(k-2)*.16,[float('nan') if z is None else z for z in v],.14,color=['#31445F','#698590','#989D75','#B87739','#148483'][k],label=('Nominal CT','Adaptive CT','Structured nominal','Structured causal','Bounded hybrid')[k])
  ax.set_xticks(range(2),['Clean','Mild noise'])
  ax.set_ylabel(('All uncertainty types','Friction only')[i]+' (deg)' if j==0 else '')
  ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
  if i==0:ax.set_title(path.capitalize(),loc='left',weight='bold')
axs[0,0].legend(frameon=False,fontsize=7)
fig.suptitle('R21 | Physics-structured feedforward and bounded hybrid correction',weight='bold')
for ext in ('png','svg','pdf'):fig.savefig(p/f'R21-structured-feedforward.{ext}',dpi=300)
def fmt(x):return '—' if x is None else f'{x:.3f}'
text=['آزمایش ۵۰ (R21): گشتاور پیش‌خور فیزیک‌محور و اصلاح محدود اصطکاک','',
'هدف: بعد از ناکامی R20 در مقایسه با کنترل کلاسیک تطبیقی، دقت نمایش فیزیک‌محور را جدا از یادگیری تقویتی بسنجیم.',
'روش: گشتاور پیش‌خور با جمله‌های اینرسی، کوریولیس، گرانش و اصطکاک محاسبه شد. بخش بازخورد از اینرسی اسمی قطری استفاده می‌کند. در نسخهٔ ترکیبی تنها ضریب اصلاح اصطکاک هر مفصل از داده‌های آموزش با رگرسیون محدود یاد گرفته شد؛ هیچ مقدار واقعی اصطکاک در اجرا وارد سیاست نشد. این آزمایش یادگیری تقویتی نیست.',
f'راستی‌آزمایی: {out["rollouts"]} اجرا، {out["completions"]} پایان کامل و {ntrace} نمونهٔ زمانی دوباره بررسی شد.',
'','خطای مشترک مفصل‌ها در درجه؛ نسخهٔ ترکیبی میانگین سه برازش مستقل:',
'مسیر | نویز | گروه | اسمی | تطبیقی | ساختاری اسمی | ساختاری علّی | ترکیبی']
for path in routes:
 for n in noises:
  for g in ('ALL','C'):
   v=table[f'{path}-{n}-{g}']
   text.append(' | '.join([path,n,'همه' if g=='ALL' else 'فقط اصطکاک',*[fmt(v[m]) for m in ('classic','adaptive','structured-nominal','structured-causal','hybrid')]]))
text+=['',f"مدل‌های عبورکرده از شرط کامل اصطکاک: {', '.join(k for k,v in out['C_claim_gate'].items() if v) or 'هیچ‌کدام'}",
f"مدل‌های عبورکرده از شرط هر سه گروه: {', '.join(k for k,v in out['broad_claim_gate'].items() if v) or 'هیچ‌کدام'}",
'عبور یا شکست فقط به این نمونه‌های شبیه‌سازی محدود است؛ از آن نتیجهٔ سخت‌افزاری یا برتری یادگیری تقویتی نمی‌گیریم.']
(p/'R21-گزارش-پیشخور-فیزیک‌محور.txt').write_text('\n'.join(text)+'\n')
files=['R21_PROTOCOL.md','R21_RUN.md','r21.py','run.sh','finish.py','freeze.json','frozen-cases.csv','R21-summary.csv','R21-summary.json','R21-گزارش-پیشخور-فیزیک‌محور.txt',*[f'{s}-fit-data.npz' for s in seeds],*[f'lock-{s}.json' for s in seeds],*[f'{r}.{x}' for r in routes for x in ('csv.gz','json','log')],*[f'R21-structured-feedforward.{x}' for x in ('png','svg','pdf')]]
with zipfile.ZipFile(p/'R21-evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(f)
 z.writestr('SHA256SUMS.txt',''.join(f'{hashlib.sha256((p/f).read_bytes()).hexdigest()}  {f}\n' for f in files))
with zipfile.ZipFile(p/'R21-evidence.zip') as z:assert z.testzip() is None
print(json.dumps(out,indent=2))
