from pathlib import Path
import csv,gzip,json,hashlib,zipfile
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
routes=('primary','transfer','excite');noises=('clean','mild')
seeds=(61,62,63)
methods=('classic','adaptive',*(f'{s}-{m}' for s in seeds for m in ('primary','coverage')))
all_rows=[];ntrace=0
for route in routes:
 rr=json.loads((p/f'{route}.json').read_text())
 assert len(rr)==192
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
        'effort_nm2_s':float(np.mean([r['effort_nm2_s'] for r in b])) if b else None}
with (p/'R19-summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=next(iter(D.values())).keys());w.writeheader();w.writerows(D.values())
def get(path,n,g,m):
 a=D[path,n,g,m]
 return a['rmse_deg'] if a['attempted']==a['completed'] else None
def arm(path,n,g,a):
 v=[get(path,n,g,f'{s}-{a}') for s in seeds]
 return float(np.mean(v)) if None not in v else None
table={f'{path}-{n}-{g}':{m:(get(path,n,g,m) if m in ('classic','adaptive') else arm(path,n,g,m)) for m in ('classic','adaptive','primary','coverage')} for path in routes for n in noises for g in ('ALL','C')}
pairs={}
for g in ('ALL','C'):
 for m in ('primary','classic','adaptive'):
  win=total=0
  for path in routes:
   for n in noises:
    for s in seeds:
     b=get(path,n,g,f'{s}-coverage');a=get(path,n,g,f'{s}-{m}' if m=='primary' else m)
     total+=1;win+=a is not None and b is not None and b<a
  pairs[g,m]=[win,total]
out={'rollouts':len(all_rows),'completions':sum(r['complete'] for r in all_rows),'trace_samples':ntrace,'results':table,'wins':{f'{g}-{m}':v for (g,m),v in pairs.items()},
     'validation':{str(s):json.loads((p/f'lock-{s}.json').read_text()) for s in seeds}}
(p/'R19-summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axs=plt.subplots(2,3,figsize=(11,6),layout='constrained')
for j,path in enumerate(routes):
 for i,g in enumerate(('ALL','C')):
  ax=axs[i,j]
  for k,m in enumerate(('classic','adaptive','primary','coverage')):
   v=[table[f'{path}-{n}-{g}'][m] for n in noises]
   ax.bar(np.arange(2)+(k-1.5)*.19,[float('nan') if z is None else z for z in v],.17,color=['#31445F','#698590','#B87739','#148483'][k],label=('Nominal CT','Adaptive CT','Primary-only imitation','Coverage + precision')[k])
  ax.set_xticks(range(2),['Clean','Mild noise'])
  ax.set_ylabel(('All uncertainty types','Friction only')[i]+' (deg)' if j==0 else '')
  ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
  if i==0:ax.set_title(path.capitalize(),loc='left',weight='bold')
axs[0,0].legend(frameon=False,fontsize=7)
fig.suptitle('R19 | Supervised torque imitation coverage pilot (lower is better)',weight='bold')
for ext in ('png','svg','pdf'):fig.savefig(p/f'R19-coverage-precision.{ext}',dpi=300)
def fmt(x):return '—' if x is None else f'{x:.3f}'
text=['آزمایش ۴۸ (R19): پوشش چند مسیر و دقت تقلید گشتاور','',
'هدف: بررسی اینکه پوشش مسیرهای بیشتر و نمونه‌های نزدیک به حرکت مرجع، خطای شبکه را کم می‌کند یا نه.',
'روش: دو شبکهٔ هم‌اندازه برای هر بذر، با تعداد داده، گام آموزش و معلم گشتاور برابر آموزش دیدند. یکی فقط مسیر اصلی را دید؛ دیگری از مسیرهای متنوع و نمونه‌های نزدیک‌تر به مرجع استفاده کرد. این تقلید نظارت‌شده است، نه یادگیری تقویتی. تغییرها هم‌زمان‌اند و سهم دقیق هر تغییر معلوم نیست.',
f'راستی‌آزمایی: {out["rollouts"]} اجرا، {out["completions"]} پایان کامل و {ntrace} نمونهٔ زمانی دوباره بررسی شد.',
'','خطای مشترک مفصل‌ها در درجه، میانگین سه بذر شبکه:',
'مسیر | نویز | گروه | اسمی | تطبیقی | تقلید مسیر اصلی | تقلید متنوع']
for path in routes:
 for n in noises:
  for g in ('ALL','C'):
   v=table[f'{path}-{n}-{g}']
   text.append(' | '.join([path,n,'همه' if g=='ALL' else 'فقط اصطکاک',*[fmt(v[m]) for m in ('classic','adaptive','primary','coverage')]]))
text+=['',f"مدل متنوع در گروه فقط اصطکاک در {pairs['C','primary'][0]} از ۱۸ مقایسه از شبکهٔ مسیر اصلی، در {pairs['C','classic'][0]} از ۱۸ از کنترل اسمی و در {pairs['C','adaptive'][0]} از ۱۸ از کنترل تطبیقی دقیق‌تر بود.",
'این نتیجه بررسی امکان‌پذیری در شبیه‌ساز است؛ تکرار روی نمونه‌ها و خانواده‌های تازه و جدا کردن اثر مسیر از اثر نمونه‌گیری لازم است.']
(p/'R19-گزارش-پوشش-مسیر.txt').write_text('\n'.join(text)+'\n')
files=['NEXT_R20.md','R19_RUN.md','R19_PROTOCOL.md','r19.py','finish.py','freeze.json','frozen-cases.csv','R19-summary.csv','R19-summary.json','R19-گزارش-پوشش-مسیر.txt',*[f'{s}-{m}.pt' for s in seeds for m in ('primary','coverage')],*[f'lock-{s}.json' for s in seeds],*[f'{r}.{x}' for r in routes for x in ('csv.gz','json','log')],*[f'R19-coverage-precision.{x}' for x in ('png','svg','pdf')]]
with zipfile.ZipFile(p/'R19-evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(p/f,f)
 z.writestr('SHA256SUMS.txt',''.join(f'{hashlib.sha256((p/f).read_bytes()).hexdigest()}  {f}\n' for f in files))
with zipfile.ZipFile(p/'R19-evidence.zip') as z:assert z.testzip() is None
print(json.dumps(out,indent=2))
