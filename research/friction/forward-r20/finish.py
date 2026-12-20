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
methods=('classic','adaptive',*(f'{s}-{m}' for s in seeds for m in ('frozen','synthetic','visited')))
all_rows=[];ntrace=0
for route in routes:
 rr=json.loads((p/f'{route}.json').read_text())
 assert len(rr)==264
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
with (p/'R20-summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=next(iter(D.values())).keys());w.writeheader();w.writerows(D.values())
def get(path,n,g,m,key='rmse_deg'):
 a=D[path,n,g,m]
 return a[key] if a['attempted']==a['completed'] else None
def arm(path,n,g,a):
 v=[get(path,n,g,f'{s}-{a}') for s in seeds]
 return float(np.mean(v)) if None not in v else None
table={f'{path}-{n}-{g}':{m:(get(path,n,g,m) if m in ('classic','adaptive') else arm(path,n,g,m)) for m in ('classic','adaptive','frozen','synthetic','visited')} for path in routes for n in noises for g in ('ALL','C')}
pairs={}
for g in ('ALL','C'):
 for m in ('frozen','synthetic','classic','adaptive'):
  win=total=0
  for path in routes:
   for n in noises:
    for s in seeds:
     b=get(path,n,g,f'{s}-visited');a=get(path,n,g,f'{s}-{m}' if m in ('frozen','synthetic') else m)
     total+=1;win+=a is not None and b is not None and b<a
  pairs[g,m]=[win,total]
gates=[]
for path in routes:
 for n in noises:
  for s in seeds:
   q=get(path,n,'C',f'{s}-visited');a=get(path,n,'C','classic');b=get(path,n,'C','adaptive')
   e=get(path,n,'C',f'{s}-visited','effort_nm2_s');e1=get(path,n,'C','classic','effort_nm2_s');e2=get(path,n,'C','adaptive','effort_nm2_s')
   broad=[]
   for g in ('B','D'):
    aa=get(path,n,g,f'{s}-visited');bb=get(path,n,g,'adaptive');broad.append(aa is not None and bb is not None and aa<=bb)
   gates.append({'path':path,'noise':n,'seed':s,'rmse_no_regression':None not in (q,a,b) and q<=min(a,b),
      'effort_max_5pct':None not in (e,e1,e2) and e<=1.05*min(e1,e2),'B_and_D_no_regression':all(broad)})
complete=sum(r['complete'] for r in all_rows)
weights={str(s):json.loads((p/f'lock-{s}.json').read_text()) for s in seeds}
for s,a in weights.items():
 for arm_,r in a.items():
  zz=np.load(p/f'{s}-{arm_}-training.npz')
  assert len(zz['X'])==len(zz['Y'])==r['equally_weighted_examples']==7200
  assert hashlib.sha256(zz['X'].tobytes()+zz['Y'].tobytes()).hexdigest()==r['input_target_sha256']
  assert hashlib.sha256((p/f'{s}-{arm_}.pt').read_bytes()).hexdigest()==r['sha256']
out={'rollouts':len(all_rows),'completions':complete,'trace_samples':ntrace,'results':table,'wins':{f'{g}-{m}':v for (g,m),v in pairs.items()},
     'gates':gates,'C_claim_gate':complete==len(all_rows) and all(x['rmse_no_regression'] and x['effort_max_5pct'] for x in gates),
     'broad_claim_gate':complete==len(all_rows) and all(x['rmse_no_regression'] and x['effort_max_5pct'] and x['B_and_D_no_regression'] for x in gates)}
(p/'R20-summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axs=plt.subplots(2,3,figsize=(11,6),layout='constrained')
for j,path in enumerate(routes):
 for i,g in enumerate(('ALL','C')):
  ax=axs[i,j]
  for k,m in enumerate(('classic','adaptive','frozen','synthetic','visited')):
   v=[table[f'{path}-{n}-{g}'][m] for n in noises]
   ax.bar(np.arange(2)+(k-2)*.16,[float('nan') if z is None else z for z in v],.14,color=['#31445F','#698590','#989D75','#B87739','#148483'][k],label=('Nominal CT','Adaptive CT','Frozen R19','Synthetic labels','Visited-state labels')[k])
  ax.set_xticks(range(2),['Clean','Mild noise'])
  ax.set_ylabel(('All uncertainty types','Friction only')[i]+' (deg)' if j==0 else '')
  ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
  if i==0:ax.set_title(path.capitalize(),loc='left',weight='bold')
axs[0,0].legend(frameon=False,fontsize=7)
fig.suptitle('R20 | Bounded supervised relabeling on visited states',weight='bold')
for ext in ('png','svg','pdf'):fig.savefig(p/f'R20-relabeling.{ext}',dpi=300)
def fmt(x):return '—' if x is None else f'{x:.3f}'
text=['آزمایش ۴۹ (R20): بازبرچسب‌گذاری گشتاور روی حالت‌هایی که شبکه واقعاً تجربه می‌کند','',
'هدف: جدا از یادگیری تقویتی، بسنجیم آیا آموزش روی حالت‌های بازدیدشده فاصله تا کنترل گشتاور تطبیقی را کم می‌کند.',
'روش: در هر بذر، دو شبکه از وزن‌های یکسان R19 شروع شدند و تعداد نمونه، گام آموزش و معلم گشتاور برابر بود. در یکی نیمی از نمونه‌ها از حرکت واقعی شبکه در شبیه‌ساز و در دیگری از حالت مصنوعی بود. پارامتر واقعی تنها در معلم آفلاین استفاده شد و ورودی اجرای سیاست نبود. این مقایسه هم‌زمان واقع‌گراییِ حالت و تخمین پارامتر را تغییر می‌دهد؛ اثر جداگانهٔ هرکدام ثابت نشده است.',
f'راستی‌آزمایی: {out["rollouts"]} اجرا، {out["completions"]} پایان کامل و {ntrace} نمونهٔ زمانی دوباره بررسی شد.',
'','خطای مشترک مفصل‌ها در درجه، میانگین سه بذر شبکه:',
'مسیر | نویز | گروه | اسمی | تطبیقی | R19 ثابت | برچسب مصنوعی | حالت بازدیدشده']
for path in routes:
 for n in noises:
  for g in ('ALL','C'):
   v=table[f'{path}-{n}-{g}']
   text.append(' | '.join([path,n,'همه' if g=='ALL' else 'فقط اصطکاک',*[fmt(v[m]) for m in ('classic','adaptive','frozen','synthetic','visited')]]))
text+=['',f"مدل بازبرچسب‌گذاری در گروه فقط اصطکاک در {pairs['C','synthetic'][0]} از ۱۸ مقایسه از مدل مصنوعی، در {pairs['C','classic'][0]} از ۱۸ از کنترل اسمی و در {pairs['C','adaptive'][0]} از ۱۸ از کنترل تطبیقی دقیق‌تر بود.",
f"شرط عدم افت خطای اصطکاک: {sum(g['rmse_no_regression'] for g in gates)}/۱۸. شرط حداکثر ۵٪ افزایش تلاش گشتاور: {sum(g['effort_max_5pct'] for g in gates)}/۱۸.",
'مدل تنها در صورت احراز هم‌زمان همهٔ شروط ارتقا می‌گیرد. در صورت شکست، قدم بعد مقایسهٔ مستقل جبران‌ساز فیزیک‌محور است، نه دست‌کاری پاداش.']
(p/'R20-گزارش-بازبرچسب‌گذاری.txt').write_text('\n'.join(text)+'\n')
files=['NEXT_R21_CONDITIONAL.md','R20_PROTOCOL.md','R20_RUN.md','r20.py','run.sh','finish.py','freeze.json','frozen-cases.csv','R20-summary.csv','R20-summary.json','R20-گزارش-بازبرچسب‌گذاری.txt',*[f'{s}-{m}.pt' for s in seeds for m in ('synthetic','visited')],*[f'{s}-{m}-training.npz' for s in seeds for m in ('synthetic','visited')],*[f'lock-{s}.json' for s in seeds],*[f'{r}.{x}' for r in routes for x in ('csv.gz','json','log')],*[f'R20-relabeling.{x}' for x in ('png','svg','pdf')]]
with zipfile.ZipFile(p/'R20-evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(p/f,f)
 z.writestr('SHA256SUMS.txt',''.join(f'{hashlib.sha256((p/f).read_bytes()).hexdigest()}  {f}\n' for f in files))
with zipfile.ZipFile(p/'R20-evidence.zip') as z:assert z.testzip() is None
print(json.dumps(out,indent=2))
