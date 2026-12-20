from pathlib import Path
import csv,gzip,json,hashlib,zipfile
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
routes=('slow-holdout','multi-holdout');noises=('clean','mild','stress')
methods=('classic','adaptive','structured-causal')
all_rows=[];ntrace=0
for route in routes:
 rr=json.loads((p/f'{route}.json').read_text())
 assert len(rr)==486
 t=defaultdict(list)
 with gzip.open(p/f'{route}.csv.gz','rt') as f:
  for a in csv.DictReader(f):
   x=[float(a[k]) for k in ('t','err1_deg','err2_deg','u1','u2','term','trunc')]
   assert np.isfinite(x).all() and abs(x[3])<=20.000001 and abs(x[4])<=8.000001
   t[a['noise'],a['case'],a['start'],a['method']].append(x)
 expected={(n,g+str(i),str(j),m) for n in noises for g in 'BCD' for i in range(1,7) for j in (1,2,3) for m in methods}
 assert t.keys()==expected and {(x['noise'],x['case'],x['start'],x['method']) for x in rr}==expected
 for r in rr:
  x=np.array(t[r['noise'],r['case'],r['start'],r['method']]);ntrace+=len(x)
  assert len(x)==r['n'] and abs(r['duration_s']-x[-1,0])<1e-10
  assert np.all(np.diff(x[:,0])>0) and bool(x[-1,6])==r['complete'] and bool(x[-1,5])!=r['complete']
  assert np.all(x[:-1,5:]==0) and np.allclose(np.abs(x[:,3:5]).max(axis=0),r['peak_torque_Nm'])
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
   for m in methods:
    a=[r for r in all_rows if r['path']==path and r['noise']==n and r['method']==m and (g=='ALL' or r['case'][0]==g)]
    b=[r for r in a if r['complete']]
    D[path,n,g,m]={'path':path,'noise':n,'stratum':g,'method':m,'attempted':len(a),'completed':len(b),'rmse_deg':float(np.mean([r['joint_score_deg'] for r in b])) if b else None,
        'effort_nm2_s':float(np.mean([r['effort_nm2_s'] for r in b])) if b else None,'peak_joint1_nm':max(r['peak_torque_Nm'][0] for r in a),'peak_joint2_nm':max(r['peak_torque_Nm'][1] for r in a)}
with (p/'R22-summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=next(iter(D.values())).keys());w.writeheader();w.writerows(D.values())
effects=[]
for j,path in enumerate(routes):
 for i,n in enumerate(noises):
  for g in 'BCD':
   for comparator in ('classic','adaptive'):
    a={ (r['case'],r['start']):r for r in all_rows if (r['path'],r['noise'],r['case'][0],r['method'])==(path,n,g,comparator) }
    b={ (r['case'],r['start']):r for r in all_rows if (r['path'],r['noise'],r['case'][0],r['method'])==(path,n,g,'structured-causal') }
    assert a.keys()==b.keys()
    good=all(a[k]['complete'] and b[k]['complete'] for k in a)
    if not good:
     effects.append(dict(path=path,noise=n,stratum=g,comparator=comparator,n_physical=6,all_complete=False,rmse_delta_deg=None,rmse_pct_reduction=None,delta95_deg=None,effort_ratio=None))
     continue
    ids=sorted({k[0] for k in a});assert len(ids)==6
    cluster=np.array([np.mean([a[k]['joint_score_deg']-b[k]['joint_score_deg'] for k in a if k[0]==c]) for c in ids])
    rg=np.random.default_rng(2026122052+10*j+i)
    boot=cluster[rg.integers(0,6,(6000,6))].mean(axis=1)
    c=np.mean([r['joint_score_deg'] for r in a.values()])
    ea=np.mean([r['effort_nm2_s'] for r in a.values()]);eb=np.mean([r['effort_nm2_s'] for r in b.values()])
    effects.append(dict(path=path,noise=n,stratum=g,comparator=comparator,n_physical=6,all_complete=True,rmse_delta_deg=float(cluster.mean()),
      rmse_pct_reduction=float(100*cluster.mean()/c),delta95_deg=np.quantile(boot,[.025,.975]).tolist(),effort_ratio=float(eb/ea)))
with (p/'R22-paired-effects.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=effects[0].keys());w.writeheader();w.writerows(effects)
complete=sum(x['complete'] for x in all_rows)
C=[x for x in effects if x['stratum']=='C']
cg=all(x['all_complete'] and x['rmse_delta_deg']>=0 and x['effort_ratio']<=1.05 for x in C) and complete==len(all_rows)
bg=cg and all(x['all_complete'] and x['rmse_delta_deg']>=0 for x in effects if x['stratum'] in 'BD' and x['comparator']=='adaptive')
out={'rollouts':len(all_rows),'completions':complete,'trace_samples':ntrace,'C_claim_gate':cg,'broad_claim_gate':bg,'paired':effects,
     'summary':{f'{r}-{n}-{g}':{m:D[r,n,g,m] for m in methods} for r in routes for n in noises for g in ('ALL',*'BCD')}}
(p/'R22-summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axs=plt.subplots(2,3,figsize=(11,6),layout='constrained')
for j,n in enumerate(noises):
 for i,r in enumerate(routes):
  a=axs[i,j]
  for k,g in enumerate('BCD'):
   q=next(z for z in effects if (z['path'],z['noise'],z['stratum'],z['comparator'])==(r,n,g,'adaptive'))
   if q['delta95_deg'] is not None:
    v=q['rmse_delta_deg'];l,h=q['delta95_deg']
    a.errorbar(k,v,yerr=[[max(0.,v-l)],[max(0.,h-v)]],fmt='o',color=['#2d4262','#24867d','#b77137'][k],capsize=3)
  a.axhline(0,color='#29415b',lw=.8);a.set_xlim(-.45,2.45);a.set_xticks(range(3),('Mass','Friction','Combined'))
  if i==0:a.set_title(n.capitalize()+' noise',loc='left',weight='bold')
  if j==0:a.set_ylabel(('Slow route' if i==0 else 'Multi-frequency route')+'\nRMSE reduction (deg)')
  a.grid(axis='y',alpha=.25);a.set_axisbelow(True)
fig.suptitle('R22 | Causal structured controller vs adaptive CT: paired bootstrap by plant',weight='bold')
for ext in ('png','svg','pdf'):fig.savefig(p/f'R22-independent-confirmation.{ext}',dpi=300)
def fmt(x):return '—' if x is None else f'{x:.3f}'
text=['آزمایش ۵۱ (R22): تأیید مستقل کنترل‌گر پیش‌خور ساختاری','',
'روش: کنترل‌گر ساختاری علّی R21 بدون تنظیم دوباره در دو مسیر تازه و در سه سطح نویز همراه با کنترل اسمی و تطبیقی مقایسه شد. در هر گروه عدم قطعیت شش سامانهٔ مستقل با سه نقطهٔ شروع بررسی شدند. این مرحله یادگیری تقویتی یا آزمایش سخت‌افزاری نیست.',
f'راستی‌آزمایی: {out["rollouts"]} اجرا، {out["completions"]} پایان کامل و {ntrace} نمونهٔ زمانی دوباره بررسی شد.',
'','فقط اصطکاک: مسیر | نویز | اسمی | تطبیقی | ساختاری علّی | درصد کاهش نسبت به تطبیقی']
for r in routes:
 for n in noises:
  q=next(z for z in C if (z['path'],z['noise'],z['comparator'])==(r,n,'adaptive'))
  vals=[D[r,n,'C',m]['rmse_deg'] for m in methods]
  text.append(' | '.join([r,n,*[fmt(x) for x in vals],fmt(q['rmse_pct_reduction'])+'٪']))
text+=['',f"شرط عدم افت در فقط اصطکاک و تلاش گشتاور: {'پاس شد' if cg else 'پاس نشد'}.",
f"شرط عدم افت در هر سه گروه نسبت به مقایسه‌های از پیش تعیین‌شده: {'پاس شد' if bg else 'پاس نشد'}.",
'حدود عدم قطعیت از نمونه‌گیری دوبارهٔ سامانه‌های فیزیکی به دست آمده، نه از شمردن نمونه‌های زمانی به‌عنوان داده‌های مستقل. موارد موفق و ناموفق جدا ثبت شده‌اند.']
(p/'R22-گزارش-تأیید-مستقل.txt').write_text('\n'.join(text)+'\n')
files=['R22_PROTOCOL.md','R22_RUN.md','r22.py','run.sh','finish.py','freeze.json','frozen-cases.csv','R22-summary.csv','R22-paired-effects.csv','R22-summary.json','R22-گزارش-تأیید-مستقل.txt',*[f'{r}.{x}' for r in routes for x in ('csv.gz','json','log')],*[f'R22-independent-confirmation.{x}' for x in ('png','svg','pdf')]]
with zipfile.ZipFile(p/'R22-evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(f)
 z.writestr('SHA256SUMS.txt',''.join(f'{hashlib.sha256((p/f).read_bytes()).hexdigest()}  {f}\n' for f in files))
with zipfile.ZipFile(p/'R22-evidence.zip') as z:assert z.testzip() is None
print(json.dumps(out,indent=2))
