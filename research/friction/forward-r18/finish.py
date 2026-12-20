import csv,gzip,json,sys,hashlib,zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
routes=('primary','transfer','excite'); noises=('clean','mild')
methods=('classic','adaptive',*(f'{s}-{m}' for s in (11,22,33) for m in ('causal','zero','oracle')))
all_rows=[]; tracecount=0
for route in routes:
    rows=json.loads((p/f'{route}.json').read_text()); assert len(rows)==396
    expected={(n,g+str(i),s,m) for n in noises for g in 'BCD' for i in (1,2) for s in (1,2,3) for m in methods}
    assert {(a['noise'],a['case'],a['start'],a['method']) for a in rows}==expected
    traces=defaultdict(list)
    with gzip.open(p/f'{route}.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            v=[float(r[k]) for k in ('t','err1_deg','err2_deg','u1','u2')]
            assert np.isfinite(v).all() and abs(v[3])<=20.000001 and abs(v[4])<=8.000001
            traces[(r['noise'],r['case'],int(r['start']),r['method'])].append((*v,int(r['term']),int(r['trunc'])))
    assert traces.keys()==expected
    for r in rows:
        a=np.array(traces[(r['noise'],r['case'],r['start'],r['method'])])
        assert r['n']==len(a) and abs(r['duration_s']-a[-1,0])<1e-10
        assert np.all(np.diff(a[:,0])>0) and bool(a[-1,6])==r['complete'] and bool(a[-1,5])!=r['complete']
        assert np.all(a[:-1,5:]==0) and np.allclose(np.abs(a[:,3:5]).max(axis=0),r['peak_torque_Nm'])
        if r['complete']:
            assert len(a)==200 and np.allclose(np.sqrt(np.mean(a[:,1:3]**2,axis=0)),r['rmse_deg'],rtol=0,atol=1e-10)
            assert np.isclose(np.sum(np.diff(np.r_[0,a[:,0]])*np.sum(a[:,3:5]**2,axis=1)),r['effort_nm2_s'],rtol=0,atol=1e-10)
        else:
            assert r['joint_score_deg'] is None
        tracecount+=len(a)
    all_rows.extend(rows)
summary=[]
for path in routes:
 for noise in noises:
  for group in ('ALL',*'BCD'):
   for method in methods:
    rr=[r for r in all_rows if r['path']==path and r['noise']==noise and (group=='ALL' or r['case'][0]==group) and r['method']==method]
    ok=[r for r in rr if r['complete']]
    row={'route':path,'noise':noise,'group':group,'method':method,'n':len(rr),'completed':len(ok)}
    for name in ('joint_score_deg','effort_nm2_s','near_limit_pct'):
        row[name]=float(np.mean([r[name] for r in ok])) if ok else None
    row['peak_u1'],row['peak_u2']=np.max([r['peak_torque_Nm'] for r in rr],axis=0)
    err=np.abs([np.array(r['truth'][2:])-np.array(r['est'][2:]) for r in rr])
    nom=np.abs([np.array(r['truth'][2:])-.05 for r in rr])
    row['b_terminal_mae']=float(err.mean());row['b_nominal_mae']=float(nom.mean());row['friction_info_min_eig_median']=float(np.median([r['friction_info_eigenvalue'][0] for r in rr]))
    summary.append(row)
k={(r['route'],r['noise'],r['group'],r['method']):r for r in summary}
with (p/'R18-summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
def row(path,noise,method):return k[path,noise,'C',method]
def mean(path,noise,mode):
    vals=[row(path,noise,f'{s}-{mode}') for s in (11,22,33)]
    return float(np.mean([v['joint_score_deg'] for v in vals])) if all(v['completed'] for v in vals) else None
headline={}
for path in routes:
 for noise in noises:
    slug=f'{path}-{noise}'
    headline[slug]={'rmse':{m:row(path,noise,m)['joint_score_deg'] if m in ('classic','adaptive') else mean(path,noise,m) for m in ('classic','adaptive','causal','zero','oracle')},
      'est_error':{m:row(path,noise,m)['b_terminal_mae'] for m in ('adaptive','11-causal','22-causal','33-causal')},
      'nominal_est_error':row(path,noise,'classic')['b_nominal_mae'],
      'obs':row(path,noise,'adaptive')['friction_info_min_eig_median'],
      'all_rmse':{m:k[path,noise,'ALL',m]['joint_score_deg'] for m in ('classic','adaptive','11-causal','22-causal','33-causal')}}
for r in all_rows:
    assert r['peak_q_rad']<np.pi or not r['complete']
    assert r['peak_dq_rad_s']<8 or not r['complete']
oracle_beats={'classic':0,'adaptive':0};oracle_improves=0
for path in routes[:2]:
 for noise in noises:
  for s in (11,22,33):
    q=row(path,noise,f'{s}-oracle')['joint_score_deg'];c=row(path,noise,f'{s}-causal')['joint_score_deg']
    oracle_improves+=q is not None and c is not None and q<c
    for m in oracle_beats:oracle_beats[m]+=q is not None and q<row(path,noise,m)['joint_score_deg']
out={'matched_rollouts':len(all_rows),'complete':sum(x['complete'] for x in all_rows),'trace_samples':tracecount,
     'oracle_beats_out_of_12':oracle_beats,'oracle_improves_vs_causal_out_of_12':oracle_improves,'friction_only':headline}
(p/'R18-summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
fig,axs=plt.subplots(2,3,figsize=(11.4,6),layout='constrained')
cols=['#334961','#227E89','#A85F32','#785B9C','#CB933C']
names=('Nominal CT','Adaptive CT','Actor: causal','Actor: zeroed','Actor: oracle friction')
for i,noise in enumerate(noises):
 for j,route in enumerate(routes):
    ax=axs[i,j]
    for k,m in enumerate(('classic','adaptive','causal','zero','oracle')):
       v=headline[f'{route}-{noise}']['rmse'][m]
       ax.bar(k,float('nan') if v is None else v,width=.72,label=names[k],color=cols[k])
    ax.set_xticks(range(5),('CT','Adapt.','Causal','Zero','Oracle'),fontsize=8)
    ax.set_ylabel('Mean joint RMSE (deg)' if j==0 else '')
    if i==0:ax.set_title(('Primary','Transfer','Excitation')[j],loc='left',weight='bold')
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.set_ylim(bottom=0)
for j in range(3):
 hi=max(axs[i,j].get_ylim()[1] for i in range(2))
 for i in range(2):axs[i,j].set_ylim(0,hi*1.04)
axs[0,0].annotate('Clean sensor',(-.34,.5),xycoords='axes fraction',rotation=90,ha='center',va='center',fontsize=8)
axs[1,0].annotate('Mild sensor noise',(-.34,.5),xycoords='axes fraction',rotation=90,ha='center',va='center',fontsize=8)
fig.suptitle('R18 | Friction-only tracking: frozen actors and matched baselines',weight='bold')
for ext in ('png','svg','pdf'):fig.savefig(p/f'R18-friction-diagnostic.{ext}',dpi=300)
def fmt(x):return '–' if x is None else f'{x:.3f}'
lines=['آزمایش ۴۷ (R18): ریشه‌یابی افت دقت وقتی فقط اصطکاک تغییر می‌کند','',
'هدف: مشخص کنیم ضعف دقت در آزمون قبل از تخمین اصطکاک است یا از نحوهٔ استفادهٔ شبکه از آن. این آزمایش آموزشی یا مقایسهٔ DDPG نیست. هیچ مدل یا تنظیمی روی داده‌های آزمون عوض نشده است.',
'روش: کنترل کلاسیک اسمی، کنترل گشتاور تطبیقی، و سه سیاست ثابت با ورودی تخمین علّی، حذف کانال‌های تخمینی یا اصطکاک واقعی شبیه‌ساز مقایسه شدند. در حالت آخر تخمین جرم همچنان علّی است. اصطکاک واقعی فقط برای تشخیص علت استفاده شده و در عمل دادهٔ قابل مشاهده نیست.',
f'راستی‌آزمایی: {out["matched_rollouts"]} اجرای جفت‌شده؛ {out["complete"]} پایان کامل؛ بازحساب مستقیم خطای هر مفصل و گشتاور از {tracecount} نمونهٔ زمانی و کنترل سقف گشتاور ۲۰ و ۸ نیوتن‌متر.',
'',
'فقط اصطکاک، میانگین RMSE درجه (هر مسیر و نویز جداگانه):',
'مسیر | نویز | کلاسیک | تطبیقی | شبکه علّی | حذف تخمین | اصطکاک واقعی']
routes_fa={'primary':'اصلی','transfer':'انتقال','excite':'تحریک'}
for path in routes:
 for noise in noises:
    s=headline[f'{path}-{noise}']
    lines.append(' | '.join([routes_fa[path], 'بدون نویز' if noise=='clean' else 'نویز ملایم', *[fmt(s['rmse'][m]) for m in ('classic','adaptive','causal','zero','oracle')]]))
lines+=['',f'در مسیر اصلی و انتقال، اصطکاک دقیق در {oracle_improves} از ۱۲ مقایسهٔ سیاست/مسیر/نویز از تخمین علّی بهتر بود؛ در {oracle_beats["classic"]} از ۱۲ مورد از کلاسیک اسمی و در {oracle_beats["adaptive"]} از ۱۲ مورد از تطبیقی بهتر بود.',
'محدودیت: دو نمونهٔ فیزیکی تازه در هر گروه با سه شروع مشترک، برای تشخیص اولیه؛ نتیجهٔ سخت‌افزاری یا اثبات کلی نیست. تحریک مسیر را عوض می‌کند و سطح سختی یکسانی نمی‌سازد. حذف ورودی هم معادل آموزش مجدد بدون آن نیست.',
('قدم بعد: چون دانستن اصطکاک واقعی به‌طور یکنواخت مشکل را حل نکرد، ابتدا خطای تقریب و حساسیت شبکه به اصطکاک را مستقل از تخمین بسنجیم؛ بعد معلم گشتاور و روش تطبیقی را روی همان شرایط جفت‌شده ارزیابی کنیم.' if oracle_beats['classic']<12 or oracle_beats['adaptive']<12 else 'قدم بعد: روی برآورد علّی اصطکاک و مشاهده‌پذیری کار کنیم و نتیجه را با دادهٔ تازه بسنجیم.')]
(p/'R18-گزارش-ریشه‌یابی-اصطکاک.txt').write_text('\n'.join(lines)+'\n')
files=['R18_RUN.md','NEXT_R19.md','R18_PROTOCOL.md','r18.py','finish.py','freeze.json','scenarios.csv','R18-summary.csv','R18-summary.json','R18-گزارش-ریشه‌یابی-اصطکاک.txt',*[f'{r}.{x}' for r in routes for x in ('csv.gz','json','log')],*[f'R18-friction-diagnostic.{x}' for x in ('png','svg','pdf')]]
with zipfile.ZipFile(p/'R18-evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(p/f,f)
 z.writestr('SHA256SUMS.txt',''.join(f'{hashlib.sha256((p/f).read_bytes()).hexdigest()}  {f}\n' for f in files))
with zipfile.ZipFile(p/'R18-evidence.zip') as z:assert z.testzip() is None
print(json.dumps(out,indent=2))
