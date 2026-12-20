from pathlib import Path
import csv,json,gzip
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent;D=P/'run'
def js(p):return json.loads(Path(p).read_text())
L=js(D/'lock.json');R=js(D/'rest-scores.json')+js(D/'moving-scores.json')
arms=['dob','frozen','scalar','predictive']; tiers=['rest','moving']; kinds=['tipUp','tipDown','viscUp','viscDown','bothUp','bothDown']
strata=[f'{p}-{n}' for p in kinds for n in ('mild','stress')]
groups=['change','sham','tip','visc','both',*kinds,*strata,'sham0','shamL']
names=dict(dob='DOB',frozen='R57',scalar='Scalar fixed',predictive='Preview')
keys=['late','early','early_error_peak','rmse','effort','peak','near','torque_rms','alpha_mean']
def in_group(c,g):
 p=c['plant']
 return g=='change' and p in kinds or g=='sham' and p.startswith('sham') or g in ('tip','visc','both') and p.startswith(g) or g in (p,p+'-'+c['noise'])
def stats(rows):
 m=[q['score'] for q in rows];ok=[x for x in m if x['complete']]
 def avg(k):
  q=[x[k] for x in ok if x[k] is not None];return np.mean(q,axis=0).tolist() if q else None
 return dict(n=len(m),complete=len(ok),cal_complete=sum(r['cal']['complete'] for r in rows),sustained=sum(x['sustained'] for x in ok),finish=sum(x['finish_band'] for x in ok),**{k:avg(k) for k in keys})
M={t:{a:{g:stats([r for r in R if r['case']['tier']==t and r['arm']==a and in_group(r['case'],g)]) for g in groups} for a in arms} for t in tiers}
def within(a,b,k,lim):
 return a[k] is not None and b[k] is not None and bool(np.all(np.asarray(a[k])<=np.asarray(b[k])+lim))
def effort(a,b):
 return a['effort'] is not None and b['effort'] is not None and bool(np.all(np.array(a['effort'])<=np.array(b['effort'])*1.05))
def gates(m):
 a=m['predictive']['change'];h=m['predictive']['sham']; refs=('dob','frozen','scalar')
 return dict(complete=all(z['complete']==z['cal_complete']==z['n'] for u in arms for z in (m[u]['change'],m[u]['sham'])),
  shoulder=all(a['late'][0]<=m[r]['change']['late'][0]+.10 for r in refs),
  elbow=all(a['late'][1]<=min(m[r]['change']['late'][1]-.10,.9*m[r]['change']['late'][1]) for r in refs),
  sustained=a['sustained']>=max(.75*a['n'],*[m[r]['change']['sustained'] for r in refs]),
  finish=all(a['finish']>=m[r]['change']['finish'] for r in refs),
  strata=all(within(m['predictive'][k],m[r][k],'late',.10) for k in strata for r in refs),
  sham=all(within(h,m[r]['sham'],'late',.15) and effort(h,m[r]['sham']) for r in refs),
  effort=all(effort(a,m[r]['change']) for r in refs))
G={t:gates(M[t]) for t in tiers}
idx={(r['case']['id'],r['arm']):r['score'] for r in R}
pair={}
for t in tiers:
 pair[t]={}
 for g in groups:
  obs=[]
  for r in R:
   if r['arm']!='predictive' or r['case']['tier']!=t or not in_group(r['case'],g):continue
   a=r['score'];b=idx[r['case']['id'],'scalar']
   if a['complete'] and b['complete'] and a['late'] is not None and b['late'] is not None:obs.append(np.array(a['late'])-b['late'])
  pair[t][g]=dict(n=len(obs),mean=np.mean(obs,axis=0).tolist() if obs else None,elbow_wins=sum(bool(x[1]<-1e-10) for x in obs),elbow_ties=sum(bool(abs(x[1])<=1e-10) for x in obs))
switch={}
for t in tiers:
 q={}
 for line in gzip.open(D/f'{t}.jsonl.gz','rt'):
  r0=json.loads(line)
  if r0['arm']!='predictive':continue
  if '-sham' in r0['id']:key='sham'
  else:key='change'
  a=np.array([v['alpha'][0] for v in r0['tr']])
  row=q.setdefault(key,dict(n=0,bins=[0]*5,changes=0,large=0))
  row['n']+=len(a);row['bins']=[x+int(np.count_nonzero(a==v)) for x,v in zip(row['bins'],L['choices'])]
  row['changes']+=int(np.sum(abs(np.diff(a))>1e-10));row['large']+=int(np.sum(abs(np.diff(a))>=.5))
 switch[t]=q
(P/'R68-summary.json').write_text(json.dumps(dict(metrics=M,gates=G,pairs=pair,switch=switch,choices=L['choices']),indent=2))
with (P/'R68-by-stratum.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['tier','arm','group','attempts','complete','sustained','finish',*[f'{k}_J{j}' for k in keys for j in (1,2)]])
 for t in tiers:
  for a in arms:
   for g in groups:
    x=M[t][a][g];w.writerow([t,a,g,x['n'],x['complete'],x['sustained'],x['finish'],*[y for k in keys for y in (x[k] or [None,None])]])
with (P/'R68-cases.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['id','tier','type','noise','arm','complete','reason','sustained','finish',*[f'{k}_J{j}' for k in keys for j in (1,2)]])
 for r in R:
  c=r['case'];x=r['score'];w.writerow([c['id'],c['tier'],c['plant'],c['noise'],r['arm'],x['complete'],x['end'],x['sustained'],x['finish_band'],*[y for k in keys for y in (x[k] or [None,None])]])
fig,ax=plt.subplots(2,3,figsize=(14,7),layout='constrained')
fig.suptitle('R68 | Same torque limits, causal receding-horizon arbitration',weight='bold',fontsize=17)
for t,row in zip(tiers,ax):
 for j,a in enumerate(row):
  label=('Shoulder late RMSE (deg)','Elbow late RMSE (deg)','Sustained fraction')[j]
  v=[M[t][k]['change']['late'][j] if j<2 else M[t][k]['change']['sustained']/24 for k in arms]
  a.bar(range(4),v,color=['#607891','#af793f','#817f99','#007e75','#497cba'])
  for i,q in enumerate(v):a.text(i,q+max(v)*.018,f'{q:.3f}',ha='center',fontsize=8)
  a.set_xticks(range(4),[names[k] for k in arms],rotation=14);a.set_title(t.capitalize()+' / '+label);a.spines[['top','right']].set_visible(False)
  a.set_ylim(0,1.10 if j==2 else max(v)*1.18)
  if j==2:a.axhline(.75,color='#9d3441',lw=1,ls='--',label='75% floor');a.legend(fontsize=8,loc='lower right')
for ext in ('svg','png','pdf'):fig.savefig(P/f'R68-blend.{ext}',dpi=180)
ch={ 'complete':'تکمیل همه اجراها و کالیبراسیون‌ها','shoulder':'شانه','elbow':'حداقل مزیت آرنج','sustained':'بازیابی پایدار','finish':'بازیابی انتهایی','strata':'محافظ نوع تغییر و نویز','sham':'حالت شاهد','effort':'هزینه گشتاور'}
r=f"""# R68 | انتخاب وزن کنترل با نگاه ۸۰ میلی‌ثانیه‌ای

در هر گام، مشاهده‌گر اغتشاش R65 و اصلاح ثابت DDPG از R57 (بذر ۵۵۱۰۱) دو پیشنهاد گشتاور می‌دهند. نسخهٔ پیش‌بین، هر بار پنج ترکیب وزنی ۰، ۰٫۲۵، ۰٫۵، ۰٫۷۵ و ۱ را در چهار گام ۲۰ میلی‌ثانیه‌ای روی **مدل تخمینی** امتحان می‌کند و فقط انتخاب همین گام را اعمال می‌کند. در هر گام آیندهٔ فرضی، کنترل پایه با فرمان مسیر و حالت پیش‌بینی‌شده دوباره محاسبه و پیشنهاد نگه‌داشته‌شده به فضای باقی‌ماندهٔ گشتاور پروجکت می‌شود. هیچ آموزش یا انتخاب وزن از روی آزمون، و هیچ دسترسی به تغییر واقعی بار/اصطکاک، اندازه‌گیری آینده یا حالت واقعی وجود ندارد. دانستن مرجع آینده، پیش‌فرض این روش است.

- معیار پیش‌بینی شامل خطای زاویه (وزن آرنج بیشتر از شانه)، خطای سرعت، تلاش گشتاور، اندازهٔ اصلاح و جریمهٔ کوچک تغییر وزن است. مدل تخمینی در افق ثابت می‌ماند؛ کنترل پایه با بازخورد فرضی دوباره محاسبه می‌شود، اما دو پیشنهاد کنترلی جدید از آینده فرض نمی‌شوند.
- دو سر ترکیب و روش تک‌وزن ۰٫۱۲۵ که مستقل در R67 قفل شده بود در همان نوارهای نویز و مسیرها اجرا شدند. چهار شاخه محدودیت اصلاح ۱٫۲۰ و ۰٫۶۰ و سقف کل ۲۰ و ۸ نیوتن‌متر دارند.
- بانک قفل‌شده تازه: سکون و حرکت هر کدام ۲۴ تغییر و ۸ شاهد. بار، اصطکاک ویسکوز و هردو، به تفکیک جهت تغییر و دو سطح نویز؛ بدون تأخیر حسگر و بدون ضربهٔ واقعی.
- الهام کلی از [پژوهش Gholami و Sharifi](https://doi.org/10.1016/j.robot.2026.105689) است، نه پیاده‌سازی یا بازتولید آن. مقاله ورودی مجازیِ سطح شتاب را در یک گام و بدون پیش‌نمای مسیر محاسبه می‌کند؛ اینجا چهار گام و انتخاب وزن گسسته با مرجع معلوم داریم.

## نتیجهٔ آزمون کنارگذاشته‌شده
| وضعیت | روش | RMSE دیرهنگام شانه / آرنج (درجه) | بازیابی پایدار | باند پایان | تکمیل تغییر |
|---|---|---:|---:|---:|---:|
"""
for t in tiers:
 for a in arms:
  x=M[t][a]['change'];j=' / '.join(f'{v:.3f}' for v in x['late']);r+=f"| {t} | {names[a]} | {j} | {x['sustained']}/{x['n']} | {x['finish']}/{x['n']} | {x['complete']}/{x['n']} |\n"
for t in tiers:
 g=G[t];p=pair[t]['change'];r+=f"\n**{t}:** تغییر زوجی میانگین شانه / آرنج (پیش‌بین منهای تک‌وزن ثابت): {p['mean'][0]:+.3f}° / {p['mean'][1]:+.3f}°. آرنج در {p['elbow_wins']}/{p['n']} مورد بهتر و در {p['elbow_ties']} مورد برابر است. حکم همهٔ معیارها: {'قبول' if all(g.values()) else 'رد'}. معیارهای ردشده: {', '.join(ch[k] for k,v in g.items() if not v) or 'هیچ‌کدام'}.\n"
r+="\n**تفسیر:** پیش‌بینی سود را تنها در همین شبیه‌سازی، افق و وزن‌های قفل‌شده می‌آزماید. معیار ارتقا مقایسه با هر سه مرجع است، نه فقط وزن ثابت، و بهترین مقدار خطا به‌تنهایی دلیل ارتقا نیست. تعداد تغییرات وزن برای بررسی رفتار نوسانی و سهم هر وزن ثبت شده‌اند. این آزمایش تضمین پایداری، کار روی تأخیر حسگر، یا نتیجهٔ سخت‌افزاری نیست.\n\n"
r+='## رفتار وزن\n'
for t in tiers:
 for group,d in switch[t].items():
  r+=f"- {t}/{group}: سهم وزن‌ها (از ۰ تا ۱): {d['bins']}؛ تغییر در {d['changes']} گام، که {d['large']} بار اندازهٔ تغییر حداقل ۰٫۵ بود.\n"
r+='\n'
r+='ممیزی مستقل: '+(P/'audit.log').read_text().strip()+'\n'
(P/'R68-گزارش.md').write_text(r)
print(json.dumps(dict(gates=G,switch=switch,paired={t:pair[t]['change'] for t in tiers}),indent=1))
