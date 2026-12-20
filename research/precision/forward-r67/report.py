from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent;D=P/'run'
def js(p):return json.loads(Path(p).read_text())
L=js(D/'lock.json');S=js(D/'selection.json');R=js(D/'rest-scores.json')+js(D/'moving-scores.json')
arms=['dob','frozen','scalar','axis','learned']; tiers=['rest','moving']; kinds=['tipUp','tipDown','viscUp','viscDown','bothUp','bothDown']
strata=[f'{p}-{n}' for p in kinds for n in ('mild','stress')]
groups=['change','sham','tip','visc','both',*kinds,*strata,'sham0','shamL']
names=dict(dob='DOB',frozen='R57',scalar='Scalar fixed',axis='Joint fixed',learned='R66 learned')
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
 a,s=m['axis']['change'],m['scalar']['change'];h,g=m['axis']['sham'],m['scalar']['sham']
 return dict(complete=all(z['complete']==z['cal_complete']==z['n'] for z in (a,s,h,g)),
  shoulder=a['late'] is not None and s['late'] is not None and a['late'][0]<=s['late'][0]+.10,
  elbow=a['late'] is not None and s['late'] is not None and a['late'][1]<=min(s['late'][1]-.10,.9*s['late'][1]),
  sustained=a['sustained']>=max(.75*a['n'],s['sustained']), finish=a['finish']>=s['finish'],
  strata=all(within(m['axis'][k],m['scalar'][k],'late',.10) for k in strata),
  sham=within(h,g,'late',.15) and effort(h,g),effort=effort(a,s))
G={t:gates(M[t]) for t in tiers}
idx={(r['case']['id'],r['arm']):r['score'] for r in R}
pair={}
for t in tiers:
 pair[t]={}
 for g in groups:
  obs=[]
  for r in R:
   if r['arm']!='axis' or r['case']['tier']!=t or not in_group(r['case'],g):continue
   a=r['score'];b=idx[r['case']['id'],'scalar']
   if a['complete'] and b['complete'] and a['late'] is not None and b['late'] is not None:obs.append(np.array(a['late'])-b['late'])
  pair[t][g]=dict(n=len(obs),mean=np.mean(obs,axis=0).tolist() if obs else None,elbow_wins=sum(bool(x[1]<-1e-10) for x in obs),elbow_ties=sum(bool(abs(x[1])<=1e-10) for x in obs))
(P/'R67-summary.json').write_text(json.dumps(dict(metrics=M,gates=G,pairs=pair,selection=S,learned=L['learned']),indent=2))
with (P/'R67-by-stratum.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['tier','arm','group','attempts','complete','sustained','finish',*[f'{k}_J{j}' for k in keys for j in (1,2)]])
 for t in tiers:
  for a in arms:
   for g in groups:
    x=M[t][a][g];w.writerow([t,a,g,x['n'],x['complete'],x['sustained'],x['finish'],*[y for k in keys for y in (x[k] or [None,None])]])
with (P/'R67-cases.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['id','tier','type','noise','arm','complete','reason','sustained','finish',*[f'{k}_J{j}' for k in keys for j in (1,2)]])
 for r in R:
  c=r['case'];x=r['score'];w.writerow([c['id'],c['tier'],c['plant'],c['noise'],r['arm'],x['complete'],x['end'],x['sustained'],x['finish_band'],*[y for k in keys for y in (x[k] or [None,None])]])
fig,ax=plt.subplots(2,3,figsize=(14,7),layout='constrained')
fig.suptitle('R67 | Same torque limits, fixed scalar versus separate joint weights',weight='bold',fontsize=17)
for t,row in zip(tiers,ax):
 for j,a in enumerate(row):
  label=('Shoulder late RMSE (deg)','Elbow late RMSE (deg)','Sustained fraction')[j]
  v=[M[t][k]['change']['late'][j] if j<2 else M[t][k]['change']['sustained']/24 for k in arms]
  a.bar(range(5),v,color=['#607891','#af793f','#817f99','#007e75','#497cba'])
  for i,q in enumerate(v):a.text(i,q+max(v)*.018,f'{q:.3f}',ha='center',fontsize=8)
  a.set_xticks(range(5),[names[k] for k in arms],rotation=14);a.set_title(t.capitalize()+' / '+label);a.spines[['top','right']].set_visible(False)
  a.set_ylim(0,1.10 if j==2 else max(v)*1.18)
  if j==2:a.axhline(.75,color='#9d3441',lw=1,ls='--',label='75% floor');a.legend(fontsize=8,loc='lower right')
for ext in ('svg','png','pdf'):fig.savefig(P/f'R67-blend.{ext}',dpi=180)
ch={ 'complete':'تکمیل همه اجراها و کالیبراسیون‌ها','shoulder':'شانه','elbow':'حداقل مزیت آرنج','sustained':'بازیابی پایدار','finish':'بازیابی انتهایی','strata':'محافظ نوع تغییر و نویز','sham':'حالت شاهد','effort':'هزینه گشتاور'}
r=f"""# R67 | آیا قفل کردن وزن شانه و آرنج به هم، عملکرد را محدود می‌کند؟

در هر لحظه دو پیشنهاد برای اصلاح گشتاور داریم: مشاهده‌گر اغتشاش R65 و اصلاح یادگرفته‌شدهٔ ثابت R57 (بذر ۵۵۱۰۱). وزن صفر یعنی پیشنهاد مشاهده‌گر، وزن یک یعنی پیشنهاد R57. R66 برای هر دو مفصل یک وزن داشت. در R67 بررسی کردیم که آیا آزاد کردن این دو وزن، بدون افزایش بودجهٔ عملگر، به نتیجهٔ بهتری می‌رسد. این آزمایش آموزشی دوباره نیست؛ هر دو شبکهٔ ثابت، دقیقاً نُه گزینه دارند و یک انتخاب برای همهٔ شرایط انجام می‌دهند.

## آنچه قفل شد
- دو بانک جدا، هر کدام ۶۴ اجرای پایهٔ همتا: در سکون و حرکت هر کدام ۲۴ تغییر و ۸ شاهد. بار، اصطکاک ویسکوز و هردو، به تفکیک جهت تغییر و دو سطح نویز. تأخیر حسگر صفر است؛ ضربهٔ فیزیکی واقعی مدل نشده.
- گزینه‌های اسکالر: ۰ تا ۱ با گام ۰٫۱۲۵ برای هر دو مفصل. گزینه‌های دوبعدی: ۰، ۰٫۵ یا ۱ برای هر مفصل. معیار مشترک: تکمیل، کسری از ۷۵٪ پایداری، محافظ‌های شانه/گشتاور/شاهد/زیرگروه، شمار بازیابی، سپس خطا و تلاش.
- انتخاب فقط روی اعتبارسنجی: اسکالر **{S['scalar']}** و دوبعدی **{S['axis']}**. مدل قبلی R66 ({L['learned']['seed']} در {L['learned']['steps']} گام) برای زمینهٔ مقایسه است و از اعتبارسنجی همان R66 انتخاب شد، نه آزمون R67.
- امکان اعمال هر مؤلفه بین دو پیشنهاد مجاز است. سقف اصلاح شانه و آرنج ۱٫۲۰ و ۰٫۶۰ و سقف کل هر مفصل ۲۰ و ۸ نیوتن‌متر است. این کار جهت برداری اصلاح قبلی را حفظ نمی‌کند؛ بنابراین خطا، اثر شانه و گشتاور واقعی جدا حساب می‌شوند.

## نتیجهٔ آزمون کنارگذاشته‌شده
| وضعیت | روش | RMSE دیرهنگام شانه / آرنج (درجه) | بازیابی پایدار | باند پایان | تکمیل تغییر |
|---|---|---:|---:|---:|---:|
"""
for t in tiers:
 for a in arms:
  x=M[t][a]['change'];j=' / '.join(f'{v:.3f}' for v in x['late']);r+=f"| {t} | {names[a]} | {j} | {x['sustained']}/{x['n']} | {x['finish']}/{x['n']} | {x['complete']}/{x['n']} |\n"
for t in tiers:
 g=G[t];p=pair[t]['change'];r+=f"\n**{t}:** تغییر زوجی میانگین شانه / آرنج (دوبعدی منهای تک‌وزن): {p['mean'][0]:+.3f}° / {p['mean'][1]:+.3f}°. آرنج در {p['elbow_wins']}/{p['n']} مورد بهتر و در {p['elbow_ties']} مورد برابر است. حکم همهٔ معیارها: {'قبول' if all(g.values()) else 'رد'}. معیارهای ردشده: {', '.join(ch[k] for k,v in g.items() if not v) or 'هیچ‌کدام'}.\n"
r+="\n**تفسیر:** این آزمون دربارهٔ دو شبکهٔ کوچک و وزن‌های ثابت، در همین توزیع شبیه‌سازی است. حتی یک تفاوت معنی‌دارِ مهندسی در بخشی از آزمایش، برتری کنترل مستقلِ آموخته‌شده یا رفتار سخت‌افزار را اثبات نمی‌کند. اگر شبکهٔ دوبعدی روی همان قطر انتخاب شده باشد، آزمون برتری تجربی انتخاب را پشتیبانی نکرده؛ این نتیجه ناتوانی تمام وزن‌های مستقل را ثابت نمی‌کند. جزئیات شاهد، بیشینهٔ خطای زودهنگام، انرژی گشتاور و خانواده/نویز در CSVها ثبت شده‌اند.\n\n"
if S['axis']==[0.,0.]:
 r+="شبکهٔ دوبعدی در اعتبارسنجی اصلاح یادگرفته‌شده را برای **هر دو مفصل** کنار گذاشت و خود مشاهده‌گر را انتخاب کرد. پس هر برتری یا ضعف آن در آزمون نهایی دربارهٔ همان مشاهده‌گر در برابر یک ترکیب اسکالر کم‌وزن است، نه شاهدی بر سودِ تغییر مستقل جهت اصلاح. این نتیجه به تفکیک ابعاد در شبکهٔ درشت نیز محدود است: شبکهٔ اسکالر وزن ۰٫۱۲۵ را داشت که در شبکهٔ دوبعدی وجود نداشت. شمار گزینه‌ها یکسان بود، اما شبکهٔ دوبعدی کنار قطر تفکیک ریزتری نداشت.\n\n"
r+="در مسیرِ مدل یادگرفته‌شدهٔ مقایسه‌ای، یک خطای گرد کردن در عدد ۳۲بیتی قبل از اجرای کامل شناسایی شد. پس از نگه داشتن ردپای قبلی، همان فرمول اسکالر R66 با دقت ۶۴بیتی بازپخش شد؛ وزن‌ها، معیارها و سقف‌ها عوض نشدند. لاگ و پروندهٔ بازآغاز قابل ممیزی‌اند.\n\n"
r+='برابری شاخه‌های ثابت با اجرای اولیه: '+(P/'fixed-crosscheck.log').read_text().strip()+'\n\n'
r+='ممیزی مستقل: '+(P/'audit.log').read_text().strip()+'\n'
(P/'R67-گزارش.md').write_text(r)
print(json.dumps(dict(gates=G,weights={k:S[k] for k in ('scalar','axis')},paired={t:pair[t]['change'] for t in tiers}),indent=1))
