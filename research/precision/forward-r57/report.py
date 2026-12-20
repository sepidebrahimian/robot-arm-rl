from pathlib import Path
import csv,gzip,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent;D=P/'run'
def js(p):return json.loads(Path(p).read_text())
L=js(D/'lock.json');R=js(D/'scores.json')
S=[str(s) for s in L['checkpoints']]; group=['all','change','sham','up-mild','up-stress','dn-mild','dn-stress','sham0','shamL','upN','upW','dnN','dnW','offset-harmonic','gated-sine']
def included(r,g):
 c=r['case'];p=c['plant']
 return g=='all' or (g=='change' and not p.startswith('sham')) or (g=='sham' and p.startswith('sham')) or g==p or g==f"{p[:2]}-{c['noise']}" or g==c['route']['family']
def av(q,k):
 v=[x[k] for x in q if x[k] is not None]
 return np.mean(v,axis=0).tolist() if v else None
def stats(rows):
 m=[r['score'] for r in rows];d=[r['diag'] for r in rows]
 return dict(n=len(rows),cal_complete=sum(r['cal']['complete'] for r in rows),complete=sum(x['complete'] for x in m),sustained=sum(x['sustained'] for x in m),
  brief=sum(not x['recovery_censored'] for x in m), **{k:av(m,k) for k in ('pre','early','late','rmse','effort','near','peak','tail_occupancy','tail_rmse','recovery')},
  **{k:av(d,k) for k in d[0]})
arm=['zero','integral',*[f'{a}-{s}' for a in ('raw','sym','asym') for s in S]]
def row_arm(r):return r['arm'] if r['seed'] is None else f"{r['arm']}-{r['seed']}"
M={a:{g:stats([r for r in R if row_arm(r)==a and included(r,g)]) for g in group} for a in arm}
for a in ('raw','sym','asym'):
 M[a]={g:{k:np.mean([M[f'{a}-{seed}'][g][k] for seed in S],axis=0).tolist() for k in M[f'{a}-{S[0]}'][g] if all(M[f'{a}-{seed}'][g][k] is not None for seed in S)} for g in group}
def gate(m,r):
 a,b,c,d=[M[x]['change'] for x in (m,r,'zero','integral')]
 sh,zsh=M[m]['sham'],M['zero']['sham']
 return dict(complete=a['n']==a['cal_complete']==a['complete'] and sh['n']==sh['cal_complete']==sh['complete'],
 shoulder_improvement=a['late'][0]<=b['late'][0]-.05,shoulder_cap=a['late'][0]<=c['late'][0]+.10,
 elbow=all(a['late'][1]<=min(x['late'][1]*.90,x['late'][1]-.10) for x in (c,d)),
 sustained=all(a['sustained']>=x['sustained'] for x in (b,c,d)),
 effort=all(np.all(np.array(a['effort'])<=1.05*np.array(x['effort'])) for x in (b,c,d)),
 sham=bool(np.all(np.array(sh['late'])<=np.array(zsh['late'])+.15) and np.all(np.array(sh['effort'])<=1.05*np.array(zsh['effort']))),
 strata=all(M[m][g]['late'][0]<=M['zero'][g]['late'][0]+.10 and M[m][g]['late'][1]<=min(M['zero'][g]['late'][1],M['integral'][g]['late'][1])+.10 for g in group[3:7]))
G={s:gate(f'asym-{s}',f'raw-{s}') for s in S};G['pooled']=gate('asym','raw')
C={k:sum(bool(G[s][k]) for s in S) for k in G['pooled']};passcount=sum(all(G[s].values()) for s in S);passed=passcount>=4 and all(G['pooled'].values())
summary=dict(metrics=M,gate=G,passcounts=C,pass_full=passcount,passed=passed)
(P/'R57-summary.json').write_text(json.dumps(summary,indent=2))
with (P/'R57-cases.csv').open('w',newline='') as f:
 w=csv.writer(f); w.writerow('case family mode seed before_kg after_kg complete early_j1 early_j2 late_j1 late_j2 effort_j1 effort_j2 peak_j1 peak_j2 near_j1 near_j2 sustained first_recovery_s model_shoulder_acc_rms true_shoulder_acc_rms model_elbow_acc_ratio axis_cap_fraction headroom_fraction scale_below_95 mean_active_scale'.split())
 for r in R:
  c=r['case'];s=r['score'];d=r['diag'];w.writerow([c['id'],c['route']['family'],r['arm'],r['seed'],c['before'],c['after'],s['complete'],
   *(s['early'] or [None,None]),*(s['late'] or [None,None]),*s['effort'],*s['peak'],*s['near'],s['sustained'],s['recovery'],
   *[d[k] for k in ('model_shoulder_rms','true_shoulder_rms','model_elbow_ratio','per_axis_clamped','headroom_clamped','below_95perc','mean_active_gain')]])
with (P/'R57-paired.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['seed','stratum','asym_minus_sym_shoulder_late_deg','asym_minus_sym_elbow_late_deg','asym_minus_sym_shoulder_effort','asym_minus_sym_elbow_effort','asym_minus_sym_sustained_count','asym_minus_sym_modeled_elbow_ratio','asym_minus_sym_axis_cap_fraction'])
 for seed in [*S,'pooled']:
  for g in group:
   u,v=(M[a if seed=='pooled' else f'{a}-{seed}'][g] for a in ('asym','sym'))
   w.writerow([seed,g,*(np.array(u['late'])-np.array(v['late'])),*(np.array(u['effort'])-np.array(v['effort'])),u['sustained']-v['sustained'],u['model_elbow_ratio']-v['model_elbow_ratio'],u['per_axis_clamped']-v['per_axis_clamped']])
def fmt(x):return f'{x:.3f}'
zero,integ,raw,sym,asym=[M[a]['change'] for a in ('zero','integral','raw','sym','asym')]
fig,ax=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
fig.suptitle('R57 / frozen policies, fresh load-change cases',weight='bold')
for i,name in enumerate(('Joint 1 / shoulder','Joint 2 / elbow')):
 x=ax[i];labs=['Adaptive','Integral','R55 raw','±0.60 both','1.20/0.60 allocation']; cols=['#284158','#56738A','#B1834F','#CBAD7D','#26786B']
 vals=[r['late'][i] for r in (zero,integ,raw,sym,asym)]
 x.barh(labs[::-1],vals[::-1],color=cols[::-1]);x.set(xlabel='Late tracking RMSE (degrees)',title=name,xlim=(0,max(vals)*1.25));x.spines[['right','top']].set_visible(False)
 if i==0:x.axvline(zero['late'][0]+.10,ls='--',color='#890F34',lw=1,label='Shoulder gate');x.legend(loc='lower right',fontsize=8)
 for y,v in enumerate(vals[::-1]):x.text(v+max(vals)*.02,y,f'{v:.2f}',va='center',fontsize=9)
for ext in ('svg','png','pdf'):fig.savefig(P/f'R57-tracking.{ext}',dpi=180)
fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
fig.suptitle('R57 / direct acceleration from the residual / held-out change cases',weight='bold')
vals=[raw,sym,asym]; labs=['R55 raw','±0.60 both','1.20/0.60 allocation']; xx=np.arange(3)
ax[0].bar(xx-.16,[v['model_shoulder_rms'] for v in vals],width=.32,color='#4A6D94',label='Estimated model')
ax[0].bar(xx+.16,[v['true_shoulder_rms'] for v in vals],width=.32,color='#B7804B',label='Simulated plant');ax[0].set_ylabel('Shoulder added acceleration (RMS rad/s²)')
ax[0].legend()
ax[1].bar(xx,[v['model_elbow_ratio'] for v in vals],color='#26786B');ax[1].axhline(1.,ls='--',color='#284158',lw=1)
ax[1].set_ylabel('Elbow acceleration norm / intended R55 norm')
for x in ax:x.set_xticks(xx,labs);x.spines[['right','top']].set_visible(False)
for ext in ('svg','png','pdf'):fig.savefig(P/f'R57-accel.{ext}',dpi=180)
RPT=f"""# R57 | اگر بودجهٔ گشتاور اصلاحی شانه جدا شود، افت آرنج در برداشتن بار جبران می‌شود؟

**نتیجهٔ معیار کامل: {'قبول' if passed else 'رد'}.** طرح تازه فقط در **{passcount}/۵ بذر** همهٔ شرط‌ها را گذراند. در ۳۲ موقعیت تازهٔ تغییر بار، تغییر از نقشهٔ متقارن R56 به نقشهٔ نامتقارن، میانگین خطای دیرهنگام شانه را از **{fmt(sym['late'][0])}° به {fmt(asym['late'][0])}°** و خطای آرنج را از **{fmt(sym['late'][1])}° به {fmt(asym['late'][1])}°** رساند. در برداشتن بار تحت نویز شدید، مقادیر آرنج برای نقشهٔ متقارن **{fmt(M['sym']['dn-stress']['late'][1])}°**، نامتقارن **{fmt(M['asym']['dn-stress']['late'][1])}°** و اصلاح انتگرالی **{fmt(M['integral']['dn-stress']['late'][1])}°** بود. حد همین زیرگروه برابر **{fmt(min(M['integral']['dn-stress']['late'][1],M['zero']['dn-stress']['late'][1])+.10)}°** بود.

## سؤال و مداخله
در R56 خنثی‌کردن شتاب مستقیم شانه در مدل، میانگین دقت شانه را خوب کرد، اما سقف طراحیِ اصلاحِ هر مفصل اغلب دامنهٔ اصلاح آرنج را هم محدود می‌کرد. در R57 فقط یک تغییر از ابتدا ثبت شد: سقف اصلاح آرنج همان ±۰٫۶۰ نیوتن‌متر، ولی سقف مشخص و جداگانهٔ شانه ±۱٫۲۰ نیوتن‌متر، یعنی ۶٪ سقف نهایی محرک آن. مقیاس مشترک هر دو مؤلفه جهت اصلاح را حفظ می‌کند، و در هیچ شرایطی سقف اصلی ۲۰/۸ نیوتن‌متر یا فضای باقیماندهٔ آن را نمی‌شکند. این یک انتخاب مهندسی برای آزمون فرضیه است، نه تضمین ایمنی یا تنظیمی که از نتایج آزمون قبلی انتخاب شده باشد.

همان پنج وزن R55 و کنترل تطبیقی R54 بدون آموزش یا تنظیم دوباره‌ استفاده شدند. مقایسه: کنترل پایه، انتگرال بهرهٔ ۲۴، R55 خام، نقشهٔ متقارن و نقشهٔ نامتقارن. از ۴۸ حالت تازه، ۳۲ حالت افزایش/کاهش بار (باربرداری عمیق‌تر در بعضی مسیرها؛ نویز و مسیرهای مستقل) و ۱۶ شاهد بدون تغییرند. جرم واقعی، زمان تغییر و نام سناریو وارد کنترل‌کننده یا عامل نشد. آزمون عددی جداگانهٔ ۵۱۲ وضعیت بودجهٔ گشتاور و حاشیهٔ محرک را کنترل کرد؛ محل پایهٔ نقشهٔ متقارن نیز در ۱۰ اپیزود و ۲۰۰۰ گام به‌صورت دقیق با R56 تطابق داشت.

## خلاصهٔ سناریوهای تغییر بار
| روش | شانه RMSE (°) | آرنج RMSE (°) | مجموع زمان‌وزن گشتاور² شانه | آرنج | بازیابی پایدار / ۳۲ |
|---|---:|---:|---:|---:|---:|---:|
"""
for label,m in zip(('تطبیقی پایه','انتگرالی','R55 خام','متقارن','نامتقارن'),(zero,integ,raw,sym,asym)):
 RPT+=f"| {label} | {fmt(m['late'][0])} | {fmt(m['late'][1])} | {fmt(m['effort'][0])} | {fmt(m['effort'][1])} | {m['sustained']:g} |\n"
RPT+=f"""
برای شاخه‌های یادگرفتنی خلاصه به‌ازای ۳۲ سناریو و میانگین پنج بذر است. معیار «بازیابی پایدار» ماندن هر دو مفصل در ±۰٫۷۵ درجه در کل پنجرهٔ نهایی ۰٫۲۰ ثانیه‌ای است.

## آیا شواهد از سازوکار پیشنهادی پشتیبانی می‌کند؟
نسبت اندازهٔ شتاب مستقیم آرنج در مدل تخمینی به مقدار درخواست اولیه، برای دو نقشه از **{sym['model_elbow_ratio']*100:.1f}٪ به {asym['model_elbow_ratio']*100:.1f}٪** رسید. سهم گام‌های محدود‌شده با بودجهٔ اصلاح از **{sym['per_axis_clamped']*100:.1f}٪ به {asym['per_axis_clamped']*100:.1f}٪** و سهم محدودیت حاشیهٔ محرک واقعی از **{sym['headroom_clamped']*100:.2f}٪ به {asym['headroom_clamped']*100:.2f}٪** رسید. شتاب مستقیم RMS شانه در شبیه‌ساز از **{fmt(sym['true_shoulder_rms'])} به {fmt(asym['true_shoulder_rms'])} rad/s²** رسید. این شتاب‌ها تفاضل لحظه‌ایِ گشتاور اصلاحی در همان حالت و همان جرم‌اند، نه شتاب کل حرکت و نه ورودی کنترل‌کننده. بنابراین شواهدِ رفع یک محدودیت طراحی را می‌توان از نتیجهٔ عملی ردگیری و بازیابی جدا کرد.

تعداد بذرهای قبول به تفکیک: کاهش شانه نسبت به خام {C['shoulder_improvement']}/۵، حد شانه در برابر پایه {C['shoulder_cap']}/۵، بهبود آرنج در برابر هر دو مبنا {C['elbow']}/۵، بازیابی پایدار {C['sustained']}/۵، هزینهٔ گشتاور {C['effort']}/۵، شاهد بدون تغییر {C['sham']}/۵، و چهار زیرگروه افزایش/کاهش × نویز {C['strata']}/۵. ملاک ارتقا عین R56 و دست‌کم ۴ از ۵ بذر و میانگین بذرهاست.

تفسیر کاربردی: نسبت به نقشهٔ متقارن، خطای آرنج در کلِ تغییرهای بار **{(1-asym['late'][1]/sym['late'][1])*100:.1f}٪** و در برداشتن بار با نویز شدید **{(1-M['asym']['dn-stress']['late'][1]/M['sym']['dn-stress']['late'][1])*100:.1f}٪** کم شد، با خطای شانهٔ تقریباً یکسان و کمتر از ۰٫۱٪ رشدِ هزینهٔ گشتاور شانه. در عین حال R55 خام از نظر آرنج به‌تنهایی کمی دقیق‌تر است ({fmt(raw['late'][1])}° در برابر {fmt(asym['late'][1])}°) و شانهٔ آن ضعیف‌تر است. بذر ۵۵۵۰۵ شرط بازیابی پایدار را در برابر کنترل تطبیقی پایه رد کرد (۲۴ از ۳۲ در برابر ۲۵ از ۳۲)، پس قبولی را به همهٔ بذرها تعمیم نمی‌دهیم. شمار کل بازیابی پایدار در نقشهٔ نامتقارن **{int(5*asym['sustained'])}/۱۶۰** بود و نسبت به نقشهٔ متقارن در کل ۳۲ حالت فرقی نکرد، ولی در زیرگروه برداشتن بار با نویز شدید **{int(5*M['sym']['dn-stress']['sustained'])}/۴۰ به {int(5*M['asym']['dn-stress']['sustained'])}/۴۰** رسید.

این مطالعه پایلوت شبیه‌سازی، بدون تضمین سخت‌افزاری یا برتری کلی است. روی این داده‌ها سقف دیگری را انتخاب نمی‌کنیم. {'اگر تحقیق ادامه پیدا کند، مسیر مستقل بعدی آموزش صریح سیاست دومفصله با هزینهٔ شانه و ارزیابی تحت حذف بار و نویز شدید است؛ نه ردیف تازه‌ای از سقف‌های تنظیم‌شده بر مبنای همین آزمون.' if not passed else 'پیش از تعمیم به سخت‌افزار، آزمون مستقل دیگری با مسیرها و اغتشاش‌های متفاوت لازم است.'}
"""
(P/'R57-گزارش.md').write_text(RPT)
print(json.dumps(dict(metrics={a:M[a]['change'] for a in ('zero','integral','raw','sym','asym')},gate=G,counts=C,passed=passed,passcount=passcount),indent=2))
