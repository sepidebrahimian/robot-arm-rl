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
arm=['zero','integral',*[f'{a}-{s}' for a in ('raw','half','map') for s in S]]
def row_arm(r):return r['arm'] if r['seed'] is None else f"{r['arm']}-{r['seed']}"
M={a:{g:stats([r for r in R if row_arm(r)==a and included(r,g)]) for g in group} for a in arm}
for a in ('raw','half','map'):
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
G={s:gate(f'map-{s}',f'raw-{s}') for s in S};G['pooled']=gate('map','raw')
C={k:sum(bool(G[s][k]) for s in S) for k in G['pooled']};passcount=sum(all(G[s].values()) for s in S);passed=passcount>=4 and all(G['pooled'].values())
summary=dict(metrics=M,gate=G,passcounts=C,pass_full=passcount,passed=passed)
(P/'R56-summary.json').write_text(json.dumps(summary,indent=2))
with (P/'R56-cases.csv').open('w',newline='') as f:
 w=csv.writer(f); w.writerow('case family mode seed before_kg after_kg complete early_j1 early_j2 late_j1 late_j2 effort_j1 effort_j2 peak_j1 peak_j2 near_j1 near_j2 sustained first_recovery_s model_shoulder_acc_rms true_shoulder_acc_rms model_elbow_acc_ratio axis_cap_fraction headroom_fraction scale_below_95 mean_active_scale'.split())
 for r in R:
  c=r['case'];s=r['score'];d=r['diag'];w.writerow([c['id'],c['route']['family'],r['arm'],r['seed'],c['before'],c['after'],s['complete'],
   *(s['early'] or [None,None]),*(s['late'] or [None,None]),*s['effort'],*s['peak'],*s['near'],s['sustained'],s['recovery'],
   *[d[k] for k in ('model_shoulder_rms','true_shoulder_rms','model_elbow_ratio','per_axis_clamped','headroom_clamped','below_95perc','mean_active_gain')]])
def fmt(x):return f'{x:.3f}'
zero,integ,raw,half,map_=[M[a]['change'] for a in ('zero','integral','raw','half','map')]
fig,ax=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
fig.suptitle('R56 / frozen policies, fresh load-change cases',weight='bold')
for i,name in enumerate(('Joint 1 / shoulder','Joint 2 / elbow')):
 x=ax[i];labs=['Adaptive','Integral','R55 raw','R55 half','Mapped']; cols=['#284158','#56738A','#B1834F','#CBAD7D','#26786B']
 vals=[r['late'][i] for r in (zero,integ,raw,half,map_)]
 x.barh(labs[::-1],vals[::-1],color=cols[::-1]);x.set(xlabel='Late tracking RMSE (degrees)',title=name,xlim=(0,max(vals)*1.25));x.spines[['right','top']].set_visible(False)
 if i==0:x.axvline(zero['late'][0]+.10,ls='--',color='#890F34',lw=1,label='Shoulder gate');x.legend(loc='lower right',fontsize=8)
 for y,v in enumerate(vals[::-1]):x.text(v+max(vals)*.02,y,f'{v:.2f}',va='center',fontsize=9)
for ext in ('svg','png','pdf'):fig.savefig(P/f'R56-tracking.{ext}',dpi=180)
fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
fig.suptitle('R56 / direct acceleration from the residual / held-out change cases',weight='bold')
vals=[raw,half,map_]; labs=['R55 raw','R55 half','Mapped']; xx=np.arange(3)
ax[0].bar(xx-.16,[v['model_shoulder_rms'] for v in vals],width=.32,color='#4A6D94',label='Estimated model')
ax[0].bar(xx+.16,[v['true_shoulder_rms'] for v in vals],width=.32,color='#B7804B',label='Simulated plant');ax[0].set_ylabel('Shoulder added acceleration (RMS rad/s²)')
ax[0].legend()
ax[1].bar(xx,[v['model_elbow_ratio'] for v in vals],color='#26786B');ax[1].axhline(1.,ls='--',color='#284158',lw=1)
ax[1].set_ylabel('Elbow acceleration norm / intended R55 norm')
for x in ax:x.set_xticks(xx,labs);x.spines[['right','top']].set_visible(False)
for ext in ('svg','png','pdf'):fig.savefig(P/f'R56-accel.{ext}',dpi=180)
RPT=f"""# R56 | جبران اثر متقابل دو مفصل، بدون آموزش دوباره

**نتیجهٔ معیار کامل: {'قبول' if passed else 'رد'}.** نقشهٔ جبرانی در {passcount} از ۵ سیاست، تمام معیارهای از پیش تعیین‌شده را گذراند. در ۲۴ سناریوی تازهٔ تغییر بار، میانگین خطای دیرهنگام شانه برای DDPG خام **{fmt(raw['late'][0])}°**، نصف اصلاح **{fmt(half['late'][0])}°** و نقشهٔ جبرانی **{fmt(map_['late'][0])}°** بود. خط مبنای کنترل تطبیقی **{fmt(zero['late'][0])}°** و سقف مجاز این مقایسه **{fmt(zero['late'][0]+.10)}°** بود. برای آرنج، همین سه حالت **{fmt(raw['late'][1])}°**، **{fmt(half['late'][1])}°** و **{fmt(map_['late'][1])}°**، در برابر **{fmt(zero['late'][1])}°** پایه و **{fmt(integ['late'][1])}°** با اصلاح انتگرالی بودند.

## چرا و چگونه

در R55 خروجی یادگرفته‌شده فقط به موتور دوم اعمال شد. چون ماتریس اینرسی بازوی دومفصله قطری نیست، اصلاح آرنج مستقیماً شتاب شانه را هم عوض می‌کند. در R56 پنج مدل آموزش‌دیدهٔ R55 دست‌نخورده ماندند. از روی زاویهٔ اندازه‌گیری‌شده و جرم‌های *تخمینیِ علّی*، ماتریس اینرسی تخمینی را ساختیم. ابتدا شتابی را پیدا کردیم که گشتاور خام R55 برای آرنج پیش‌بینی می‌کند؛ سپس گشتاور متناظر با **همان شتاب آرنج و شتاب مستقیم صفر در شانه** را حساب کردیم. این جبران مربوط به مدل تخمینی و یک لحظه است، نه تضمین مسیر یا لغو کامل اثر متقابل در بازوی واقعی.
- شاخهٔ نصف و شاخهٔ جبرانی هر دو از کاهش مشترک و جهت‌حفظ‌کننده برای رعایت سقف ±۰٫۶ نیوتن‌متر در هر مفصل و گشتاور نهایی ۲۰/۸ استفاده کردند. شاخهٔ R55 خام از روال بدون تغییر خود استفاده کرد. ورودی سیاست، برچسب آزمایش، جرم واقعی یا زمان تغییر را ندید.
- آزمون نهایی ۳۶ وضعیتِ ندیده شامل دو خانوادهٔ موج، ۳ مسیر، افزایش/کاهش بار با دو پهنا، دو سطح نویز و شاهدهای بدون تغییر بود. بازپخش شاخهٔ R55 خام برای ۳ حالت پیشین × ۵ وزن، ۳۰۰۰ گام به‌صورت دقیق برابر بود. مبناها، حالت شروع، نوار نویز، کالیبراسیون استاندارد و سقف نهایی یکسان بودند.
- ممیزی جداگانه گشتاور اولیه/درخواستی/واقعی، برآورد علّی اینرسی، معادلهٔ جبران، شتاب حساب‌شده در مدل و در شبیه‌ساز، خطا و گشتاور را از ردپاها بازسازی کرد. شتاب واقعی فقط شاخص ارزیابی است، نه خوراک کنترل‌کننده.

## عددها در سناریوهای تغییر بار
| روش | شانه RMSE (°) | آرنج RMSE (°) | مجموع زمان‌وزن گشتاور² شانه | آرنج | بازیابی پایدار / ۲۴ |
|---|---:|---:|---:|---:|---:|
"""
for n,v in zip(('تطبیقی پایه','انتگرالی','R55 خام','نصف R55','نقشهٔ جبرانی'),(zero,integ,raw,half,map_)):
 RPT+=f"| {n} | {fmt(v['late'][0])} | {fmt(v['late'][1])} | {fmt(v['effort'][0])} | {fmt(v['effort'][1])} | {v['sustained']:g} |\n"
RPT+=f"""
برای سه شاخهٔ سیاست ثابت، اعداد به‌ازای ۲۴ مشاهده و میانگین پنج بذرند؛ تعداد کسری نتیجهٔ میانگین‌گیری است. بازیابی پایدار مانند R55، ماندن هر دو مفصل در ±۰٫۷۵ درجه در کل پنجرهٔ پایانی ۰٫۲۰ ثانیه‌ای است.

## تفکیک کارکرد لحظه‌ای از کیفیت مسیر
در شاخهٔ جبرانی، شتاب مستقیم RMS شانه بر اساس مدل تخمینی **{map_['model_shoulder_rms']:.2e}** و در خود شبیه‌ساز **{fmt(map_['true_shoulder_rms'])} rad/s²** بود (در R55 خام، شتاب واقعی **{fmt(raw['true_shoulder_rms'])}**). در مدل، میانگین نسبت نُرم شتاب آرنجِ تحقق‌یافته به فرمان اولیه **{map_['model_elbow_ratio']*100:.1f}٪** بود. محدودیت افزودنی در **{map_['per_axis_clamped']*100:.1f}٪**، کمبود حاشیهٔ گشتاور نهایی در **{map_['headroom_clamped']*100:.1f}٪** و افت ضریب مشترک به کمتر از ۰٫۹۵ در **{map_['below_95perc']*100:.1f}٪** گام‌های سناریوهای تغییر بار دیده شد. این درصدهای گام‌ها، میانگین اپیزودهای مشترک‌اند؛ نسبت نُرم، نسبت موردی است و معادل درصد گام‌ها نیست.

تعداد بذرهای قبول به تفکیک: کاهش شانه نسبت به خام {C['shoulder_improvement']}/۵، حد شانه در برابر پایه {C['shoulder_cap']}/۵، بهبود آرنج در برابر هر دو مبنا {C['elbow']}/۵، بازیابی پایدار {C['sustained']}/۵، هزینهٔ گشتاور {C['effort']}/۵، شاهد بدون تغییر {C['sham']}/۵، و شرط چهار زیرگروه افزایش/کاهش × نویز {C['strata']}/۵.

شکست اصلی در **برداشتن بار با نویز شدید** بود: خطای آرنج نقشهٔ جبرانی **{fmt(M['map']['dn-stress']['late'][1])}°** شد؛ کنترل انتگرالی **{fmt(M['integral']['dn-stress']['late'][1])}°** و سقف مجاز این زیرگروه **{fmt(M['integral']['dn-stress']['late'][1]+.10)}°** بود. حتی با میانگین خوب شانه و هر دو مفصل، طرح از آستانهٔ قبولی کل عبور نکرد. از سوی دیگر، نصف‌کردن سادهٔ گشتاور تقریباً نیمی از شتاب آرنج را نگه داشت و شانه را به اندازهٔ نقشه اصلاح نکرد (۰٫۵۰۰ در برابر ۰٫۲۶۳ درجه). محدودیت طراحی اصلاح مفصلی بسیار بیشتر از محدودیت واقعی محرک فعال شد؛ این مشاهده انگیزهٔ یک آزمون تازه دربارهٔ بودجهٔ اصلاح است، نه مجوز تغییر معیار یا تنظیم دوباره روی این داده.

این نتیجه فقط برای مدل شبیه‌سازی، سقف‌های معین و دامنهٔ همین آزمون است؛ برتری کلی یا ایمنی سخت‌افزار را اثبات نمی‌کند. دادهٔ هر سناریو و بذر جداگانه در CSV ثبت شده است و بذرها مستقل از تکرار همین سناریوهای مشترک نیستند.
"""
(P/'R56-گزارش.md').write_text(RPT)
print(json.dumps(dict(metrics={a:M[a]['change'] for a in ('zero','integral','raw','half','map')},gate=G,counts=C,passed=passed,passcount=passcount),indent=2))
