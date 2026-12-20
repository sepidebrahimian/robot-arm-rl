from pathlib import Path
import csv,gzip,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent;D=P/'run'
def js(p):return json.loads(Path(p).read_text())
L=js(D/'lock.json');R=js(D/'scores.json');S=list(map(str,L['seeds']));T=('rest','moving')
C=['dob','frozen','scalar','predictive'];A=[*C,*S,*[f'direct-{s}' for s in S],*[f'projected-{s}' for s in S]]
K=('tipUp','tipDown','viscUp','viscDown','bothUp','bothDown')
# Each signed plant type and sensor noise is explicitly tested by the gate.
SG=[f'{p}-{n}' for p in K for n in ('mild','stress')]
G=['all','change','sham','sham0','shamL',*K,'tip','visc','both',*SG]
def qual(r,g):
 c=r['case'];p=c['plant']
 return g=='all' or (g=='change' and p in K) or (g=='sham' and p.startswith('sham')) or g==p or g in ('tip','visc','both') and p.startswith(g) or g==p+'-'+c['noise']
def av(q,k):
 v=[x[k] for x in q if x.get(k) is not None]
 return np.mean(v,axis=0).tolist() if v else None
def stats(rows):
 m=[r['score'] for r in rows];comp=[z for z in m if z['complete']]
 ets={k:sum(z['end']==k for z in m) for k in sorted({z['end'] for z in m})}
 return dict(n=len(rows),cal_complete=sum(r['cal']['complete'] for r in rows),complete=len(comp),sustained=sum(x['sustained'] for x in comp),
  finish=sum(x['finish_band'] for x in comp),brief=sum(not x['recovery_censored'] for x in comp),events=sum(x['event_ref_speed'] is not None for x in m),termination=ets,
  **{k:av(comp,k) for k in ('pre','early','late','rmse','effort','near','peak','tail_occupancy','tail_rmse','recovery','torque_rms','finish_rms_speed','finish_rmse','early_error_peak','increment_rms','mean_abs_dob','mean_abs_total_correction','opposite_fraction','near_residual_budget','action_mean','increment_peak','beta_rms','ray_limit_fraction','true_increment_acc_rms')},
  **{k:av(m,k) for k in ('event_ref_speed','event_actual_speed')})
M={}
for t in T:
 d=M[t]={a:{g:stats([r for r in R if r['case']['tier']==t and r['arm']==a and qual(r,g)]) for g in G} for a in A}
 for mode,keyset in (('pooled',S),('direct',[f'direct-{s}' for s in S]),('projected',[f'projected-{s}' for s in S])):
  d[mode]={g:{k:(np.mean([d[s][g][k] for s in keyset],axis=0).tolist() if all(d[s][g][k] is not None for s in keyset) else None)
   for k in d[keyset[0]][g] if k!='termination'} for g in G}
def v(m,k,i):
 return None if m[k] is None else m[k][i]
def threshold(x,y,margin):
 return x is not None and y is not None and x<=y+margin
def better(x,y):
 return x is not None and y is not None and x<=min(.9*y,y-.10)
def effort(a,b):
 return a['effort'] is not None and b['effort'] is not None and bool(np.all(np.array(a['effort'])<=1.05*np.array(b['effort'])))
def gate(d,arm):
 names=[*C,'direct','projected'] if arm=='pooled' else [*C,f'direct-{arm}',f'projected-{arm}'];r=d[arm]['change'];refs=[d[x]['change'] for x in names];s=d[arm]['sham'];ds=d['dob']['sham']
 return dict(complete=all(vv['complete']==vv['cal_complete']==vv['n'] for vv in (r,s,*refs,*[d[x]['sham'] for x in names])),
     shoulder=all(threshold(v(r,'late',0),v(z,'late',0),.10) for z in refs),
     elbow=all(better(v(r,'late',1),v(z,'late',1)) for z in refs),
     sustained=r['sustained']>=.75*r['n'] and all(r['sustained']>=z['sustained'] for z in refs),
     finish=r['finish']>=.75*r['n'] and all(r['finish']>=z['finish'] for z in refs),
     effort=all(effort(r,z) for z in refs),
     sham=all(threshold(v(s,'late',j),v(ds,'late',j),.15) for j in (0,1)) and effort(s,ds),
     strata=all(all(threshold(v(d[arm][g],'late',j),v(d[z][g],'late',j),.10) for z in names for j in (0,1)) for g in SG))
gates={}
for tier,d in M.items():
 q={s:gate(d,s) for s in [*S,'pooled']};count={k:sum(bool(q[s][k]) for s in S) for k in q['pooled']};pc=sum(all(q[s].values()) for s in S)
 gates[tier]=dict(passed=bool(pc>=4 and all(q['pooled'].values())),seed_count=pc,counts=count,clauses=q)
selections={s:js(D/s/'selected.json')['steps'] for s in S}
summary=dict(metrics=M,gates=gates,chosen=selections)
(P/'R71-summary.json').write_text(json.dumps(summary,indent=2))
with (P/'R71-cases.csv').open('w',newline='') as f:
 w=csv.writer(f); w.writerow('tier pair mode before_kg after_kg b1_pre b2_pre b1_post b2_post event_actual_speed steps completion_reason complete early_j1 early_j2 early_abs_angle_peak_j1 early_abs_angle_peak_j2 late_j1 late_j2 effort_j1 effort_j2 u_rms_j1 u_rms_j2 peak_j1 peak_j2 near_j1 near_j2 sustained finish_band first_recovery_s increment_rms_j1 increment_rms_j2 true_direct_acc_rms_j1 true_direct_acc_rms_j2 beta_rms beta_limit_fraction'.split())
 for r in R:
  c=r['case'];s=r['score'];w.writerow([c['tier'],c['pair'],r['arm'],c['before'],c['after'],*c['nuisance'][2:],*c['fr_after'],s['event_actual_speed'],s['steps'],s['end'],s['complete'],
    *(s['early'] or [None,None]),*(s['early_error_peak'] or [None,None]),*(s['late'] or [None,None]),*s['effort'],*s['torque_rms'],*s['peak'],*s['near'],s['sustained'],s['finish_band'],s['recovery'],
    *s.get('increment_rms',[None,None]),*s.get('true_increment_acc_rms',[None,None]),s.get('beta_rms'),s.get('ray_limit_fraction')])
with (P/'R71-by-group.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['tier','arm','group','attempts','complete','event_seen','shoulder_late_deg_complete','elbow_late_deg_complete','sustained','finish_band','effort_shoulder','effort_elbow','peak_shoulder','peak_elbow','early_angle_peak_shoulder','early_angle_peak_elbow','true_acc_j1','true_acc_j2','ray_clip'])
 for t in T:
  for a in [*A,'direct','projected','pooled']:
   for g in G:
    m=M[t][a][g];w.writerow([t,a,g,m['n'],m['complete'],m['events'],*(m['late'] or [None,None]),m['sustained'],m['finish'],*(m['effort'] or [None,None]),*(m['peak'] or [None,None]),*(m['early_error_peak'] or [None,None]),*(m['true_increment_acc_rms'] or [None,None]),m['ray_limit_fraction']])
with (P/'R71-validation.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['seed','checkpoint','objective','chosen'])
 for s in S:
  for r in js(D/s/'validation.json'):w.writerow([s,r['steps'],r['objective'],r['steps']==selections[s]])
def fmt(x):return '—' if x is None else f'{x:.3f}'
pairs=[*C,'direct','projected','pooled']; labels=['DOB','R57','R67 fixed','R68 preview','R70 direct','R70 projected','DDPG ray'];colors=['#354F66','#BD854F','#939DB0','#776F95','#943F48','#527B97','#267B6C']
fig,ax=plt.subplots(2,3,figsize=(17,7.7),layout='constrained')
fig.suptitle('R71 / estimated shoulder-priority residual / unseen matched routes',weight='bold')
for i,t in enumerate(T):
 for j,metric in enumerate(('late shoulder','late elbow','sustained event band')):
  x=ax[i,j]
  for b,a in enumerate(pairs):
   m=M[t][a]['change'];y=v(m,'late',j) if j<2 else m['sustained']/m['n']
   if y is not None:x.bar(b,y,.67,color=colors[b]);x.text(b,y+.015,fmt(y),ha='center',va='bottom',fontsize=8)
  x.set_xticks(range(len(labels)),labels,rotation=30,ha='right');x.set_title(f'{t.capitalize()} / {metric}')
  x.set_ylabel('Degrees' if j<2 else 'Settled fraction')
  if j==2:x.set_ylim(0,1.08);x.axhline(.75,ls='--',color='#8A1735',lw=1)
  elif max([v(M[t][a]['change'],'late',j) or 0 for a in pairs])>0:
   x.set_ylim(0,max([v(M[t][a]['change'],'late',j) or 0 for a in pairs])*1.15+.04)
  x.spines[['right','top']].set_visible(False)
for ext in ('svg','png','pdf'):fig.savefig(P/f'R71-comparison.{ext}',dpi=180)
fig,ax=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
fig.suptitle('R71 / isolated acceleration from extra correction / true simulated plant (audit only)',weight='bold')
for i,t in enumerate(T):
 a=ax[i];labs=['Direct R70','Projected R70','DDPG ray'];xx=np.arange(len(labs))
 for ji in (0,1):
  vals=[v(M[t][k]['change'],'true_increment_acc_rms',ji) or 0 for k in ('direct','projected','pooled')]
  a.bar(xx+(ji-.5)*.30,vals,.30,label=['Shoulder','Elbow'][ji],color=['#437C95','#BE935B'][ji])
 a.set_xticks(xx,labs);a.set(ylabel='Isolated acceleration RMS (rad/s²)',title=t.capitalize())
 a.spines[['right','top']].set_visible(False)
 if i==0:a.legend(fontsize=8,loc='best')
for ext in ('svg','png','pdf'):fig.savefig(P/f'R71-acceleration.{ext}',dpi=180)
RPT="""# R71 | آیا می‌شود دقت آرنج را بهتر کرد بدون این‌که شانه مستقیماً آسیب ببیند؟

در R70 آزادیِ هر دو مؤلفهٔ گشتاور به آرنج کمک کرد ولی شانه ضعیف‌تر شد. در R71 کنترل تطبیقی پایه و اصلاح مشاهده‌گر R65 دست‌نخورده‌اند. سیاست جدید فقط یک عدد علامت‌دار می‌دهد؛ گشتاور افزوده روی ستون دوم ماتریس اینرسیِ تخمینی قرار می‌گیرد. در همان لحظه و فقط در همین مدل، این گشتاور شتاب مستقیم برای آرنج و شتاب مستقیم صفر برای شانه دارد. همهٔ کران‌ها روی همان یک عدد اعمال شدند (تقاطع بازه‌های دو مفصل)، نه با بریدن جداگانهٔ دو گشتاور. سقف اصلاح کل ۱٫۲۰ و ۰٫۶۰ و سقف محرک ۲۰ و ۸ نیوتن‌متر حفظ شد. این رابطه تضمین نمی‌کند که شانه در مدل واقعی یا انتهای مسیر دقیق‌تر باشد.

سه مقایسهٔ یادگرفتنی کنار هم آمده‌اند: R70 اصلی بدون تغییر، همان ۵ وزن R70 بدون آموزش دوباره اما با نگاشت جبرانی جدید، و R71 با آموزش یک خروجی جدید. در شاخهٔ دوم فقط شتاب آرنجِ پیش‌بینی‌شده از اصلاح دو‌محورهٔ R70 روی راستای حفاظت شانه اعمال و به کران اسکالر محدود شد. اضافه بر آنها، مشاهده‌گر R65، سیاست ثابت R57، ترکیب ثابت R67 و روش پیش‌بین R68 در هر شرایط دوباره اجرا شدند. فقط R68 مرجع از قبل معلوم را جلوتر می‌بیند؛ هیچ روش جرم واقعی، برچسب نوع اغتشاش یا زمان رویداد را به‌عنوان ورودی دریافت نکرده است. پیش‌آزمون صفر خروجی را در ۴۰۰ گام با DOB و ۱۵۳۶ حالت کران را دقیق بررسی کرد.

پنج بذر × ۴۸هزار گام، ۲۵۶ وضعیت آموزش، ۳۲ وضعیت اعتبارسنجی مستقل و ۶۴ وضعیت آزمون تازه ثبت شدند. انتخاب وزن از ۱۲، ۲۴، ۳۶ و ۴۸هزار گام فقط روی اعتبارسنجی بود. هر دستهٔ حرکت/سکون شامل ۲۴ تغییر واقعی بار/ویسکوزیته/هردو (افزایش، کاهش و دو نویز) و ۸ شاهد است. این آزمون بدون تأخیر حسگر و بدون مدل ضربهٔ واقعی است.
"""
for t in T:
 g=gates[t]; s=g['counts'];lab='سکون' if t=='rest' else 'حرکت'
 RPT+=f"\n- **{lab}:** {'قبول' if g['passed'] else 'رد'}، {g['seed_count']}/۵ بذر معیار کامل. تکمیل {s['complete']}/۵، مزیت آرنج {s['elbow']}/۵، حد شانه {s['shoulder']}/۵، بازیابی {s['sustained']}/۵، پایان پایدار {s['finish']}/۵، هزینهٔ گشتاور {s['effort']}/۵، شاهدها {s['sham']}/۵، همهٔ زیرگروه‌ها {s['strata']}/۵.\n"
RPT+="""
## نتیجهٔ قابل دفاع: نگاشت مفید بود، آموزش دوباره برنده نشد

در هر دو دسته **صفر از پنج بذر تازه** معیار کامل را گذراند. آموزش دوباره روی راستای محافظ شانه خطای شانه را در سکون/حرکت به **۰٫۱۴۴°/۰٫۱۳۷°** رساند و معیار شانه و هزینهٔ گشتاور را برای هر پنج بذر رعایت کرد. ولی آرنج **۰٫۳۴۷°/۰٫۳۳۶°** شد؛ از وزن‌های ثابت R70 که فقط نگاشتشان عوض شد (**۰٫۲۵۴°/۰٫۲۴۷°**) بهتر نبود. شرط آرنج، شاهدها و تمام زیرگروه‌های علامت‌دار هم برای عامل تازه رد شدند. هیچ‌یک از **۱۲۱۶** تلاش شبیه‌ساز ناتمام نبود.

مقایسه‌ای که نقش نگاشت را جدا می‌کند همان پنج وزن ثابت است: با تغییر نگاشت، خطای شانه در سکون **۰٫۳۱۴° → ۰٫۱۴۴°** و در حرکت **۰٫۳۲۸° → ۰٫۱۳۸°** شد، با تغییر کوچک آرنج از **۰٫۲۴۴° به ۰٫۲۵۴°** و از **۰٫۲۴۵° به ۰٫۲۴۷°**. RMS تحریک مستقیم شانه در مدلِ واقعی شبیه‌ساز از **۱٫۴۵۰ به ۰٫۰۴۰** در سکون و از **۱٫۵۰۴ به ۰٫۰۴۱ rad/s²** در حرکت رسید. در مقابل، بخشی از پاسخ سریع آرنج از دست رفت: قلهٔ نیم‌ثانیهٔ اول بدتر شد و کرانِ اسکالر در حدود ۲۲٪ و ۲۶٪ گام‌ها فعال بود.

این مقایسه از قبل به‌عنوان **شاخهٔ توصیفی، نه نامزد ارتقا** ثبت شده بود. حتی اگر جداگانه نگاه کنیم، در حرکت بهبود آرنج نسبت به قوی‌ترین روش قطعی (R57) **۰٫۰۷۹ درجه** بود، کمتر از ۰٫۱۰ درجه. خطای آرنجِ شاهد متحرک **۰٫۲۸۱°** در برابر **۰٫۱۲۹°** مشاهده‌گر و آزمایش کاهشِ ویسکوزیته با نویز ملایم همچنان نقاط ضعف بودند. پس شواهد به نفع حفاظت شانه با نگاشت است، نه به نفع برتری کلی یا تعمیم به سخت‌افزار.

## عددها در حالت تغییر واقعی

| زمان تغییر | روش | خطای دیرهنگام شانه (°) | آرنج (°) | بازیابی پایدار / ۲۴ | پایان پایدار / ۲۴ | تلاش کامل / ۲۴ |
|---|---|---:|---:|---:|---:|---:|
"""
for t in T:
 for a in pairs:
  m=M[t][a]['change'];l=m['late'] or [None,None]
  RPT+=f"| {'سکون' if t=='rest' else 'حرکت'} | {dict(dob='مشاهده‌گر R65',frozen='R57 ثابت',scalar='ترکیب ثابت R67',predictive='پیش‌بین R68',direct='R70 مستقیم ثابت',projected='R70 نگاشت‌شدهٔ ثابت',pooled='DDPG روی راستای حفاظت')[a]} | {fmt(l[0])} | {fmt(l[1])} | {m['sustained']:g} | {m['finish']:g} | {m['complete']:g} |\n"
RPT+="""
در سه شاخهٔ دارای وزن یادگرفته‌شده، اعداد به‌ازای ۲۴ سناریو و میانگین پنج بذرند. هر دو نوار بازیابی رویداد و پایان اپیزود باید دست‌کم ۷۵٪ و نه کمتر از هر رقیب باشند. هیچ تلاش ناقصی حذف نشد. CSV زاویهٔ قلهٔ نیم‌ثانیهٔ اول، گشتاور اوج، هزینهٔ مربع گشتاور، اشباع و تحریک لحظه‌ایِ شانه و آرنج را نگه می‌دارد. تحریک مستقیم شانه در مدل تخمینی با معادله بازبینی شد؛ مقادیر زیر مربوط به **مدل واقعی شبیه‌ساز** و صرفاً ارزیابی، نه ورودی کنترل‌کننده‌اند.
"""
for t in T:
 lab='سکون' if t=='rest' else 'حرکت'
 RPT+=f"\n- **{lab}:** "
 for a,label in [('direct','R70 خام'),('projected','R70 نگاشت‌شده'),('pooled','R71')]:
  m=M[t][a]['change'];v0=m['true_increment_acc_rms'] or [None,None]
  RPT+=f"{label} شانه/آرنج **{fmt(v0[0])}/{fmt(v0[1])} rad/s²**؛ "
 RPT+='\n'
RPT+="""
## پیشینهٔ روش
- [Dietrich, Ott و Albu-Schäffer، مرور تصویرسازی فضای پوچ در ربات‌های گشتاورکنترل](https://doi.org/10.1177/0278364914566516).
- [Ott, Dietrich و Albu-Schäffer، کنترل تطبیق‌پذیری اولویت‌دار برای بازوهای افزونه](https://doi.org/10.1016/j.automatica.2015.01.015).

این دو منبع فقط انگیزهٔ اولویت دینامیکی را توضیح می‌دهند. این آزمایش روی بازوی دومفصله و یک راستای اصلاح علّی است؛ الگوریتم، آزمایش، یا تضمین پایداری آن مقاله‌ها را بازتولید نکرده است.
"""
(P/'R71-گزارش.md').write_text(RPT)
print(json.dumps(dict(gates=gates,chosen=selections,selected={t:{a:{g:M[t][a][g] for g in ('all','change','tip','visc','both','sham')} for a in pairs} for t in T}),indent=2))
