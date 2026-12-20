from pathlib import Path
import csv,gzip,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent;D=P/'run'
def js(p):return json.loads(Path(p).read_text())
L=js(D/'lock.json');R=js(D/'scores.json');S=list(map(str,L['seeds']));T=('rest','moving')
C=['dob','frozen','scalar','predictive'];A=[*C,*S]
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
  **{k:av(comp,k) for k in ('pre','early','late','rmse','effort','near','peak','tail_occupancy','tail_rmse','recovery','torque_rms','finish_rms_speed','finish_rmse','early_error_peak','increment_rms','mean_abs_dob','mean_abs_total_correction','opposite_fraction','near_residual_budget','action_mean','increment_peak')},
  **{k:av(m,k) for k in ('event_ref_speed','event_actual_speed')})
M={}
for t in T:
 d=M[t]={a:{g:stats([r for r in R if r['case']['tier']==t and r['arm']==a and qual(r,g)]) for g in G} for a in A}
 d['pooled']={g:{k:(np.mean([d[s][g][k] for s in S],axis=0).tolist() if all(d[s][g][k] is not None for s in S) else None)
   for k in d[S[0]][g] if k!='termination'} for g in G}
def v(m,k,i):
 return None if m[k] is None else m[k][i]
def threshold(x,y,margin):
 return x is not None and y is not None and x<=y+margin
def better(x,y):
 return x is not None and y is not None and x<=min(.9*y,y-.10)
def effort(a,b):
 return a['effort'] is not None and b['effort'] is not None and bool(np.all(np.array(a['effort'])<=1.05*np.array(b['effort'])))
def gate(d,arm):
 r=d[arm]['change'];refs=[d[x]['change'] for x in C];s=d[arm]['sham'];ds=d['dob']['sham']
 return dict(complete=all(vv['complete']==vv['cal_complete']==vv['n'] for vv in (r,s,*refs,*[d[x]['sham'] for x in C])),
     shoulder=all(threshold(v(r,'late',0),v(z,'late',0),.10) for z in refs),
     elbow=all(better(v(r,'late',1),v(z,'late',1)) for z in refs),
     sustained=r['sustained']>=.75*r['n'] and all(r['sustained']>=z['sustained'] for z in refs),
     finish=r['finish']>=.75*r['n'] and all(r['finish']>=z['finish'] for z in refs),
     effort=all(effort(r,z) for z in refs),
     sham=all(threshold(v(s,'late',j),v(ds,'late',j),.15) for j in (0,1)) and effort(s,ds),
     strata=all(all(threshold(v(d[arm][g],'late',j),v(d[z][g],'late',j),.10) for z in C for j in (0,1)) for g in SG))
gates={}
for tier,d in M.items():
 q={s:gate(d,s) for s in [*S,'pooled']};count={k:sum(bool(q[s][k]) for s in S) for k in q['pooled']};pc=sum(all(q[s].values()) for s in S)
 gates[tier]=dict(passed=bool(pc>=4 and all(q['pooled'].values())),seed_count=pc,counts=count,clauses=q)
selections={s:js(D/s/'selected.json')['steps'] for s in S}
summary=dict(metrics=M,gates=gates,chosen=selections)
(P/'R70-summary.json').write_text(json.dumps(summary,indent=2))
with (P/'R70-cases.csv').open('w',newline='') as f:
 w=csv.writer(f); w.writerow('tier pair mode before_kg after_kg b1_pre b2_pre b1_post b2_post event_actual_speed steps completion_reason complete early_j1 early_j2 early_abs_angle_peak_j1 early_abs_angle_peak_j2 late_j1 late_j2 effort_j1 effort_j2 u_rms_j1 u_rms_j2 peak_j1 peak_j2 near_j1 near_j2 sustained finish_band first_recovery_s increment_rms_j1 increment_rms_j2 total_corr_abs_j1 total_corr_abs_j2 dob_abs_j1 dob_abs_j2 opp_fraction_j1 opp_fraction_j2 near_budget_j1 near_budget_j2'.split())
 for r in R:
  c=r['case'];s=r['score'];w.writerow([c['tier'],c['pair'],r['arm'],c['before'],c['after'],*c['nuisance'][2:],*c['fr_after'],s['event_actual_speed'],s['steps'],s['end'],s['complete'],
    *(s['early'] or [None,None]),*(s['early_error_peak'] or [None,None]),*(s['late'] or [None,None]),*s['effort'],*s['torque_rms'],*s['peak'],*s['near'],s['sustained'],s['finish_band'],s['recovery'],
    *[v for k in ('increment_rms','mean_abs_total_correction','mean_abs_dob','opposite_fraction','near_residual_budget') for v in s.get(k,[None,None])]])
with (P/'R70-by-group.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['tier','arm','group','attempts','complete','event_seen','shoulder_late_deg_complete','elbow_late_deg_complete','sustained','finish_band','effort_shoulder','effort_elbow','peak_shoulder','peak_elbow','early_angle_peak_shoulder','early_angle_peak_elbow','increment_rms_j1','increment_rms_j2','opp_fraction_j1','opp_fraction_j2'])
 for t in T:
  for a in [*A,'pooled']:
   for g in G:
    m=M[t][a][g];w.writerow([t,a,g,m['n'],m['complete'],m['events'],*(m['late'] or [None,None]),m['sustained'],m['finish'],*(m['effort'] or [None,None]),*(m['peak'] or [None,None]),*(m['early_error_peak'] or [None,None]),*(m['increment_rms'] or [None,None]),*(m['opposite_fraction'] or [None,None])])
with (P/'R70-validation.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['seed','checkpoint','objective','chosen'])
 for s in S:
  for r in js(D/s/'validation.json'):w.writerow([s,r['steps'],r['objective'],r['steps']==selections[s]])
def fmt(x):return '—' if x is None else f'{x:.3f}'
fig,ax=plt.subplots(2,3,figsize=(15,7),layout='constrained')
fig.suptitle('R70 / two signed residuals anchored to DOB / unseen uncertainty',weight='bold')
for i,t in enumerate(T):
 for j,metric in enumerate(('late shoulder','late elbow','sustained event band')):
  x=ax[i,j]; pairs=[*C,'pooled']; labels=['DOB','R57','R67 fixed','R68 preview','DDPG'];colors=['#354F66','#BD854F','#939DB0','#776F95','#267B6C']
  for b,a in enumerate(pairs):
   m=M[t][a]['change'];y=v(m,'late',j) if j<2 else m['sustained']/m['n']
   if y is not None:x.bar(b,y,.67,color=colors[b]);x.text(b,y+.015,fmt(y),ha='center',va='bottom',fontsize=8)
  x.set_xticks(range(len(labels)),labels,rotation=16,ha='right');x.set_title(f'{t.capitalize()} / {metric}')
  x.set_ylabel('Degrees' if j<2 else 'Settled fraction')
  if j==2:x.set_ylim(0,1.08);x.axhline(.75,ls='--',color='#8A1735',lw=1)
  elif max([v(M[t][a]['change'],'late',j) or 0 for a in pairs])>0:
   x.set_ylim(0,max([v(M[t][a]['change'],'late',j) or 0 for a in pairs])*1.15+.04)
  x.spines[['right','top']].set_visible(False)
for ext in ('svg','png','pdf'):fig.savefig(P/f'R70-comparison.{ext}',dpi=180)
fig,ax=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
fig.suptitle('R70 / additional direction used alongside the DOB / same total residual budgets',weight='bold')
for i,t in enumerate(T):
 a=ax[i];labs=['sham','tip','visc','both']; x=np.arange(len(labs))
 for ji in (0,1):
  vals=[v(M[t]['pooled'][l],'increment_rms',ji) or 0 for l in labs]
  a.bar(x+(ji-.5)*.30,vals,.30,label=['Shoulder','Elbow'][ji],color=['#437C95','#BE935B'][ji])
 a.set_xticks(x,labs);a.set(ylabel='Learned increment RMS (N·m)',title=t.capitalize())
 a.spines[['right','top']].set_visible(False)
 if i==0:a.legend(fontsize=8,loc='best')
for ext in ('svg','png','pdf'):fig.savefig(P/f'R70-direction.{ext}',dpi=180)
RPT="""# R70 | اصلاح دومفصله در ظرفیت باقی‌ماندهٔ مشاهده‌گر

بر خلاف وزن‌دهی R66 تا R69، این عامل دو مؤلفهٔ مستقلِ علامت‌دار روی خروجی مشاهده‌گر اغتشاش R65 اعمال کرد. نخست خود مشاهده‌گر با همان فیلتر و تخمین‌گر خروجی می‌دهد. سپس برای هر مفصل فاصلهٔ باقیمانده در جهت مثبت یا منفی از همین گشتاور تا کران قانونی محاسبه می‌شود. عدد عامل در بازهٔ منفی یک تا مثبت یک فقط همان فاصله را مصرف می‌کند. در نتیجه عامل می‌تواند جهت تازه‌ای پیشنهاد دهد، اما **مجموع اصلاح مشاهده‌گر و یادگیری** همچنان از ۱٫۲۰ و ۰٫۶۰ نیوتن‌متر و از سقف واقعی ۲۰ و ۸ عبور نمی‌کند. صفر خروجی عامل در ۴۰۰ گام از آزمون‌های قبلی، ردپای خودِ R65 را عیناً بازپخش کرد؛ ۲۰۴۸ عمل انتهایی نیز در آزمون جبری دقیقاً کران مجاز را رعایت کردند.

عامل فقط خطای اندازه‌گیری‌شده، مشتق مرجع، گشتاور قبلی، دو جرم کالیبره‌شده و تخمین نوک، نوآوری مشاهده‌گر و فضای مجاز باقیمانده را دریافت کرد. زمان یا علامت رویداد، جرم واقعی، نوع اغتشاش و برچسب نویز وارد سیاست نشدند. روش پیش‌بین R68 تنها رقیبی است که چند نمونه از مرجعِ از قبل معلوم را جلوتر می‌بیند، نه حالت یا جرم واقعی آینده. آزمون بدون تأخیر حسگر و بدون مدل ضربهٔ واقعی است.

پنج بذر × ۴۸هزار گام، ۲۵۶ وضعیت آموزش، ۳۲ وضعیت اعتبارسنجی مستقل و ۶۴ وضعیت آزمون تازه ثبت شدند. انتخاب وزن از ۱۲، ۲۴، ۳۶ و ۴۸هزار گام فقط روی اعتبارسنجی بود. مقایسهٔ نهایی شامل خود R65، سیاست ثابت R57 با کوچک‌ترین شناسه، ترکیب ثابت ۰٫۱۲۵ R67 و پیش‌بین دقیق R68 است. هر دستهٔ حرکت/سکون شامل ۲۴ تغییر واقعی بار/ویسکوزیته/هردو (افزایش، کاهش و دو نویز) و ۸ شاهد است.
"""
for t in T:
 g=gates[t]; s=g['counts'];lab='سکون' if t=='rest' else 'حرکت'
 RPT+=f"\n- **{lab}:** {'قبول' if g['passed'] else 'رد'}، {g['seed_count']}/۵ بذر معیار کامل. تکمیل {s['complete']}/۵، مزیت آرنج {s['elbow']}/۵، حد شانه {s['shoulder']}/۵، بازیابی {s['sustained']}/۵، پایان پایدار {s['finish']}/۵، هزینهٔ گشتاور {s['effort']}/۵، شاهدها {s['sham']}/۵، همهٔ زیرگروه‌ها {s['strata']}/۵.\n"
RPT+="""
## نتیجهٔ قابل دفاع

**هیچ‌یک از پنج بذر در هیچ دسته معیار کامل را نگذراند.** میانگین خطای دیرهنگام آرنج در سکون **۰٫۲۵۷۳۳°** در برابر **۰٫۳۰۶۷۳°** پیش‌بین R68 (بهترین رقیب) شد. در حرکت عدد **۰٫۲۴۳۴۴°** در برابر **۰٫۳۴۳۰۸°** R57 بود. بهبود حرکت با رقم گرد شاید ۰٫۱۰ درجه به‌نظر بیاید، ولی تفاضل واقعی **۰٫۰۹۹۶۴۶°**، کمتر از حد از پیش اعلام‌شدهٔ ۰٫۱۰ درجه است. حتی اگر این شرط عددی را کنار می‌گذاشتیم، خطای شانهٔ دیرهنگام در سکون **۰٫۱۴۵° → ۰٫۳۳۲°** و در حرکت **۰٫۱۳۹° → ۰٫۳۴۶°** نسبت به DOB رسید و هر پنج بذر شرط شانه را رد کردند.

این یک بده‌بستان واقعی بود: قلهٔ خطای آرنج در نیم‌ثانیهٔ اول با روش جدید در سکون/حرکت **۰٫۵۷۴°/۰٫۶۱۷°** شد؛ اما قلهٔ شانه **۰٫۸۱۴°/۱٫۰۰۸°** در برابر **۰٫۱۸۷°/۰٫۱۶۱°** DOB بود. شاهدهای بدون تغییر هم خطای شانهٔ بالاتری داشتند. در حرکت بازیابی رویداد **۱۱۱/۱۲۰** بود، درحالی‌که R57 در ۲۳/۲۴ وضعیت (معادل ۱۱۵/۱۲۰) پایدار شد. تمام ۵۷۶ تلاش کامل شدند و افزایشِ هزینهٔ گشتاور برای هیچ بذر از سقف ۵٪ عبور نکرد.

این مشاهده با آزاد شدن جهت تازهٔ اصلاح سازگار است: RMS بردار افزوده و فراوانی جهت مخالف صفر نبود، ولی سقف مجموع گشتاور تغییر نکرد. بهبود محلی آرنج به قیمت دقت شانه و عملکرد شاهد به معنی بهبود کلی نیست. این آزمون، روی همین مسیرها و اغتشاش‌های شبیه‌سازی، نشان نداد که اصلاح یادگرفته‌شدهٔ دومفصله جایگزین قابل‌اتکایی برای مبناهای قوی باشد.

## عددها در حالت تغییر واقعی

| زمان تغییر | روش | خطای دیرهنگام شانه (°) | آرنج (°) | بازیابی پایدار / ۲۴ | پایان پایدار / ۲۴ | تلاش کامل / ۲۴ |
|---|---|---:|---:|---:|---:|---:|
"""
for t in T:
 for a in [*C,'pooled']:
  m=M[t][a]['change'];l=m['late'] or [None,None]
  RPT+=f"| {'سکون' if t=='rest' else 'حرکت'} | {dict(dob='مشاهده‌گر R65',frozen='R57 ثابت',scalar='ترکیب ثابت R67',predictive='پیش‌بین R68',pooled='DDPG دومفصله')[a]} | {fmt(l[0])} | {fmt(l[1])} | {m['sustained']:g} | {m['finish']:g} | {m['complete']:g} |\n"
RPT+="""
تعداد کسری در روش جدید میانگین پنج بذر روی ۲۴ وضعیت مشترک است. هم بازیابی رویداد و هم پایانِ اپیزود باید دست‌کم ۷۵٪ و نه کمتر از هر رقیب باشند. هیچ تلاش ناقصی حذف نشد. پروندهٔ CSV زاویهٔ قله در نیم‌ثانیهٔ اول، گشتاور اوج و RMS، هزینهٔ مربع گشتاور، اشباع و سهم اصلاح خلافِ جهت DOB را ثبت می‌کند. افزایش یادگیری در یک جهت نباید با افزایش سقف گشتاور اشتباه شود.
"""
for t in T:
 m=M[t]['pooled']['change'];m0=m['increment_rms'] or [None,None];opp=m['opposite_fraction'] or [None,None];lab='سکون' if t=='rest' else 'حرکت'
 RPT+=f"\n- **{lab}:** RMS اصلاح افزوده برای شانه/آرنج **{fmt(m0[0])}/{fmt(m0[1])} N·m**؛ در **{fmt(None if opp[0] is None else 100*opp[0])}٪/{fmt(None if opp[1] is None else 100*opp[1])}٪** گام‌ها جهت اصلاح افزوده خلاف جهت مشاهده‌گر بود.\n"
(P/'R70-گزارش.md').write_text(RPT)
print(json.dumps(dict(gates=gates,chosen=selections,selected={t:{a:{g:M[t][a][g] for g in ('all','change','tip','visc','both','sham')} for a in [*C,'pooled']} for t in T}),indent=2))
