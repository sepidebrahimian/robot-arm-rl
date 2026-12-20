from pathlib import Path
import csv,gzip,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent;D=P/'run'
def js(p):return json.loads(Path(p).read_text())
L=js(D/'lock.json');R=js(D/'scores.json');S=list(map(str,L['seeds']));T=('rest','moving')
C=['dob','frozen','fixed'];A=[*C,*S]
K=('tipUp','tipDown','viscUp','viscDown','bothUp','bothDown')
# Each signed plant type and sensor noise is explicitly tested by the gate.
SG=[f'{p}-{n}' for p in K for n in ('mild','stress')]
G=['all','change','sham','sham0','shamL',*K,'tip','visc','both',*SG]
def qual(r,g):
 c=r['case'];p=c['plant']
 return g=='all' or (g=='change' and p in K) or (g=='sham' and p.startswith('sham')) or g==p or g in ('tip','visc','both') and p.startswith(g) or g==p+'-'+c['noise']
def av(q,k):
 v=[x[k] for x in q if x[k] is not None]
 return np.mean(v,axis=0).tolist() if v else None
def stats(rows):
 m=[r['score'] for r in rows];comp=[z for z in m if z['complete']]
 ets={k:sum(z['end']==k for z in m) for k in sorted({z['end'] for z in m})}
 return dict(n=len(rows),cal_complete=sum(r['cal']['complete'] for r in rows),complete=len(comp),sustained=sum(x['sustained'] for x in comp),
  finish=sum(x['finish_band'] for x in comp),brief=sum(not x['recovery_censored'] for x in comp),events=sum(x['event_ref_speed'] is not None for x in m),termination=ets,
  **{k:av(comp,k) for k in ('pre','early','late','rmse','effort','near','peak','tail_occupancy','tail_rmse','recovery','torque_rms','finish_rms_speed','finish_rmse','early_error_peak','alpha_mean','alpha_std','alpha_lower','alpha_upper','alpha_late')},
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
     finish=all(r['finish']>=z['finish'] for z in refs),
     effort=all(effort(r,z) for z in refs),
     sham=all(threshold(v(s,'late',j),v(ds,'late',j),.15) for j in (0,1)) and effort(s,ds),
     strata=all(all(threshold(v(d[arm][g],'late',j),v(d[z][g],'late',j),.10) for z in C for j in (0,1)) for g in SG))
gates={}
for tier,d in M.items():
 q={s:gate(d,s) for s in [*S,'pooled']};count={k:sum(bool(q[s][k]) for s in S) for k in q['pooled']};pc=sum(all(q[s].values()) for s in S)
 gates[tier]=dict(passed=bool(pc>=4 and all(q['pooled'].values())),seed_count=pc,counts=count,clauses=q)
fixed=min(js(D/'fixed-val.json'),key=lambda a:(a['objective'],a['alpha']))
selections={s:js(D/s/'selected.json')['steps'] for s in S}
summary=dict(metrics=M,gates=gates,fixed_alpha=fixed['alpha'],chosen=selections)
(P/'R66-summary.json').write_text(json.dumps(summary,indent=2))
with (P/'R66-cases.csv').open('w',newline='') as f:
 w=csv.writer(f); w.writerow('tier pair mode before_kg after_kg b1_pre b2_pre b1_post b2_post event_actual_speed steps completion_reason complete early_j1 early_j2 early_abs_angle_peak_j1 early_abs_angle_peak_j2 late_j1 late_j2 effort_j1 effort_j2 u_rms_j1 u_rms_j2 peak_j1 peak_j2 near_j1 near_j2 sustained finish_band first_recovery_s alpha_mean alpha_std alpha_late alpha_near0_frac alpha_near1_frac'.split())
 for r in R:
  c=r['case'];s=r['score'];w.writerow([c['tier'],c['pair'],r['arm'],c['before'],c['after'],*c['nuisance'][2:],*c['fr_after'],s['event_actual_speed'],s['steps'],s['end'],s['complete'],
    *(s['early'] or [None,None]),*(s['early_error_peak'] or [None,None]),*(s['late'] or [None,None]),*s['effort'],*s['torque_rms'],*s['peak'],*s['near'],s['sustained'],s['finish_band'],s['recovery'],s['alpha_mean'],s['alpha_std'],s['alpha_late'],s['alpha_lower'],s['alpha_upper']])
with (P/'R66-by-group.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['tier','arm','group','attempts','complete','event_seen','shoulder_late_deg_complete','elbow_late_deg_complete','sustained','finish_band','effort_shoulder','effort_elbow','peak_shoulder','peak_elbow','early_angle_peak_shoulder','early_angle_peak_elbow','alpha_mean','alpha_late'])
 for t in T:
  for a in [*A,'pooled']:
   for g in G:
    m=M[t][a][g];w.writerow([t,a,g,m['n'],m['complete'],m['events'],*(m['late'] or [None,None]),m['sustained'],m['finish'],*(m['effort'] or [None,None]),*(m['peak'] or [None,None]),*(m['early_error_peak'] or [None,None]),m['alpha_mean'],m['alpha_late']])
with (P/'R66-validation.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['kind','seed','alpha_or_checkpoint','objective','chosen'])
 for a in js(D/'fixed-val.json'):w.writerow(['fixed',None,a['alpha'],a['objective'],a['alpha']==fixed['alpha']])
 for s in S:
  for r in js(D/s/'validation.json'):w.writerow(['ddpg',s,r['steps'],r['objective'],r['steps']==selections[s]])
def fmt(x):return '—' if x is None else f'{x:.3f}'
fig,ax=plt.subplots(2,3,figsize=(14,7),layout='constrained')
fig.suptitle('R66 / frozen endpoints, equal-authority learned arbitration, unseen cases',weight='bold')
for i,t in enumerate(T):
 for j,metric in enumerate(('late shoulder','late elbow','sustained event band')):
  x=ax[i,j]; pairs=[*C,'pooled']; labels=['DOB','R57','Fixed mix','DDPG α'];colors=['#354F66','#BD854F','#939DB0','#267B6C']
  for b,a in enumerate(pairs):
   m=M[t][a]['change'];y=v(m,'late',j) if j<2 else m['sustained']/m['n']
   if y is not None:x.bar(b,y,.67,color=colors[b]);x.text(b,y+.015,fmt(y),ha='center',va='bottom',fontsize=8)
  x.set_xticks(range(len(labels)),labels);x.set_title(f'{t.capitalize()} / {metric}')
  x.set_ylabel('Degrees' if j<2 else 'Settled fraction')
  if j==2:x.set_ylim(0,1.08);x.axhline(.75,ls='--',color='#8A1735',lw=1)
  elif max([v(M[t][a]['change'],'late',j) or 0 for a in pairs])>0:
   x.set_ylim(0,max([v(M[t][a]['change'],'late',j) or 0 for a in pairs])*1.15+.04)
  x.spines[['right','top']].set_visible(False)
for ext in ('svg','png','pdf'):fig.savefig(P/f'R66-comparison.{ext}',dpi=180)
fig,ax=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
fig.suptitle('R66 / learned arbitration weight by uncertainty group (descriptive labels, never actor inputs)',weight='bold')
for i,t in enumerate(T):
 a=ax[i];labs=['sham','tip','visc','both']; x=np.arange(len(labs))
 for ss in S:
  a.plot(x,[M[t][ss][l]['alpha_late'] for l in labs],'o-',color='#569789',alpha=.38,lw=1)
 a.plot(x,[M[t]['pooled'][l]['alpha_late'] for l in labs],'o-',color='#286454',alpha=1,lw=2.2,label='Mean, five fixed seeds')
 a.axhline(fixed['alpha'],color='#A57839',ls='--',lw=1.5,label='Selected fixed α')
 a.set_xticks(x,labs);a.set(ylim=(-.02,1.02),ylabel='Mean late α (0 = DOB, 1 = frozen R57)',title=t.capitalize())
 a.spines[['right','top']].set_visible(False)
 if i==0:a.legend(fontsize=8,loc='best')
for ext in ('svg','png','pdf'):fig.savefig(P/f'R66-arbitration.{ext}',dpi=180)
RPT=f"""# R66 | یادگیریِ وزن بین دو اصلاحِ کنترل، با همان بودجهٔ گشتاور

هدف انتخاب یک وزن پیوسته بین دو اصلاح بود: مشاهده‌گر اغتشاش R65 و اصلاح DDPG ثابت R57. گشتاور پایه در هر گام برای هر دو یکی است. هر اصلاح جداگانه با بودجهٔ ۱٫۲۰ و ۰٫۶۰ نیوتن‌متر و فضای باقی‌مانده از سقف ۲۰ و ۸ محدود شد؛ میانگین وزنی نمی‌تواند از مجموعهٔ مجاز بیرون برود. این روش افزایش بودجه یا انتخاب با آگاهی از نوع واقعی اغتشاش نیست. هر دو نامزد از همان زاویه/سرعت اندازه‌گیری‌شده، مدل تخمینی علّی و گشتاورهای واقعیِ گذشته استفاده کردند. وزنِ ۰ یعنی فقط مشاهده‌گر و وزنِ ۱ یعنی فقط R57. برای R57 بذر **۵۵۱۰۱** بر اساس کوچک‌ترین شناسه انتخاب شد، نه بر اساس عملکرد. دو سر ترکیب در ۸۰۰ گام از آزمون‌های قبلی، پدیده و ردپای گشتاور اصلی را عیناً تکرار کردند.

۵ عامل با ۳۲هزار گام به‌ازای هر بذر، ۲۵۶ وضعیت آموزش و ۳۲ وضعیت اعتبارسنجی جداگانه آموزش دیدند. سیاست‌ها فقط از روی اعتبارسنجی میان ۸، ۱۶، ۲۴ و ۳۲ هزار گام انتخاب شدند. بهترین وزن ثابت از شبکهٔ از پیش مشخص ۰، ۰٫۲۵، ۰٫۵، ۰٫۷۵ و ۱ هم روی همان اعتبارسنجی **{fixed['alpha']:g}** شد. هیچ کدام از این انتخاب‌ها دادهٔ آزمون نهایی را ندیدند. هر اپیزود یادگیری فقط ۲۲ ویژگی علّی را می‌دید: خطا و مسیر اندازه‌گیری‌شده، نوآوری مشاهده‌گر و دو بردار اصلاح قبل/بعد از قید. جرم واقعی، برچسب نوع اغتشاش، زمان رویداد و نویز در ورودی نبودند.

آزمون نهایی ۶۴ وضعیت تازه را به‌طور جدا در سکون و حرکت بررسی کرد: در هر دسته ۲۴ تغییر واقعی بار/اصطکاک ویسکوز/هردو (افزایش و کاهش و دو سطح نویز) و ۸ شاهد. بار و ویسکوزیته فقط پارامتر سمت شبیه‌سازند، بدون مدل ضربهٔ واقعی یا تأخیر حسگر. در این آزمون بیش از ۵٪ افزایش هزینهٔ گشتاور، افت شانه یا زیرگروه، کمبود بازیابی پایدار یا مزیت کمتر از معیار در آرنج، مانع قبولی بودند.
"""
for t in T:
 g=gates[t]; s=g['counts'];lab='سکون' if t=='rest' else 'حرکت'
 RPT+=f"\n- **{lab}:** {'قبول' if g['passed'] else 'رد'}، {g['seed_count']}/۵ بذر معیار کامل. تکمیل {s['complete']}/۵، مزیت آرنج {s['elbow']}/۵، حد شانه {s['shoulder']}/۵، بازیابی {s['sustained']}/۵، پایان پایدار {s['finish']}/۵، هزینهٔ گشتاور {s['effort']}/۵، شاهدها {s['sham']}/۵، همهٔ زیرگروه‌ها {s['strata']}/۵.\n"
RPT+="""
## نتیجهٔ قابل دفاع

**وزن‌دهی یادگرفتنی هیچ‌کدام از معیارهای کامل سکون یا حرکت را نگذراند، هرچند چند بهبود کوچک داشت.** خطای دیرهنگام آرنج در سکون به **۰٫۲۵۳°** رسید، در برابر **۰٫۲۹۳°** قوی‌ترین رقیب ثابت (ترکیب با وزن ۰٫۷۵)، **۰٫۳۰۸°** R57 و **۰٫۳۸۵°** مشاهده‌گر. در حرکت عدد **۰٫۳۰۹°** بود، در برابر **۰٫۳۱۶°** قوی‌ترین رقیب (R57)، **۰٫۳۲۳°** ترکیب ثابت و **۰٫۵۴۳°** مشاهده‌گر. مزیت نسبت به قوی‌ترین رقیب در سکون حدود ۰٫۰۴۰ درجه و در حرکت ۰٫۰۰۷ درجه بود، نه حد از پیش تعیین‌شدهٔ ۰٫۱۰ درجه. هر پنج بذر در سکون کمی بهتر از قوی‌ترین رقیب شدند، اما هیچ بذر در هیچ دسته به شرط کامل مزیت آرنج نرسید.

بازیابی پایدار به‌ترتیب **۱۱۲/۱۲۰** و **۱۱۹/۱۲۰** بود؛ بهترین رقیب برای همان وضعیت‌ها **۲۳/۲۴** و **۲۴/۲۴** داشت. هر پنج بذر در هر دو دسته شروط شانه، هزینهٔ گشتاور و شاهدها را گذراندند، ولی شروط همهٔ زیرگروه‌های علامت‌دار را فقط ۲/۵ در سکون و ۱/۵ در حرکت گذراندند. میانگین وزن دیرهنگام حدود ۰٫۴۸ در سکون و ۰٫۵۳ در حرکت است؛ این نشان نمی‌دهد سیاست نوع فیزیکی اغتشاش را تشخیص می‌دهد. خطای آرنجِ شاهدها از ترکیب ثابت بهتر و از DOB خالص بدتر بود.

جمع‌بندی: این روش می‌تواند در دامنهٔ همین شبیه‌سازی، بخشی از مزیت هر دو کنترل‌کننده را ترکیب کند، ولی برای جایگزینی قوی‌ترین رقیب شواهد کافی ندارد. این آزمایش بدون تأخیر است و دربارهٔ تأخیر حسگر، ضربهٔ واقعی، یا عملکرد سخت‌افزار ادعایی نمی‌کند. داده، وزن و معیار را بعد از مشاهدهٔ نتیجه تغییر ندادیم.

## عددها در حالت تغییر واقعی

| زمان تغییر | روش | خطای دیرهنگام شانه (°) | آرنج (°) | بازیابی پایدار / ۲۴ | پایان پایدار / ۲۴ | تلاش کامل / ۲۴ | وزن متوسطِ پنجرهٔ دیرهنگام |
|---|---|---:|---:|---:|---:|---:|---:|
"""
for t in T:
 for a in [*C,'pooled']:
  m=M[t][a]['change'];l=m['late'] or [None,None]
  RPT+=f"| {'سکون' if t=='rest' else 'حرکت'} | {dict(dob='مشاهده‌گر R65',frozen='R57 ثابت',fixed='ترکیب ثابت',pooled='ترکیب یادگرفته‌شده')[a]} | {fmt(l[0])} | {fmt(l[1])} | {m['sustained']:g} | {m['finish']:g} | {m['complete']:g} | {fmt(m['alpha_late'])} |\n"
RPT+="""
در هر دسته، پنج بذر تازه با سناریوهای مشترک سنجیده شدند؛ تعداد کسریِ بازیابی حاصل میانگین‌گیری به‌ازای ۲۴ حالت هر بذر است. خطا فقط برای اجراهای کامل توصیف می‌شود، اما تلاش ناقص از مخرج حذف نمی‌شود. آزمون از پیش اعلام کرد که میانگین هر دسته و دست‌کم ۴ از ۵ بذر باید هم‌زمان تمام شروط را احراز کنند. برتریِ یک بذر یا یک نوع اغتشاش جایگزین این معیار نیست. فایل CSV خطای قله در نیم‌ثانیهٔ اول، مربع گشتاور زمان‌وزن، RMS و اوج گشتاور، اشباع، پایان و بازیابی، و سهم زمانی وزن نزدیک به دو سر را ثبت کرده است.
"""
(P/'R66-گزارش.md').write_text(RPT)
print(json.dumps(dict(gates=gates,fixed_alpha=fixed['alpha'],chosen=selections,selected={t:{a:{g:M[t][a][g] for g in ('all','change','tip','visc','both','sham')} for a in [*C,'pooled']} for t in T}),indent=2))
