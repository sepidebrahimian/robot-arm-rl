from pathlib import Path
import csv,gzip,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent;D=P/'run'
def js(p):return json.loads(Path(p).read_text())
L=js(D/'lock.json');R=js(D/'scores.json')
S=list(map(str,L['seeds']));T=('rest','moving');CO=('primary','focus')
C=('dob','frozen','scalar','predictive');A=[*C,*[f'direct-{s}' for s in S],*[f'projected-{s}' for s in S]]
K=('tipUp','tipDown','viscUp','viscDown','bothUp','bothDown')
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
  **{k:av(comp,k) for k in ('pre','early','late','rmse','effort','near','peak','tail_occupancy','tail_rmse','recovery','torque_rms','finish_rms_speed','finish_rmse','early_error_peak','increment_rms','true_increment_acc_rms','beta_rms','ray_limit_fraction')},
  **{k:av(m,k) for k in ('event_ref_speed','event_actual_speed')})
M={}
for co in CO:
 M[co]={}
 for t in T:
  d=M[co][t]={a:{g:stats([r for r in R if r['case']['cohort']==co and r['case']['tier']==t and r['arm']==a and qual(r,g)]) for g in G} for a in A}
  for mode,keyset in (('direct',[f'direct-{s}' for s in S]),('projected',[f'projected-{s}' for s in S])):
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
def nm(s):return ('projected','direct') if s=='pooled' else (f'projected-{s}',f'direct-{s}')
def mechanism(d,s):
 a,b=nm(s);r=d[a]['change'];z=d[b]['change']
 return dict(complete=all(vv['complete']==vv['cal_complete']==vv['n'] for vv in (r,z,d[a]['all'],d[b]['all'])),
  shoulder_gain=threshold(v(r,'late',0),v(z,'late',0),-.05),elbow_noninferior=threshold(v(r,'late',1),v(z,'late',1),.10))
def gate(d,s):
 a,b=nm(s);r=d[a]['change'];refs=[d[x]['change'] for x in C];dref=[*refs,d[b]['change']];sh=d[a]['sham'];ds=d['dob']['sham']
 return dict(complete=all(vv['complete']==vv['cal_complete']==vv['n'] for vv in (r,sh,d[b]['all'],*[d[x]['all'] for x in C])),
     shoulder=all(threshold(v(r,'late',0),v(z,'late',0),.10) for z in refs),
     elbow=all(better(v(r,'late',1),v(z,'late',1)) for z in refs),
     sustained=r['sustained']>=.75*r['n'] and all(r['sustained']>=z['sustained'] for z in dref),
     finish=r['finish']>=.75*r['n'] and all(r['finish']>=z['finish'] for z in dref),
     effort=all(effort(r,z) for z in dref),
     sham=all(threshold(v(sh,'late',j),v(ds,'late',j),.15) for j in (0,1)) and effort(sh,ds),
     strata=all(all(threshold(v(d[a][g],'late',j),v(d[z][g],'late',j),.10) for z in C for j in (0,1)) for g in SG))
def summarizer(d,fn):
 q={s:fn(d,s) for s in [*S,'pooled']};count={k:sum(bool(q[s][k]) for s in S) for k in q['pooled']};pc=sum(all(q[s].values()) for s in S)
 return dict(passed=bool(pc>=4 and all(q['pooled'].values())),seed_count=pc,counts=count,clauses=q)
gates={co:{t:dict(mechanism=summarizer(M[co][t],mechanism),whole=summarizer(M[co][t],gate) if co=='primary' else None) for t in T}for co in CO}
flags={}
for co in CO:
 flags[co]={}
 for t in T:
  d=M[co][t]
  flags[co][t]={s:{g:[d[nm(s)[0]][g]['late'][i]-min(d[b][g]['late'][i] for b in (('dob',) if g.startswith('sham') else C)) for i in (0,1)]
       for g in [*SG,'sham0','shamL','sham'] if d[nm(s)[0]][g]['late'] is not None} for s in [*S,'pooled']}
summary=dict(metrics=M,gates=gates,guard_deltas=flags)
(P/'R72-summary.json').write_text(json.dumps(summary,indent=2))
with (P/'R72-cases.csv').open('w',newline='') as f:
 w=csv.writer(f); w.writerow('cohort tier pair mode before_kg after_kg b1_pre b2_pre b1_post b2_post event_actual_speed steps completion_reason complete early_j1 early_j2 early_abs_angle_peak_j1 early_abs_angle_peak_j2 late_j1 late_j2 effort_j1 effort_j2 u_rms_j1 u_rms_j2 peak_j1 peak_j2 near_j1 near_j2 sustained finish_band first_recovery_s true_direct_acc_rms_j1 true_direct_acc_rms_j2 beta_limit_fraction'.split())
 for r in R:
  c=r['case'];s=r['score'];w.writerow([c['cohort'],c['tier'],c['pair'],r['arm'],c['before'],c['after'],*c['nuisance'][2:],*c['fr_after'],s['event_actual_speed'],s['steps'],s['end'],s['complete'],
    *(s['early'] or [None,None]),*(s['early_error_peak'] or [None,None]),*(s['late'] or [None,None]),*s['effort'],*s['torque_rms'],*s['peak'],*s['near'],s['sustained'],s['finish_band'],s['recovery'],
    *s.get('true_increment_acc_rms',[None,None]),s.get('ray_limit_fraction')])
with (P/'R72-by-group.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['cohort','tier','arm','group','attempts','complete','event_seen','shoulder_late_deg_complete','elbow_late_deg_complete','sustained','finish_band','effort_shoulder','effort_elbow','peak_shoulder','peak_elbow','early_angle_peak_shoulder','early_angle_peak_elbow','true_acc_j1','true_acc_j2','ray_clip'])
 for co in CO:
  for t in T:
   for a in [*A,'direct','projected']:
    for g in G:
     m=M[co][t][a][g];w.writerow([co,t,a,g,m['n'],m['complete'],m['events'],*(m['late'] or [None,None]),m['sustained'],m['finish'],*(m['effort'] or [None,None]),*(m['peak'] or [None,None]),*(m['early_error_peak'] or [None,None]),*(m['true_increment_acc_rms'] or [None,None]),m['ray_limit_fraction']])
def fmt(x):return '—' if x is None else f'{x:.3f}'
pairs=[*C,'direct','projected']; labels=['DOB','R57','R67 fixed','R68 preview','R70 direct','R70 projected'];colors=['#354F66','#BD854F','#939DB0','#776F95','#943F48','#2A826E']
fig,ax=plt.subplots(2,3,figsize=(16,7.5),layout='constrained')
fig.suptitle('R72 / independently locked PRIMARY cohort / frozen models, no training',weight='bold')
for i,t in enumerate(T):
 for j,metric in enumerate(('late shoulder','late elbow','sustained event band')):
  x=ax[i,j]
  for b,a in enumerate(pairs):
   m=M['primary'][t][a]['change'];y=v(m,'late',j) if j<2 else m['sustained']/m['n']
   if y is not None:x.bar(b,y,.67,color=colors[b]);x.text(b,y+.015,fmt(y),ha='center',va='bottom',fontsize=8)
  x.set_xticks(range(len(labels)),labels,rotation=26,ha='right');x.set_title(f'{t.capitalize()} / {metric}')
  x.set_ylabel('Degrees' if j<2 else 'Settled fraction')
  if j==2:x.set_ylim(0,1.08);x.axhline(.75,ls='--',color='#8A1735',lw=1)
  elif max([v(M['primary'][t][a]['change'],'late',j) or 0 for a in pairs])>0:
   x.set_ylim(0,max([v(M['primary'][t][a]['change'],'late',j) or 0 for a in pairs])*1.15+.04)
  x.spines[['right','top']].set_visible(False)
for ext in ('svg','png','pdf'):fig.savefig(P/f'R72-primary.{ext}',dpi=180)
fig,ax=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
fig.suptitle('R72 / separate targeted cohort / late elbow error (degrees)',weight='bold')
for i,t in enumerate(T):
 a=ax[i];labs=['Viscosity down','Zero-load sham','Loaded sham'];xx=np.arange(len(labs))
 for ji in range(len(pairs)):
  vals=[v(M['focus'][t][pairs[ji]][k],'late',1) or 0 for k in ('viscDown','sham0','shamL')]
  a.bar(xx+(ji-2.5)*.13,vals,.13,label=labels[ji],color=colors[ji])
 a.set_xticks(xx,labs);a.set(ylabel='Late elbow RMSE (degrees)',title=t.capitalize())
 a.spines[['right','top']].set_visible(False)
 if i==0:a.legend(fontsize=8,loc='best',ncol=2)
for ext in ('svg','png','pdf'):fig.savefig(P/f'R72-focus.{ext}',dpi=180)
RPT="""# R72 | آیا حفاظت شانه با وزن ثابت R70 در آزمون مستقل تکرار شد؟

این آزمون **هیچ آموزش، انتخاب وزن، تغییر بهره، تغییر سقف یا تنظیمی** نداشت. پنج نسخهٔ R70 که قبلاً فقط بر اساس اعتبارسنجی انتخاب شده بودند با همان وزن‌ها دوباره اجرا شدند: یک‌بار به روش مستقیم و یک‌بار با نگاشت محافظ شانهٔ R71، روی سناریوهای کاملاً تازه. مشاهده‌گر R65، سیاست ثابت R57، ترکیب ثابت R67 و پیش‌بین R68 نیز روی همان شرایط دوباره اجرا شدند. فقط R68 مرجع از پیش معلوم را جلوتر می‌بیند و هیچ روش از جرم واقعیِ آینده، زمان رویداد یا برچسب آزمایش استفاده نمی‌کند. سقف گشتاور عملی و سقف اصلاح کل هم‌چنان یکسان بود. ۲۸ اجرای بایگانی R71 پیش از آزمون با ۵۶۰۰ گام به‌صورت دقیق بازپخش شدند.

نتایج به دو مجموعهٔ جدا تقسیم شدند: **۶۴ وضعیت اصلی** (۲۴ تغییر و ۸ شاهد در هر دستهٔ حرکت/سکون) و **۲۴ وضعیت هدفمندِ تازه** (در هر دسته ۴ کاهشِ شدیدتر ویسکوزیته و ۸ شاهد دو نوع). مجموعهٔ هدفمند به آزمون اصلی اضافه یا پس از دیدن داده انتخاب نشد. تأخیر حسگر، ضربهٔ واقعیِ گرفتن یا رهاکردن و سخت‌افزار بررسی نشدند. آزمونِ سازوکار یعنی شانه حداقل ۰٫۰۵ درجه بهتر از R70 مستقیم و آرنج بیش از ۰٫۱۰ درجه بدتر نشود؛ این شرط با معیار ارتقای کل فرق دارد.
"""
for co in CO:
 for t in T:
  gs=gates[co][t]; mech=gs['mechanism'];wh=gs['whole']; lab='سکون' if t=='rest' else 'حرکت'
  RPT+=f"\n- **{'مجموعهٔ اصلی' if co=='primary' else 'مجموعهٔ هدفمند'}، {lab}:** سازوکار {'برقرار' if mech['passed'] else 'برقرار نبود'}؛ {mech['seed_count']}/۵ بذر+شرط میانگین. "
  if wh:
   z=wh['counts']; RPT+=f"معیار کامل {'قبول' if wh['passed'] else 'رد'}، {wh['seed_count']}/۵. مزیت آرنج {z['elbow']}/۵، حد شانه {z['shoulder']}/۵، بازیابی {z['sustained']}/۵، پایان {z['finish']}/۵، شاهدها {z['sham']}/۵، زیرگروه‌های علامت‌دار {z['strata']}/۵."
  else:RPT+='این شاخه نامزد ارتقا نبود.'
  RPT+='\n'
RPT+="""
## نتیجهٔ قابل دفاع

**حفاظت شانه تکرار شد؛ برتری کل کنترل‌کننده تکرار نشد.** در مجموعهٔ اصلی، انتقال همان پنج سیاست ثابت از گشتاور مستقیم به راستای محافظ شانه خطای شانه را در سکون از **۰٫۳۵۶° به ۰٫۱۵۶°** و در حرکت از **۰٫۳۵۴° به ۰٫۱۳۵°** رساند. خطای آرنج از **۰٫۲۵۰° به ۰٫۳۱۸°** و از **۰٫۲۳۷° به ۰٫۲۸۹°** بیشتر شد، اما هر دو افزایش زیر حاشیهٔ از پیش ثبت‌شدهٔ ۰٫۱۰ درجه بودند. شرط سازوکار در **۴/۵ بذر سکون و ۵/۵ بذر حرکت** (به‌علاوهٔ میانگین) برقرار بود. اثر مستقیم اصلاح روی شتاب شانه در مدلِ واقعیِ شبیه‌ساز از حدود **۱٫۴۶ به ۰٫۰۳۲** و **۱٫۴۸ به ۰٫۰۳۴ rad/s²** رسید؛ این شاخص شتابِ افزودهٔ جداشده در همان حالت است، نه شتاب کل حرکت.

در ارتقای کل، روش پیش‌بین R68 در این مجموعه بهترین رقیب قطعی از نظر آرنج بود. در سکون خطای آرنج نگاشت **۰٫۳۱۸°** و R68 **۰٫۲۵۳°** بود. در حرکت خطای نگاشت **۰٫۲۸۹°** و R68 **۰٫۳۲۵°** شد؛ بهبود **۰٫۰۳۷°** (حدود ۱۱٪) از حد ۰٫۱۰ درجه کمتر بود. هیچ بذر در هیچ‌یک از دو دسته معیار کامل را نگذراند. بازیابی پایدار تجمعیِ نگاشت در سکون و حرکت **۱۰۴/۱۲۰** و **۱۱۴/۱۲۰** بود؛ بهترین رقیب قطعی به‌ترتیب معادل **۱۱۰/۱۲۰** و **۱۱۵/۱۲۰**. گشتاور در معیار ۵٪ برای هر پنج بذر قابل قبول بود، ولی شاهد و زیرگروه‌های علامت‌دار نیز مانع ارتقا شدند.

مجموعهٔ هدفمند حفاظت شانه را در **۵/۵** بذر برای هر دو دسته تأیید کرد، ولی در کاهش ویسکوزیته خطای آرنج نگاشت **۰٫۲۷۹°/۰٫۲۷۹°** و R68 **۰٫۱۷۰°/۰٫۱۴۴°** بود. نتیجهٔ دو نوع شاهد نیز یکسان نبود: در شاهد بدون بارِ آن مجموعه، آرنج در سکون از **۰٫۰۹۰° به ۰٫۲۵۱°** نسبت به DOB رسید، اما شاهد بارگذاری‌شده همان الگوی افزایش را نداشت. این ۲۴ وضعیت هدفمند به دادهٔ اصلی اضافه نشدند. بهبود قابل دفاع همین **حفاظت شانه با هزینهٔ محدود دقت آرنج در برابر همان سیاست مستقیم** است، نه برتری عمومی بر کنترل کلاسیک یا آمادگی سخت‌افزار.

## عددها در حالات تغییر واقعی
| مجموعه و زمان تغییر | روش | خطای دیرهنگام شانه (°) | آرنج (°) | بازیابی پایدار | پایان پایدار |
|---|---|---:|---:|---:|---:|
"""
labels_f=dict(dob='مشاهده‌گر R65',frozen='R57 ثابت',scalar='ترکیب ثابت R67',predictive='پیش‌بین R68',direct='R70 مستقیم ثابت',projected='R70 نگاشت‌شدهٔ ثابت')
for co in CO:
 for t in T:
  for a in pairs:
   m=M[co][t][a]['change'];l=m['late'] or [None,None]
   RPT+=f"| {'اصلی' if co=='primary' else 'هدفمند'} / {'سکون' if t=='rest' else 'حرکت'} | {labels_f[a]} | {fmt(l[0])} | {fmt(l[1])} | {m['sustained']:g}/{m['n']:g} | {m['finish']:g}/{m['n']:g} |\n"
RPT+="""
شمار کسری برای پنج وزن از میانگین‌گیری به‌ازای تعداد سناریوها حاصل شده است. معیار اصلی بهبود آرنج دست‌کم ۱۰٪ و ۰٫۱۰ درجه نسبت به قوی‌ترین رقیب قطعی در این داده، بدون افت نامجاز شانه، هزینهٔ گشتاور، بازیابی/پایان، شاهد و هر زیرگروه است. ستون‌های تکمیل، خطای اولیه، گشتاور و شتاب مستقیم ناشی از اصلاح در فایل CSV ذخیره شده‌اند؛ هیچ تلاش ناقصی حذف نشد. بازتولید حفاظت شانه به‌تنهایی برتری کلی یا انتقال به سخت‌افزار نیست.
"""
(P/'R72-گزارش.md').write_text(RPT)
print(json.dumps(dict(gates=gates,guard_deltas=flags,selected={co:{t:{a:{g:M[co][t][a][g] for g in ('all','change','viscDown','sham0','shamL')} for a in pairs} for t in T} for co in CO}),indent=2))
