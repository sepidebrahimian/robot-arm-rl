from pathlib import Path
import csv,gzip,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent;D=P/'run'
def js(p):return json.loads(Path(p).read_text())
L=js(D/'lock.json');R=js(D/'scores.json')
S=[str(s) for s in L['checkpoints']]; T=['rest','moving']; I=L['interfaces']
A=['zero','integral',*[f'asym-{s}' for s in S]]
G=['all','change','sham','up-mild','up-stress','dn-mild','dn-stress','sham0','shamL','upN','upW','dnN','dnW','blend-e','blend-f']
def qualify(r,g):
 c=r['case'];p=c['plant']
 return g=='all' or (g=='change' and not p.startswith('sham')) or (g=='sham' and p.startswith('sham')) or g==p or g==f"{p[:2]}-{c['noise']}" or g==c['route']['family']
def av(q,k):
 v=[x[k] for x in q if x[k] is not None]
 return np.mean(v,axis=0).tolist() if v else None
def stats(rows):
 m=[r['score'] for r in rows];comp=[z for z in m if z['complete']]
 ets={k:sum(z['end']==k for z in m) for k in sorted({z['end'] for z in m})}
 return dict(n=len(rows),cal_complete=sum(r['cal']['complete'] for r in rows),complete=len(comp),sustained=sum(x['sustained'] for x in comp),
  finish=sum(x['finish_band'] for x in comp),brief=sum(not x['recovery_censored'] for x in comp),events=sum(x['event_ref_speed'] is not None for x in m),termination=ets,
  **{k:av(comp,k) for k in ('pre','early','late','rmse','effort','near','peak','tail_occupancy','tail_rmse','recovery','torque_rms','finish_rms_speed','finish_rmse','prediction_q_rmse','early_error_peak')},
  **{k:av(m,k) for k in ('event_ref_speed','event_actual_speed')})
def arm(r):return r['arm'] if r['seed'] is None else f"{r['arm']}-{r['seed']}"
M={}
for t in T:
 M[t]={}
 for it in I:
  d=M[t][it]={a:{g:stats([r for r in R if r['case']['tier']==t and r['interface']==it and arm(r)==a and qualify(r,g)]) for g in G} for a in A}
  d['asym']={g:{k:(np.mean([d[f'asym-{seed}'][g][k] for seed in S],axis=0).tolist() if all(d[f'asym-{seed}'][g][k] is not None for seed in S) else None)
   for k in d[f'asym-{S[0]}'][g] if k!='termination'} for g in G}
def v(m,k,i):
 return None if m[k] is None else m[k][i]
def threshold(x,y,margin):
 return x is not None and y is not None and x<=y+margin
def percent(x,y):
 return x is not None and y is not None and x<=min(.9*y,y-.10)
def vo(a,b,k,i,margin):return threshold(v(a,k,i),v(b,k,i),margin)
def effort(a,b):
 return a['effort'] is not None and b['effort'] is not None and bool(np.all(np.array(a['effort'])<=1.05*np.array(b['effort'])))
def assess(d,m):
 n,z,j=[d[x]['change'] for x in (m,'zero','integral')]; ns,zs,js=d[m]['sham'],d['zero']['sham'],d['integral']['sham']
 return dict(complete=all(vv['complete']==vv['cal_complete']==vv['n'] for vv in (n,z,j,ns,zs,js)),
  shoulder=all(vo(n,x,'late',0,.10) for x in (z,j)),elbow=all(percent(v(n,'late',1),v(x,'late',1)) for x in (z,j)),
  sustained=n['sustained']>=.75*n['n'] and all(n['sustained']>=x['sustained'] for x in (z,j)),
  finish=n['finish']>=.75*n['n'] and all(n['finish']>=x['finish'] for x in (z,j)),
  effort=all(effort(n,x) for x in (z,j)),
  sham=all(vo(ns,zs,'late',i,.15) for i in range(2)) and effort(ns,zs) and ns['n']==ns['complete']==ns['cal_complete'],
  strata=all(all(vo(d[m][g],d[a][g],'late',i,.10) for a in ('zero','integral') for i in range(2)) for g in G[3:7]))
gates={}
for tier,c in M.items():
 d=c['cv'];q={s:assess(d,f'asym-{s}') for s in S};q['pooled']=assess(d,'asym')
 count={k:sum(bool(q[s][k]) for s in S) for k in q['pooled']};pc=sum(all(q[s].values()) for s in S)
 gates[tier]=dict(passed=bool(pc>=4 and all(q['pooled'].values())),seed_count=pc,counts=count,clauses=q)
summary=dict(metrics=M,gates=gates)
(P/'R60-summary.json').write_text(json.dumps(summary,indent=2))
with (P/'R60-cases.csv').open('w',newline='') as f:
 w=csv.writer(f); w.writerow('tier pair interface mode seed before_kg after_kg event_ref_speed_rad_s event_actual_speed_rad_s steps completion_reason complete early_j1 early_j2 early_abs_angle_peak_j1 early_abs_angle_peak_j2 late_j1 late_j2 effort_j1 effort_j2 u_rms_j1 u_rms_j2 peak_j1 peak_j2 near_j1 near_j2 sustained finish_band finish_speed_j1 finish_speed_j2 first_recovery_s q_projection_rmse_j1 q_projection_rmse_j2'.split())
 for r in R:
  c=r['case'];s=r['score'];w.writerow([c['tier'],c['pair'],r['interface'],r['arm'],r['seed'],c['before'],c['after'],s['event_ref_speed'],s['event_actual_speed'],s['steps'],s['end'],s['complete'],
   *(s['early'] or [None,None]),*(s['early_error_peak'] or [None,None]),*(s['late'] or [None,None]),*s['effort'],*s['torque_rms'],*s['peak'],*s['near'],s['sustained'],s['finish_band'],*(s['finish_rms_speed'] or [None,None]),s['recovery'],*s['prediction_q_rmse']])
with (P/'R60-by-group.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['tier','interface','arm','group','attempts','complete','event_seen','shoulder_late_deg_complete','elbow_late_deg_complete','sustained','finish_band','effort_shoulder','effort_elbow','peak_shoulder','peak_elbow','early_angle_peak_shoulder','early_angle_peak_elbow'])
 for t in T:
  for it in I:
   for a in ['zero','integral','asym']:
    for g in G:
     m=M[t][it][a][g];w.writerow([t,it,a,g,m['n'],m['complete'],m['events'],*(m['late'] or [None,None]),m['sustained'],m['finish'],*(m['effort'] or [None,None]),*(m['peak'] or [None,None]),*(m['early_error_peak'] or [None,None])])
def fmt(x):return '—' if x is None else f'{x:.3f}'
fig,ax=plt.subplots(2,3,figsize=(14,7),layout='constrained')
fig.suptitle('R60 / exact CV correction / same observations across comparators at each delay',weight='bold')
for i,t in enumerate(T):
 for j,metric in enumerate(('late shoulder','late elbow','final band')):
  a=ax[i,j]
  for k,it in enumerate(I):
   for b,(arm,col) in enumerate(zip(('zero','integral','asym'),('#2A4762','#AC8755','#2B796B'))):
    m=M[t][it][arm]['change'];y=v(m,'late',j) if j<2 else m['finish']/m['n']
    if y is not None:a.bar(k+(b-1)*.22,y,.21,color=col,label={'zero':'Adaptive','integral':'Integral','asym':'Frozen DDPG trim'}[arm] if k==0 else '')
  a.set_xticks(range(len(I)),['No delay','Stale 40 ms','CV 40 ms']);a.set_title(f'{t.capitalize()} / {metric}')
  a.set_ylabel('Degrees' if j<2 else 'Settled fraction')
  if j==2:a.set_ylim(0,1.08);a.axhline(.75,ls='--',color='#8A1735',lw=1)
  a.spines[['right','top']].set_visible(False)
  if (i,j)==(0,0):a.legend(fontsize=8,loc='best')
for ext in ('svg','png','pdf'):fig.savefig(P/f'R60-comparison.{ext}',dpi=180)
RPT="""# R60 | با جبران تأخیر، آیا DDPG مزیتی نسبت به همان کنترل تطبیقی دارد؟

آزمون روی ۴۸ وضعیت تازه، ۲۴ وضعیت در سکون و ۲۴ وضعیت در حرکت (هر گروه شامل ۱۶ تغییر واقعی و ۸ شاهد بدون تغییر) انجام شد. وزن‌ها، سقف گشتاور، بهرهٔ انتگرال و کالیبراسیون را تغییر ندادیم. پیش‌بینی سرعت ثابت R59 فقط زاویه را به اندازهٔ «عمر نمونه × سرعت رسیدۀ همان نمونه» به جلو می‌برد؛ سرعت حسگر، تخمین جرم و گشتاور ثبت‌شده تغییر نمی‌کنند. هر سه کنترل‌کننده در مقایسهٔ ۴۰ میلی‌ثانیه همان اندازه‌گیری اصلاح‌شده را می‌بینند. تخمین‌گر همچنان نمونه‌های خام را با گشتاور واقعاً اعمال‌شده در بازهٔ زمانی مربوط به آن نمونه جفت می‌کند، نه با موقعیت پیش‌بینی‌شده. بازپخش بدون تأخیر و ۴۰ میلی‌ثانیهٔ خام به‌ترتیب ۶۰۰ و ۶۰۰ گام R58 عیناً مطابق بود و ۴۰۰ گام خط مبنای جبران‌شده نیز با R59 عیناً بازپخش شد.
"""
for t in T:
 g=gates[t]; s=g['counts'];lab='سکون' if t=='rest' else 'حرکت'
 RPT+=f"\n- **{lab}:** {'قبول' if g['passed'] else 'رد'}، {g['seed_count']}/۵ بذر معیار کامل. تکمیل {s['complete']}/۵، مزیت آرنج {s['elbow']}/۵، حد شانه {s['shoulder']}/۵، بازیابی پایدار {s['sustained']}/۵، پایان پایدار {s['finish']}/۵، هزینهٔ گشتاور {s['effort']}/۵، شاهدها {s['sham']}/۵، هر چهار زیرگروه {s['strata']}/۵.\n"
RPT+="""
## نتیجهٔ اصلی: تخمین بهتر، بازیابی بهتر نداد

در مدل DDPG ثابت، جبران ۴۰ میلی‌ثانیه خطای تخمین زاویهٔ آرنج را نسبت به حسگر خام از **۱٫۳۰۴° به ۰٫۶۶۳°** در سکون و از **۱٫۳۵۵° به ۰٫۶۴۵°** در حرکت رساند. این خطا، تفاوت موقعیت برآوردشده با حالت شبیه‌ساز است و با خطای ردگیری فرق دارد. در ۸۰ اجرای تغییر بار به‌ازای هر دسته (۱۶ وضعیت × پنج بذر)، مدل DDPG جبران‌شده **هیچ بازیابی پایدار در پنجرهٔ رویداد و هیچ پایان پایداری** نداشت. همهٔ اجراها از نظر شبیه‌ساز کامل بودند؛ «کامل» یعنی به انتهای زمان رسیدن، نه قرار گرفتن در نوار خطا.

در سکون، خطای دیرهنگام آرنج DDPG **۱٫۶۶۱°** در برابر **۱٫۸۲۴°** تطبیقی جبران‌شده و **۱٫۴۱۴°** انتگرالی جبران‌شده بود. در حرکت اعداد **۱٫۷۰۱°، ۱٫۹۷۱°، و ۱٫۷۳۹°** شدند؛ مزیت نسبت به انتگرال حدود ۲٫۲٪ بود، نه ۱۰٪. با DDPG هزینهٔ مربع‌گشتاور آرنج نسبت به تطبیقی جبران‌شده حدود ۲۶٫۶٪ (سکون) و ۲۱٫۳٪ (حرکت) بیشتر شد. مدلی که در حالت بدون تأخیر پایین‌ترین خطای آرنج (۰٫۴۲۴° و ۰٫۴۰۹°) را داد، با جبران سادهٔ حسگر به همان رفتار برنگشت. در جبران‌شدهٔ حرکت، حتی مبنای تطبیقی فقط ۹ از ۱۶ بازیابی پایدار داشت و در سکون هیچ‌کدام از مبناهای جبران‌شده بازیابی پایدار نگرفتند. بنابراین این آزمون، نه شکست CV در همهٔ کاربردها و نه موفقیت R59 روی همهٔ مسیرها را ثابت می‌کند؛ نشان می‌دهد برای وزن‌های ثابت R55/R57 و دامنهٔ این آزمون **CV به‌عنوان اصلاح ورودی به‌تنهایی کافی نیست**.

## عددها در حالت تغییر واقعی بار

| زمان تغییر | حسگر | روش | خطای دیرهنگام شانه (°) | آرنج (°) | پایدار رویداد / ۱۶ | پایدار پایان / ۱۶ | کامل / ۱۶ |
|---|---|---|---:|---:|---:|---:|---:|
"""
for t in T:
 for it in I:
  for a in ('zero','integral','asym'):
   m=M[t][it][a]['change'];l=m['late'] or [None,None]
   RPT+=f"| {'سکون' if t=='rest' else 'حرکت'} | {dict(guard='بدون تأخیر',stale='۴۰ ms خام',cv='۴۰ ms اصلاح‌شده')[it]} | {dict(zero='تطبیقی پایه',integral='انتگرالی بهرهٔ ۲۴',asym='اصلاح DDPG')[a]} | {fmt(l[0])} | {fmt(l[1])} | {m['sustained']:g} | {m['finish']:g} | {m['complete']:g} |\n"
RPT+="""
اعداد DDPG میانگین پنج بذرند. خطای دیرهنگام تنها برای اجراهای کامل است؛ هیچ اجرای ناقصی از مخرج حذف نمی‌شود. آزمون ۴۰ میلی‌ثانیهٔ خام و بدون تأخیر فقط مقایسهٔ سازوکار و کنترل منفی‌اند؛ در بخش معیار قبولی به‌عنوان رقیب جایگزین نشده‌اند. برای قبولی، بهبود متوسط کافی نبود: بازیابیِ رویداد و ماندنِ پایدار در انتهای مسیر هر دو دست‌کم ۱۲ از ۱۶ موقعیت و نه کمتر از هر دو رقیب جبران‌شده، و محدودیت‌های هزینهٔ گشتاور، شاهدها و گروه‌ها باید هم‌زمان برقرار باشند. برای بازیابی رویداد پنجرهٔ ۲٫۲۰ تا ۲٫۴۰ ثانیه بعد از تغییر، و برای پایان مسیر آخرین ۰٫۲۰ ثانیهٔ کل اپیزود سنجیده شد. سقف خطای زاویه برای هر دو ۰٫۷۵ درجه در هر دو مفصل بود.

فایل CSV خطای قله در نیم‌ثانیهٔ اول، گشتاور اوج، هزینهٔ زمان‌وزن گشتاور²، RMS گشتاور، خطای زاویهٔ پیش‌بینی‌شده، سرعت واقعی در لحظهٔ تغییر و دلیل پایان هر اجرا را نگه می‌دارد. تغییر بار هنگام حرکت در شبیه‌ساز فقط به معنای تغییر پارامتر جرم است و سرعت موقع تغییر نمی‌پرد؛ ضربه و انتقال تکانهٔ سخت‌افزاری مدل نشده‌اند. این مقایسه در یک شبیه‌ساز و روی این مسیرهای مستقل است، نه تأیید سخت‌افزار یا رتبه‌بندی همهٔ الگوریتم‌ها.
"""
(P/'R60-گزارش.md').write_text(RPT)
print(json.dumps(dict(gates=gates,selected={t:{i:{a:{g:M[t][i][a][g] for g in ('all','change','dn-stress','sham')} for a in ('zero','integral','asym')} for i in I} for t in T}),indent=2))
