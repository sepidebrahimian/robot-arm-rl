from pathlib import Path
import csv,gzip,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent;D=P/'run'
def js(p):return json.loads(Path(p).read_text())
L=js(D/'lock.json');R=js(D/'scores.json')
S=[str(s) for s in L['checkpoints']]; tiers=list(L['stress'])
A=['zero','integral',*[f'{a}-{s}' for a in ('raw','sym','asym') for s in S]]
G=['all','change','sham','up-mild','up-stress','dn-mild','dn-stress','sham0','shamL','upN','upW','dnN','dnW','blend-a','blend-b','core']
core={r['case']['pair'] for r in R if r['case']['tier']=='combined'}
def qualify(r,g):
 c=r['case'];p=c['plant']
 return g=='all' or (g=='change' and not p.startswith('sham')) or (g=='sham' and p.startswith('sham')) or g==p or g==f"{p[:2]}-{c['noise']}" or g==c['route']['family'] or g=='core' and c['pair'] in core and not p.startswith('sham')
def av(q,k):
 v=[x[k] for x in q if x[k] is not None]
 return np.mean(v,axis=0).tolist() if v else None
def stats(rows):
 m=[r['score'] for r in rows];d=[r['diag'] for r in rows if r['score']['complete']]; comp=[z for z in m if z['complete']]
 ets={k:sum(z['end']==k for z in m) for k in sorted({z['end'] for z in m})}
 return dict(n=len(rows),cal_complete=sum(r['cal']['complete'] for r in rows),complete=len(comp),sustained=sum(x['sustained'] for x in comp),
  finish=sum(x['finish_band'] for x in comp),brief=sum(not x['recovery_censored'] for x in comp),events=sum(x['event_ref_speed'] is not None for x in m),termination=ets,
  **{k:av(comp,k) for k in ('pre','early','late','rmse','effort','near','peak','tail_occupancy','tail_rmse','recovery','torque_rms','finish_rms_speed','finish_rmse')},
  **{k:av(m,k) for k in ('event_ref_speed','event_actual_speed')},
  **{k:av(d,k) for k in ('model_shoulder_rms','true_shoulder_rms','model_elbow_ratio','per_axis_clamped','headroom_clamped','below_95perc','mean_active_gain')})
def arm(r):return r['arm'] if r['seed'] is None else f"{r['arm']}-{r['seed']}"
M={}
for tier in tiers:
 a=S
 d=M[tier]={a:{g:stats([r for r in R if r['case']['tier']==tier and arm(r)==a and qualify(r,g)]) for g in G} for a in A}
 for a in ('raw','sym','asym'):
  d[a]={g:{k:(np.mean([d[f'{a}-{seed}'][g][k] for seed in S],axis=0).tolist() if all(d[f'{a}-{seed}'][g][k] is not None for seed in S) else None)
   for k in d[f'{a}-{S[0]}'][g] if k!='termination'} for g in G}
def v(m,k,i):
 return None if m[k] is None else m[k][i]
def threshold(x,y,margin):
 return x is not None and y is not None and x<=y+margin
def percent(x,y):
 return x is not None and y is not None and x<=min(.9*y,y-.10)
def vo(a,b,k,i,margin):return threshold(v(a,k,i),v(b,k,i),margin)
def effort(a,b):
 return a['effort'] is not None and b['effort'] is not None and bool(np.all(np.array(a['effort'])<=1.05*np.array(b['effort'])))
def assess(d,m,r):
 n,p,z,j=[d[x]['change'] for x in (m,r,'zero','integral')]; ns,zs=d[m]['sham'],d['zero']['sham']
 return dict(complete=all(vv['complete']==vv['cal_complete']==vv['n'] for vv in (n,p,z,j,ns,zs,d[r]['sham'],d['integral']['sham'])),
  shoulder_improvement=vo(n,p,'late',0,-.05),shoulder_cap=vo(n,z,'late',0,.10),
  elbow=all(percent(v(n,'late',1),v(x,'late',1)) for x in (z,j)),sustained=all(n['sustained']>=x['sustained'] for x in (p,z,j)),
  effort=all(effort(n,x) for x in (p,z,j)),
  sham=all(vo(ns,zs,'late',i,.15) for i in range(2)) and effort(ns,zs) and ns['n']==ns['complete']==ns['cal_complete'],
  strata=all(vo(d[m][g],d['zero'][g],'late',0,.10) and all(vo(d[m][g],d[a][g],'late',1,.10) for a in ('zero','integral')) for g in G[3:7]))
gates={}
for tier,d in M.items():
 q={s:assess(d,f'asym-{s}',f'raw-{s}') for s in S};q['pooled']=assess(d,'asym','raw')
 count={k:sum(bool(q[s][k]) for s in S) for k in q['pooled']};pc=sum(all(q[s].values()) for s in S)
 gates[tier]=dict(passed=bool(pc>=4 and all(q['pooled'].values())),seed_count=pc,counts=count,clauses=q,exploratory=tier=='harsh')
summary=dict(metrics=M,gates=gates)
(P/'R58-summary.json').write_text(json.dumps(summary,indent=2))
with (P/'R58-cases.csv').open('w',newline='') as f:
 w=csv.writer(f); w.writerow('tier pair mode seed before_kg after_kg delay_s eval_start_motion event_ref_speed_rad_s event_actual_speed_rad_s steps completion_reason complete early_j1 early_j2 late_j1 late_j2 effort_j1 effort_j2 u_rms_j1 u_rms_j2 peak_j1 peak_j2 near_j1 near_j2 sustained finish_band finish_speed_j1 finish_speed_j2 first_recovery_s model_shoulder_acc_rms true_shoulder_acc_rms model_elbow_acc_ratio axis_cap_fraction headroom_fraction'.split())
 for r in R:
  c=r['case'];s=r['score'];d=r['diag'];w.writerow([c['tier'],c['pair'],r['arm'],r['seed'],c['before'],c['after'],c['delay_steps']*.02,c['motion'],s['event_ref_speed'],s['event_actual_speed'],s['steps'],s['end'],s['complete'],
   *(s['early'] or [None,None]),*(s['late'] or [None,None]),*s['effort'],*s['torque_rms'],*s['peak'],*s['near'],s['sustained'],s['finish_band'],*(s['finish_rms_speed'] or [None,None]),s['recovery'],
   *[d[k] for k in ('model_shoulder_rms','true_shoulder_rms','model_elbow_ratio','per_axis_clamped','headroom_clamped')]])
with (P/'R58-by-group.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['tier','arm','group','attempts','complete','event_seen','shoulder_late_deg_complete','elbow_late_deg_complete','sustained','finish_band','effort_shoulder','effort_elbow','peak_shoulder','peak_elbow'])
 for t in tiers:
  for a in ['zero','integral','raw','sym','asym']:
   for g in G:
    m=M[t][a][g];w.writerow([t,a,g,m['n'],m['complete'],m['events'],*(m['late'] or [None,None]),m['sustained'],m['finish'],*(m['effort'] or [None,None]),*(m['peak'] or [None,None])])
def fmt(x):return '—' if x is None else f'{x:.3f}'
globalnames={'rep':'Independent replication','delay':'40 ms / rest','moving':'Moving / no delay','combined':'40 ms + moving','harsh':'80 ms + faster (exploratory)'}
RNAME={'rep':'تکرار مستقل بدون تأخیر، بارگذاری در سکون','delay':'تأخیر ۴۰ میلی‌ثانیه در سکون','moving':'تغییر بار حین حرکت بدون تأخیر','combined':'حرکت و تأخیر ۴۰ میلی‌ثانیه','harsh':'اکتشافی: حرکت تندتر و تأخیر ۸۰ میلی‌ثانیه'}
series=['zero','integral','raw','sym','asym']; visual=['Adaptive','Integral','R55 raw','R56 symmetric','R57 asymmetric']; colors=['#233D55','#517287','#B58150','#C7AD79','#16795F']
fig,ax=plt.subplots(1,3,figsize=(15,5.4),layout='constrained')
fig.suptitle('R58 / stress tiers kept separate / no adaptation or tuning',weight='bold')
for i,name in enumerate(('Joint 1 / shoulder late RMSE','Joint 2 / elbow late RMSE','Completion / included for every attempt')):
 a=ax[i]
 for j,b in enumerate(series):
  vals=[v(M[t][b]['change'],'late',i) if i<2 else M[t][b]['all']['complete']/M[t][b]['all']['n'] for t in tiers]
  for k,y in enumerate(vals):
   pos=k+(j-2)*.145
   if y is None:a.text(pos,0.0,'×',ha='center',va='bottom',color=colors[j],fontsize=10)
   else:a.bar(pos,y,width=.145,color=colors[j],label=visual[j] if k==0 else '')
 a.set_xticks(range(len(tiers)),['Replication','Delay/rest','Moving','Both','Harsh*'],rotation=24,ha='right');a.set_title(name)
 a.set_ylabel('Degrees, completed episodes only' if i<2 else 'Completed fraction');a.spines[['top','right']].set_visible(False)
 if i==0:a.legend(fontsize=8,loc='upper left')
fig.get_layout_engine().set(rect=(0,.07,1,.93))
fig.text(.50,.005,'× = no complete-case estimate (or at least one seed without any), never a pass. * Exploratory hard stress.',ha='center',fontsize=8)
for ext in ('svg','png','pdf'):fig.savefig(P/f'R58-transport.{ext}',dpi=180)
RPT="""# R58 | روش منتخب R57 کجا دوباره جواب می‌دهد و کجا از کار می‌افتد؟

وزن‌ها، الگوریتم، سقف‌ها و رقیب‌ها دست نخورده ماندند. آزمون شامل دو فرم موجِ ترکیبی و حالت‌های آغازین ندیده بود. ۲۴ سناریو برای تکرار مستقل و یک زیرمجموعهٔ جفت‌شدهٔ ۱۲تایی برای هر آزمون تأخیر/حرکت/ترکیب و حالت اکتشافی استفاده شدند؛ **این اجراها نمونه‌های مستقل آماری نیستند**: ۷۲ ردیف شرایط متقاطع و ۱۲۲۴ اجرای برنامه‌ریزی‌شده روی شرایط و بذرهای مشترک‌اند. قبولی هر ردیف مستقل از بقیه گزارش می‌شود؛ معرف شرایط خارج از آن نیست.

| دستهٔ آزمون | قبولی معیار کامل | بذر | تعداد وضعیت |
|---|---|---:|---:|
"""
for t in tiers:
 g=gates[t];label='قبول' if g['passed'] else 'رد'
 if t=='harsh':label='اکتشافی؛ '+label
 RPT+=f"| {RNAME[t]} | {label} | {g['seed_count']}/۵ | {M[t]['zero']['all']['n']} |\n"
RPT+="""
## نتیجهٔ قابل دفاع

- **تکرار بدون تأخیر:** کم‌شدن خطای آرنج از ۱٫۳۱۱ به ۰٫۳۵۴ درجه دوباره دیده شد، ولی بهبود موضعی معادل قبولی سراسری نیست. بازیابی پایدار نقشهٔ نامتقارن **۵۴/۸۰** در برابر **۱۲/۱۶** پایه (معادل ۶۰/۸۰) بود و شاخه در این معیار میانگین رد شد.
- **تغییر بار حین حرکت بدون تأخیر:** خطای آرنج ۰٫۴۱۱ درجه در برابر ۲٫۰۸۲ درجهٔ پایه و ۱٫۵۰۳ درجهٔ انتگرالی شد؛ بازیابی هم **۳۶/۴۰** در برابر ۵/۸ پایه بود. دلیل رد، شاهدهای بدون تغییر بار بود: خطای آرنج ۰٫۲۹۰ به‌جای ۰٫۱۳۷ درجهٔ پایه شد، حدود ۰٫۰۰۴ درجه بالاتر از حد میانگینِ از پیش ثبت‌شده، و فقط ۲/۵ بذر شرط شاهد را گذراندند. این یک رد نزدیک در میانگین است، نه شکست وسیع آرنج در حالت حرکت.
- **تأخیر ۴۰ میلی‌ثانیه:** هیچ روش در دستهٔ تأخیر خالی بازیابی پایدار نگرفت. خطای آرنجِ نقشهٔ نامتقارن در حالت سکون ۲٫۷۴۹ درجه شد که از انتگرال ۲٫۵۸۷ و نقشهٔ متقارن ۲٫۳۸۸ بدتر است. با حرکت و تأخیر، به‌رغم کاهش خطای آرنج، بازیابی نقشهٔ نامتقارن **۱/۴۰** و پایه **۵/۸** بود؛ خرج گشتاور مربع‌شدهٔ آرنج نسبت به پایه تقریباً ۱۳٪ بالا رفت.
- **۸۰ میلی‌ثانیه + حرکت تندتر (فقط اکتشافی):** ۱۱/۶۰ اجرای نقشهٔ نامتقارن کامل شد، در برابر ۲۰/۶۰ متقارن و ۸/۱۲ برای هر مبنای کلاسیک. خطای شرطیِ بازمانده‌ها نمایندهٔ همهٔ تلاش‌ها نیست. از این آزمون، نسخه‌ای برای سخت‌افزار پیشنهاد نمی‌شود.

جمع‌بندی: بهبود آرنج در سناریوهای مشخصِ بدون تأخیر قابل بازتولید بود، ولی معیار کامل روی مسیرهای تازه و تحت تأخیر تأیید نشد. نتیجهٔ مثبت R57 برای دامنهٔ همان آزمایش محفوظ است؛ تعمیم آن به مقاومت کلی موجه نیست.

## روش، تأخیر واقعی در ورودی، و فرض تکانه

در روال بدون تأخیر، بازپخش ۶ اپیزود قبلی و تمام ۱۲۰۰ گام عیناً با R57 تطابق داشت. در روال دارای تأخیر، پیش از پر شدن بافر حسگر یک اندازه‌گیری اولیه ثابت نگه داشته شد. کنترل‌کننده از حسگر دیررس و مرجع زمان جاری استفاده می‌کند. برای به‌روزرسانی جرم، نمونهٔ دیررس با **همان گشتاور واقعاً اعمال‌شده در بازهٔ گذشتهٔ مربوط به آن نمونه** جفت شد؛ نمونه یا گشتاور آینده‌ای وارد کنترل نمی‌شود. به محض رسیدن نمونه، تخمین فعلی به‌روزرسانی می‌شود، اما این هم‌ترازی، تأخیر بازخورد را جبران نمی‌کند. تأخیر محرک یا پردازش خارج از حسگر وارد نشد؛ کالیبراسیون استاندارد قبل از اجرای این سناریوها دست‌نخورده بود.

در حرکت، سرعت مرجع در لحظهٔ تغییر بار واقعاً غیرصفر بود و سرعت خود بازو هم ثبت شد. شبیه‌ساز فقط جرم را تغییر داد و در آن لحظه زاویه یا سرعت را نپرید؛ این مدلِ ضربه، گیرش یا انتقال تکانهٔ سخت‌افزاری نیست. انحراف در حالات فشار بالا می‌تواند محدودیت سرعت یا زاویهٔ شبیه‌ساز را فعال کند. همهٔ چنین اجراهایی در مخرج هستند و معیار عدم شکست را رد می‌کنند.

## خطای تغییر بار، جدا به تفکیک دسته

خطاهای این جدول فقط برای اجراهای کامل‌اند. خط تیره یعنی برای آن روش برآورد قابل مقایسه نداریم؛ جایگزین شکست نیست. تعداد تکمیل و بازیابی هر بذر، دلایل توقف، اوج و RMS گشتاور، مربع‌گشتاورِ زمان‌وزن، سرعت و خطای انتهای مسیر، زمان بازیابی و شدت اشباع در CSV آمده است. اگر حتی یک بذر هیچ اجرای کاملی نداشته باشد، میانگین بین‌بذری گزارش نمی‌شود.

| دسته | روش | شانه RMSE (°) | آرنج RMSE (°) | کامل / تلاش در هر بذر | بازیابی پایدار / هر بذر | افتادن پایان مسیر در نوار / هر بذر |
|---|---|---:|---:|---:|---:|---:|
"""
labels=['تطبیقی پایه','انتگرالی','R55 خام','R56 متقارن','R57 نامتقارن']
for t in tiers:
 for a,label in zip(series,labels):
  m=M[t][a]['change']; l=m['late'] or [None,None]
  RPT+=f"| {RNAME[t]} | {label} | {fmt(l[0])} | {fmt(l[1])} | {m['complete']:g}/{m['n']:g} | {m['sustained']:g} | {m['finish']:g} |\n"
RPT+="""
## نحوهٔ خواندن نتیجه
بهبود متوسط آرنج یا شانه برای قبول کافی نیست. معیار R57 بدون تغییر، بازیابی، تلاش کامل، سقف هزینهٔ گشتاور، شاهدها و چهار زیرگروه افزایش/کاهش بار × نویز را به‌عنوان شروط جداگانه بررسی می‌کند. نتیجهٔ اکتشافی سخت به نتایج تأییدی اضافه نشده است. بازیابی پایدارِ معیار، پنجرهٔ .۲۰ ثانیه‌ای در انتهای ۲٫۴ ثانیه بعد از تغییر است؛ «پایان مسیر» ستون جداگانهٔ ۰٫۲۰ ثانیهٔ نهایی کل اپیزود است. فایل با کل داده‌های خام امکان بازپخش و دیدن شکست‌ها را می‌دهد. نتیجه دربارهٔ سخت‌افزار، تأخیر محرک، ضربهٔ واقعی یا رتبه‌بندی همهٔ الگوریتم‌های کنترل نیست.
"""

RPT+='''
## سرعت لحظهٔ تغییر و ماتریس جفت‌شده
سرعت مرجع و سرعت خود بازو به رادیان بر ثانیه‌اند. میانگین سرعت مربوط به رویدادهایی است که قبل از توقف واقعاً رخ دادند؛ شمار رخدادها/تلاش‌ها جداست. خطاهای ستون «هستهٔ جفت‌شده» فقط زیرمجموعهٔ مشترک ۱۲ وضعیت را شامل می‌شود (۸ تغییر بار)، نه همهٔ ۲۴ وضعیت تکرار مستقل.

| دسته | سرعت مرجع | سرعت بازو | رخداد / کلِ تغییرهای بار به‌ازای هر بذر | شانه در هستهٔ جفت‌شده (°) | آرنج در هستهٔ جفت‌شده (°) |
|---|---:|---:|---:|---:|---:|
'''
for t in tiers:
 r=M[t]['asym']['change'];m=M[t]['asym']['core'];l=m['late'] or [None,None]
 RPT+=f"| {RNAME[t]} | {fmt(r['event_ref_speed'])} | {fmt(r['event_actual_speed'])} | {r['events']:g}/{r['n']:g} | {fmt(l[0])} | {fmt(l[1])} |\n"
for t in tiers:
 g=gates[t]; keys=g['counts']
 RPT+=f"\n- **{RNAME[t]}:** تکمیل {keys['complete']}/۵، مزیت آرنج {keys['elbow']}/۵، حد شانه {keys['shoulder_cap']}/۵، بازیابی {keys['sustained']}/۵، گشتاور {keys['effort']}/۵، شاهد {keys['sham']}/۵، چهار زیرگروه {keys['strata']}/۵.\n"
(P/'R58-گزارش.md').write_text(RPT)
print(json.dumps(dict(gates=gates,selected={t:{a:{g:M[t][a][g] for g in ('all','change','dn-stress','core')} for a in series} for t in tiers}),indent=2))
