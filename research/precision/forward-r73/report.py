from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent;D=P/'run'
def js(p):return json.loads(Path(p).read_text())
L=js(D/'lock.json');O=js(D/'threshold-contract.json')
R=js(D/'scores.json')
groups=('sham0','shamL','tipUp','tipDown','viscUp','viscDown','bothUp','bothDown')
methods=('norm','signed')
def stats(rows,m):
 v=[r['judgment'][m] for r in rows]; n=len(v);hits=[q['delay'] for q in v if q['timed']]
 prior=sum(q['first_information'] is not None for q in v)
 active=sum(any(f['signed'] is not None and x['first_information'] is not None and x['first_information']<=f['k']<=x['first_information']+40 for f in r['features']) for r,x in zip(rows,v))
 return dict(n=n,complete=sum(r['complete'] and r['cal_complete'] for r in rows),has_motion=prior,
   eligible_after_info=active,eligible_any=sum(q['eligible']>0 for q in v),sign_avail=sum(q['sign_available'] for q in v),
   sign_correct=sum(q['sign_correct'] for q in v),alarms=sum(q['alarm_any'] for q in v),premature=sum(q['premature'] for q in v),
   pre_event=sum(q['pre_event'] for q in v),timed=len(hits),median=float(np.median(hits)) if hits else None,
   elapsed_info=[(x['first_information']-r['case']['event_step'])*.02 for r,x in zip(rows,v) if x['first_information'] is not None],
   info_conditioned_evidence=[max(w) if (w:=[f[m] for f in r['features'] if f[m] is not None and x['first_information'] is not None and x['first_information']<=f['k']<=x['first_information']+40]) else None for r,x in zip(rows,v)])
M={m:{tier:{g:stats([r for r in R if r['case']['plant']==g and (tier=='pooled' or r['case']['tier']==tier)],m) for g in groups} for tier in ('pooled','rest','moving')} for m in methods}
pos=M['signed']['pooled']['viscDown'];contract=O['selected']
def rat(r,k):return r[k]/r['n']
neg={g:rat(M['signed']['pooled'][g],'alarms') for g in ('sham0','shamL','tipUp','tipDown','viscUp')}
gates=dict(useful_calibrated_threshold=contract['signed'] is not None,complete=all(r['complete'] and r['cal_complete'] for r in R),
     information=rat(pos,'has_motion')>=.80,timed=rat(pos,'timed')>=.70,
     rest_and_moving=all(rat(M['signed'][t]['viscDown'],'timed')>=.60 for t in ('rest','moving')),
     median=pos['median'] is not None and pos['median']<=.50,sign=rat(pos,'sign_correct')>=.80,
     false_alarms=all(v<=L['false_alarm_limits'][g] for g,v in neg.items()),premature=rat(pos,'premature')<=.10)
summary=dict(metrics=M,thresholds=contract,calibration=O['calibration'],gate=gates,passed=all(gates.values()),
 completed_native=sum(r['steps'] for r in R),completed_trials=sum(r['complete'] for r in R))
(P/'R73-summary.json').write_text(json.dumps(summary,indent=2))
with (P/'R73-cases.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('case class tier noise event_k informative_k norm_alarm signed_alarm norm_premature signed_premature norm_timed signed_timed norm_delay_s signed_delay_s signed_eligible_knots sign_eval_available sign_correct calibration_complete complete steps'.split())
 for r in R:
  n=r['judgment']['norm'];s=r['judgment']['signed']; c=r['case']
  w.writerow([c['id'],c['plant'],c['tier'],c['noise'],c['event_step'],s['first_information'],n['alarm'],s['alarm'],n['premature'],s['premature'],n['timed'],s['timed'],n['delay'],s['delay'],s['eligible'],s['sign_available'],s['sign_correct'],r['cal_complete'],r['complete'],r['steps']])
with (P/'R73-calibration-grid.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['detector','threshold','valid','timed_hits','pure_down_attempts','median_timed_delay_s','premature',*neg])
 for m in methods:
  for x in O['calibration'][m]['grid']:
   w.writerow([m,x['threshold'] if x['threshold'] is not None else 'off',x['valid'],x['hits'],x['n'],x['median'],x['premature'],*[x['negative'][k] for k in neg]])
fig,ax=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
fig.suptitle('R73 / threshold calibration only / timely detection vs negative controls',weight='bold')
for i,m in enumerate(methods):
 a=ax[i]
 for q in O['calibration'][m]['grid']:
  x=max(q['negative'].values());y=q['hits']/q['n']; a.scatter(x,y,marker='o' if q['valid'] else 'x',color='#236A60' if q['valid'] else '#A9504A',alpha=.9)
 a.set(xlim=(-.035,1.04),ylim=(-.044,1.04),xlabel='Worst false-alarm rate among sham and confound classes',ylabel='Timely pure-down hit rate',title={'norm':'Whitened innovation CUSUM','signed':'Signed residual regression'}[m])
 a.spines[['right','top']].set_visible(False)
 a.text(.03,.93,'○ feasible  × rejected\nLocked: '+('off (no useful tie choice)' if contract[m] is None else str(contract[m])),transform=a.transAxes,va='top',fontsize=8)
for ext in ('svg','png','pdf'):fig.savefig(P/f'R73-calibration.{ext}',dpi=180)
fig,ax=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
fig.suptitle('R73 / independent cohort / information is not equivalent to robust identification',weight='bold')
for j,t in enumerate(('rest','moving')):
 a=ax[j];l=['sham0','shamL','tipUp','tipDown','viscUp','viscDown','bothUp','bothDown'];xx=np.arange(len(l))
 q=M['signed'][t]
 for i,(k,label) in enumerate([('has_motion','Measured motion'),('eligible_after_info','Signed eligibility ≤0.8 s'),('sign_avail','Direction estimate in fixed window')]):
  a.bar(xx+(i-1)*.23,[rat(q[g],k) for g in l],width=.22,label=label,color=['#597D9B','#287E6A','#BD9253'][i])
 a.set_xticks(xx,l,rotation=35,ha='right');a.set(ylim=(0,1.15),ylabel='Fraction of attempts',title=t.capitalize())
 a.spines[['right','top']].set_visible(False)
 if j==0:a.legend(fontsize=8,loc='best')
for ext in ('svg','png','pdf'):fig.savefig(P/f'R73-observability.{ext}',dpi=180)
off=lambda x:'غیرفعال (آستانهٔ بی‌نهایت)' if x is None else str(x)
RPT=f"""# R73 | آیا افتِ ویسکوزیته را می‌توان از روی تاریخچهٔ موجود تشخیص داد؟

این یک آزمون **مشاهدهٔ غیرفعال** بود، نه تغییر کنترل‌کننده یا آموزش مدل. در هر دو مجموعه کنترل‌کنندهٔ R65 و کالیبراسیون استاندارد دست‌نخورده ماندند. تشخیص‌گر فقط نمونهٔ رسیدهٔ زاویه/سرعت و گشتاور واقعاً اعمال‌شده در بازهٔ مربوط را دید. زمان رویداد، برچسب آزمایش، جرم و اصطکاک واقعی، نویز و حالت آینده وارد تشخیص‌گر نشدند. برچسب‌ها فقط برای محاسبهٔ نرخ تشخیص و زمان‌سنجی استفاده شدند.

۹۶ وضعیت برای تعیین آستانه و ۹۶ وضعیت مستقل برای آزمون نهایی رسم شدند. زمان رویداد و زمان ساختگیِ شاهدها از قبل تصادفی شد و در شاخهٔ سکون/حرکت، مسیرهای مانده‌گذاشته‌شدهٔ متفاوت آزموده شدند. سهم هر نوع حالت و هر سطح نویز ثابت بود: بدون بار، با بار ولی بدون تغییر، افزایش/کاهش بارِ تنها، افزایش/کاهش ویسکوزیتهٔ تنها و دو علامتِ تغییر ترکیبی. تغییر ترکیبی در معیار تأییدیِ «کاهش ویسکوزیتهٔ تنها» وارد نشد. در سکون واقعی ستون ویسکوزیته با سرعت تقریباً صفر ضعیف و ممکن است غیرقابل مشاهده باشد؛ تشخیص‌گر نباید به‌زور حدس بزند.

## دو خوانش از همان داده
- **هنجار/جمع تجمعی:** اختلاف میانگین نوآوری کوتاه و پیشینِ طولانی‌تر پس از نرمال‌سازی با نویز تجربی کالیبراسیون. این عدد جهت و علت فیزیکی را جدا نمی‌کند.
- **برازش علامت‌دار:** با انتگرال معادلهٔ تکانه، سهم جرم‌ها و بار نوک حذف شد و تغییر ضرایب ویسکوز روی دو ستون انتگرال سرعت ارزیابی شد. وقتی سرعت یا شرط عددی برای تفکیک کافی نبود، خروجی «ممتنع» بود. برآورد علامت روی پنجرهٔ ثابتِ از پیش ثبت‌شده، مستقل از آستانه، هم سنجیده شد.

آستانه‌های به‌دست‌آمده فقط از کالیبراسیون: **هنجار: {off(contract['norm'])}؛ علامت‌دار: {off(contract['signed'])}**. قرارداد قبل از باز کردن مجموعهٔ مستقل ثبت و نسخهٔ آن تأیید شد. صفر هشدار با آستانهٔ غیرفعال، موفقیت در تشخیص نیست. نمودار آستانه فقط به داده‌های کالیبراسیون تعلق دارد و روی دادهٔ آزمون بهینه‌سازی نشده است.

## نتیجهٔ قابل دفاع: اختلاط بار و اصطکاک با این داده جدا نشد

در کالیبراسیون، روش جمع تجمعی هیچ آستانهٔ عددیِ قابل قبول نداشت. نقطه‌ای که بیشترین تشخیص به‌موقع را می‌داد فقط **۳ از ۱۲** کاهش ویسکوزیته را گرفت، با **۵۰٪** هشدار در شاهدِ بدون بار، **۲۵٪** در شاهدِ بارگذاری‌شده و **۱۰۰٪** در هر دو علامتِ تغییر صرفاً بار. در روش علامت‌دار، تنها آستانهٔ عددیِ مجاز **۲۴** بود که **هیچ‌یک** از ۱۲ کاهش ویسکوزیته را به‌موقع تشخیص نداد؛ آستانهٔ صفر **۵ از ۱۲** را گرفت، اما در هر دو شاهد **۲۵٪** و در افزایش صرفاً بار **۵ از ۱۲** هشدار نادرست داشت. قاعدهٔ از پیش ثبت‌شده برای هر دو، توقف هشدار را انتخاب کرد. هشدار صفر در آزمون مستقل به معنای قابل اعتماد بودن نیست.

در ۱۲ کاهشِ خالصِ ویسکوزیتهٔ مستقل همهٔ موارد پس از رویداد حرکتِ اندازه‌گیری‌شدهٔ کافی برای معیار سرعت داشتند. با وجود آن، در ۰٫۸ ثانیهٔ بعد از شروع حرکتِ قابل سنجش، برازشِ علامت‌دار فقط **۶ از ۱۲** مورد از شرط سرعت و شرط عددی با هم گذشت. جهت تغییر هر دو مفصل فقط در **۴ از ۱۲** درست بود (۳ از ۶ در شروع از سکون و ۱ از ۶ در تغییر حین حرکت). تشخیص به‌موقع **۰ از ۱۲** و میانهٔ تأخیر تعریف‌نشده است. این شکست صرفاً از بی‌حرکتی نیست؛ حتی با گذشتن از حد سرعت، در بعضی اجراها جداکردن سهم ویسکوزیته از جرم و بار، با همین زمان و نویز، قابل اتکا نبود. نتیجه دلیلی برای وصل‌کردن این آشکارساز به فرمان کنترل نیست.

### چرا هر ۱۲ مورد قابل برازش نشدند؟
هر ۱۲ کالیبراسیونِ مرجع از شرط عددی عبور کردند و هر ۱۲ اجرای کاهش ویسکوزیته دست‌کم یک پنجرهٔ با سرعت کافی و نسبت شرطی مجاز (حداکثر ۲۰) داشتند. اما در **هر شش حالت نویز شدید** مقدار منفردِ کوچک‌ترِ ستون‌های ویسکوزیته پس از حذف جرم و بار و سفیدسازی، در **هیچ‌یک از ۹ نقطهٔ زمانی پس از شروع حرکت** به کف ۵ نرسید. در هر شش حالت نویز ملایم دست‌کم یک پنجره هم‌زمان واجد شرایط بود. پس مانع اندازهٔ مطلقِ اطلاعات باقی‌مانده بود، نه الزاماً نسبتِ شرطیِ بد یا قبولی‌نداشتن کل کالیبراسیون. این عدد هم به هم‌پوشانی ستون‌های مدل و هم به مقیاس نویز مشاهده حساس است؛ از این مقایسه سهمِ هرکدام را به تنهایی نتیجه نمی‌گیریم.

ضرایب ویسکوزیتهٔ تشخیص‌گر با ریدج برازش شدند ولی به بازهٔ مصنوعی بریده نشدند؛ کران تخمین بار در DOB باعث خودداری تشخیص‌گر نشد. آستانهٔ هشدار نیز در تعیین این شش پنجره نقشی نداشت و جداگانه با دادهٔ کالیبراسیون غیرفعال شد. وضعیت هر پنجره، مقدار منفرد قبل/بعد از حذف ستون‌های مزاحم و مقیاس سفیدسازی در CSV توصیفیِ پیوست آمده است.

## آزمون مستقل

| دسته | تعداد | حرکت قابل‌اطلاعات پس از رویداد | برازش علامت‌دار در پنجرهٔ .۸s | جهت قابل ارزیابی در پنجرهٔ ثابت | هشدار هنجار / علامت‌دار |
|---|---:|---:|---:|---:|---:|
"""
labels={'sham0':'شاهد بدون بار','shamL':'شاهد با بار','tipUp':'افزایش بار','tipDown':'کاهش بار','viscUp':'افزایش ویسکوزیته','viscDown':'کاهش ویسکوزیته','bothUp':'افزایش هم‌زمان','bothDown':'کاهش هم‌زمان'}
for g in groups:
 a=M['signed']['pooled'][g];b=M['norm']['pooled'][g]
 RPT+=f"| {labels[g]} | {a['n']} | {a['has_motion']} | {a['eligible_after_info']} | {a['sign_avail']} | {b['alarms']} / {a['alarms']} |\n"
RPT+=f"""
برای کاهش خالص ویسکوزیته: تشخیص به‌موقعِ علامت‌دار **{pos['timed']}/{pos['n']}**، علامت صحیح هر دو مفصل در ارزیابی ثابت **{pos['sign_correct']}/{pos['n']}**. نبود برازش معتبر یا نبود هشدار به‌عنوان موفقیت شمرده نشد. تأخیر میانه فقط در صورت وجود یک تشخیص به‌موقع تعریف می‌شود.

**نتیجهٔ معیار کامل امکان‌پذیری: {'قبول' if all(gates.values()) else 'رد'}.** این نتیجه می‌گوید با تاریخچه، پارامترها و قاعدهٔ از پیش ثبت‌شدهٔ حاضر، روش قابل اتکا به دست نیامده؛ حکم ناممکن‌بودن تشخیص در همهٔ تحریک‌ها یا معماری‌ها نیست. آزمون نه تشخیص ضربه در ربات واقعی است و نه مجوز روشن‌کردن کنترل تطبیقی جدید. هیچ کنترل‌کننده‌ای از این هشدارها فرمان نگرفت.

## پیشینه
- [Grotjahn، Daemi و Heimann، شناسایی اصطکاک و دینامیک اجسام صلب ربات](https://doi.org/10.1016/S0020-7683(00)00141-4).
- [Wang و همکاران، تشخیص برخورد تحت اغتشاش دینامیکی](https://doi.org/10.1016/j.ymssp.2025.112517).
این منابع فقط انگیزهٔ جداسازی مدل و نوآوری را می‌دهند؛ آزمایش یا تضمین آن‌ها در این مرحله بازتولید نشده است.
"""
(P/'R73-گزارش.md').write_text(RPT)
print(json.dumps(dict(gates=gates,passed=all(gates.values()),metrics={m:{t:{g:M[m][t][g] for g in groups} for t in ('pooled','rest','moving')} for m in methods}),indent=2))
