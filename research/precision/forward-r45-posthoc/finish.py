from pathlib import Path
import json, hashlib, zipfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
P=Path(__file__).parent.resolve()
D=json.loads((P/'R45-posthoc-summary.json').read_text())
seeds=[45101,45202,45303]; colors=['#006fab','#d06d00','#794a9a']
pair=D['route_paired']; signed=D['signed']; validation=D['validation']
def f(x,n=2):
 return '—' if x is None else format(x,f'.{n}f')
def signpair(r,a,b,n=2):
 return f(r[a],n)+' / '+f(r[b],n)
pair_lines=[]
for r in pair:
 pair_lines.append(f"| {r['seed']} | {r['route']} | {r['paired']}/{r['attempted']} | {r['zero_fail']} / {r['payload_fail']} | {signpair(r,'delta_q1','delta_q2')} | {f(r['delta_mean'])} | {signpair(r,'delta_effort1','delta_effort2')} | {f(r['delta_near1']*100)} / {f(r['delta_near2']*100)} |")
sig_lines=[]
for r in signed:
 if r['route']!='all' or (r['subset']=='failed' and not r['episodes']):continue
 sig_lines.append(f"| {r['method']} | {r['load']:.3f} | {'کامل' if r['subset']=='complete' else 'ناموفق'} | {r['episodes']}/{r['attempted']} | {r['steps']:,} | {signpair(r,'signed1','signed2')} | {signpair(r,'torque1','torque2')} |")
tra_lines=[]
for r in D['training']:
 tra_lines.append(f"| {r['method']} | {r['episodes']} | {r['completed']} | {r['failed']} | {r['angle_limit']} / {r['speed_limit']} | {r['unfinished_steps']} |")
val_lines=[]
for m in [r['method'] for r in D['training']]:
 row=[]
 for z in [r for r in validation if r['method']==m]:
  x=f"{f(z['rmse'])} ({z['failed']}/۱۲)"
  row.append('**'+x+'**' if z['selected'] else x)
 val_lines.append('| '+m+' | '+' | '.join(row)+' |')
doc=f'''# R45 | ممیزی تکمیلی داده‌های موجود (فاز ۲)

هیچ آموزش، انتخاب چک‌پوینت یا بازاجرای تازه انجام نشد. از CSV و ردپاهای ذخیره‌شده، **۵۷۶ تلاش، ۵۶۰ پایان کامل، ۱۶ شکست و ۱۱۴٬۴۰۸ فرمان** را راستی‌آزمایی کردیم. جدول‌های همراه هم اعداد هر اجرا و هم تحلیل جمعی را ثبت می‌کنند.

## ۱. مسیر، خطا و محدودیت
شکست‌ها به‌ترتیب مسیرهای ۰، ۱ و ۲: **۰/۱۹۲، ۲/۱۹۲، ۱۴/۱۹۲** برای کل هشت روش. همهٔ شکست‌ها متعلق به گروه آموزش با بار و بارهای ۰ تا ۰٫۱۷۷ کیلوگرم بودند. در مسیر ۲، بذر 45202 به‌تنهایی ۱۲ شکست داشت. هر سه مسیر آزمون تازه‌اند؛ در هارمونیک دوم بردارِ چرخه‌ای مسیر ۰ برابر (۲٫۴، ۳٫۲)، مسیر ۱ برابر (۱٫۸، ۲٫۸)، و مسیر ۲ برابر (۳٫۶، ۱٫۷) است. رقم ۳٫۶ بالاترین مؤلفه و فراتر از سقف ۳ آموزش است؛ مسیرهای ۰ و ۱ هم معادل توزیع گسستهٔ {{۲،۳}} نیستند. مسیرها علاوه بر فرکانس، دامنه و مرکز متفاوت دارند، بنابراین تعداد شکست‌ها علت مستقل فرکانس را اثبات نمی‌کند.

اختلاف‌ها **با بار منهای بدون بار در آموزش** و فقط بر جفت‌هایی است که هر دو تا انتها رسیده‌اند. شکست‌ها جداگانه با مخرج کل همان خانه گزارش شده‌اند. عدد نزدیک سقف اختلاف واحد درصد از گام‌هایی است که قدرمطلق گشتاورشان دست‌کم ۹۹٪ سقف بوده. تلاش انتگرال مربع گشتاور است.

| بذر | مسیر | جفت کامل / تلاش در هر بازو | شکست بدون / با بار | Δ RMSE مفصل ۱ / ۲ (°) | Δ میانگین (°) | Δ تلاش ۱ / ۲ ((N·m)²s) | Δ نزدیک سقف ۱ / ۲ (واحد درصد) |
|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(pair_lines)}

میانگین دو مفصل در هر **۹ از ۹** خانهٔ بذر–مسیر برای نسخهٔ با بار بدتر است (۴٫۰۶ تا ۲۶٫۰۹ درجه)، پس اختلاف کلی فقط از شکست‌های مسیر ۲ نمی‌آید. کاهش خطای مفصل اول در بذر 45303 با افت مفصل دوم همراه بود. جدول‌های CSV خطای مطلق، نرخ شکست و مقادیر جداگانهٔ تلاش و سقف را نیز دارند.

## ۲. خطای علامت‌دار و گشتاور
تعریف خطا q_ref−q بعد از هر فرمان، در درجه است. ابتدا میانگین گام‌های هر اپیزود و سپس میانگین هم‌وزن اپیزودها گزارش شده؛ برای میانگین گشتاور هر اپیزود، مدت واقعی فرمان وزن دارد. اجراهای ناقص فقط تا پایان موجود و **جدا** گزارش شده‌اند. مقادیر جدول روی هر سه مسیر تجمیع شده‌اند؛ تفکیک ۰، ۱ و ۲ در signed-error-torque.csv هست.

| روش | بار (kg) | زیرمجموعه | شمار / تلاش | گام | خطای علامت‌دار ۱ / ۲ (°) | میانگین گشتاور ۱ / ۲ (N·m) |
|---|---:|---|---:|---:|---:|---:|
{chr(10).join(sig_lines)}

برای هر سه بذرِ بدون بار آموزشی، بایاس مفصل ۲ در بار صفر منفی است و در ۰٫۵۴۹ کیلوگرم به صفر نزدیک‌تر می‌شود؛ هم‌زمان گشتاورِ میانگین مفصل ۲ بیشتر می‌شود. در هر دو انتها هر بذر ۱۲/۱۲ اجرای کامل دارد. این الگو با خنثی‌شدن بخشی از بایاس سازگار است؛ **اثبات نمی‌کند** که کاهش خطا فقط از گرانش آمده است، چون سیاست با تغییر حرکت فرمانش را نیز عوض می‌کند و دینامیک/اینرسی هم تغییر می‌کند. در مفصل ۱ الگو یکنواخت نیست. RMSE مفصل ۲ از بار صفر تا بار نهایی برای همه کم شده، اما کاهش روی تمام پله‌ها در بذر 45202 کاملاً یکنواخت نیست: ۳۰٫۳۱۸۶° در ۰٫۴۷۸ به ۳۰٫۳۵۴۵° در ۰٫۵۴۹ می‌رسد.

## ۳. آموزش و اعتبارسنجی
شمار زیر فقط اپیزودهایی است که پیش از پایان بودجه بسته شده‌اند؛ گام‌های اپیزود آخرِ باز در ستون آخرند و شکست شمرده نمی‌شوند.

| روش | اپیزود بسته‌شده | کامل | ناموفق | شکست زاویه / سرعت | گام آخرین اپیزود باز |
|---|---:|---:|---:|---:|---:|
{chr(10).join(tra_lines)}

سلول‌ها RMSE روی کامل‌ها (شکست از ۱۲) هستند؛ موارد پررنگ چک‌پوینت‌های انتخاب‌شدهٔ اصلی‌اند. خانهٔ خط‌تیره بدون اجرای کامل است.

| روش | ۵k | ۱۰k | ۱۵k | ۲۰k |
|---|---:|---:|---:|---:|
{chr(10).join(val_lines)}

در ۱۵k تا ۲۰k هر سه سیاست بدون بار دقیق‌تر شدند؛ افت خطا در دو بذر اول ۲۹٫۹۰ و ۳۹٫۸۷ درجه و در سومی فقط ۱٫۹۵ درجه است. ناپایداری روند دیده می‌شود؛ این مشاهده نه اثبات همگرایی است نه تضمین سودِ آموزش طولانی. روند گروه با بار یکسان نبود: 45202 هم خطا و هم شکست بیشتر داشت؛ 45303 در ۱۵k همهٔ آزمون‌ها را باخت ولی در ۲۰k همه را کامل کرد و هنوز از RMSE در ۱۰k بدتر بود؛ در 45101 میانگین مشروط به تکمیل ظاهراً بهتر شد ولی ۳ شکست اضافه شد. بنابراین کاهش میانگین در 45101 به‌تنهایی بهبود عمومی محسوب نمی‌شود.

## بازتولید
posthoc.py از فایل‌های مرحلهٔ اصلی می‌خواند و خروجی جدا می‌نویسد؛ finish.py گزارش و شکل‌ها را می‌سازد. R45-posthoc-summary.json هش ورودی‌ها، نتایج هر گروه، میانگین‌های علامت‌دار و وضعیت اعتبارسنجی را ذخیره می‌کند. screen-derived.csv هر اجرای آزمون، screen-failures.csv هر شکست، و دو جدول اعتبارسنجی/آموزش هر منبع را جدا کرده‌اند. دادهٔ خام در بایگانی R45 باقی مانده و در این ZIP تکرار نشده است.
'''
(P/'R45-posthoc-audit.md').write_text(doc)
fig,ax=plt.subplots(2,2,figsize=(11,7.3),layout='constrained')
fig.suptitle('R45 post-hoc audit | saved trajectories and validation only',fontsize=15,fontweight='bold')
for i,s in enumerate(seeds):
 p=[r for r in pair if r['seed']==s]
 ax[0,0].plot([r['route'] for r in p],[r['delta_mean'] for r in p],marker='o',label=str(s),color=colors[i],lw=2)
 for m in ['zero','payload']:
  v=[r for r in validation if r['method']==f'{s}-{m}']
  st=np.array([r['steps']/1000 for r in v])
  y=[r['rmse'] if r['rmse'] is not None else np.nan for r in v]
  name=f'{s} {m}'
  ax[1,0].plot(st,y,ls='-' if m=='zero' else '--',marker='o',color=colors[i],label=name)
  ax[1,1].plot(st,[r['failed'] for r in v],ls='-' if m=='zero' else '--',marker='o',color=colors[i],label=name)
 z=[r for r in signed if r['method']==f'{s}-zero' and r['route']=='all' and r['subset']=='complete']
 for j,style in [(1,'--'),(2,'-')]:
  ax[0,1].plot([r['load'] for r in z],[r[f'signed{j}'] for r in z],style,marker='o',color=colors[i],
           label=f'{s} Q{j}')
ax[0,0].axhline(0,color='#787878',lw=.8)
ax[0,0].set(xlabel='Held-out route',ylabel='Payload minus zero RMSE (deg)',title='A. All nine route/seed comparisons worsen',xticks=[0,1,2])
ax[0,0].text(.02,.055,'All methods: failures by route = 0 / 2 / 14',transform=ax[0,0].transAxes,fontsize=8)
ax[0,0].legend(ncol=3,fontsize=8,loc='upper right')
ax[0,1].axhline(0,color='#787878',lw=.8)
ax[0,1].set(xlabel='Test payload (kg)',ylabel='Signed qref − q (deg)',title='B. Zero-payload arms: Q1 dashed, Q2 solid',xticks=[0,.549])
ax[0,1].text(.02,.90,'Seed colors as in A; endpoints 12/12',transform=ax[0,1].transAxes,fontsize=8)
ax[1,0].set(xlabel='Training decisions (thousands)',ylabel='Validation RMSE (deg)',title='C. Completed-only validation RMSE',xticks=[5,10,15,20])
ax[1,0].legend(ncol=2,fontsize=7,loc='upper left')
ax[1,1].set(xlabel='Training decisions (thousands)',ylabel='Failed of 12',title='D. Validation failures',xticks=[5,10,15,20],yticks=[0,3,6,9,12])
for a in ax.flat: a.grid(alpha=.22)
for ext in ('png','svg','pdf'):fig.savefig(P/f'R45-posthoc.{ext}',dpi=150)
with zipfile.ZipFile(P/'R45-posthoc-audit.zip','w',zipfile.ZIP_DEFLATED) as z:
 for x in sorted(P.iterdir()):
  if x.suffix in ('.md','.py','.csv','.json','.png','.pdf','.svg','.log'):
   z.write(x,x.name)
z=P/'R45-posthoc-audit.zip'
print(z,z.stat().st_size,hashlib.sha256(z.read_bytes()).hexdigest())
