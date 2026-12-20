"""Render audited R46 summaries and separate reproducible archives."""
import json, zipfile
import numpy as np
from runner import ROOT as p, SEEDS, OPTIONS, BUDGET, sha
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
A=json.loads((p/'verified-summary.json').read_text())
G=A['by_group']['primary']; V=A['by_group']['ood']; gate=A['gate']
fmt=lambda x: '—' if x is None else f'{x:.3f}'
r=[]
for k in SEEDS:
 d=G['dual_minus_native'][str(k)]
 n=G['method'][f'{k}-native']
 t=G['method'][f'{k}-dual']
 r.append(f"| {k} | {n['complete']}/{n['attempted']} ← {t['complete']}/{t['attempted']} | {d['common_complete']} | {fmt(d.get('y',{}).get('mean'))} | {fmt(d.get('x',{}).get('mean'))} | {fmt(d.get('mean_delta'))} |")
def refs(table):
 return '، '.join(f"{n}: {table['method'][m]['complete']}/{table['method'][m]['attempted']} اجرا و {fmt(table['method'][m]['complete_only']['mean'] if table['method'][m]['complete_only'] else None)}°" for m,n in [('ct','ثابت'),('adaptive','R14')])
d=gate['arm']
o=[]
for s in SEEDS:
 x=V['dual_minus_native'][str(s)]
 o.append(f"{s}: تغییر {fmt(x.get('mean_delta'))}° روی {x['common_complete']} جفت کامل، تکمیل {x['complete_y']} و {x['complete_x']} از {x['compared']}")
warm=[f'{s}-{a}' for s in SEEDS for a in OPTIONS if json.loads((p/f'{s}-{a}'/'selected.json').read_text())['step']==5000]
warm_note='چک‌پوینت منتخب '+', '.join(warm)+' از مرحلهٔ ۵ هزار گامِ گرم‌کردن با صفر به‌روزرسانی شبکه است؛ خود آموزش تا ۵۰ هزار گام انجام شده بود. این انتخاب نشانهٔ همگرایی نیست.' if warm else 'هیچ انتخابی از مرحلهٔ گرم‌کردنِ بدون به‌روزرسانی نبود.'
text=f"""# R46 | آیا پاداش دوتایی نئون، رهگیری DDPG را بدون بار نوک بهتر می‌کند؟

## چرا و روش
آزمون R45 تغییر دامنهٔ آموزش را جدا کرد، اما روشن نکرد آیا شکل پاداش گلوگاه است. این آزمون، کل پاداش پیشنهادی را در مقابل پاداش اصلی مقایسه می‌کند؛ سهم هر جزء به‌تنهایی مشخص نیست. در فرمول جایگزین E میانگین مربع خطای حقیقی پس از فرمان (رادیان²) و U میانگین مربع عمل نرمال‌شدهٔ اعمالی است: 0.5 exp(-E/0.35²) + 0.5 exp(-E/0.05²) - 0.005 U - 10 terminated. جریمه فقط برای شکست واقعی است، نه رسیدن به افق. هر گامِ بدون شکست حداکثر ۰٫۰۰۵ زیان دارد و جریمه از کل زیانِ باقی‌ماندهٔ حداکثر ۱ واحدی بزرگ‌تر است. پاداش اصلی در گروه کنترل ثابت ماند.

پنج بذر تازه و جفت‌شده، هریک دو آموزش DDPG برابر، هر آموزش ۵۰ هزار تصمیم با همان حالت ۱۰بعدی، دو گشتاور مستقیم، بین −۲۰ تا +۲۰ و −۸ تا +۸ نیوتن‌متر، افق ۴ ثانیه و بار نوک صفر. جرم بند و اصطکاک در اپیزودهای آموزشی متنوع‌اند، با جریان ورودی مشترک به ازای شمارهٔ بازنشانی، ولی سیاست‌های متفاوت ممکن است تعداد بازنشانی متفاوت داشته باشند. ۱۲ حالت اعتبارسنجی مستقل برای انتخاب چک‌پوینت و دو مجموعهٔ آزمون جدا: ۲۴ مسیر هم‌خانواده (اصلی) و ۱۲ مسیر با فرکانس بالاتر (انتقال تشخیصی). آستانه و ترتیب انتخاب با هش {sha(p/'freeze.json')} قبل از آموزش قفل شد. هر دو مرجع کلاسیک در آزمون حضور داشتند ولی در انتخاب شبکه‌ها دخیل نبودند.

## نتیجهٔ ممیزی شده
**{A['episodes']} تلاش، {A['completed']} کامل، {A['decisions']:,} فرمان.** شصت چک‌پوینت با هش و قوانین انتخاب فقط بر اساس اعتبارسنجی بررسی شدند. ستون‌های خطا فقط از جفت‌هایی با دو اجرای کامل محاسبه شده‌اند. عدد تغییر مثبت به معنی خطای بیشتر با پاداش جدید است. {warm_note}

| بذر | شمار کامل‌ها (اصلی ← دوتایی) | جفت کامل از ۲۴ | خطای اصلی (درجه) | خطای دوتایی (درجه) | دوتایی منهای اصلی (درجه) |
|---|---:|---:|---:|---:|---:|
{chr(10).join(r)}

در آزمون هم‌خانواده، میانگین هم‌وزن بذرها: اصلی **{fmt(d['native']['seed_level_mean'])}°** (تکمیل ۱۰۰٪: {'بله' if d['native']['perfect_completion'] else 'نه'})، دوتایی **{fmt(d['dual']['seed_level_mean'])}°** (تکمیل ۱۰۰٪: {'بله' if d['dual']['perfect_completion'] else 'نه'}). تغییر هم‌وزن بذرها بر جفت‌های کامل **{fmt(gate['primary_equal_seed_mean_of_paired_changes'])}°**. مراجع: {refs(G)}.

**نتیجهٔ معیار ثابت (میانگین زیر ۵ درجه، تکمیل همهٔ اجراهای اصلیِ واجد اعتبار، و بهبود جفت‌شده نسبت به پاداش اصلی): {'گذشت' if gate['outcome_supported'] else 'نگذشت'}.** معیار پایهٔ پایدار برای مرحلهٔ بعد: اصلی {'گذشت' if d['native']['stable'] else 'نگذشت'}؛ دوتایی {'گذشت' if d['dual']['stable'] else 'نگذشت'}. نتیجه محدود به این پاداش کامل، الگوریتم، بودجه و شرایط آزمون است و دربارهٔ سهم یک جزء پاداش یا مشاهده حکم قطعی نمی‌دهد.

## انتقال فرکانسی (تشخیصی، نه معیار اصلی)
{'; '.join(o)}. مراجع انتقال: {refs(V)}. جدول ماشین‌خوان شامل RMSE جداگانه، مخرج، علت خاتمه، تلاش گشتاور و سهم نزدیک سقف است. فایل منحنی اعتبارسنجی و رکورد هر اپیزود نیز ذخیره شده‌اند. بازپخش بدون آموزش با REPLAY.md ممکن است؛ نتایج آزمون سخت‌افزاری نیستند.
"""
(p/'R46-گزارش-آزمایش.md').write_text(text)
fig,axs=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
color={'native':'#2877B5','dual':'#D55E00'}
for a in OPTIONS:
 for i,s in enumerate(SEEDS):
  x=json.loads((p/f'{s}-{a}'/'validation.json').read_text())
  y=[z['criterion'][1] if z['criterion'][0]<12 else np.nan for z in x]
  axs[0].plot(np.asarray(BUDGET)/1000,y,'.-',color=color[a],alpha=.62,label=a if i==0 else None)
  unit=G['method'][f'{s}-{a}']; j=i+(-.17 if a=='native' else .17)
  if unit['complete_only']:
   axs[1].bar(j,unit['complete_only']['mean'],width=.30,color=color[a],alpha=.82,label=a if i==0 else None)
  axs[1].text(j,1+ (unit['complete_only']['mean'] if unit['complete_only'] else 0),f"{unit['complete']}/24",rotation=90,color=color[a],ha='center',va='bottom',fontsize=8)
axs[0].set(xlabel='Training decisions (thousands)',ylabel='Validation mean joint RMSE (deg)')
axs[1].set(xlabel='Paired seed',ylabel='Primary mean joint RMSE (deg)',xticks=np.arange(5),xticklabels=SEEDS)
axs[1].axhline(5,ls='--',c='#777777',label='prespecified 5°')
axs[1].margins(y=.28)
for x in axs:x.legend(fontsize=8);x.grid(axis='y',alpha=.21)
fig.suptitle('R46: frozen DDPG reward ablation with zero tip payload')
for k in ('png','svg','pdf'):fig.savefig(p/f'R46-reward-comparison.{k}',dpi=180)
plt.close(fig)

paths=[p/k for k in ('runner.py','launch.sh','audit.py','report.py','PROTOCOL.md','REPLAY.md','cases.json','freeze.json','verified-summary.json','R46-گزارش-آزمایش.md','screen-episodes.csv','screen-episodes.json','screen-traces.jsonl.gz','validation-curve.csv')]
paths+=list(p.glob('R46-reward-comparison.*'))+list((p/'logs').glob('*.log'))
paths += [j for s in SEEDS for a in OPTIONS for j in (p/f'{s}-{a}').glob('*') if j.suffix!='.zip']
def pack(name,files):
 dest=p/name
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for f in files:z.write(f,f.relative_to(p.parent))
 with zipfile.ZipFile(dest) as z:assert z.testzip() is None
 return dest
q=[pack('R46-results.zip',paths)]
selected=[]
for s in SEEDS:
 for a in OPTIONS:
  path=p/f'{s}-{a}'
  choice=json.loads((path/'selected.json').read_text())
  selected.extend((path/'selected.json',path/f'checkpoint-{choice["step"]}.zip'))
q.append(pack('R46-selected-models.zip',selected+[p/'REPLAY.md']))
for i,sset in enumerate((SEEDS[:2],SEEDS[2:4],SEEDS[4:]),1):
 q.append(pack(f'R46-checkpoints-{i}.zip',[j for s in sset for a in OPTIONS for j in sorted((p/f'{s}-{a}').glob('checkpoint-*.zip'))]))
q.append(p/'R46-frozen-source.zip')
with (p/'SHA256SUMS.txt').open('w') as f:
 for x in q:f.write(f'{sha(x)}  {x.name}\n')
for x in q: print(x.name,x.stat().st_size,sha(x),flush=True)
