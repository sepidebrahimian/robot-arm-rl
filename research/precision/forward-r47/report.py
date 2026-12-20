"""Generate R47 report/figures from audited results. Archive missing-data status honestly."""
import json,hashlib,zipfile,gzip
from pathlib import Path
from statistics import mean
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
s=json.loads((p/'verified-summary.json').read_text());g=s['by_group']['primary']; o=s['by_group']['ood']; l=s['by_group']['primary_light'];gate=s['gate']
seeds=[47101,47202,47303,47404,47505]
fmt=lambda x: '—' if x is None else f'{x:.3f}'
head=f"""# R47 | اثر تاریخچهٔ علّی چهارگامی در رهگیری TD3

## طرح
چون R46 هیچ گروه DDPG پایدارِ زیر ۵ درجه به‌دست نداد، برای گام چهارم طبق گزینهٔ جایگزین نئون، **هر دو گروه** TD3 با بودجهٔ ۱۰۰هزار گام و پاداش اصلی یکسان گرفتند. پنج بذر تازه جفت شدند. بار صفر تا ۰٫۵۵ کیلوگرم، شرایط اولیه، مرجع، جرم و اصطکاک بندها، حسگر نویزی، سقف گشتاور ۲۰/۸ و افق ۴ثانیه‌ای همسان بود. بازخورد شامل موقعیت و سرعت اندازه‌گیری‌شده و عمل واقعاً اعمال‌شده از چهار تصمیم پیشین است؛ پارامتر پنهان، حالت بی‌نویز و نگاه به آینده در ورودی شبکه نیست. گروه کنترل همان ۱۰ ویژگی جاری را دارد؛ ۲۴ جایگاه با صفر پر شدند تا معماری و شمار پارامترهای شبکه برابر شود.

۱۲ حالت اعتبارسنجی مستقل شامل بار صفر برای گزینش چک‌پوینت، ۲۴ حالت اصلی هم‌خانوادهٔ ندیده و ۱۲ حالت انتقالِ فرکانس بالاتر داشتیم؛ انتخاب فقط بر اساس اعتبارسنجی بود. قفل: `{hashlib.sha256((p/'freeze.json').read_bytes()).hexdigest()}`. پس از قطع محیط، هشت اجرای کامل‌شده با چک‌پوینت و اعتبارسنجی بایت‌به‌بایت از نسخهٔ پشتیبان برگشتند. بذر پنجم در هر دو بازو با همان طرح و بذر از آغاز اجرا شد؛ از وزن میانی به‌عنوان ازسرگیری دقیق استفاده نشد.

## نتیجهٔ ممیزی شده
**{s['episodes']} تلاش، {s['completed']} نوبت کامل و {s['decisions']} فرمان.** ۷۰ چک‌پوینت با هش و قاعدهٔ انتخاب بررسی شدند. بازسازی مستقل از ردپا، زمان‌بندی، خطای زاویه، عمل محدودشده، تلاش کنترلی (انتگرال مربع، نه انرژی الکتریکی)، سهم نزدیکی حد و ورودی علّی را بررسی کرد. اعداد Δ، تاریخچه منهای تک‌گام روی نوبت‌های کامل مشترک‌اند؛ منفی یعنی کاهش. نوبت ناقص جدا، نه به‌عنوان عدد دقت قابل مقایسه، گزارش شده است.

| بذر | کامل تک‌گام / تاریخچه از ۲۴ | جفت کامل | Δ مفصل ۱ (درجه) | Δ مفصل ۲ (درجه) | کامل تاریخچه روی بار صفر/سبک | شرط بهبود هر دو |
|---|---:|---:|---:|---:|---:|---|
"""
for seed in seeds:
 rec=g['hist_minus_one'][str(seed)]
 di=rec.get('joint_delta',[None,None]); z=l['method'][f'{seed}-hist']
 head+=f"| {seed} | {rec['complete_y']} / {rec['complete_x']} | {rec['common_complete']} | {fmt(di[0])} | {fmt(di[1])} | {z['complete']}/{z['attempted']} | {'گذشت' if gate['wins'][str(seed)] else 'نگذشت'} |\n"
a=[g['method'][f'{seed}-one']['complete_only'] for seed in seeds]
b=[g['method'][f'{seed}-hist']['complete_only'] for seed in seeds]
avg=lambda rows:fmt(mean(x['mean'] for x in rows)) if all(x is not None for x in rows) else 'تعریف‌نشده برای همهٔ بذرها'
head+=f"""
میانگین هم‌وزن خطای بذرها در اجراهای کامل: تک‌گام **{avg(a)}°** و تاریخچه **{avg(b)}°**؛ این دو عدد وقتی مخرج تکمیل فرق می‌کند جایگزین جدول جفت‌شده نیستند. مرجع CT ثابت **{fmt(g['method']['ct']['complete_only']['mean'])}°** و R14 تطبیقی **{fmt(g['method']['adaptive']['complete_only']['mean'])}°**، صرفاً برای توصیف.
 
**آستانهٔ از پیش ثبت‌شده {'گذشت' if gate['outcome_supported'] else 'نگذشت'}:** بهبود دست‌کم ۰٫۱۰ درجه در هر مفصل در حداقل ۴ از ۵ بذر (مخرج مشترک کافی)، بدون شکست تاریخچه در بار صفر/سبک، بدون کاهش تکمیل در هیچ بذر و با اعتبارسنجی قابل انتخاب برای همه. تعداد بذرهای با بهبود هر دو مفصل **{sum(gate['wins'].values())}/۵**؛ عدم شکست بار سبک **{'بله' if gate['perfect_hist_light'] else 'خیر'}**؛ عدم افت تکمیل در همهٔ بذرها **{'بله' if gate['completion_nonworse_each_seed'] else 'خیر'}**. این نتیجه محدود به تاریخچهٔ چهارگامی، TD3، پاداش و بودجهٔ حاضر است. اگر هر دو گروه از مراجع عقب بمانند، حتی برد نسبی به معنی کنترل‌گر تطبیقیِ کاربردی نیست.

## انتقال فرکانسی و فایل‌های همراه
"""
for seed in seeds:
 rec=o['hist_minus_one'][str(seed)]; di=rec.get('joint_delta',[None,None])
 head+=f"- بذر {seed}: Δ دو مفصل {fmt(di[0])} / {fmt(di[1])}°، {rec['common_complete']} جفت کامل، شمار کامل تک‌گام/تاریخچه={rec['complete_y']}/{rec['complete_x']} از ۱۲.\n"
if any(x.get('episode_logs_recovered') is False for x in s['training_episodes'].values()):
 head+='\nلاگ پایان تک‌تک نوبت‌های آموزشی برای هشت اجرای اولیه در نسخهٔ پشتیبان موجود نبود. جدول انتخاب، فایل‌های اعتبارسنجی و تمام وزن‌های این هشت اجرا موجود و ممیزی‌شده‌اند؛ تعداد نوبت‌های آموزشی مفقود را برآورد نکردیم.\n'
head+='\nCSV هر نوبت خطای هر مفصل، پایان/شکست، تلاش، گشتاور علامت‌دار و درصد نزدیک سقف را دارد. خلاصهٔ JSON نتایج جفت‌شده، تفاوت تلاش و نزدیکی سقف را جدا نگه می‌دارد. ادعایی دربارهٔ سخت‌افزار، خانوادهٔ کامل RL، یا ویژگی‌های تاریخچهٔ دیگر نداریم.\n'
(p/'R47-گزارش-آزمایش.md').write_text(head)

fig,axes=plt.subplots(1,2,figsize=(11.5,4.2),layout='constrained')
x=np.arange(5)
for ax,(name,data) in zip(axes,[('Primary held-out',g),('Frequency transfer',o)]):
 deltas=[data['hist_minus_one'][str(seed)].get('joint_delta',[np.nan,np.nan]) for seed in seeds]
 a=np.array(deltas)
 ax.bar(x-.17,a[:,0],.32,label='Joint 1',color='#145694')
 ax.bar(x+.17,a[:,1],.32,label='Joint 2',color='#ce602d')
 ax.axhline(0,c='#404040',lw=.8); ax.axhline(-.1,c='#999999',lw=.8,ls=':')
 ax.set_title(name)
 ax.set_xticks(x,[str(v) for v in seeds]);ax.set_xlabel('Paired seed')
 ax.set_ylabel('RMSE history minus one-step (degrees)')
 ax.grid(axis='y',alpha=.15)
 ax.legend(frameon=False,loc='best',fontsize=8)
fig.suptitle('R47: causal history at fixed TD3 budget • jointly completed cases')
for f in ('png','svg','pdf'): fig.savefig(p/f'R47-history-comparison.{f}',dpi=165)

def pack(name, files):
 with zipfile.ZipFile(p/name,'w',zipfile.ZIP_DEFLATED) as z:
  for f in files:z.write(f,f.relative_to(p))
 assert (p/name).stat().st_size<32*1024**2
 with zipfile.ZipFile(p/name) as z:assert z.testzip() is None
runs=[p/f'{seed}-{arm}' for seed in seeds for arm in ('one','hist')]
weights=[r/f'checkpoint-{k}.zip' for r in runs for k in (5000,10000,20000,40000,60000,80000,100000)]
selected=[r/f'checkpoint-{json.loads((r/"selected.json").read_text())["step"]}.zip' for r in runs]
for i in range(0,len(weights),20):pack(f'R47-checkpoints-{1+i//20}.zip',weights[i:i+20])
pack('R47-selected-models.zip', selected+[r/'selected.json' for r in runs])
reports=[p/name for name in ['verified-summary.json','screen-episodes.json','screen-episodes.csv','validation-curve.csv','R47-گزارش-آزمایش.md','R47-history-comparison.png','R47-history-comparison.svg','R47-history-comparison.pdf','PROTOCOL.md','REPLAY.md','runner.py','audit.py','report.py','cases.json','freeze.json']]
pack('R47-results.zip',reports+[r/n for r in runs for n in ('validation.json','episodes.jsonl','selected.json') if (r/n).is_file()]+list((p/'logs').glob('*.log')))
raw=p/'screen-traces.jsonl.gz'
if raw.stat().st_size<31*1024**2:
 pack('R47-raw-traces.zip',[raw])
else:
 with gzip.open(raw,'rb') as f:
  index=0
  while True:
   lines=[]
   for _ in range(60):
    l=f.readline()
    if not l:break
    lines.append(l)
   if not lines:break
   index+=1
   part=p/f'raw-traces-{index:02}.jsonl.gz'
   part.write_bytes(gzip.compress(b''.join(lines)))
   pack(f'R47-raw-traces-{index:02}.zip',[part])
(p/'SHA256SUMS.txt').write_text(''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n' for f in sorted(p.glob('R47-*.zip'))))
print((p/'SHA256SUMS.txt').read_text())
