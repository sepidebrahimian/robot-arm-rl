from pathlib import Path
import hashlib,json,zipfile
from runner import ROOT,SEEDS,OPTIONS

S=json.loads((ROOT/'verified-summary.json').read_text())
G=S['by_group']
def val(s):
 if s is None:return '—'
 return f'{s:.3f}'
P=G['positive']; A=G['all']
rows=[]
for s in SEEDS:
 rec=P['payload_minus_zero'][str(s)]
 steps=[json.loads((ROOT/f'{s}-{a}'/'selected.json').read_text())['step'] for a in OPTIONS]
 w=' / '.join(str(v) for v in steps)
 rows.append(f"| {s} | {w} | {rec['complete_y']}/{rec['complete_x']} از {rec['compared']} | {rec['common_complete']} | {val(rec.get('y',{}).get('mean'))} | {val(rec.get('x',{}).get('mean'))} | {val(rec.get('mean_delta'))} |")
zero_load=G['0.0']['method']
method=[]
for m,x in A['method'].items():
 z=zero_load[m]; v=x['complete_only']; w=z['complete_only']
 method.append(f"| {m} | {x['complete']}/{x['attempted']} | {val(v['mean'] if v else None)} | {z['complete']}/{z['attempted']} | {val(w['mean'] if w else None)} |")
wins=[s for s in SEEDS if P['payload_minus_zero'][str(s)].get('mean_delta',1)<0]
vs=[(s,a) for s in SEEDS for a in OPTIONS if P['versus_adaptive'][f'{s}-{a}'].get('mean_delta',1)<0]
ineligible=[k for k,v in S['eligible_validation'].items() if not v]
both_pos=sum(P['payload_minus_zero'][str(s)].get('both_joint_wins',0) for s in SEEDS)
tot_pairs=sum(P['payload_minus_zero'][str(s)]['common_complete'] for s in SEEDS)
note = 'همهٔ شش چک‌پوینت منتخب حداقل یک اجرای اعتبارسنجی کامل داشتند.' if not ineligible else 'چک‌پوینت‌های بدون اجرای کامل اعتبارسنجی و بنابراین فاقد اعتبار رقابتی: '+', '.join(ineligible)+'؛ اگر در آزمون حضور دارند توصیفی هستند.'
doc=f'''# R45 | آیا دیدن بار نوک هنگام آموزش، DDPG را بهبود می‌دهد؟

## چرا و روش
آزمایش‌های R42/R43 فقط انتقال مدل‌های قبلی را می‌سنجیدند: بار نوک در آموزش آن مدل‌ها همیشه صفر بود. در R45 دو گروه DDPG **جدید** با سه بذر جفت‌شده آموزش دیدند؛ تنها مداخله گزینه‌های جرم بار نوک در آموزش بود. هر دو گروه جرم بندها، اصطکاک لزج، مسیر تناوبی متنوع، شروع و نویز اندازه‌گیری یکسان (به ازای شمارهٔ نوبت در هر بذر)، معماری و پاداش بومی یکسان داشتند. بذر هر جفت مستقل از دو جفت دیگر است. سیاست‌ها گشتاور کامل دو مفصل را بدون مدل، جبران‌گر، تخمین‌گر یا مشاهدهٔ جرم واقعی و تحت سقف ۲۰/۸ نیوتن‌متر تولید می‌کنند. با واگرایی کنترل، شمارهٔ نوبت لزوماً به همان زمان آموزش نگاشت نمی‌شود. دورهٔ آموزش کوتاه است: ۲۰هزار تصمیم به‌ازای هر سیاست، ۵هزار دادهٔ اولیه و ۱۵هزار به‌روزرسانی. از قبل چهار چک‌پوینت مشخص و انتخاب تنها بر اساس ۱۲ حالت اعتبارسنجی قفل شدند. ۷۲ آزمون جدا برای هر روش شامل سه مسیر تازه، بارهای مثبت خارج از نقاط گسستهٔ آموزش/اعتبارسنجی و بار صفر بود. CT ثابت و R14 تطبیقی در این مرحله بدون تغییرند. نسخهٔ ۵پارامتری را به این مداخله مخلوط نکردیم.

## نتیجهٔ اصلی: بارهای مثبت
ستون‌های خطا فقط بر اساس نوبت‌هایی‌اند که در همان جفت هر دو کامل شدند. اختلافِ مثبت یعنی آموزش همراه بار خطای بیشتر دارد. ترتیب در ستون‌های گام و تکمیل «بدون/با بار هنگام آموزش» است.

| بذر | گام منتخب بدون/با بار | تکمیل بدون/با بار | کامل مشترک | خطای بدون بار (°) | خطای با بار (°) | اختلاف با منهای بدون (°) |
|---:|---|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

{note}
- کاهش خطای میانگین در **{len(wins)} از ۳ بذر** روی جفت‌های کامل مثبت مشاهده شد. در سطح تک‌سناریو **{both_pos} از {tot_pairs}** جفت کامل، خطای **هر دو مفصل** با آموزش بار کمتر بود. این جفت‌ها مستقلِ آماری نیستند و این شمارش جای نتایج بذرها را نمی‌گیرد.
- تعداد نسخه‌های آموزشی که روی مثبت‌ها و موارد کامل مشترک میانگین خطایشان از R14 تطبیقی کمتر بود: **{len(vs)} از ۶**. در مقایسهٔ خام برنده فرض نکنید که گشتاور، هر دو مفصل یا تکمیل نیز بهتر شده؛ CSV و JSON جداگانه ثبت شده‌اند.
- **{S['episodes']} اجرا**، **{S['completed']} کامل** و **{S['decisions']:,} فرمان**. برای نتیجهٔ قابل تعمیم به بودجهٔ اصلی، آموزش کامل و بذرهای بیشتر لازم است؛ پایلوت ۲۰هزارگامی نه اثبات برتری و نه رد کلی DDPG است.

## وضعیت نوبت‌ها و بار صفر (مقایسهٔ توصیفی)
در جدول زیر میانگین‌ها روی تمام نوبت‌های کاملِ **هر روش به‌تنهایی**‌اند. در حضور شکست، آن‌ها به‌تنهایی برای مقایسهٔ مستقیم عادلانه نیستند.

| روش | تکمیل تمام بارها | خطای تمام اجراهای کامل (°) | تکمیل بار صفر | خطای بار صفر (°) |
|---|---:|---:|---:|---:|
{chr(10).join(method)}

## راستی‌آزمایی و فایل‌ها
کنترل صحت پارامترها و نویزِ جفت در ۴۰ نوبت برای هر بذر، ۲۴ چک‌پوینت و تکمیل ۱۲۰ هزار تصمیم آموزش بررسی شدند. audit.py خطا، تلاش گشتاور (مربع گشتاور انتگرال‌گیری‌شده، نه برق)، سقف گشتاور، نویز و تکمیل را از ردپاهای ذخیره‌شده دوباره محاسبه کرد. verified-summary.json تفکیک ۶ بار، RMSE هر مفصل، تلاش هر مفصل، تکمیل و امتیاز جفت‌شده را دارد. screen-episodes.csv خروجی تک‌اجرا، screen-traces.jsonl.gz دنبالهٔ خام تصمیم‌ها و نمودار با PNG/SVG/PDF در دسترس است. هیچ‌یک به main یا ادعای سخت‌افزاری ارتقا داده نشده است.
'''
(ROOT/'R45-گزارش-آزمایش.md').write_text(doc)
with zipfile.ZipFile(ROOT/'R45-results.zip','w',zipfile.ZIP_DEFLATED) as z:
 wanted=['runner.py','PROTOCOL.md','REPLAY.md','cases.json','freeze.json','launch-pids.txt','audit.py','report.py',
         'verified-summary.json','screen-episodes.csv','screen-episodes.json','screen-traces.jsonl.gz',
         'R45-گزارش-آزمایش.md',*(f'R45-payload-coverage.{s}' for s in ('png','svg','pdf'))]
 for f in wanted:z.write(ROOT/f,f)
 for f in sorted((ROOT/'logs').glob('*.log')):z.write(f,f.relative_to(ROOT))
 for s in SEEDS:
  for a in OPTIONS:
   r=ROOT/f'{s}-{a}'
   for f in r.iterdir():
    if f.name.endswith(('.json','.zip','.jsonl')):z.write(f,f.relative_to(ROOT))
print(hashlib.sha256((ROOT/'R45-results.zip').read_bytes()).hexdigest(),(ROOT/'R45-results.zip').stat().st_size)
