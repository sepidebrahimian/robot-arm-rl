import csv,json,hashlib,zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent; D=P/'run'; S=json.loads((P/'R62-summary.json').read_text()); G=S['groups']; L=json.loads((D/'lock.json').read_text())
seeds=L['seeds']
def f(x):return '—' if x is None else f'{x:.3f}'
r=[]
for age,tier in [(0,'rest'),(0,'moving'),(2,'rest'),(2,'moving')]:
 g=G[f'{age}-{tier}']
 for k in ('zero','integral','blind','aware'):
  d=g[k]['changed']; r.append([age*20,tier,k,d['attempted'],d['complete'],*(d['late'] or [None,None]),d['sustained'],d['finish'],*(d['effort'] or [None,None])])
with (P/'R62-overview.csv').open('w',newline='') as h:
 w=csv.writer(h); w.writerow(['age_ms','motion','method','N_changed','complete','J1_late_deg','J2_late_deg','sustained','finish','J1_effort','J2_effort']);w.writerows(r)
cases={c['id']:c for c in L['splits']['test']}
with (P/'R62-episodes.csv').open('w',newline='') as h:
 w=csv.writer(h); w.writerow(['case','motion','plant','noise','age_ms','arm','complete','joint1_late_deg','joint2_late_deg','sustained','finish','joint1_effort','joint2_effort','decisions'])
 for part in range(8):
  for row in json.loads((D/f'scores-{part}.json').read_text()):
   c=cases[row['id']];q=row['score']
   w.writerow([c['id'],c['tier'],c['plant'],c['noise'],row['age']*20,row['name'],q['complete'],*(q['late'] or [None,None]),q['sustained'],q['finish_band'],*q['effort'],q['steps']])
body=[]
for age,tier,arm,n,ok,j1,j2,band,fin,e1,e2 in r:body.append(f'| {age} | {tier} | {arm} | {ok}/{n} | {f(j1)} | {f(j2)} | {band}/{n} | {fin}/{n} | {f(e1)} / {f(e2)} |')
extra=[]
for tier in ('rest','moving'):
 p=S['paired'][f'2-{tier}']; d=p['pooled']; ds=[]
 for s in seeds:
  u=p[str(s)]; ds.append(f"{s}: {f(u['aware']['late'][1]-u['blind']['late'][1] if u['count'] else None)}° (تعداد {u['count']})")
 gate=S['gates'][tier]; missed=', '.join(k for k,v in gate['None']['detail'].items() if not v) or 'هیچ‌کدام'
 extra.append(f"- {tier}: تغییر هم‌وزن خطای مفصل دوم در جفت‌های کامل، سیاستِ دارای سن نمونه منهای سیاستِ بدون اطلاعات سن = {f(d['aware']['late'][1]-d['blind']['late'][1] if d['aware'] else None)}°. {', '.join(ds)}. آزمون همهٔ شرط‌ها: {'گذشت' if gate['promotion'] else 'نگذشت'}؛ شرط‌های ردشده در تجمیع: {missed}.")
note=f"""# R62 — آیا دانستن سنِ اندازه‌گیری به DDPG کمک می‌کند؟

در R61 قرار دادن تأخیر در دادهٔ آموزش، خطای مفصل دوم را در ۴۰ میلی‌ثانیه کمتر کرد ولی عملکرد بدون تأخیر افت کرد و بازیابی به معیار نرسید. اینجا هر دو گروه DDPG، هرکدام با پنج بذر جفت و ۳۲ هزار تصمیم برای هر بذر، **دقیقاً همان ترکیب سن‌های صفر، ۲۰ و ۴۰ میلی‌ثانیه** را تجربه می‌کنند. تنها فرق این است که گروه aware در آخرین خانهٔ بردار ورودی، فاصلهٔ زمانی تصمیم و آخرین اندازه‌گیریِ در دسترس (نرمال‌شده به ۴۰ میلی‌ثانیه) را می‌بیند و گروه blind در همان خانه صفر دارد. حتی در شروع نوبت، سن از زمان واقعی نمونهٔ موجود حساب می‌شود. هیچ سیاستی از جرم واقعی، لحظهٔ تغییر بار یا اطلاعات پنهان شبیه‌ساز در آزمون استفاده نمی‌کند. سقف‌های گشتاور، پیش‌بینی سرعت‌ثابت و تطبیق با رسیدهای زمان‌دارِ گشتاور اعمال‌شده ثابت‌اند. در اجرای اولیه محیط اجرایی بازنشانی شد و وزن‌های به‌دست‌آمده آن‌جا از دست رفت. هر ده آموزش از صفر با همان طرح قفل‌شده و همان بذرها تکرار شدند؛ هیچ نتیجه‌ای از آزمون ندیدهٔ اجرای اولیه مبنای انتخاب یا تنظیم نبود.

آزمون با دو سرعتِ لحظهٔ تغییر (سکون / حرکت)، دو سن صفر / ۴۰ میلی‌ثانیه و حالت‌های کنترل‌شدهٔ بدون تغییر بار انجام شد. مرجع zero همان کنترل تطبیقی با پیش‌بینی زاویه و بدون باقی‌مانده است؛ integral انتگرال با بهرهٔ ۲۴ را به کار می‌گیرد. مدل ثابت R57 نیز در دادهٔ ماشینی هست، اما مرجع معیار پذیرش نیست. همهٔ انتخاب وزن‌ها پیش از دیدن آزمون و فقط با اعتبارسنجی انجام شد. محاسبهٔ کانال سن و خروجی همهٔ مدل‌های منتخب روی ویژگی‌های ثبت‌شده به‌صورت مستقل بازبینی شد.

## یافته‌های بررسی‌شده
{S['episodes']} آزمون، {S['completed']} کامل و {S['decisions']:,} تصمیم. تمام چهل وزن اعتبارسنجی و قواعد گزینش، هم‌ترازی نمونهٔ خام و گشتاور واقعی، سقف خروجی، نرخ تکمیل و امتیازها از دادهٔ خام بررسی شدند. جدول فقط موارد تغییر بار را نشان می‌دهد. خطا به درجه و تلاش برابر انتگرال مربع گشتاور بر حسب نیوتن‌متر مربع‌ثانیه است. ستون R برای بازهٔ پایدار پس از تغییر، F برای پایدار ماندن در پایان نوبت است. خطا و تلاش تنها روی نوبت‌های کامل‌اند؛ عدد تکمیل جدا گزارش می‌شود.

| سن (ms) | حرکت | روش | کامل | خطای مفصل ۱ | خطای مفصل ۲ | R | F | تلاش مفصل ۱ / ۲ |
|---:|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(body)}

## مقایسهٔ جفت‌شده در ۴۰ میلی‌ثانیه
عدد منفی یعنی میانگین خطای کمتر با افزودن سن نمونه. شرط‌های پذیرش از قبل قفل بودند؛ بهتر شدن یک میانگین بدون تکمیل، بازهٔ پایدار، رعایت تلاش و محافظت از مفصل اول، پذیرش نیست.
{chr(10).join(extra)}

آزمایش، پایلوت شبیه‌سازی است: بودجه، مدل اصطکاک و تغییر لحظه‌ایِ پارامتر را تغییر نمی‌دهد و به معنی آزمایش تماس/ضربه یا بهینه بودن یک الگوریتم برای ربات واقعی نیست.
"""
(P/'R62-گزارش.md').write_text(note)
fig,ax=plt.subplots(2,2,figsize=(10,6.6),layout='constrained')
labels=['CV adaptive','CV integral','Age masked','Age visible'];colors=['#626262','#26805D','#377EB8','#D95F02']
for i,tier in enumerate(('rest','moving')):
 for j,metric in enumerate(('late','sustained')):
  a=ax[i,j]
  for k,key in enumerate(('zero','integral','blind','aware')):
   offset=(k-1.5)*.19
   cells=[G[f'{age}-{tier}'][key]['changed'] for age in (0,2)]
   y=[(v['late'][1] if v['late'] else np.nan) if metric=='late' else v['sustained']/v['attempted'] for v in cells]
   a.bar(np.arange(2)+offset,y,.18,color=colors[k],label=labels[k])
  a.set_xticks([0,1],['0 ms','40 ms']);a.set_title(tier+' • '+('Elbow late RMSE' if metric=='late' else 'Sustained fraction'))
  if metric=='sustained':a.axhline(.75,ls='--',color='black',alpha=.5);a.set_ylim(0,1.08)
  else:a.set_ylabel('deg')
  a.grid(axis='y',alpha=.22)
ax[0,0].legend(fontsize=8,frameon=False)
for ext in ('png','svg','pdf'):fig.savefig(P/f'R62-comparison.{ext}',dpi=180)
plt.close(fig)

paths=[P/k for k in ('r62.py','launch.sh','r62-restart-wrapper.sh','audit.py','report.py','PROTOCOL.md','REPLAY.md','R62-گزارش.md','R62-summary.json','R62-overview.csv','R62-episodes.csv')]
paths+=[D/'preflight.json']+list(P.glob('R62-comparison.*')) + list(D.glob('scores-*.json')) + list((P/'logs').glob('*.log'))
paths += [j for s in seeds for a in ('blind','aware') for j in (D/f'{s}-{a}').glob('*.json')]
def pack(name,files):
 dest=P/name
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for h in files:z.write(h,h.relative_to(P.parent))
 with zipfile.ZipFile(dest) as z:assert z.testzip() is None
 assert dest.stat().st_size<32*1024*1024
 return dest
q=[pack('R62-results.zip',paths)]
for i in range(8):q.append(pack(f'R62-raw-{i}.zip',[D/f'raw-{i}.jsonl.gz']))
for j,g in enumerate((seeds[:2],seeds[2:4],seeds[4:]),1):q.append(pack(f'R62-checkpoints-{j}.zip',[h for s in g for a in ('blind','aware') for h in sorted((D/f'{s}-{a}').glob('*.zip'))]))
sel=[]
for s in seeds:
 for a in ('blind','aware'):
  folder=D/f'{s}-{a}'; w=json.loads((folder/'selected.json').read_text());sel.extend([folder/'selected.json',folder/f"{w['step']}.zip"])
q.append(pack('R62-selected-models.zip',sel))
q.append(P/'R62-frozen.zip')
with (P/'SHA256SUMS.txt').open('w') as f0:
 for u in q:
  digest=hashlib.sha256(u.read_bytes()).hexdigest();f0.write(f'{digest}  {u.name}\n');print(u.name,u.stat().st_size,digest,flush=True)
