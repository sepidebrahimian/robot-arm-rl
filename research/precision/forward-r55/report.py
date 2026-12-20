from pathlib import Path
import csv,gzip,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent; D=P/'run'
def load(s):return json.loads(Path(s).read_text())
L=load(D/'lock.json');R=load(D/'test.json')
arms=['zero','integral',*map(str,L['seeds'])]
def group(rows,j):
 c=rows['case'];p=c['plant']
 return j=='all' or j=='change' and not p.startswith('sham') or j=='sham' and p.startswith('sham') or j==p or j==f"{p[:2]}-{c['noise']}"
groups=['all','change','sham','up-mild','up-stress','dn-mild','dn-stress','sham0','shamL','upN','upW','dnN','dnW']
def avg(r,k):
 v=[x['score'][k] for x in r if x['score'][k] is not None]
 return np.mean(v,axis=0).tolist() if v else None
def metrics(rows):
 return dict(n=len(rows),cal_complete=sum(r['cal']['complete'] for r in rows),complete=sum(r['score']['complete'] for r in rows),
   sustained=sum(r['score']['sustained'] for r in rows),brief=sum(not r['score']['recovery_censored'] for r in rows),
   **{k:avg(rows,k) for k in ('pre','early','late','rmse','effort','near','peak','tail_occupancy','tail_rmse','recovery')})
allm={a:{g:metrics([r for r in R if r['arm']==a and group(r,g)]) for g in groups} for a in arms}
def pooled(g):
 vals=[allm[a][g] for a in arms[2:]]
 return {k:np.mean([v[k] for v in vals],axis=0).tolist() for k in vals[0] if all(v[k] is not None for v in vals)}
allm['pooled']={g:pooled(g) for g in groups}
def check(a,b):
 x,y=allm[a]['change'],allm[b]['change'];s,t=allm[a]['sham'],allm[b]['sham']
 return dict(complete=x['n']==x['complete']==x['cal_complete'] and s['n']==s['complete']==s['cal_complete'],
  elbow=x['late'][1]<=.9*y['late'][1] and x['late'][1]<=y['late'][1]-.1,
  shoulder=x['late'][0]<=y['late'][0]+.10,sustained=x['sustained']>=y['sustained'],
  effort=bool(np.all(np.array(x['effort'])<=1.05*np.array(y['effort']))),
  sham=bool(np.all(np.array(s['late'])<=np.array(t['late'])+.15) and np.all(np.array(s['effort'])<=1.05*np.array(t['effort']))),
  strata=all(allm[a][g]['late'][1]<=allm[b][g]['late'][1]+.10 for g in groups[3:7]))
gates={a:{b:check(a,b) for b in arms[:2]} for a in [*arms[2:],'pooled']}
passcounts={k:sum(all(gates[a][b][k] for b in arms[:2]) for a in arms[2:]) for k in next(iter(gates['pooled'].values()))}
passes=sum(all(v for x in gates[a].values() for v in x.values()) for a in arms[2:])
ok=passcounts['elbow']>=4 and passes>=4 and all(v for x in gates['pooled'].values() for v in x.values())
V=load(D/'integral-val.json'); gb=min(V,key=lambda v:(v['objective'],v['gain']))
selected={str(s):load(D/str(s)/'selected.json')['steps'] for s in L['seeds']}
summary=dict(metrics=allm,gates=gates,counts=passcounts,seeds_pass=passes,pass_all=ok,integral_gain=gb['gain'],checkpoints=selected)
(P/'R55-summary.json').write_text(json.dumps(summary,indent=2))
with (P/'R55-holdout.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('case arm mass_before mass_after cal_complete complete early_j1 early_j2 late_j1 late_j2 all_j1 all_j2 effort_j1 effort_j2 near_j1 near_j2 peak_j1 peak_j2 brief_seconds sustained final_tip'.split())
 for r in R:
  s=r['score'];c=r['case'];w.writerow([c['id'],r['arm'],c['before'],c['after'],r['cal']['complete'],s['complete'],*(s['early'] or [None,None]),*(s['late'] or [None,None]),*s['rmse'],*s['effort'],*s['near'],*s['peak'],s['recovery'],s['sustained'],s['last_tip']])
with (P/'R55-validation.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['arm','setting','objective_change_late_elbow_deg_with_failure_penalty','chosen'])
 for row in V:w.writerow(['integral',row['gain'],row['objective'],row['gain']==gb['gain']])
 for a in arms[2:]:
  for x in load(D/a/'validation.json'):w.writerow([a,x['steps'],x['objective'],x['steps']==selected[a]])
fig,ax=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
fig.suptitle('R55 / bounded residual on the elbow / fresh matched load-change cases',weight='bold')
for i,name in enumerate(('Joint 1','Joint 2')):
 a=ax[i];labs=['Adaptive','Integral',*arms[2:],'DDPG mean'];colors=['#17374C','#528099',*(['#70A48F']*5),'#32715B']
 labels=[*arms,'pooled']; vals=[allm[z]['change']['late'][i] for z in labels]
 a.barh(labs[::-1],vals[::-1],color=colors[::-1]);a.set(xlabel='Late tracking RMSE (degrees)',title=name,xlim=(0,max(vals)*1.21)); a.spines[['right','top']].set_visible(False)
 for y,v in enumerate(vals[::-1]):a.text(v+.025,y,f'{v:.2f}',va='center',fontsize=8)
for ext in ('svg','png','pdf'):fig.savefig(P/f'R55-residual.{ext}',dpi=180)
base,integ,po=[allm[a]['change'] for a in ('zero','integral','pooled')]
def fmt(x):return f'{x:.3f}'
rpt=f"""# R55 | آیا اصلاح کوچکِ یادگرفتنی برای مفصل دوم واقعاً کمک می‌کند؟

**نتیجهٔ غربال‌گری از پیش ثبت‌شده: {'قبول' if ok else 'رد'}.** در ۱۶ سناریوی تغییر بار که در آموزش و انتخاب مدل دیده نشده بودند، خطای دیرهنگام مفصل دوم به‌ترتیب **{fmt(base['late'][1])}°** برای کنترل تطبیقی پایه، **{fmt(integ['late'][1])}°** برای اصلاح انتگرالی و **{fmt(po['late'][1])}°** برای میانگین پنج آموزش DDPG بود. فقط **{passcounts['elbow']}/۵** بذر از هر دو رقیب دست‌کم ۱۰٪ و دست‌کم ۰٫۱۰ درجه بهتر بودند و **{passes}/۵** بذر همهٔ شروط را پاس کردند. شرطِ اصلی چهار بذر از پنج بود.

## چرا با وجود بهبود آرنج، کل روش رد شد؟

در میانگین پنج بذر، بهبود آرنج **{(1-po['late'][1]/base['late'][1])*100:.1f}٪** در برابر کنترل تطبیقی و **{(1-po['late'][1]/integ['late'][1])*100:.1f}٪** در برابر انتگرال بود. اما خطای مفصل اول در برابر پایه از **{fmt(base['late'][0])}° به {fmt(po['late'][0])}°** رسید. افزایش **{fmt(po['late'][0]-base['late'][0])}°** بیش از حد مجاز ۰٫۱۰ درجه بود؛ هر پنج بذر همین شرط را رد کردند. در کاهشِ بزرگ بار، کاهش خطای آرنج از **{fmt(allm['zero']['dnW']['late'][1])}° به {fmt(allm['pooled']['dnW']['late'][1])}°** هم‌زمان شد با افزایش خطای شانه از **{fmt(allm['zero']['dnW']['late'][0])}° به {fmt(allm['pooled']['dnW']['late'][0])}°**. این بده‌بستان به سقف نهایی گشتاور نسبت داده نمی‌شود: در ۱۶ حالت تغییر بار، هیچ نمونه‌ای برای هیچ روش به ۹۹٪ سقف نهایی نرسید. این شواهد با اثر کوپل مکانیکی و بازخور برآوردگر سازگار است، اما سهم هرکدام را جدا نمی‌کند.

بازیابی پایدار در جمع پنج بذر **{int(5*po['sustained'])}/۸۰** اپیزود بود؛ پایه **{base['sustained']}/۱۶** و انتگرال **{integ['sustained']}/۱۶**. در غربال شاهدِ بدون تغییر، چهار بذر از پنج هر دو رقیب را پاس کردند. این تعداد جایگزین معیار شانه نیست.

## سؤال و وجه تفاوت

پایه، خودِ کنترل تطبیقی R54 با کالیبراسیون استاندارد است. آزمایش نمی‌پرسد آیا DDPG می‌تواند جای کل کنترل‌کننده را بگیرد؛ می‌پرسد آیا وقتی جرم نوک بازو نامعلوم است و شناساگر کاملاً دقیق نیست، یک ترم کوچک روی **فقط مفصل دوم** به خروجی همان کنترل‌کننده چیزی اضافه می‌کند که یک انتگرال ساده و هم‌سقف نمی‌تواند. R47 گشتاور مستقیم را با TD3 آموخت؛ R48–R54 به کالیبراسیون، تشخیص و سازگاری پرداختند. این تمایز در پروژه است، نه ادعای نخستین استفاده از کنترل باقیمانده در ادبیات.

## روش و انصاف مقایسه

- در هر حالت، دو جرم توزیع‌شده در مسیر کالیبراسیون استاندارد R54 تخمین زده شدند. فقط این دو تخمین منتقل شدند؛ تخمین لحظه‌ایِ جرم نوک در هر اپیزود از صفر شروع شد و با داده‌های علّی و گشتاور واقعی به‌روز شد.
- سه روش: پایه (اصلاح صفر)، افزودن انتگرال خطای اندازه‌گیری‌شده با جلوگیری از انباشت هنگام اشباع، و افزودن خروجی DDPG. هر دو اصلاح حداکثر ±۰٫۶ نیوتن‌متر روی مفصل دومند. سقف گشتاور نهایی برای همه یکسان: ۲۰ و ۸ نیوتن‌متر. به‌علت کوپل مکانیکی و مسیر تطبیق، مفصل اول هم جدا سنجیده شد.
- DDPG خطای اندازه‌گیری‌شدهٔ زاویه و سرعت، سرعت و شتاب مرجع، تخمین علّی بار، گشتاور پایهٔ آرنج، آخرین گشتاور واقعی آرنج و انتگرال خطای قبلی را می‌بیند. زمان یا علامت تعویض بار، جرم واقعی، برچسب آزمایش و نوار نویز در ورودی نبودند. از حالت داخلی شبیه‌ساز فقط برای پاداش آموزش و ارزیابی، نه ورودی عامل، استفاده شد.
- ۵ آموزش مستقل × ۲۴٬۰۰۰ گام؛ وزن انتخابی هر بذر فقط از روی ۲۴ سناریوی اعتبارسنجی، میان ۸، ۱۶ و ۲۴ هزار گام انتخاب شد. بهرهٔ انتگرال **{gb['gain']}** از شبکهٔ ۰، ۱٫۵، ۳، ۶، ۱۲ و ۲۴، فقط روی همان اعتبارسنجی انتخاب شد.
- ۲۴ حالت نهایی جداگانه با نویز ملایم/شدید و مسیرهای تازه: ۱۶ تغییر بار (افزایش/کاهش و دو پهنا)، و ۸ حالت شاهد بدون تغییر. مسیر، ریست، حالت شروع و نوار نویز برای همهٔ روش‌های هر سناریو یکی بود. بار تنها در شبیه‌ساز و در بخش توقف مرجع تغییر کرد؛ مدل ضربهٔ واقعی را بازنمایی نمی‌کند.
- بررسی تطابق: اصلاح صفر با R54 در ۲۴ سناریوی اصلی و هر ۴۸۰۰ گام عیناً مطابق بود. ممیزی جداگانه تعداد تلاش‌ها، گشتاور خام و محدودشده، آنتی‌ویندوآپ، نمره‌های اصلی و هش ۱۵ نقطهٔ ذخیره را بررسی کرد. کد، نسخه‌ها، تنظیمات، آزمون‌ها، خروجی خام و وزن‌ها برای بازپخش نگه داشته شدند.

## عددها در حالت‌های تغییر بار

| روش | خطای دیرهنگام مفصل ۱ (°) | مفصل ۲ (°) | گشتاور²×زمان مفصل ۱ | مفصل ۲ | داخل نوار نهایی | کامل |
|---|---:|---:|---:|---:|---:|---:|
"""
for a in [*arms,'pooled']:
 m=allm[a]['change'];label={'zero':'تطبیقی پایه','integral':'انتگرالی','pooled':'میانگین ۵ بذر (به‌ازای ۱۶ اپیزود)'}.get(a,a)
 rpt+=f"| {label} | {fmt(m['late'][0])} | {fmt(m['late'][1])} | {fmt(m['effort'][0])} | {fmt(m['effort'][1])} | {m['sustained']:g}/۱۶ | {m['complete']:g}/۱۶ |\n"
rpt+="""
خطای دیرهنگام، ریشهٔ میانگین مربع خطای هر اپیزود در پنجرهٔ ۱ تا ۲٫۴ ثانیه پس از تغییر است و سپس میان اپیزودها میانگین گرفته شد. «داخل نوار نهایی» یعنی هر دو مفصل در تمام نمونه‌های بازهٔ پایانیِ ۰٫۲۰ ثانیه‌ای در ±۰٫۷۵ درجه بمانند. بهبود خطا به‌تنهایی به معنای بهبود بازیابی نیست. فایل CSV خطای زودهنگام، کل اپیزود، هزینهٔ گشتاور، بازیابی، نوار نهایی و نزدیکی به محدودیت گشتاور را به تفکیک سناریو دارد.

## حدود استنباط و منابع
این مقایسه پایلوت شبیه‌سازی در دو نوع مسیر نگه‌داشته‌شده است؛ اجرای سخت‌افزار، تضمین پایداری، برتری کلی روی کنترل تطبیقی، یا نوآوری روش در ادبیات را اثبات نمی‌کند. بذرها همان شرایط نهایی را دوباره می‌سنجند و نباید تعداد اپیزودها را نمونه‌های مستقل آماری جا زد. این منابع فقط انگیزهٔ الگوبرداری‌اند و ادعای آن‌ها در آزمایش ما بازتولید نشده است:
- [Johannink et al., Residual Reinforcement Learning for Robot Control, ICRA 2019](https://doi.org/10.1109/ICRA.2019.8794127)، ترکیب اصلاح یادگرفتنی با کنترل مرسوم برای مسئلهٔ مونتاژ.
- [Staessens et al., Constrained residual reinforcement learning with adaptive bounds, 2026](https://doi.org/10.1016/j.engappai.2026.115343)، کران وابسته به حالت و معماری متفاوت؛ اینجا کران ثابت است.
"""
if not ok:rpt+="\n**پیشنهاد:** R55 را نتیجهٔ غربال‌گری نگه داریم، نه جایگزین کنترل تطبیقی. گام بعد آزمایشی علّی برای تفکیک کوپل مکانیکی از بازخور تخمین‌گر، و سپس بررسی یک اصلاح دومفصله یا اصلاحی با قید صریح خطای شانه است. طرح و آزمون نگه‌داشته‌شدهٔ تازه لازم است؛ انتخاب پسینی چند بذر جایگزین آن نیست.\n"
(P/'R55-گزارش.md').write_text(rpt)
print(json.dumps(dict(gain=gb['gain'],chosen=selected,main={a:allm[a]['change'] for a in ['zero','integral','pooled']},passes=passes,pass_counts=passcounts),indent=2))
