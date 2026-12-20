import csv,gzip,json
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from r35 import ALPHAS,ROUTES,SEEDS,BOUND,P,dump
from robot_arm_rl.reference import PeriodicReference
R=P/'run'
s=json.loads((R/'summary.json').read_text());m=s['methods']
idx={c['case_id']:i for i,c in enumerate(json.loads((R/'cases.json').read_text()))}
ref={r:PeriodicReference(*j,4) for r,j in ROUTES.items()}
heads={}
for label in m:
    alpha=0 if label in ('nominal','zero') else float(label.split('-')[1])
    by=defaultdict(list)
    with gzip.open(R/f'trace-{label}.csv.gz','rt') as f:
        for d in csv.DictReader(f):
            v={k:float(j) if k not in ('case','route') else j for k,j in d.items()}
            key=(d['case'],d['route'],'mild' if v['mild'] else 'clean')
            by[key].append(v)
    episodes=json.loads((R/f'episodes-{label}.json').read_text())
    assert len(episodes)==len(by)==36
    heads[label]=len(by),sum(map(len,by.values()))
    for ep in episodes:
        key=ep['case'],ep['route'],ep['noise'];a=by[key]
        x=lambda fields:np.array([[v[k] for k in fields.split()] for v in a])
        t=x('t_s')[:,0];dto=np.diff(np.r_[0,t]);err=x('e1deg e2deg')
        u,h,b,p,e,g=map(x,('tau1_Nm tau2_Nm','anchor1 anchor2','raw1 raw2','proposed1 proposed2','effective1 effective2','pre_e1rad pre_e2rad'))
        assert np.all(np.abs(u)<=[20,8]) and np.all(np.abs(p)<=alpha*BOUND+1e-15)
        assert np.allclose(p,np.clip(alpha*b,-1,1)*BOUND,rtol=0,atol=1e-15)
        assert np.allclose(u,np.clip(h+p,[-20,-8],[20,8]),rtol=0,atol=6e-15) and np.allclose(u,h+e,rtol=0,atol=6e-15)
        assert np.array_equal(x('extra_clip1 extra_clip2').sum(axis=0),ep['extra_clip_count'])
        assert np.array_equal((((e*g)>0)&(np.abs(e)>1e-12)).sum(axis=0),ep['eff_agreement_steps'])
        assert np.allclose(np.max(np.abs(e),axis=0),ep['eff_peak_Nm'],rtol=0,atol=1e-15)
        true=np.array([ref[key[1]].at(v)[0] for v in t])-np.deg2rad(err)
        noise=np.random.default_rng(np.random.SeedSequence([350277,'AB'.index(key[1]),idx[key[0]]])).standard_normal((201,4))[1:len(a)+1,:2]*.0005
        if key[2]=='clean':noise[:]=0
        assert np.allclose(x('measured_q1 measured_q2')-true,noise,rtol=0,atol=1e-14)
        assert len(a)==ep['n'] and a[-1]['terminated']+a[-1]['truncated']==1
        if ep['complete']:
            assert len(a)==200 and a[-1]['truncated']
            assert np.allclose(np.sqrt(np.mean(err*err,axis=0)),ep['rmse_deg'],rtol=0,atol=1e-12)
            assert abs(dto@np.sum(u*u,axis=1)-ep['effort_nm2_s'])<1e-10
        else:assert a[-1]['terminated'] and ep['rmse_deg'] is None
audit=dict(episodes=sum(j[0] for j in heads.values()),steps=sum(j[1] for j in heads.values()),by_method=heads,recomputed=['tracking','effort','scaled proposed correction','effective correction','final saturation','peak and direction','common measured-angle noise','end flags'])
dump(P/'verification.json',audit)
fig,axes=plt.subplots(2,2,figsize=(10,6.5),layout='constrained',sharey=True)
colors=['#2d6c9f','#8a549c','#48846f']
for ax,(route,noise) in zip(axes.flat,[(r,n) for r in ROUTES for n in ('clean','mild')]):
    for seed,color in zip(SEEDS,colors):
        rows=[m[f'{seed}-{alpha:.2f}']['compares']['zero'][route+noise]['all'] for alpha in ALPHAS]
        data=[v.get('score_reduction_pct',float('nan')) for v in rows]
        ax.plot(ALPHAS,data,marker='o',label=str(seed),color=color)
    ax.axhline(0,color='#202836',lw=1,ls='--')
    ax.axhline(10,color='#A1323B',lw=1,ls=':',label='10% block criterion' if (route,noise)==('A','clean') else None)
    ax.set_xticks(ALPHAS,('0.25','0.50','1.00'));ax.grid(axis='y',alpha=.2);ax.set_title(f'Route {route} • {noise}')
    if noise=='clean':ax.set_ylabel('RMSE reduction vs adaptive-zero (%)')
    if route=='B':ax.set_xlabel('Fixed residual scale α')
fig.suptitle('R35 | Attenuating already trained residual actors',fontsize=15,fontweight='bold')
axes[0,0].legend(fontsize=8,loc='lower left')
for t in ('png','svg'):fig.savefig(P/f'R35-paired.{t}',dpi=150)
labels=[f'{seed}-{a:.2f}' for seed in SEEDS for a in ALPHAS]
pairs=[m[k]['compares']['zero']['all'] for k in labels];wins=sum(d['wins'] for d in pairs)
out=[f"""# R35 | آیا اصلاح کوچک‌تر TD3 جواب می‌دهد؟

در R31 هر سه عامل اصلاح گشتاور از کنترل‌گر تطبیقی بدون اصلاح بدتر بودند. اینجا فقط دامنهٔ اصلاح را به یک‌چهارم، نصف یا مقدار کامل تغییر دادیم؛ وزن‌ها و قاعدهٔ کنترل‌گر اصلی دست نخورد. با ۹ حالت تازه، دو مرجع تازه و دو سطح نویز مشترک، عامل را هم با کنترل‌گر اسمی و هم با همان کنترل‌گر تطبیقی بدون اصلاح سنجیدیم. هر سه تغییر گشتاور در همان محدودهٔ ۲۰ و ۸ نیوتن‌متر روی فرمان نهایی عمل می‌کنند. با تغییر ضریب، مسیر بازو و مشاهدهٔ بعدی عامل هم تغییر می‌کند؛ بنابراین نتیجه، کالبدشکافی سادهٔ یک دنباله‌ فرمان ثابت نیست.

**نتیجه:** {sum(s['gates'].values())} ضریب از ۳ به معیار قبولی رسید. {wins} از {sum(j['paired'] for j in pairs)} جفتِ ردیف‌های یادگرفته‌شده دقیق‌تر از خط مبنا بود؛ بردهای منفرد معیار انتخاب نیستند. شرط قبولی برای هر سه بذر و هر ترکیب مسیر–نویز، دست‌کم ۱۰٪ کاهش خطا، بدون پسرفت اصطکاک یا یکی از مفصل‌ها و حداکثر ۱٪ افزایش تلاش گشتاور بود.

| بذر–ضریب | تکمیل | جفت کامل | خطای اصلاح ° | خطای تطبیقی ° | کاهش خطا ٪ | تغییر تلاش ٪ |
|---|---:|---:|---:|---:|---:|---:|
"""]
for k,d in zip(labels,pairs):
    if d['paired']:
        out.append(f"| {k} | {m[k]['complete']}/36 | {d['paired']} | {d['score_left']:.5f} | {d['score_right']:.5f} | {d['score_reduction_pct']:+.3f} | {-d['effort_reduction_pct']:+.3f} |\n")
    else:out.append(f"| {k} | {m[k]['complete']}/36 | 0 | — | — | — | — |\n")
out.append(f"\nمرجع اسمی {m['nominal']['complete']}/36 و تطبیقی بدون اصلاح {m['zero']['complete']}/36 اجرا را کامل کردند. نمودار هر چهار ترکیب مسیر–نویز را جدا نشان می‌دهد. تلاش، انتگرال مجموع مربع گشتاور است، نه انرژی الکتریکی. محاسبهٔ خطا و تلاش فقط روی جفت‌های کامل است.\n")
if not any(s['gates'].values()):out.append("\n**تصمیم:** در تنظیم قفل‌شده، کوچک‌کردن دامنه برای عبور از معیار کافی نبود. ضریب تازه‌ای از روی این داده انتخاب نمی‌کنیم و این مرحله را دوباره آموزش نمی‌دهیم. این نتیجه به همهٔ کنترل‌گرهای اصلاحی یا سخت‌افزار تعمیم داده نمی‌شود.\n")
else:out.append("\n**تصمیم:** برای بررسی دوباره، فقط یک آزمون تأییدی قفل‌شده روی دادهٔ دیده‌نشده لازم است؛ ادعای برتری کلی نداریم.\n")
out.append(f"\n**ممیزی:** پس از قطع محیط، آزمون از صفر و با همان فایل قفل‌شده اجرا شد. صفر بودن اصلاح را روی ۱٬۲۰۰ تصمیم، جدا از مسیرهای آزمون، با خط مبنا تطبیق دادیم. {audit['episodes']} اپیزود و {audit['steps']} تصمیم آزمون از فایل خام کنترل شد. جهت، توافق علامت اصلاح با خطای زاویه اندازه‌گیری‌شده، قلهٔ اصلاح و برش فرمان به تفکیک مسیر، نوع عدم قطعیت و نویز در خلاصهٔ ماشینی آمده‌اند؛ توافق علامت، دلیل درستی جهت گشتاور نیست.\n")
(P/'R35-گزارش-آزمایش.md').write_text(''.join(out),encoding='utf-8')
print(audit)
