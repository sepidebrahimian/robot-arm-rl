"""Verify every R36 paired window from raw records; generate scientific plot and report."""
from collections import defaultdict
import gzip,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from r36 import P,ROUTES,GRID,HORIZON,BOUND,tape,pkey,stats,dump
from robot_arm_rl.reference import PeriodicReference
R=P/'run'
s=json.loads((R/'summary.json').read_text())
rows=json.loads((R/'windows.json').read_text())
idx={c['case_id']:i for i,c in enumerate(json.loads((R/'cases.json').read_text()))}
refs={k:PeriodicReference(*v,4) for k,v in ROUTES.items()}
def groupkey(v):return (v['case'],v['route'],v['noise'])
anchors={};probes=defaultdict(dict)
with gzip.open(R/'traces.jsonl.gz','rt') as f:
    for line in f:
        v=json.loads(line);k=groupkey(v)
        if v['kind']=='anchor':
            assert k not in anchors
            anchors[k]=v['records']
        else:
            d=(*k,v['at']);g=tuple(v['grid'])
            assert g not in probes[d];probes[d][g]=v['records']
assert len(anchors)==24 and len(probes)==48
num=0;paired_zero=0;both_joints=0;all_probe_fail=0
for window in rows:
    a,route,n=groupkey(window);k=(a,route,n,window['at'])
    targets=probes[k];assert set(targets)==set(GRID)
    arec=anchors[k[:3]]
    assert len(arec)==200 and arec[-1]['truncated']
    assert targets[0,0]==arec[k[-1]:k[-1]+HORIZON]
    paired_zero+=len(targets[0,0])
    noise=tape(np.random.SeedSequence([360277,'AB'.index(route),idx[a]]),n=='mild')
    found=[]
    z=window['probes']['0,0']
    for g,tr in targets.items():
        d=window['probes'][pkey(g)]
        values=lambda name:np.array([v[name] for v in tr])
        u,h,b,e=[values(t) for t in ('command','anchor','residual','effective')]
        assert np.all(np.abs(u)<=[20,8]) and np.allclose(b,BOUND*g,rtol=0,atol=1e-14)
        assert np.allclose(u,np.clip(h+b,[-20,-8],[20,8]),rtol=0,atol=7e-15)
        assert np.allclose(u,h+e,rtol=0,atol=7e-15)
        assert np.allclose(values('measured')-values('state_after'),noise[k[-1]+1:k[-1]+1+len(tr)],rtol=0,atol=1e-14)
        err=np.array([refs[route].at(t)[0] for t in values('time_s')])-values('state_after')[:,:2]
        assert np.allclose(err,values('q_error_rad'),rtol=0,atol=1e-14)
        e2=np.sqrt(np.mean(np.rad2deg(err)**2,axis=0));eff=values('dt')@(u*u)
        assert np.allclose(e2,d['rmse_deg'],rtol=0,atol=1e-13)
        assert np.allclose(eff,d['effort_nm2_s'],rtol=0,atol=1e-12)
        completed=len(tr)==HORIZON and not values('terminated').any() and not values('truncated').any()
        assert completed==d['complete']
        assert np.array_equal(values('clip').sum(axis=0),d['extra_clip_counts'])
        expected=completed and np.all(eff<=1.01*np.asarray(z['effort_nm2_s'])+1e-14)
        assert expected==d['eligible']
        if expected:found.append((np.mean(e2),sum(map(abs,g)),g))
        num+=len(tr);all_probe_fail+=int(not completed)
    winner=min(found)[2]
    true_winner=tuple(window['best']['best_grid']);assert winner==true_winner
    if window['best']['improved']:
        both_joints+=int(np.all(np.asarray(window['probes'][pkey(winner)]['rmse_deg'])<np.asarray(z['rmse_deg'])))
assert {k:s[k] for k in ('overall','per_plant','per_block','signs')}==stats(rows)
audit=dict(trajectories=len(anchors),windows=len(rows),probes=sum(len(v) for v in probes.values()),probe_decisions=num,zero_exact=paired_zero,
    incomplete=all_probe_fail,both_joints_improved_at_selected=both_joints, checks=['window score','effort per joint','command caps/residual','shared noise all four channels','best eligible grid','bit exact unbroken zero continuation'])
dump(P/'verification.json',audit)
fig,(a,b)=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
fig.suptitle('R36 | Offline best of nine small residuals (0.20 s windows)',fontsize=15,fontweight='bold')
for i,c in enumerate(s['per_plant']):
    vals=[d['best']['gain_pct'] for d in rows if d['case']==c]
    a.scatter(np.linspace(i-.17,i+.17,len(vals)),vals,s=29,color='#2e6d9d',alpha=.6)
    a.scatter(i,np.median(vals),s=48,marker='D',color='#173a52',zorder=5)
a.axhline(5,color='#a13e4e',ls=':',label='5% descriptive cutoff');a.axhline(0,color='#202836',lw=1)
a.set_xticks(range(len(s['per_plant'])),[c[3:] for c in s['per_plant']]);a.set_ylabel('Offline RMSE reduction (%)');a.set_xlabel('Physical case • 8 correlated windows per case');a.legend(fontsize=8,loc='best');a.grid(axis='y',alpha=.2)
mat=np.array([[s['signs'][pkey((i,j))]['wins'] for j in (-1,0,1)] for i in (-1,0,1)])
im=b.imshow(mat,cmap='Blues',vmin=0,vmax=48)
for i,g in enumerate((-1,0,1)):
    for j,h in enumerate((-1,0,1)):
        d=s['signs'][pkey((g,h))]
        b.text(j,i,f"{d['wins']} wins\n{d['eligible']} feasible",ha='center',va='center',color='white' if mat[i,j]>25 else '#182633',fontsize=9)
b.set_xticks(range(3),('−.125','0','+.125'));b.set_yticks(range(3),('−.25','0','+.25'))
b.set_xlabel('Joint 2 candidate correction (N·m)');b.set_ylabel('Joint 1 candidate correction (N·m)');b.set_title('Each fixed sign tested on all 48 windows')
for t in ('png','svg'):fig.savefig(P/f'R36-opportunity.{t}',dpi=150)
o=s['overall'];stats_rows=s['per_plant']
winning=[z for z in rows if z['best']['improved']]
deltas=np.array([np.array(z['probes'][pkey(z['best']['best_grid'])]['rmse_deg'])-np.array(z['probes']['0,0']['rmse_deg']) for z in winning])
if len(winning) and {z['at'] for z in winning}=={40} and {z['case'][-2] for z in winning}=={'D'} and np.all(deltas[:,0]>0) and np.all(deltas[:,1]<0):
    detail=f"همهٔ این پنجره‌ها فقط در حالت ترکیبی D و در ۰٫۸ ثانیه بودند. در تک‌تک موارد، خطای مفصل اول {deltas[:,0].min():.4f} تا {deltas[:,0].max():.4f} درجه زیاد شد و خطای مفصل دوم {(-deltas[:,1]).min():.4f} تا {(-deltas[:,1]).max():.4f} درجه کم شد. هیچ بهبودی در جرم‌تنها، اصطکاک‌تنها، یا پنجرهٔ ۲٫۵ ثانیه دیده نشد."
else:detail="" 
out=[f"""# R36 | آیا در محدودهٔ کوچک گشتاور اصلاً فرصتی برای اصلاح هست؟

**سؤال:** R31 و R35 نشان دادند اصلاحِ یادگرفته‌شده نسبت به همان کنترل‌گر تطبیقی به‌تنهایی، در مجموعهٔ آزمون دقت را بدتر کرد. اینجا سؤال ساده‌تر است: آیا اگر با نگاه به آینده از بین چند فرمان کوچک بهترین را انتخاب کنیم، در افق خیلی کوتاه می‌توان خطا را کم کرد؟

**روش:** ۶ حالت تازه (۲ تغییر جرم، ۲ تغییر اصطکاک، ۲ تغییر ترکیبی)، ۲ مرجع تازه و دو سطح نویز. از هر مسیر، پس از ۰٫۸ و ۲٫۵ ثانیه، وضعیت کامل شبیه‌ساز و تاریخچهٔ تخمین را کپی کردیم. ۹ فرمان ثابتِ ضربدری را روی هر کپی به مدت ۰٫۲۰ ثانیه امتحان کردیم؛ سقف اصلاح دو مفصل ۰٫۲۵ و ۰٫۱۲۵ نیوتن‌متر و سقف فرمان کامل ۲۰ و ۸ نیوتن‌متر دست‌نخورده بود. دنبالهٔ نویز و مرجع بین تمام کپی‌های یک پنجره یکسان بود. انتخابِ پس از دیدن نمره فقط از میان اجراهای کامل و با حداکثر ۱٪ افزایش تلاش گشتاور **هر مفصل** انجام شد. تابع کنترل از جرم یا اصطکاک واقعی استفاده نکرد؛ شبیه‌ساز برای کپی‌کردن گیاه و اندازه‌گیری خطا به آن‌ها دسترسی داشت.

**نتیجه:** {o['improved']} از {o['n']} پنجره پس از این انتخاب خوش‌بینانه خطای کمتری داشتند و {o['at_least_5pct']} پنجره دست‌کم ۵٪ بهبود نشان دادند. میانهٔ کاهش {o['median_gain_pct']:.2f}٪ و {o['median_gain_deg']:.5f} درجه بود. بیشترین افتِ خطای مطلق {o['max_gain_deg']:.5f} درجه بود. در {both_joints} پنجره، اصلاح انتخاب‌شده خطای **هر دو مفصل** را کم کرد. {detail} پنجره‌های یک گیاه مستقل از هم نیستند؛ شمارش را به‌عنوان نمونهٔ آماری مستقل تفسیر نمی‌کنیم.

| حالت فیزیکی | پنجرهٔ بهتر | بهبود ≥۵٪ | میانهٔ کاهش خطا ٪ |
|---|---:|---:|---:|
"""]
for c,d in stats_rows.items():out.append(f"| {c} | {d['improved']}/{d['n']} | {d['at_least_5pct']} | {d['median_gain_pct']:.2f} |\n")
best=max((z['wins'],z['eligible'],k) for k,z in s['signs'].items())
out.append(f"""\n**علامت اصلاح:** موفق‌ترین ترکیب ثابتِ علامت ({best[2]}) در {best[0]} از ۴۸ پنجره با رعایت سقف تلاش بهتر از صفر بود؛ در {best[1]} پنجره مجاز بود. ±۱ یعنی اعمال سقف اصلاح همان مفصل، ۰ یعنی بدون اصلاح. این آمار، مجوز استفاده از یک علامت در همهٔ مسیرها نیست. نمودار شمارش همهٔ ترکیب‌ها را نشان می‌دهد.

**ممیزی و محدودیت:** {audit['probes']} اجرای کوتاه و {audit['probe_decisions']} تصمیم از دادهٔ خام دوباره محاسبه شد. مسیرِ ادامه بدون اصلاح با {audit['zero_exact']} تصمیم کپی صفر دقیقاً یکی بود، نه فقط میانگین خطایش. انتخاب هر نقطه بعد از دیدن آینده است، روی شبکه‌ای گسسته و در یک افق کوتاه. بنابراین نتیجه صرفاً وجود یا محدودیتِ **فرصت موضعی** در همین شبیه‌ساز را نشان می‌دهد؛ به‌معنی برتری کنترل‌گر، نتیجهٔ آموزش، یا تضمین قابل‌استفاده‌بودن به‌صورت آنلاین نیست.
""")
(P/'R36-گزارش-آزمایش.md').write_text(''.join(out),encoding='utf-8')
print(audit)
