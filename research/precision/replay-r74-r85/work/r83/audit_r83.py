"""Reporting wrapper: no calibration, scoring alteration or new closed-loop simulation."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import csv,json
from pathlib import Path
from statistics import mean
import numpy as np
import run_r83 as R
import evaluate83 as ev
P=R.p; D=R.D
assert R.sha(P/'R83-execution-edge-v2.zip')=='2f32f8961010dfc235cb61b58b03cb8c449c794be402dc6c7aedfaebf2de2468'

def figures(A,B):
    import matplotlib 
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(11.7,5.25),layout='constrained')
    for J,ss,color,y in ((A,'Development','#4a788f',0),(B,'Independent shadow','#167663',1)):
        tab=J['primary_route_table']; data=[r['means'][0] for r in tab]
        ax[0].scatter(data,[y+.060*((i%3)-1) for i in range(len(data))],color=color,s=42,alpha=.72,zorder=3)
        if data:
            avg=mean(data);lo,hi=J['primary']['route97p5']['measured_mae_gain_deg']
            ax[0].errorbar(avg,y,xerr=[[avg-lo],[hi-avg]],color='#1e2732',lw=1.6,fmt='D',ms=6,capsize=4,zorder=4)
    ax[0].axvline(0,color='#94a2ad');ax[0].axvline(ev.MIN_GAIN,color='#98743a',ls='--',lw=1.3,label='Practical floor')
    ax[0].grid(axis='x',alpha=.14);ax[0].set_yticks([0.,1.],['Development','Independent shadow'])
    ax[0].set_ylim(-.35,1.35);ax[0].legend(loc='lower right',fontsize=8,frameon=False)
    ax[0].set_xlabel('J2 angle MAE reduction (degrees; positive is better)')
    ax[0].set_title('Load step, 40 ms, gravity-loaded geometry',loc='left',weight='semibold',fontsize=11)
    G={(r['delay_ms'],r['condition']):r for r in B['all_cells'] if r['window']=='mature' and r['posture']=='gravity-loaded'}
    Q=['no-change','viscosity-step','load-step'];labels=['No change','Viscosity step','Load step']
    v=np.arange(len(Q));width=.32
    for d,shift,color in ((20,-width/2,'#7593a3'),(40,width/2,'#167663')):
        ax[1].bar(v+shift,[-G[(d,g)]['axes'][1]['mean_delta_deg'] for g in Q],width,color=color,label=f'{d} ms')
    ax[1].axhline(0,color='#788590',lw=1);ax[1].grid(axis='y',alpha=.14)
    ax[1].set_xticks(v,labels);ax[1].set_ylabel('J2 angle MAE reduction (degrees)')
    ax[1].set_title('Independent paired controls at fixed delay',loc='left',weight='semibold',fontsize=11)
    ax[1].legend(frameon=False,fontsize=8)
    for a in ax:
        a.spines[['top','right']].set_visible(False)
    fig.suptitle('R83 | Carry the existing disturbance estimate through the forecast?',x=.05,ha='left',fontsize=16,weight='semibold',color='#17354b')
    fig.supxlabel('Two forecasts share each sensor/command prefix. Only the original controller drives the plant.',fontsize=10,color='#3a5668')
    for ext in ('svg','png'):fig.savefig(D/f'R83-forecast.{ext}',dpi=180,facecolor='white')
    plt.close(fig)

def table(reports):
    writer=None
    with (D/'R83-paired-forecast-episodes.csv').open('w',newline='') as f:
        for stage,rs in reports:
            for r in rs:
                for window,d in r['data'].items():
                    K={k:r[k] for k in ('id','pair','route','route_type','posture','noise','delay','group','complete','event_step','n','end_reason')}
                    K.update(bank=stage,window=window,source_first=d['source_steps'][0],source_last=d['source_steps'][-1],
                             target_first=d['target_steps'][0],target_last=d['target_steps'][-1],time_points=len(d['source_steps']))
                    for role in ('nominal','carry'):
                        for typ in ('measured','simulator_secondary'):
                            prefix=f'{role}_{typ}'
                            for label,arr in d[prefix].items():
                                for j,z in enumerate(arr,1):K[f'{prefix}_{label}_J{j}']=z
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=list(K));writer.writeheader()
                    writer.writerow(K)

def report(A,B,K):
    q=B['primary'];ci=q['route97p5'];valid=B['heldout_support_for_shadow_mechanism_only']
    cmp=lambda S:f"{S['primary']['baseline_mae_deg']:.3f}° → {S['primary']['baseline_mae_deg']-S['primary']['measured_mae_gain_deg']:.3f}°"
    rep=['# R83 | آیا پیش‌بینیِ بازو کمبود گشتاور را جا انداخته بود؟','',
         '**'+('شاهد مستقل از این فرضیه در پیش‌بینی پشتیبانی کرد؛ هنوز درمان حلقه‌بسته تأیید نشده است.' if valid else
                'شاهد مستقل حدهای از پیش تعیین‌شده را کامل پاس نکرد؛ مجوز تغییر فرمان یا آموزش نداریم.')+'**','',
         'در R82، بعد از افزایش بار، خطای آرنج حتی با اطلاعات دقیق رسید بسته‌ها زیاد شد. اینجا یک قسمت را جدا کردیم: '
         'پیش‌بینی حرکت حین انتظارِ رسیدن فرمان‌های صادرشده. فقط همان کنترل‌کنندهٔ بدون یادگیریِ R82 بازو را حرکت داد. '
         'از همان اندازه‌گیری‌ها، تخمین پارامتر و همان فرمان‌های در صف، دو پیش‌بینیِ هم‌زمان گرفتیم. پیش‌بینی دوم، '
         'تخمینِ همین ناظر از کمبود گشتاور را هم در مدل حرکتِ افق انتظار گذاشت. این پیش‌بینی هیچ فرمانی به بازو نداد.','',
         '## معیار اصلی: خطای اندازه‌گیری‌شدهٔ زاویهٔ آرنج در افق ۴۰ میلی‌ثانیه','',
         'پس از گذشت پنج نمونهٔ لازم برای ناظر، در مسیرهای پُربارِ گرانشی و هنگام تغییر فقط بار:','',
         '| بانک | RMSE نیست: میانگین قدرمطلق خطای پیش‌بینی | بهبودِ جفت‌شده نسبت به بدون تغییر | مسیر با بهبود مثبت |',
         '|---|---:|---:|---:|',
         f"| توسعه | {cmp(A)} | {A['primary']['excess_load_vs_sham_deg']:.3f}° | {A['primary']['positive_routes']}/{A['gravity_loaded_routes']} |",
         f"| مستقل | {cmp(B)} | {q['excess_load_vs_sham_deg']:.3f}° | {q['positive_routes']}/{B['gravity_loaded_routes']} |",'',
         f"در دادهٔ مستقل، افت خطا {q['measured_mae_gain_deg']:.3f} درجه ({100*q['fraction_gain']:.1f}٪) بود؛ "
         f"بازهٔ ۹۷٫۵٪ بر اساس مسیر [{ci['measured_mae_gain_deg'][0]:.3f}، {ci['measured_mae_gain_deg'][1]:.3f}] درجه. "
         f"افزایشِ بهبود نسبت به مسیرِ جفت‌شدهٔ بدون تغییر، بازهٔ [{ci['excess_load_vs_sham_deg'][0]:.3f}، "
         f"{ci['excess_load_vs_sham_deg'][1]:.3f}] داشت. هر بار که یکی از مسیرها حذف شد، علامت اثر اصلی به این بازه محدود بود: "
         f"[{q['leave_one_route']['measured_mae_gain_deg'][0]:.3f}، {q['leave_one_route']['measured_mae_gain_deg'][1]:.3f}].",'',
         f"کاهش مقدار مطلقِ سوگیری جهت‌دار در هر حالت {q['abs_signed_bias_reduction_deg']:.3f} درجه بود. "
         f"با وضعیت واقعی شبیه‌ساز به‌عنوان معیارِ فرعیِ فقط برای امتیازدهی، کاهش MAE {q['truth_mae_gain_deg']:.3f} درجه بود. "
         f"{len(B['guard_failures'])} قید حفاظتِ از پیش ثبت‌شده رد شد؛ فهرست کامل حالت‌ها، هر دو مفصل، پنجره‌های پیش/پس و "
         "حد صدک ۹۵ در جدول‌های همراه است. در افق صفر، پیش‌بینی‌ها بیتی برابر بودند. " ,
         f"آزمون مستقل {B['complete']}/{B['physical_rows']} مسیر-حالت کامل، {K['heldout']['physical_outer_holds']:,} فرمان بازسازی‌شده و "
         f"{K['heldout']['physical_substeps']:,} گام ۲میلی‌ثانیه‌ایِ ممیزی‌شده داشت. هدف آماری هر مسیر است، نه هر نمونهٔ زمانی.",'',
         '## چه چیزی هنوز معلوم نیست؟','',
         'نتیجه نشان می‌دهد برای همان تاریخچه، پیش‌بینیِ مدل با کمبود گشتاورِ موجود بهتر یا بدتر می‌شود؛ نمی‌گوید اگر فرمان را بر اساس آن عوض کنیم، '
         'خطای ردگیری یا نوسان فرمان حتماً بهتر می‌شود. در حلقه‌بسته، خود فرمان آیندهٔ حسگر و تخمین ناظر را تغییر می‌دهد. '
         'برای آن پرسش باید یک مداخلهٔ ثابت و جداگانه، روی مسیرهای کاملاً تازه و با قیود خطا، پایان و تلاش دو مفصل، ثبت و اجرا شود. '
         'هیچ یادگیری، تغییر کنترل‌کننده، آزمون سخت‌افزاری یا مرحلهٔ R84 در این بسته اجرا نشده است.','']
    (P/'R83-report.fa.md').write_text('\n'.join(rep),encoding='utf-8')

def main():
    R.frozen();F=R.fixture_lock();L=R.test_lock();A=R.dev_lock()
    V=R.load(D/'fixture-prefix-proof.json')
    assert V['freeze_sha256']==F['freeze_sha256'] and V['every_measured_prefix_and_shadow_forecast_bit_identical']
    dev,p0=R.read_all('dev',fit_window_audit=False)
    assert ev.summarize(dev,'dev')==A['summary']
    a,p1=R.read_all('test')
    B=ev.summarize(a,'test')
    M={'development':A['summary'],'heldout':B,'no_alternative_physically_applied':True,'no_training':True,'R84_not_started':True}
    K=dict(version=R.VERSION,frozen_manifest_sha256=R.sha(D/'frozen.json'),unchanged_test_lock_sha256=R.sha(D/'test-lock.json'),
           dev=dict(physical_rows=len(dev),physical_outer_holds=sum(z['n'] for z in dev),physical_substeps=sum(z['n_substeps'] for z in dev),
                    replay_original=A['replay'],archive_recount=p0),
           heldout=dict(physical_rows=len(a),physical_outer_holds=sum(z['n'] for z in a),physical_substeps=sum(z['n_substeps'] for z in a),trace_audit=p1),
           heldout_actual_alternative_command_count=0,new_physics_runs_during_audit=0)
    R.save(D/'R83-summary.json',M);R.save(D/'R83-audit.json',K)
    table((('dev',dev),('test',a)));figures(A['summary'],B);report(A['summary'],B,K)
    print('R83_FINAL',B['heldout_support_for_shadow_mechanism_only'],len(a),K['heldout']['physical_outer_holds'],K['heldout']['physical_substeps'],
          B['primary'],len(B['guard_failures']),flush=True)
if __name__=='__main__':main()
