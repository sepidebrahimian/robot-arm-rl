"""Final R85 reporting and raw reconstruction; no new physics, fit, tuning, or next study."""
import csv
from collections import Counter
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import numpy as np
import run_r85 as R
import measure85 as ev
P=R.p; D=R.D

def table(stages):
    with (D/'R85-rollouts.csv').open('w',newline='') as f:
        writer=None
        for stage,rows in stages:
            for r in rows:
                K={k:r[k] for k in ('arm','case_id','pair','route','route_type','posture','noise','group','starting_load_context',
                    'known_physical_constant_d','known_delay_controller_assumption','event_step','steps','complete','end_reason','n_substeps')}
                K['stage']=stage;Q=r['quality']
                K['terminal_band']=Q['terminal_band']
                K['near_final_10_hold_band']=Q['near_final_10_hold_band']
                for w,vals in Q['windows'].items():
                    K[w+'_sample_count']=vals['sample_count']
                    K[w+'_window_complete']=vals['window_complete']
                    for met in ('rmse_deg','p95_abs_deg','max_abs_deg'):
                        for j,num in enumerate(vals[met] or (None,None),1):K[f'{w}_{met}_J{j}']=num
                for m,vals in Q['controls'].items():
                    for met,a in vals.items():
                        for j,num in enumerate(a,1):K[f'{m}_{met}_J{j}']=num
                for j,num in enumerate(Q['physical_speed_peak_rad_s'],1):K[f'physical_speed_peak_rad_s_J{j}']=num
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(K));writer.writeheader()
                writer.writerow(K)

def figures(M):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(11.85,5.55),layout='constrained')
    B=M['primary'];names=['Full 4 s','Late 0.30–0.70 s']
    X=np.arange(2);w=.25
    for j,(k,label,color) in enumerate((('original','Original forecast','#406e87'),('unfiltered_virtual_deficit_context','Unfiltered carry, context','#a4835d'),
                                             ('carry','Filtered virtual carry, 40 ms','#16816d'))):
        data=[B[c][k] for c in ('full','late')]
        bs=ax[0].bar(X+(j-1)*w,data,w,color=color,label=label)
        ax[0].bar_label(bs,fmt='%.2f°',padding=3,fontsize=9)
    ax[0].set_xticks(X,names);ax[0].set_ylabel('Actual elbow tracking RMSE (degrees)')
    ax[0].set_title('Gravity-loaded payload increase, fixed 40 ms',loc='left',weight='semibold',fontsize=11)
    ax[0].legend(loc='upper left',fontsize=8,frameon=False)
    ax[0].set_ylim(0,1.31*max(B[w][k] for w in ('full','late') for k in ('original','carry','unfiltered_virtual_deficit_context')))
    for j,(win,c) in enumerate((('full','#4b85a1'),('late','#187d66'))):
        T=[e[f'{win}_gain'] for e in M['primary_route_table']]
        ax[1].scatter(T,[j+.10*((i%3)-1) for i in range(len(T))],s=39,color=c,alpha=.72,zorder=3)
        v=B[win]['paired_improvement_deg'];lo,hi=B[win]['paired_route_97p5']
        ax[1].errorbar(v,j,xerr=[[max(0,v-lo)],[max(0,hi-v)]],color='#233341',lw=1.6,fmt='D',ms=6,capsize=4,zorder=4)
    ax[1].axvline(0,color='#87929e',lw=1);ax[1].axvline(ev.MIN_ABS,color='#98743a',lw=1.3,ls='--',label='Absolute minimum')
    ax[1].set_yticks([0.,1.],names);ax[1].set_ylim(-.35,1.35)
    ax[1].set_xlabel('Original minus filtered RMSE (°; positive is better)')
    ax[1].set_title('Paired tracking differences by independent route',loc='left',weight='semibold',fontsize=11)
    ax[1].legend(loc='lower right',fontsize=8,frameon=False)
    ax[0].grid(axis='y',alpha=.14);ax[1].grid(axis='x',alpha=.14)
    for a in ax:a.spines[['top','right']].set_visible(False)
    stage='Independent test' if M['phase']=='test' else 'Development only; independent test unopened'
    fig.suptitle(f'R85  |  Filter the virtual deficit only • {stage}',x=.04,ha='left',fontsize=15,weight='semibold',color='#17354b')
    fig.supxlabel('Physical DOB command compensation is unchanged; known constant latency, no policy training.',fontsize=10,color='#3a5668')
    for ext in ('svg','png'):fig.savefig(D/f'R85-tracking.{ext}',dpi=180,facecolor='white')
    plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11.9,5.2),layout='constrained')
    g=[x for x in M['mechanism_frequency_comparison'] if x['physical_delay_ms']>0]
    loc=np.arange(4);labels=[f"{x['physical_delay_ms']} ms / J{j}" for x in g for j in (1,2)]
    for i,typ in enumerate(('bandpower_10_25_Hz_N2m2','p95_rate_Nm_per_s')):
        for k,role,c in ((0,'original','#406e87'),(1,'unfiltered','#a4835d'),(2,'filtered','#16816d')):
            vals=[x['groups']['issued'][j][typ][role]/x['groups']['issued'][j][typ]['original'] for x in g for j in range(2)]
            bars=ax[i].bar(loc+(k-1)*.23,vals,.23,color=c,label=role)
            if role=='filtered':ax[i].bar_label(bars,fmt='%.2f',padding=3,fontsize=8)
        ax[i].axhline(1.,color='#78909e',lw=1)
        ax[i].set_xticks(loc,labels,rotation=14);ax[i].set_ylabel('Ratio to unchanged controller')
        ax[i].grid(axis='y',alpha=.14);ax[i].spines[['right','top']].set_visible(False)
    ax[0].set_title('Issued torque 10–25 Hz band power',loc='left',weight='semibold',fontsize=11)
    ax[1].set_title('Issued torque p95 rate',loc='left',weight='semibold',fontsize=11)
    ax[1].legend(frameon=False,loc='upper left',fontsize=8)
    fig.suptitle('R85  |  Mechanism only: actual issued command fluctuations in matched shams and viscosity controls',
                 x=.03,ha='left',fontsize=13.0,weight='semibold',color='#17354b')
    fig.supxlabel('Ratios from sampled hold commands, not electrical energy. Acceptance uses the fixed per-condition resource guards.',fontsize=10,color='#3a5668')
    for ext in ('svg','png'):fig.savefig(D/f'R85-resource-frequency.{ext}',dpi=180,facecolor='white')
    plt.close(fig)

def report(M,Au):
    passed=bool(M['heldout_closed_loop_gate'])
    h=M['phase']=='test'
    status='آزمون مستقلِ شبیه‌سازی، هم بهبود ردگیری و هم قیدهای حفاظتی را برای نسخهٔ فیلترشده تأیید کرد.' if passed else (
        'در آزمون مستقل، نسخهٔ فیلترشده همهٔ شروط از پیش ثبت‌شده را پاس نکرد.' if h else
        'قیدهای توسعه اجازهٔ بازکردن آزمون مستقل را ندادند؛ آزمون مستقل اجرا نشد.')
    P0=M['primary']
    text=['# R85 | یک فیلترِ ثابت برای اصلاح پیش‌بینی، نه برای خودِ فرمان','',f'**{status}**','',
     'در R84 ردگیری بهتر شد، اما نوسان و سرعت تغییر گشتاور از حد گذشت. در R85 فقط کمبود گشتاوری را که داخل پیش‌بینی سرعت و زاویه قرار می‌گیرد '
     'با یک فیلتر میانگین‌گیریِ علّی با ثابت زمانی ۴۰ میلی‌ثانیه نرم کردیم. جبران نهاییِ داخل فرمان همچنان همان مقدار **بدون فیلتر** را می‌دید. '
     'سه کنترل‌کننده را در همان شبیه‌ساز و روی یک جفت شرایط سنجیدیم: اولیه، نسخهٔ R84 بدون فیلتر، و همین نسخهٔ یک‌تغییری با فیلتر. '
     'سقف گشتاور، ناظر، ضرایب، حسگر، فیزیک و صف تغییر نکردند. تأخیر ثابت و در هر سه روش معلوم بود.','',
     '## نخست: خطای واقعی ردگیری','',
     'در هندسهٔ پُربار گرانشی، هنگام افزایش بار نوک بازو و با تأخیر ثابت ۴۰ میلی‌ثانیه:','',
     '| بازهٔ سنجش آرنج | کنترل اولیه | اصلاح بدون فیلتر (برای مقایسه) | اصلاح فیلترشده | بهبودِ جفت‌شده نسبت به اولیه و بازهٔ ۹۷٫۵٪ مسیر |',
     '|---|---:|---:|---:|---:|']
    for w,title in (('full','کل اجرا'),('late','۰٫۳۰ تا ۰٫۷۰ ثانیه بعد از تغییر بار')):
        z=P0[w];lo,hi=z['paired_route_97p5'];frac=z['relative_improvement']
        text.append(f"| {title} | {z['original']:.3f}° | {z['unfiltered_virtual_deficit_context']:.3f}° | {z['carry']:.3f}° | "
                    f"{z['paired_improvement_deg']:+.3f}° [{lo:+.3f}، {hi:+.3f}] ({100*frac:+.1f}٪) |")
    text+=['',f"تعداد مسیر با بهبود هم‌زمان در هر دو بازه: {M['positive_primary_routes_both_windows']}/{M['independent_primary_route_count']}. "
             'بازه‌ها از روی مسیر مستقل‌اند، نه هزاران نمونهٔ زمانی.','',
             '## دوم: آیا خودِ فرمان کمتر نوسان کرد؟','',
             'در شاهد بدون تغییر و شاهد تغییر فقط اصطکاک، توان باند ۱۰ تا ۲۵ هرتز و صدک ۹۵ نرخ تغییر فرمان را با نسخهٔ بدون فیلتر مقایسه کردیم. '
             'این دو عدد ابزار تشخیص سازوکارند؛ برای قبول عملیاتی باید قیدهای ثابتِ هر سلول نسبت به کنترل‌کنندهٔ اولیه هم پاس شوند.','',
             '| تأخیر | کاهش باند توان فرمان J1 / J2 نسبت به بدون فیلتر | کاهش صدک ۹۵ نرخ فرمان J1 / J2 |',
             '|---|---:|---:|']
    for x in M['mechanism_frequency_comparison']:
        if not x['physical_delay_ms']:continue
        row=x['groups']['issued']
        def as_pc(k):return ' / '.join(f"{r[k]['filtered_reduction_vs_unfiltered_fraction']*100:+.1f}٪" for r in row)
        text.append(f"| {x['physical_delay_ms']} ms | {as_pc('bandpower_10_25_Hz_N2m2')} | {as_pc('p95_rate_Nm_per_s')} |")
    text +=['',f"رد قیدهای کنترلی و عملیاتی با مقایسهٔ اولیه: {len(M['all_guard_failures'])}؛ از این میان "
             f"{len(M['unloading_non_reversal_guard_failures'])} ردِ قیدِ ردگیری برای کاهش بار. "
             'کاهش بار داخل معیار اصلی افزایش بار ادغام نشده است. صدک‌های خطا، پایان در باند و تلاش/گشتاور فرمان و رسیده به هر مفصل در داده همراه آمده‌اند. '
             'مربع گشتاورِ انتگرال‌گرفته‌شده معیار تلاش است، نه انرژی.']
    if M['all_guard_failures']:
        why=Counter(x['rule'].split(':')[0] for x in M['all_guard_failures'])
        text+=['','شکست‌ها به تفکیک دسته: '+ '؛ '.join(f'{k}: {v}' for k,v in sorted(why.items()))+'.']
    n=M['physical'];Q=Au['result']
    text+=['',f"از {n['rows']:,} اجرای شبیه‌سازی (هر سه نقش)، {n['complete']:,} اجرا کامل شد؛ "
             f"ممیزی مستقل {Q['independent_exact_command_holds']:,} فرمان گذشته را از حسگر و تاریخچه بازسازی کرد. "
             f"{Q['d0_identical_ab_cases']:,} گروهِ تأخیر صفر در تمام گام‌های فیزیکی هر سه نقش بیتی یکسان بودند. "
             f"{n['physics_substeps']:,} گام ۲میلی‌ثانیه‌ای شمارش شد. کامل شدن شبیه‌ساز با رسیدن به باند پایان یکی نیست.",'',
             '## حد نتیجه','',
             'این آخرین آزمایشِ این مسیر است. نتیجه فقط دربارهٔ همین مقایسهٔ شبیه‌سازیِ تأخیر ثابتِ معلوم است. '
             'هیچ آموزش، قضاوت جدید دربارهٔ DDPG، آزمونِ تأخیر نامعلوم یا سخت‌افزار و آزمایش R86 در این بسته اجرا نشده است.','']
    (P/'R85-report.fa.md').write_text('\n'.join(text),encoding='utf-8')

def main():
    R.frozen();Q=R.fixture_lock();A=R.dev_lock()
    dev,da,_=R.read_all('dev',replay=False)
    assert da['archives']==A['replay']['archives']
    assert ev.summarize(dev,'dev',A['replay'])==A['summary']
    if A['summary']['development_eligible_for_fresh_test']:
        L=R.test_lock()
        t,ta,_=R.read_all('test')
        M=ev.summarize(t,'test',ta)
        K={'development':A['summary'],'result':M,'test_opened':True,'no_training':True,'no_R86_started':True}
        H={'development':A['replay'],'result':ta,'test_lock_sha256':R.sha(D/'test-lock.json'),'physical_audit_did_not_simulate':True}
        T=(('dev',dev),('test',t))
    else:
        assert not (D/'test-lock.json').exists() and not (D/'test-fits.json').exists()
        assert not any((P/f'R85-test-block-{i:02d}.zip').exists() for i in range(12))
        M=A['summary']
        K={'development':M,'result':M,'test_opened':False,'no_training':True,'no_R86_started':True}
        H={'development':A['replay'],'result':A['replay'],'physical_audit_did_not_simulate':True,
           'sealed_untouched_reason':'registered development gate did not qualify'}
        T=(('dev',dev),)
        R.save(P/'R85-unopened-independent-manifest.json',{'test_fit_or_outcome_accessed':False,'frozen_case_manifest_sha256':R.sha(D/'test-cases.json'),
           'frozen_case_count':len(R.cases('test')),'dev_lock_sha256':R.sha(D/'dev-lock.json'),'physical_test_shards':0,
           'test_shared_fit_present':False,'test_execution_lock_present':False,'preregistered_design_retained':True})
    R.save(D/'R85-summary.json',K);R.save(D/'R85-audit.json',H)
    table(T);figures(M);report(M,H)
    print('R85_FINAL',M['phase'],M['heldout_closed_loop_gate'],M['physical'],M['primary'],len(M['all_guard_failures']),flush=True)
if __name__=='__main__':main()
