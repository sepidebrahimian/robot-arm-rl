"""Reproduce the registered condition test and generate report; no new tracking simulations."""
import csv
from collections import Counter
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import numpy as np
import run_r84 as R
import measure84 as ev

P=R.p; D=R.D
def table(stages):
    with (D/'R84-rollouts.csv').open('w',newline='') as f:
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
    fig,ax=plt.subplots(1,2,figsize=(11.7,5.35),layout='constrained')
    B=M['primary'];names=['Full 4 s','Late 0.30–0.70 s']
    X=np.arange(2);w=.25
    for j,(k,label,color) in enumerate((('original','Original forecast','#406e87'),('carry','Carry DOB in forecast','#16826c'),
                                            ('R65_zero_assumption_context','Zero-assumption R65, context','#a4835d'))):
        data=[B[c][k] for c in ('full','late')]
        bs=ax[0].bar(X+(j-1)*w,data,w,color=color,label=label)
        ax[0].bar_label(bs,fmt='%.2f°',padding=3,fontsize=9)
    ax[0].set_xticks(X,names);ax[0].set_ylabel('Actual elbow tracking RMSE (degrees)')
    ax[0].set_title('Gravity-loaded payload increase at fixed 40 ms',loc='left',weight='semibold',fontsize=11)
    ax[0].legend(loc='upper left',fontsize=8,frameon=False)
    ax[0].set_ylim(0,1.26*max(B[w][k] for w in ('full','late') for k in ('original','carry','R65_zero_assumption_context')))
    for j,(win,c) in enumerate((('full','#4b85a1'),('late','#187d66'))):
        T=[e[f'{win}_gain'] for e in M['primary_route_table']]
        ax[1].scatter(T,[j+.10*((i%3)-1) for i in range(len(T))],s=39,color=c,alpha=.72,zorder=3)
        v=B[win]['paired_improvement_deg'];lo,hi=B[win]['paired_route_97p5']
        ax[1].errorbar(v,j,xerr=[[max(0,v-lo)],[max(0,hi-v)]],color='#233341',lw=1.6,fmt='D',ms=6,capsize=4,zorder=4)
    ax[1].axvline(0,color='#87929e',lw=1)
    ax[1].axvline(ev.MIN_ABS,color='#98743a',lw=1.3,ls='--',label='Absolute minimum')
    ax[1].set_yticks([0.,1.],names);ax[1].set_ylim(-.35,1.35)
    ax[1].set_xlabel('Original minus carried RMSE (°; positive is better)')
    ax[1].set_title('Paired tracking differences by independent route',loc='left',weight='semibold',fontsize=11)
    ax[1].legend(loc='lower right',fontsize=8,frameon=False)
    ax[0].grid(axis='y',alpha=.14);ax[1].grid(axis='x',alpha=.14)
    for a in ax:a.spines[['top','right']].set_visible(False)
    stage='Independent test' if M['phase']=='test' else 'Development only; independent test unopened'
    fig.suptitle(f'R84  |  One-factor closed-loop tracking • {stage}',x=.04,ha='left',fontsize=15,weight='semibold',color='#17354b')
    fig.supxlabel('Known constant delay and original 20/8 N·m caps; no policy training or unknown-delay claim.',fontsize=10,color='#3a5668')
    for ext in ('svg','png'):fig.savefig(D/f'R84-tracking.{ext}',dpi=180,facecolor='white')
    plt.close(fig)

def report(M,dev,Au):
    g=bool(M['heldout_closed_loop_gate'])
    h=M['phase']=='test'
    status='آزمون مستقلِ شبیه‌سازی، معیارهای ثبت‌شدهٔ این یک تغییر را پاس کرد.' if g else (
        'در آزمون مستقل، شرط‌های ثبت‌شدهٔ این تغییر کامل پاس نشد.' if h else
        'قیدهای توسعه اجازهٔ بازکردن آزمون مستقل را ندادند؛ آزمون مستقل اجرا نشد.')
    P0=M['primary']
    text=['# R84 | اضافه‌کردن اثر اغتشاش به پیش‌بینیِ داخل کنترل‌کننده','',f'**{status}**','',
     'در R83 تنها خطای پیش‌بینی بهتر شد. در R84 برای اولین بار، اجازه دادیم همین پیش‌بینیِ اصلاح‌شده در محاسبهٔ فرمان دخالت کند. '
     'خود ناظر، ضرایب، حسگر، صف، پیش‌نگری مرجع و سقف‌های گشتاور هیچ تغییری نکردند. تأخیر ثابت بود و هر دو بازوی اصلی مقدار درستش را می‌دانستند. '
     'رویکرد مرجع R65 که تأخیر را صفر فرض می‌کند فقط برای درک اندازهٔ اثر در همان محیط دوباره اجرا شد.','',
     '## نخست: خطای واقعی ردگیری، نه خطای پیش‌بینی','',
     'در نزدیک‌به‌بارِ گرانشی، هنگام افزایش بار نوک بازو و با تأخیر ثابت ۴۰ میلی‌ثانیه:','',
     '| بازهٔ سنجش آرنج | کنترل قبلی | کنترل با پیش‌بینی اصلاح‌شده | R65، فقط شاهد | بهبودِ جفت‌شده و بازهٔ ۹۷٫۵٪ مسیر |',
     '|---|---:|---:|---:|---:|']
    for w,title in (('full','کل اجرا'),('late','۰٫۳۰ تا ۰٫۷۰ ثانیه بعد از تغییر بار')):
        z=P0[w];lo,hi=z['paired_route_97p5'];frac=z['relative_improvement']
        text.append(f"| {title} | {z['original']:.3f}° | {z['carry']:.3f}° | {z['R65_zero_assumption_context']:.3f}° | "
                    f"{z['paired_improvement_deg']:+.3f}° [{lo:+.3f}، {hi:+.3f}] ({100*frac:+.1f}٪) |")
    text+=['',f"تعداد مسیر با بهبود هم‌زمان در هر دو بازه: {M['positive_primary_routes_both_windows']}/{M['independent_primary_route_count']}. "
             'تمام بازه‌ها از روی مسیر مستقل‌اند، نه از روی تعداد بسیار بیشتر نمونه‌های زمانی.','',
             '## دوم: کاهش بار، شاهدها و قیمت تغییر','',
             f"رد قیدهای ثبت‌شده: {len(M['all_guard_failures'])}؛ از این میان "
             f"{len(M['unloading_non_reversal_guard_failures'])} ردِ قیدِ ردگیری در کاهش بار؛ "
             'شامِ بار ثابت و تغییر مستقل اصطکاک با همان گروه آغاز جدا ثبت شدند. قبول سقفِ عدم‌بدترشدن در کاهش بار، '
             'به‌تنهایی به معنای اثباتِ بهبود برای کاهش بار نیست. جداول هر دو مفصل، صدک ۹۵، نوسان و نرخ تغییر فرمان، تلاش، '
             'سقف گشتاور، سرعت و باند پایانی را جدا نشان می‌دهند. مربع گشتاورِ انتگرال‌گرفته‌شده معیار تلاش است، نه انرژی.']
    if M['all_guard_failures']:
        why=Counter(x['rule'].split(':')[0] for x in M['all_guard_failures'])
        text+=['','شکست‌ها به تفکیک دسته: '+ '؛ '.join(f'{k}: {v}' for k,v in sorted(why.items()))+'.']
    n=M['physical'];Q=Au['result']
    text+=['',f"از {n['rows']:,} اجرای فیزیکیِ شبیه‌سازی (شامل شاهد زمینه‌ای)، {n['complete']:,} اجرا کامل شد. "
             f"ممیزی مستقل {Q['independent_exact_command_holds']:,} فرمان گذشته را از حسگر و تاریخچه بازسازی کرد؛ "
             f"{Q['d0_identical_ab_cases']:,} جفت با تأخیر صفر در تمام گام‌های فیزیکی بیتی یکسان بودند. "
             f"{n['physics_substeps']:,} گام ۲میلی‌ثانیه‌ای شمارش شد. کامل شدن شبیه‌ساز با رسیدن به باند پایان یکی نیست.",'',
             '## حدود نتیجه','',
             'نتیجه فقط برای بازوی شبیه‌سازی و مقایسهٔ جفت‌شدهٔ تأخیر ثابتِ معلوم معتبر است. کنترل‌گر یادگیری تقویتی، حالت تأخیر نامعلوم، '
             'بازوی واقعی یا مرحلهٔ R85 در این کار اجرا نشده است.','']
    (P/'R84-report.fa.md').write_text('\n'.join(text),encoding='utf-8')

def main():
    R.frozen();Q=R.fixture_lock();A=R.dev_lock()
    dev,da,_=R.read_all('dev',replay=False)
    assert da['archives']==A['replay']['archives']
    assert ev.summarize(dev,'dev',A['replay'])==A['summary']
    if A['summary']['development_eligible_for_fresh_test']:
        L=R.test_lock()
        t,ta,_=R.read_all('test')
        M=ev.summarize(t,'test',ta)
        K={'development':A['summary'],'result':M,'test_opened':True,'no_training':True,'no_R85_started':True}
        H={'development':A['replay'],'result':ta,'test_lock_sha256':R.sha(D/'test-lock.json'),'physical_audit_did_not_simulate':True}
        T=(('dev',dev),('test',t))
    else:
        assert not (D/'test-lock.json').exists() and not (D/'test-fits.json').exists()
        assert not any((P/f'R84-test-block-{i:02d}.zip').exists() for i in range(12))
        M=A['summary']
        K={'development':M,'result':M,'test_opened':False,'no_training':True,'no_R85_started':True}
        H={'development':A['replay'],'result':A['replay'],'physical_audit_did_not_simulate':True,
           'sealed_untouched_reason':'registered development gate did not qualify'}
        T=(('dev',dev),)
    R.save(D/'R84-summary.json',K);R.save(D/'R84-audit.json',H)
    table(T);figures(M);report(M,A['summary'],H)
    print('R84_FINAL',M['phase'],M['heldout_closed_loop_gate'],M['physical'],M['primary'],len(M['all_guard_failures']),flush=True)
if __name__=='__main__':main()
