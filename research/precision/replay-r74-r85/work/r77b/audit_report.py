"""R77b independent archive/metric verification. No fitting and no simulation."""
from collections import defaultdict
import csv
from io import BytesIO
from zipfile import ZipFile
import numpy as np
from experiment import (D,P,SEEDS,COLUMNS,HORIZON,MARGINS,INCUMBENT,READY,PROBE_GAIN,WIDTH,
                        SC_SAMPLE,collected,load,save,sha,bundle,open_lock,frozen,policy_score,a)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LIMIT=np.asarray([20.,8.])

def exact_metrics(v,c,r):
    n=len(v); qt=np.rad2deg(v[:,1:3])
    t=v[:,0]-c['event_step']*.02
    u=v[:,7:9];dob=v[:,9:11];g=v[:,11];sig=v[:,12];util=v[:,13];cb=v[:,14];beta=v[:,15];dt=v[:,16]
    assert np.isfinite(v[:,[*range(13),15,16]]).all() and np.all(dt>0.) and np.all(np.diff(v[:,0])>0.)
    assert not r['complete'] or (n==200 and abs(v[-1,0]-4.)<1e-8)
    np.testing.assert_allclose(np.sqrt(np.mean(qt**2,axis=0)),r['rmse'],atol=2e-12,rtol=0.)
    idx=(t>1.+1e-9)&(t<=2.4+1e-9)
    if idx.any():
        np.testing.assert_allclose(np.sqrt(np.mean(qt[idx]**2,axis=0)),r['late'],atol=2e-12,rtol=0.)
    else:assert r['late'] is None
    latest=(t>=2.2-1e-10)&(t<=2.4+1e-10)
    finish=v[:,0]>=3.80-1e-10
    assert (latest.sum()==11 and np.max(np.abs(qt[latest]))<=.75+1e-12)==r['sustained']
    assert (finish.sum()==11 and np.max(np.abs(qt[finish]))<=.75+1e-12)==r['finish_band']
    assert np.all(abs(u)<=LIMIT+1e-12)
    np.testing.assert_array_equal(np.mean(abs(u)>=.99*LIMIT,axis=0),r['near_motor'])
    np.testing.assert_allclose(np.sum(dt[:,None]*u**2,axis=0),r['motor_effort'],atol=2e-10,rtol=0.)
    np.testing.assert_allclose(np.sum(dt[:,None]*(u-dob)**2,axis=0),r['residual_energy'],atol=2e-12,rtol=0.)
    assert np.all(u[g==0.]==dob[g==0.])
    if r['mode']=='utility':
        x=np.clip((util-r['setting'])/WIDTH,0.,1.)
        np.testing.assert_allclose(g[READY:],PROBE_GAIN*x[READY:]**2*(3.-2.*x[READY:]),rtol=0.,atol=2e-15)
        assert np.all(g[:READY]==0.) and np.isnan(util[:READY]).all() and np.isnan(cb[:READY]).all()
        assert np.isfinite(util[READY:]).all() and np.isfinite(cb[READY:]).all()
        np.testing.assert_array_equal(cb[READY:]*g[READY:],beta[READY:])
    else:
        assert np.isnan(util).all() and np.isnan(cb).all()
        if r['mode']=='inc':
            x=np.clip((sig-INCUMBENT)/.20,0.,1.)
            np.testing.assert_allclose(g,x*x*(3.-2.*x),rtol=0.,atol=2e-15)
        else:assert np.all(g==r['setting'])
    assert r['gate_mean']==float(np.mean(g)) and r['nonzero_duty']==float(np.mean(g>0.))
    return int(np.sum(g==0.))

def audit(phase):
    nroll=0;nphys=0;noact=0; archives=[]; seen=set();coverage=defaultdict(set);plan={r['id']:r for r in load(D/f'{phase}-cases.json')}
    for block in range(4):
        p=P/f'R77B-{phase}-block-{block}.zip'
        with ZipFile(p) as z:
            assert z.testzip() is None
            assert z.read('run/frozen.json')==(D/'frozen.json').read_bytes()
            if phase=='test':assert z.read('run/test-lock.json')==(D/'test-lock.json').read_bytes()
            B=__import__('json').loads(z.read(f'run/{phase}-{block}.json'))
            R=B['rows']
            if phase=='probe':
                V=defaultdict(list); raw_decisions=0
                for r in R:
                    cid,k,s=r['case_id'],r['source_k'],r['seed']
                    assert cid in plan and k in SC_SAMPLE and s in SEEDS and (cid,k,s) not in seen
                    seen.add((cid,k,s))
                    q0=np.asarray(r['true_zero_path_deg']);q1=np.asarray(r['true_pulse_path_deg'])
                    V[cid,k].append(q0)
                    assert (len(q0)==len(q1)==HORIZON)==r['valid']
                    if r['valid']:
                        diff=float(np.sqrt(np.mean(q0*q0))-np.sqrt(np.mean(q1*q1)))
                        assert abs(diff-r['true_utility_deg'])<1e-13
                    else:assert r['true_utility_deg'] is None
                    raw_decisions+=len(q1)
                    if r['candidate_beta']==0.:assert np.array_equal(q0,q1)
                for k,values in V.items():
                    assert len(values)==5 and all(np.array_equal(values[0],x) for x in values[1:])
                    raw_decisions+=len(values[0])
                raw_decisions+=200*len({k[0] for k in V})
            else:
                ct=36 if phase=='cal' else 26
                assert B['trace_columns']==list(COLUMNS) and len(R)==16*ct
                with np.load(BytesIO(z.read(f'run/{phase}-{block}-traces.npz')),allow_pickle=False) as t:
                    A,arms,scs=t['steps'],t['arms'],t['case_ids']
                assert A.shape==(16*ct,200,len(COLUMNS))
                raw_decisions=0
                for v,r,arm,cid in zip(A,R,arms,scs,strict=True):
                    assert arm==r['arm'] and cid==r['case_id'] and (cid,arm) not in seen
                    seen.add((cid,arm));coverage[cid].add(arm)
                    n=r['steps']
                    assert n>0 and np.isnan(v[n:]).all()
                    noact+=exact_metrics(v[:n],plan[cid],r)
                    raw_decisions+=n;nroll+=1
                assert len(seen)==(block+1)*16*ct
            assert raw_decisions==B['physical_decisions_including_probe_source_and_paired_branches']
            nphys+=raw_decisions
        archives.append({'file':p.name,'sha256':sha(p),'bytes':p.stat().st_size})
    if phase=='probe':assert len(seen)==64*len(SC_SAMPLE)*len(SEEDS)
    else:assert len(coverage)==len(plan) and len({frozenset(x) for x in coverage.values()})==1
    return {'physical_steps':nphys,'rollouts':nroll,'probe_pairs':len(seen) if phase=='probe' else 0,
        'exact_DOB_zero_residual_steps':noact,'checked_shards':archives}

def result():
    frozen()
    F=load(D/'probe-summary.json');S=load(D/'selection.json');Q=load(D/'dose-summary.json')
    P_a,C_a=audit('probe'),audit('cal')
    assert P_a['physical_steps']==F['source_and_branch_physical_decisions']
    assert C_a['physical_steps']==S['cal_physical_decisions'] and C_a['rollouts']==S['cal_rows']
    test=bool(Q['holdout_eligible'])
    assert test==(D/'test-lock.json').exists()
    if test:open_lock();H=audit('test')
    else:
        assert not (D/'test-fits.json').exists() and not list(P.glob('R77B-test-block-*.zip'))
        H=None
    audit_data={'probe':P_a,'cal':C_a,'test':H,'new_simulation_runs_in_audit':0,'locked_test_was_checked':test}
    save(D/'R77B-audit.json',audit_data)
    mats=[('cal',load(D/'cal-arms.json'))]
    if test:
        num,_=collected('test');mats.append(('test',a.summarize_arms(num)))
    m=S['diagnostic_margin_deg']
    R=[]
    for phase,arms in mats:
        for i,k in enumerate(SEEDS):
            r=policy_score(arms,f'u-{m:.3f}-{k}',k)
            U=arms[f'u-{m:.3f}-{k}'];q=Q['rows'][i]
            sta=q['groups'] if phase=='cal' else arms[f'static-{k}']
            er=abs(sta['all']['residual_energy']-U['all']['residual_energy'])/max(U['all']['residual_energy'],1e-8)
            dosed=bool(q['match'] and er<=.10 and U['all']['residual_energy']>1e-8)
            group={}
            for name in ('sham0','shamL','changed','rest','moving'):
                get=lambda mode:arms[mode][name]['late'][1]
                group[name]={'dob':get('dob'),'always':get(f'on-{k}'),'half':get(f'half-{k}'),
                    'incumbent':get(f'inc-{k}'),'utility':U[name]['late'][1],'static':sta[name]['late'][1],
                    'utility_minus_static':U[name]['late'][1]-sta[name]['late'][1],
                    'utility_duty':U[name]['nonzero_duty']}
            R.append({'phase':phase,'metrics':r,'groups_deg':group,'dose_relative_gap':er,'dose_match':dosed})
    final=[r for r in R if r['phase']=='test']
    passed=bool(test and all(r['metrics']['eligibility_pass'] for r in final))
    timing=bool(passed and all(r['dose_match'] and all(r['groups_deg'][k]['utility_minus_static']<=.025 for k in ('sham0','shamL','changed')) for r in final)
          and all(np.mean([r['groups_deg'][k]['utility_minus_static'] for r in final])<=-.015 for k in ('sham0','shamL')))
    out={'probe':F,'calibration':S,'dose_matches':Q['matches'],'dose_fits':Q['fit_trials'],'comparators':R,
         'tested_holdout':test,'passed_holdout':passed,'heldout_timing_supported':timing,
         'chosen_or_diagnostic_margin_deg':m,'test':H,'audit':audit_data}
    save(D/'R77B-summary.json',out)
    with (D/'R77B-strata.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['phase','arm','plant','noise','timing','cases','completed','late_RMSE_J1_deg','late_RMSE_J2_deg',
                         'full_RMSE_J1_deg','full_RMSE_J2_deg','sustained_fraction','finish_fraction','motor_energy_J1_Nm2_s',
                         'motor_energy_J2_Nm2_s','motor_99sat_fraction_J1','motor_99sat_fraction_J2','residual_energy_Nm2_s','gate_nonzero_duty'])
        for phase,_ in mats:
            rows,_=collected(phase)
            strata=defaultdict(list)
            for x in rows:strata[x['arm'],x['plant'],x['noise'],x['tier']].append(x)
            for key,rows in sorted(strata.items()):
                j=a.summarize(rows)
                writer.writerow([phase,*key,j['n'],j['complete'],*j['late'],*j['full'],j['sustained'],j['finish'],
                                 *j['motor_effort'],*j['near_motor'],j['residual_energy'],j['nonzero_duty']])
    chart(out)
    render_report(out)
    parts=[P/f for f in ('PROTOCOL.md','REPLAY.md','model_utility.py','experiment.py','audit_report.py','requirements.txt',
         'R77B-report.fa.md','R77B-preflight.zip','R77B-probe-falsifier.zip','R77B-cal-decision.zip','R77B-eligibility.zip')]
    parts+=[D/f for f in ('R77B-summary.json','R77B-audit.json','R77B-strata.csv','R77B-figure.png','R77B-figure.svg','split-audit.json','frozen.json')]
    parts+=sorted(P.glob('R77B-probe-block-*.zip'))+sorted(P.glob('R77B-cal-block-*.zip'))+sorted(P.glob('R77B-dose-*.zip'))
    if test:parts += [P/'R77B-test-locked.zip',*sorted(P.glob('R77B-test-block-*.zip'))]
    bundle(P/'R77B-results-audited.zip',[(f,str(f.relative_to(P))) for f in parts])
    print('FINAL',{'cal':S['cal_completed'],'probe_rows':F['candidate_pairs'],'eligible':test,'passed_holdout':passed,
        'heldout_timing_supported':timing,'physical_core':C_a['physical_steps'],'dose_matches':Q['matches']},flush=True)

def chart(x):
    pp=x['probe']['rows'];cs=x['calibration']['candidates']
    tag='test' if x['tested_holdout'] else 'cal'
    cc=[r for r in x['comparators'] if r['phase']==tag]
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(1,3,figsize=(15.4,4.35),layout='constrained')
    ids=[str(v['seed']) for v in pp];X=np.arange(5)
    mins=[100*v['sign_balanced_accuracy'] if v['sign_balanced_accuracy'] is not None else np.nan for v in pp]
    lift=[100*v['precision_lift'] if v['precision_lift'] is not None else np.nan for v in pp]
    ax[0].plot(X,mins,'o-',color='#276E91',label='Balanced sign accuracy (%)')
    rr=ax[0].twinx();rr.bar(X,lift,.38,color='#C47539',alpha=.47,label='Lift vs |error| (pp)')
    ax[0].axhline(55,ls='--',color='#276E91',alpha=.58,lw=1)
    rr.axhline(3,ls=':',color='#A25524',alpha=.8,lw=1)
    ax[0].set(xticks=X,xticklabels=ids,xlabel='Old actor seed',ylabel='Balanced sign accuracy (%)',title='A  |  Offline pulse falsifier')
    rr.set_ylabel('Lift at equal coverage (pp)',color='#A25524')
    ax[0].legend(frameon=False,loc='upper left',fontsize=8)
    M=np.arange(len(cs))
    for j,key,label,color in [(-1,'guards','Physical guards','#276E91'),(0,'benefit','Elbow benefit','#C47539'),(1,'passing','All + incumbent','#247853')]:
        ax[1].bar(M+j*.25,[k[key] for k in cs],.23,label=label,color=color)
    ax[1].set(xticks=M,xticklabels=[f"{r['margin_deg']:.3f}" for r in cs],yticks=range(6),ylim=(0,5.75),
              xlabel='Fixed utility margin (deg)',ylabel='Seed count out of five',title='B  |  Policy guard and gain')
    ax[1].legend(frameon=False,loc='upper right',fontsize=8)
    groups=('sham0','shamL','changed');tx=np.arange(3)
    for j,(k,label,color) in enumerate([('dob','Exact DOB','#536777'),('always','Always-on','#AA5353'),
            ('incumbent','R77a','#8667A2'),('utility','Utility','#247853'),('static','Matched-dose attempt','#C47539')]):
        v=[np.mean([r['groups_deg'][p][k] for r in cc]) for p in groups]
        ax[2].bar(tx+(j-2)*.15,v,.14,label=label,color=color)
    ax[2].set(xticks=tx,xticklabels=['No load','Loaded sham','Changed'],ylabel='Late elbow RMSE (deg)',
        title=f"C  |  {'Locked test' if tag=='test' else 'Calibration'} (margin {x['chosen_or_diagnostic_margin_deg']:.3f}°)")
    ax[2].legend(frameon=False,fontsize=8)
    fig.suptitle('R77b  |  Is this small signed residual useful?',fontsize=15)
    for ext in ('png','svg'):fig.savefig(D/f'R77B-figure.{ext}',dpi=180)
    plt.close(fig)

def fmt(x,n=3):return 'ناموجود' if x is None else f'{float(x):.{n}f}'

def render_report(x):
    f=x['probe'];s=x['calibration'];tests=x['tested_holdout'];stage='test' if tests else 'cal'
    scores=[r for r in x['comparators'] if r['phase']==stage]
    pp=sum(v['pass'] for v in f['rows'])
    q=[]
    q+=['# R77b | آیا یک اصلاح کوچک و جهت‌دار واقعاً به آرنج کمک می‌کند؟','']
    if tests:
        q+=[f"**آزمون مستقلِ قفل‌شده اجرا شد.** پذیرش همهٔ بذرها: {'بله' if x['passed_holdout'] else 'خیر'}؛ شاهد مزیت زمان‌بندی با بودجهٔ همسان: {'بله، طبق معیار ثبت‌شده' if x['heldout_timing_supported'] else 'تأیید نشد'}.",'']
    else:
        q+=['**آزمون مستقل عمداً باز نشد.** شرایط از پیش تعیین‌شده برای ورود به آن برقرار نشدند. هیچ حالت تازه‌ای برای کنترل اصلی جایگزین نشد.','']
    q+=['## هدف و روش','',
        'بزرگی خطای آرنج، به تنهایی، نشان نمی‌دهد جهت پیشنهادی اصلاح درست است. در این آزمایش، هر یک از پنج سیاستِ از قبل آموزش‌دیدهٔ R70 همان اصلاح مجاز نگاشت R71 را پیشنهاد می‌دهد. مدل با داده‌های حسگر تا همین لحظه و برآورد موجود، دو حالتِ «ناظر بدون اصلاح» و «نصف اصلاحِ مجاز فقط برای یک گام» را برای ۰٫۱ ثانیه مقایسه می‌کند. در چهار گام بعدِ پیش‌بینی، هر دو شاخه به ناظر برمی‌گردند. اگر خطای برآوردی در حالت دوم کمتر نباشد، اصلاح اعمال نمی‌شود. پژوهش از نوع شبیه‌سازی است: وزن‌ها، سقف گشتاور، کنترل‌گر پایه و ناظر تغییر نکردند.','',
        'سه مجموعهٔ جدا با مسیرها و نوارهای نویز تازه در نظر گرفته شد: محکِ پیش‌بینی، کالیبراسیونِ حلقه‌بسته و آزمون قفل‌شده؛ هر یک ۶۴ سناریو (۳۲ گروهِ جفتِ زمان رخداد). عددهای این جدول‌ها به تعداد تکرار فیزیکیِ مستقل تعبیر نشوند؛ روش‌ها و بذرها روی سناریوهای همسان اجرا شدند.','',
        '## ۱. محک پیش‌بینی روی حالت‌های مشترکِ ناظر','',
        f"جهت و منفعت تخمینی را در {f['candidate_pairs']:,} جفت پیشنهاد سنجیدیم. عدد واقعی از دو شاخهٔ آفلاین شبیه‌ساز با حالت آغازین و نویز یکسان به دست آمد؛ هیچ عدد واقعی وارد تصمیم یا تنظیم روش نشد. با تعریف کمک/آسیب روشن به فاصلهٔ بیشتر از ۰٫۰۰۵°، **{pp} از ۵ بذر** هر سه شرط پیش‌بینی را گذراندند. درصد «کمک روشن» با رتبه‌بندی صرفاً براساس بزرگی خطا و تعداد مداخلهٔ برابر مقایسه شده است.",'',
        '| بذر | نمونهٔ کمک / آسیب روشن | صحتِ متوازن جهت | بهبودِ درصد کمک نسبت به بزرگی خطا | میانگین منفعت واقعی وقتی برآورد مثبت بود (°) | قبول |',
        '|---:|:---:|---:|---:|---:|:---:|']
    for z in f['rows']:
        q.append(f"| {z['seed']} | {z['help_class']} / {z['harm_class']} | {fmt(100*z['sign_balanced_accuracy'] if z['sign_balanced_accuracy'] is not None else None,1)}% | {fmt(100*z['precision_lift'] if z['precision_lift'] is not None else None,1)} واحد درصد | {fmt(z['positive_mean_true_deg'])} | {'بله' if z['pass'] else 'خیر'} |")
    q+=['','## ۲. اجرای حلقه‌بسته روی مسیرهای جدا','',
        f"کالیبراسیون: **{s['cal_completed']:,} از {s['cal_rows']:,} اجرا کامل** (۳۶ روش برای هر سناریو). قیود برای تک‌تک بذرها بررسی شد: تکمیل، خطای شانه، تلاش گشتاور، دو شاهد بی‌بار و باردارِ بدون تغییر، حداقل سود آرنج نسبت به DOB و از دست ندادن بیش از ۰٫۰۲۵ درجه نسبت به R77a در گروه تغییر.",'',
        '| حاشیهٔ سود برآوردی (°) | گذر از قیود فیزیکی | سود کافی آرنج | نزدیک به R77a | گذر از همه | میانهٔ سود نسبت به DOB (°) |',
        '|---:|---:|---:|---:|---:|---:|']
    for y in s['candidates']:
        q.append(f"| {fmt(y['margin_deg'])} | {y['guards']}/5 | {y['benefit']}/5 | {y['incumbent']}/5 | {y['passing']}/5 | {fmt(y['median_gain_deg'])} |")
    q+=['',f"تطبیق بودجهٔ اصلاحِ ثابت، با تلورانس ۱۰٪ و بدون استفاده از خطای دنبال‌کردن، در **{x['dose_matches']} از ۵ بذر** حاصل شد. این بودجه انرژی مربعیِ اختلاف گشتاور با DOB در همان وضعیت است و با تلاش کل موتور یکی نیست. "
        +('حاشیهٔ ۰٫۰۰۵° در صورت رد همه گزینه‌ها فقط مقایسهٔ تشخیصیِ از پیش ثبت‌شده است.' if not s['chosen'] else 'انتخاب حاشیه پیش از هر اجرای آزمون مستقل مشخص شد.'),'',
        '| گروه | DOB دقیق (°) | همیشه روشن (°) | نصفِ ثابت (°) | R77a (°) | گیت سود (°) | تلاش برای بودجهٔ همسان (°) |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for k,title in [('sham0','شاهد بی‌بار'),('shamL','شاهد باردار'),('changed','سناریوی تغییر'),('rest','تغییر در مکث'),('moving','تغییر در حرکت')]:
        q.append('| '+title+' | '+' | '.join(fmt(np.mean([r['groups_deg'][k][col] for r in scores])) for col in ('dob','always','half','incumbent','utility','static'))+' |')
    q+=['',f"اعداد بالا میانگین پنج بذر در {'آزمون قفل‌شده' if tests else 'کالیبراسیون'} و مربوط به حاشیهٔ {fmt(x['chosen_or_diagnostic_margin_deg'])}° هستند. وجود بودجهٔ یکسانِ نامعتبر برای هر بذر صریحاً در خروجی ثبت شده؛ این میانگین‌ها به‌خودی‌خود مزیت علّی زمان‌بندی را ثابت نمی‌کنند.",'',
        '## ۳. ممیزی و محدودیت','',
        f"ممیزی مستقل از روی فایل خام، امتیازهای حلقه‌بسته را از {x['audit']['cal']['physical_steps']:,} تصمیم کالیبراسیون و "
        f"{x['audit']['probe']['physical_steps']:,} تصمیم محاسبه‌شده در شاخه‌های محک با جریان مبنا بازسازی کرد. حالت‌های خاموش از نظر گشتاور با DOB همان وضعیت دقیقاً برابر بودند. مقادیر بزرگِ خطا، علائم نویز و نوع رخداد فقط در تحلیل دیده شدند، نه توسط تصمیم‌گیر. نتیجه فقط به این افق کوتاه، تقریب مدل و بازوی شبیه‌سازی‌شده مربوط است؛ نمی‌توان آن را به سخت‌افزار، برتری کلی DDPG، یا پایداری تعمیم داد.",'']
    if not tests:
        missing=[]
        if not s['probe_all_five_pass']:missing.append('محک پیش‌بینی برای هر پنج بذر قبول نشد')
        if not s['chosen']:missing.append('هیچ حاشیه‌ای همهٔ قیود حلقه‌بسته و معیار حفظ کارایی R77a را پاس نکرد')
        if x['dose_matches']!=5:missing.append('تطابق بودجه در هر پنج بذر برقرار نشد')
        q+=['دلیل باز نشدن آزمون: '+ '؛ '.join(missing)+'.','']
    q+=['فایل همراه R77B-figure.png نتایج را نشان می‌دهد. R77B-strata.csv نتیجه‌ها را به تفکیک زمینه، نویز و زمان آزمون و بستهٔ ZIP همهٔ داده‌های ممیزی‌شده و دستور بازپخش را نگه می‌دارد.','']
    (P/'R77B-report.fa.md').write_text('\n'.join(q),encoding='utf-8')

if __name__=='__main__':result()
