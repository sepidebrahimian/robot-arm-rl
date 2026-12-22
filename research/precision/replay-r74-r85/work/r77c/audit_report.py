"""R77c independent raw audit and paper-facing figures; no simulation or fitting."""
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from statistics import mean
from zipfile import ZipFile
import csv
import json
import numpy as np
from experiment import (D,P,SEEDS,COLUMNS,CLASSES,REGIMES,NOISE,TIMING,KIND,PHASE_BLOCKS,INC,MARGIN,ENERGY_TOL,
                        LIMIT,CAP,a,rb,load,save,sha,bundle,open_lock,frozen,schema)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

def metrics(v,r,c,L):
    ms=v[:,:17]
    ord=v[:,19]
    n=len(ms)
    assert np.isfinite(ms[:,[*range(13),16]]).all() and np.array_equal(ord,np.arange(n))
    t=ms[:,0]-c['event_step']*.02;qt=np.rad2deg(ms[:,1:3])
    assert not r['complete'] or (n==200 and abs(ms[-1,0]-4.)<1e-8)
    np.testing.assert_allclose(np.sqrt(np.mean(qt**2,axis=0)),r['rmse'],atol=2e-12,rtol=0.)
    late=(t>1.+1e-9)&(t<=2.4+1e-9)
    if late.any():np.testing.assert_allclose(np.sqrt(np.mean(qt[late]**2,axis=0)),r['late'],atol=2e-12,rtol=0.)
    else:assert r['late'] is None
    tail=(t>=2.2-1e-10)&(t<=2.4+1e-10);finish=ms[:,0]>=3.80-1e-10
    assert (tail.sum()==11 and np.max(np.abs(qt[tail]))<=.75+1e-12)==r['sustained']
    assert (finish.sum()==11 and np.max(np.abs(qt[finish]))<=.75+1e-12)==r['finish_band']
    u=ms[:,7:9];dob=ms[:,9:11];g=ms[:,11];s=ms[:,12];util=ms[:,13];cb=ms[:,14];beta=ms[:,15];dt=ms[:,16]
    assert np.all(np.abs(u)<=LIMIT+1e-12) and np.all(dt>0.) and np.all(np.diff(ms[:,0])>0.)
    np.testing.assert_allclose(np.sum(dt[:,None]*u**2,axis=0),r['motor_effort'],atol=2e-10,rtol=0.)
    np.testing.assert_allclose(np.sum(dt[:,None]*(u-dob)**2,axis=0),r['residual_energy'],atol=2e-12,rtol=0.)
    np.testing.assert_array_equal(np.mean(abs(u)>=.99*LIMIT,axis=0),r['near_motor'])
    m=r['mode'];no=0
    if m in ('r68','adaptive'):
        assert np.isfinite(v[:,17:19]).all() and np.all(np.abs(v[:,17:19])<=CAP+1e-12)
        assert np.isnan(ms[:,13:16]).all()
        if m=='adaptive':assert np.all(v[:,17:19]==0.) and np.all(g==0.)
        else:assert np.isin(g,[0.,.25,.5,.75,1.]).all() and np.all(u[g==0.]==dob[g==0.]);no=int(np.sum(g==0.))
    else:
        assert np.isnan(v[:,17:19]).all() and np.isfinite(beta).all()
        assert np.all(u[g==0.]==dob[g==0.]);no=int(np.sum(g==0.))
        if m=='utility':
            assert np.all(g[:rb.READY]==0.) and np.isnan(util[:rb.READY]).all() and np.isnan(cb[:rb.READY]).all()
            assert r['setting']==MARGIN and np.isfinite(util[rb.READY:]).all()
            x=np.clip(util[rb.READY:]/rb.WIDTH,0.,1.)
            np.testing.assert_allclose(rb.PROBE_GAIN*x*x*(3.-2*x),g[rb.READY:],rtol=0,atol=2e-15)
            np.testing.assert_array_equal(cb[rb.READY:]*g[rb.READY:],beta[rb.READY:])
        elif m=='inc':
            x=np.clip((s-INC)/.20,0.,1.)
            np.testing.assert_allclose(g,x*x*(3.-2*x),rtol=0,atol=2e-15)
        else:
            assert np.all(g==r['setting'])
            if m=='static':assert r['setting']==L['gain'][str(r['seed'])]
    assert r['nonzero_duty']==float(np.mean(g>0.))
    return no

def extract(phase):
    L=open_lock()
    cases={r['id']:r for r in load(D/f'{phase}-cases.json')}
    R=[];seen=set();ph=0;no=0;files=[]
    count=len(schema(phase))
    for k in range(PHASE_BLOCKS[phase]):
        p=P/f'R77C-{phase}-block-{k}.zip'
        with ZipFile(p) as z:
            assert z.testzip() is None
            assert z.read('run/frozen.json')==(D/'frozen.json').read_bytes()
            if phase=='test':assert z.read('run/test-lock.json')==(D/'test-lock.json').read_bytes()
            B=json.loads(z.read(f'run/{phase}-{k}.json'))
            with np.load(BytesIO(z.read(f'run/{phase}-{k}-traces.npz')),allow_pickle=False) as t:
                arr,arms,ids=t['steps'],t['arms'],t['case_ids']
            assert arr.shape==(16*count,200,len(COLUMNS)) and B['trace_columns']==list(COLUMNS)
            out=B['rows'];nphys=0
            for v,arm,cid,r in zip(arr,arms,ids,out,strict=True):
                assert arm==r['arm'] and cid==r['case_id'] and (cid,arm) not in seen
                c=cases[cid]
                assert r['regime']==c['regime'] and r['route_kind']==c['route']['kind']
                seen.add((cid,arm))
                n=r['steps']
                assert n>0 and np.isnan(v[n:]).all()
                no+=metrics(v[:n],r,c,L);nphys+=n
            assert nphys==B['physical_decisions']
            R.extend(out);ph+=nphys
        files.append({'file':p.name,'sha256':sha(p),'bytes':p.stat().st_size})
    assert len(R)==len(cases)*count==len(seen)
    return R,{'rollouts':len(R),'complete':sum(x['complete'] for x in R),'physical_decisions':ph,
              'exact_DOB_zero_residual_steps':no,'shards':files}

def table(arms,s):
    U=arms[f'u-{s}'];B=arms['dob'];C=arms[f'inc-{s}'];R=arms['r68'];S=arms[f'static-{s}'];A=arms['adaptive']
    q=a.evaluate(arms,f'u-{s}',s)
    q['incumbent_gap_deg']=U['changed']['late'][1]-C['changed']['late'][1]
    q['R77a_noninferiority']=q['incumbent_gap_deg']<=.025
    q['confirmation_pass']=q['pass'] and q['R77a_noninferiority']
    gap_r68=R['changed']['late'][1]-U['changed']['late'][1]
    guards={f'{k}-late-J1':U[k]['late'][0]<=R[k]['late'][0]+.10 for k in ('rest','moving','sham0','shamL')}
    guards|={f'{k}-late-J2':U[k]['late'][1]<=R[k]['late'][1]+.10 for k in ('sham0','shamL')}
    guards|={f'{k}-full-J{j+1}':U[k]['full'][j]<=R[k]['full'][j]+.10 for k in ('sham0','shamL') for j in (0,1)}
    guards|={f'{k}-effort':sum(U[k]['motor_effort'])<=1.05*sum(R[k]['motor_effort']) for k in ('rest','moving','sham0','shamL')}
    guards['same_or_fewer_failures']=(U['all']['n']-U['all']['complete'])<=(R['all']['n']-R['all']['complete'])
    q['R68_robust_comparison_pass']=gap_r68>=max(.015,.05*R['changed']['late'][1]) and all(guards.values())
    q['R68_Failure_guards']=[k for k,v in guards.items() if not v]
    q['R68_changed_advantage_deg']=gap_r68
    q['R68_mean_goal_deg']=max(.015,.05*R['changed']['late'][1])
    q['static_dose_gap']=abs(U['all']['residual_energy']-S['all']['residual_energy'])/max(U['all']['residual_energy'],1e-8)
    q['static_dose_match']=q['static_dose_gap']<=ENERGY_TOL and U['all']['residual_energy']>1e-8
    q['groups']={}
    for k in ('sham0','shamL','changed','rest','moving','all'):
        q['groups'][k]={'R77b_late':U[k]['late'],'R77a_late':C[k]['late'],'R65_late':B[k]['late'],'R68_late':R[k]['late'],
           'pure_adaptive_late':A[k]['late'],'static_late':S[k]['late'],
           'always_on_late':arms[f'on-{s}'][k]['late'],'R77b_motor_effort':U[k]['motor_effort'],
           'DOB_motor_effort':B[k]['motor_effort'],'R68_motor_effort':R[k]['motor_effort'],
           'R77b_sustained':U[k]['sustained'],'DOB_sustained':B[k]['sustained'],'R68_sustained':R[k]['sustained'],
           'R77b_finish':U[k]['finish'],'DOB_finish':B[k]['finish'],'R68_finish':R[k]['finish'],
           'R77b_minus_static_J2_deg':U[k]['late'][1]-S[k]['late'][1]}
    return q

def detail(rows):
    by=defaultdict(list)
    for x in rows:by[(x['arm'],x['regime'],x['route_kind'],x['plant'],x['noise'],x['tier'])].append(x)
    S={k:a.summarize(v) for k,v in sorted(by.items())}
    assert len(S)==128*23 and all(x['n']==1 for x in S.values())
    worst=[]
    for s in SEEDS:
        for reg in REGIMES:
            for j in (0,1):
                targets=[{'seed':s,'regime':reg,'joint':j+1,'route':p,'plant':c,'noise':n,'timing':t,
                  'R77b_minus_DOB_deg':g['late'][j]-S[('dob',rg,p,c,n,t)]['late'][j]}
                  for (arm,rg,p,c,n,t),g in S.items() if arm==f'u-{s}' and rg==reg]
                q=max(targets,key=lambda o:o['R77b_minus_DOB_deg'])
                q['cells_above_plus_point10']=sum(o['R77b_minus_DOB_deg']>.10 for o in targets)
                worst.append(q)
    with (D/'R77C-strata.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['arm','regime','route_kind','signed_plant_class','noise','timing','cases','completed','late_RMSE_J1_deg','late_RMSE_J2_deg',
                    'full_RMSE_J1_deg','full_RMSE_J2_deg','sustained','finish','energy_motor_J1_Nm2_s','energy_motor_J2_Nm2_s',
                    'motor_near_limit_J1','motor_near_limit_J2','residual_energy_Nm2_s','gate_nonzero_duty'])
        for k,r in S.items():
            w.writerow([*k,r['n'],r['complete'],*r['late'],*r['full'],r['sustained'],r['finish'],*r['motor_effort'],
                        *r['near_motor'],r['residual_energy'],r['nonzero_duty']])
    return worst

def result():
    frozen()
    Dv,ad=extract('dev');Te,at=extract('test')
    doses=load(D/'dose-summary.json');assert len(doses['rows'])==5
    R={}
    for k in ('all',*REGIMES):
        ar=a.summarize_arms([r for r in Te if k=='all' or r['regime']==k])
        R[k]=[table(ar,s) for s in SEEDS]
    confirmation_ok=all(q['confirmation_pass'] for k in REGIMES for q in R[k])
    r68ok=all(q['R68_robust_comparison_pass'] for k in REGIMES for q in R[k])
    timing=confirmation_ok and doses['matches']==5 and all(q['static_dose_match'] for v in R.values() for q in v)
    timing=timing and all(q['groups'][k]['R77b_minus_static_J2_deg']<=.025
        for reg in REGIMES for q in R[reg] for k in ('sham0','shamL','changed'))
    timing=timing and all(mean(x['groups'][k]['R77b_minus_static_J2_deg'] for x in R[reg])<=-.015
        for reg in REGIMES for k in ('sham0','shamL'))
    W=detail(Te)
    g=sum(q['cells_above_plus_point10'] for q in W)
    audit={'dev':ad,'test':at,'new_simulations_in_audit':0,'raw_motion_metrics_independently_recomputed':True,
           'all_shards_verify_execution_lock':True}
    save(D/'R77C-audit.json',audit)
    z={'confirmation_pass':confirmation_ok,'all_seed_regime_pass_count':sum(q['confirmation_pass'] for k in REGIMES for q in R[k]),
       'R68_strict_comparison_pass':r68ok,'timing_only_pass':timing,'aggregate_and_strata':R,
       'worst_cell_regressions':W,'cells_above_plus_point10_counted_by_seed_joint':g,
       'dose_development_matches':doses['matches'],'dose_development_extra_trials':doses['fit_trials'],
       'dose_test_matches':{k:sum(q['static_dose_match'] for q in R[k]) for k in R},'audit':audit,
       'R68_is_predictive_hybrid_with_known_reference_preview':True,'adaptive_CT_has_no_DDPG_or_DOB':True}
    save(D/'R77C-summary.json',z)
    report(z);plot(z)
    parts=[P/f for f in ('PROTOCOL.md','REPLAY.md','requirements.txt','ref_and_cases.py','experiment.py','audit_report.py',
                         'R77C-report.fa.md','R77C-preflight.zip','R77C-doses-locked-dev.zip','R77C-test-locked.zip')]
    parts+=[D/f for f in ('R77C-audit.json','R77C-summary.json','R77C-strata.csv','R77C-figure.png','R77C-figure.svg','frozen.json','split-audit.json')]
    parts+=sorted(P.glob('R77C-dev-block-*.zip'))+sorted(P.glob('R77C-test-block-*.zip'))+sorted(P.glob('R77C-dose-*.zip'))
    bundle(P/'R77C-results-audited.zip',[(f,str(f.relative_to(P))) for f in parts])
    print('FINAL',{'confirmation':confirmation_ok,'passes':z['all_seed_regime_pass_count'],'R68_pass':r68ok,'timing':timing,
                   'dev':ad['complete'],'test':at['complete'],'test_physics':at['physical_decisions'],'worst_cells':g},flush=True)

def num(x):return f'{float(x):.3f}'

def report(q):
    R=q['aggregate_and_strata'];A=q['audit'];heads={'familiar':'دامنهٔ آشنا با مسیر تازه','combined':'عدم‌قطعیت ترکیبی دشوارتر','all':'میانگین دو دسته'}
    fmt=lambda k,g,m:num(mean(i['groups'][g][m][1] for i in R[k]))
    verdict='گذر کرد' if q['confirmation_pass'] else 'به‌طور کامل تکرار نشد'
    text=['# R77c | آزمون دوبارهٔ R77b، بدون هیچ تنظیم تازه','',
      f"**معیار تأیید عملکرد {verdict}.** {q['all_seed_regime_pass_count']} از ۱۰ ترکیب بذر و دامنهٔ عدم‌قطعیت همهٔ شرط‌ها را گذراند. در بانک تازه، {A['test']['complete']:,} از {A['test']['rollouts']:,} اجرای شبیه‌سازی کامل شد. این نتیجه نه آزمایش سخت‌افزار است نه ادعای برتری عمومی DDPG.",'',
      '## هدف و روش','',
      'می‌خواستیم بفهمیم نتیجهٔ R77b روی مسیرهای دیگری هم پابرجا می‌ماند یا فقط روی شکل مسیرهای آشنا دیده شده بود. دو مسیرِ متفاوت ساختیم: مسیرِ نقطه‌به‌نقطه با توقف نرم و تغییر جهت، و مسیر ترکیبی با چند فرکانسِ غیرصحیح و پوش نرم. هیچ حاشیه‌، وزن، ورودی یا قاعده‌ای از R77b تغییر نکرد. در دستهٔ دشوارتر، جرم بازوها بیشتر نامتوازن بود و بسته به کلاس، بار و تغییر اصطکاک هم سخت‌تر شد. طول بازو، کنترل‌کننده، سقف گشتاور، حسگر و زمان نمونه‌برداری برای همهٔ روش‌ها یکسان ماند.','',
      '۱۲۸ سناریوی آزمون داشتیم؛ هر زوجِ زمان رخداد، یک شرایط اولیه و نوار نویز را به اشتراک می‌گذاشت. بنابراین ۱۲۸ سناریو را ۱۲۸ تکرار مستقل نمی‌دانیم. مقایسه با R65 بدون یادگیری، کنترل گشتاور محاسباتی با تخمین پارامتر تطبیقی و بدون DOB، R77a، اصلاح همیشه روشن، و R68 انجام شد. **R68 کلاسیک خالص نیست:** از یک سیاست DDPG قدیمی و پیش‌نمایش مسیر مرجع شناخته‌شده استفاده می‌کند. اندازه‌گیری آینده یا اطلاعات نهان بازوی واقعی در تصمیم هیچ روشی استفاده نشد.','',
      '## خطای دیرهنگام آرنج پس از تغییر','',
      '| دسته | تطبیقی بدون DOB (°) | R65 DOB (°) | R68 پیش‌بین ترکیبی (°) | R77a مبتنی بر بزرگی خطا (°) | R77b بدون تنظیم تازه (°) |',
      '|---|---:|---:|---:|---:|---:|']
    for k in REGIMES:
        text.append('| '+heads[k]+' | '+' | '.join(fmt(k,'changed',m) for m in
                    ('pure_adaptive_late','R65_late','R68_late','R77a_late','R77b_late'))+' |')
    text+=['','هر عدد، میانگین همان سناریوها و پنج سیاست ثابت است. جدول زیر وضعیت تک‌تک بذرها را جدا می‌کند. مثبت بودن اضافه‌خطای شاهد یعنی R77b در آن شاهد خطای بیشتری از R65 داشته است.','',
       '| دسته | بذر | خطای آرنج پس از تغییر R77b (°) | اضافه‌خطای شاهد بی‌بار (°) | اضافه‌خطای شاهد باردار (°) | قیود کامل |',
       '|---|---:|---:|---:|---:|:---:|']
    for k in REGIMES:
        for i in R[k]:
            text.append(f"| {heads[k]} | {i['seed']} | {num(i['changed_elbow_gate_deg'])} | {num(i['groups']['sham0']['R77b_late'][1]-i['groups']['sham0']['R65_late'][1])} | {num(i['groups']['shamL']['R77b_late'][1]-i['groups']['shamL']['R65_late'][1])} | {'بله' if i['confirmation_pass'] else 'خیر'} |")
    for k in REGIMES:
        reasons=[str(i['seed'])+': '+', '.join(i['failed_safety']+
            ([] if i['elbow_pass'] else ['ناکافی بودن کاهش خطای آرنج'])+
            ([] if i['R77a_noninferiority'] else ['افت بیش از ۰٫۰۲۵ درجه نسبت به R77a'])) for i in R[k] if not i['confirmation_pass']]
        if reasons:text+=['',f"- علت‌های رد در {heads[k]}: "+'؛ '.join(reasons)+'.']
    w=max(q['worst_cell_regressions'],key=lambda x:x['R77b_minus_DOB_deg'])
    gap=q['cells_above_plus_point10_counted_by_seed_joint']
    text+=['',f"از میان ردیف‌های تفکیک‌شدهٔ بذر، مفصل و سناریو، **{gap}** مورد دیرهنگام بیش از ۰٫۱۰ درجه بدتر از DOB بودند. بدترین اختلاف **{num(w['R77b_minus_DOB_deg'])}°**، بذر {w['seed']} و مفصل {w['joint']}، در {w['plant']} با مسیر {w['route']}، نویز {w['noise']} و {heads[w['regime']]} بود. این بررسی مستقل از قبولی میانگین هر دسته گزارش می‌شود. در فایل R77C-strata.csv همهٔ ترکیب‌های کلاس، مسیر، نویز، زمان و دامنهٔ عدم‌قطعیت ثبت شده‌اند.",'',
       '## مقایسهٔ سخت‌گیرانه و معنی نتیجه','',
       f"معیار سخت‌گیرانهٔ مقایسه با R68 در هر دو دسته و برای هر بذر {'گذر کرد' if q['R68_strict_comparison_pass'] else 'به‌طور کامل گذر نکرد'}. در این معیار هم کاهش خطای آرنج و هم خطای شانه، دو شاهد و تلاش گشتاور لحاظ شدند. این یک مقایسه با الگوریتم مشخص روی همین بانک است، نه حکم کلی دربارهٔ کنترل تطبیقی.",
       '',
       f"گشتاور اصلاحِ ثابت، فقط روی بانک توسعه، برای {q['dose_development_matches']} از ۵ بذر در تلورانس ۱۰٪ بودجه قرار گرفت. با همان ضرایبِ بدون تنظیم، تطابق مجموع در آزمون {q['dose_test_matches']['all']} از ۵، در دامنهٔ آشنا {q['dose_test_matches']['familiar']} از ۵ و در دامنهٔ ترکیبی {q['dose_test_matches']['combined']} از ۵ بود. "
       +('شاهد مزیت زمان‌بندی طبق تعریف این پروتکل تأیید شد؛ تطابق بودجه تقریبی است.' if q['timing_only_pass'] else 'معیار نسبت دادن بهبود به زمان‌بندی به‌تنهایی برقرار نشد. اگر خطای دنبال‌کردن کم شده باشد، آن را نتیجهٔ عملکرد کل روش گزارش می‌کنیم، نه اثبات اثر مستقل زمان‌بندی.'),'',
       '## بازپخش و ممیزی','',
       f"کد دقیق R77b و انتخاب قبلی آن هش شده‌اند. هیچ خروجی آزمون برای تنظیم روش استفاده نشد. ممیزی خام مستقل {A['dev']['physical_decisions']:,} تصمیم در مرحلهٔ توسعه و {A['test']['physical_decisions']:,} تصمیم در آزمون را دوباره از ردِ خطا و گشتاور محاسبه و با نتایج ثبت‌شده تطبیق داد. فرمان‌ها در REPLAY.md، داده‌ها در ZIP و شکل در R77C-figure.png هستند. مسیر اجرای پایتون روی CPU آزمایش شده؛ راه‌اندازی روی لپ‌تاپ دانشجو، اجرای سخت‌افزار و تعمیم به همهٔ مسیرها در این مرحله بررسی نشده‌اند.",'']
    (P/'R77C-report.fa.md').write_text('\n'.join(text),encoding='utf-8')

def plot(q):
    R=q['aggregate_and_strata'];T=q['audit']['test']
    colors=['#8D9AA6','#283D53','#C47E40','#76659C','#12785F']
    names=['Adaptive CT','Exact R65 DOB','R68 predictive hybrid','R77a magnitude gate','R77b unchanged']
    keys=['pure_adaptive_late','R65_late','R68_late','R77a_late','R77b_late']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#D7E0E9',
        'axes.labelcolor':'#23384A','xtick.color':'#23384A','ytick.color':'#23384A','text.color':'#182C3E','svg.fonttype':'none'})
    f,ax=plt.subplots(1,3,figsize=(15.4,5.25),gridspec_kw={'width_ratios':[1.1,1.14,1.2]})
    f.subplots_adjust(left=.055,bottom=.225,right=.975,top=.75,wspace=.31)
    f.text(.055,.949,'R77c  /  A frozen-policy confirmation',size=19,weight='bold',va='top')
    f.text(.055,.877,'Two fresh command families  •  128 test scenarios  •  Two matched uncertainty regimes',
          size=11,color='#316D92',va='top')
    f.text(.055,.073,f"{T['complete']:,}/{T['rollouts']:,} complete. Regime-level confirmation: {q['all_seed_regime_pass_count']}/10 seed × regime checks.",size=9)
    f.text(.055,.038,f"Static dose matched (overall / familiar / combined): {q['dose_test_matches']['all']}/5 / {q['dose_test_matches']['familiar']}/5 / {q['dose_test_matches']['combined']}/5.  "
         +f"Timing-only claim {'passed' if q['timing_only_pass'] else 'not established'}.",size=9,weight='bold')
    for u,title in zip(ax,['A  /  Tracking after a real change','B  /  Baseline comparison by seed','C  /  No-change protections']):
        u.set_title(title,loc='left',size=11,weight='bold',pad=11)
        u.set_axisbelow(True);u.grid(axis='y',color='#DDE4EB',linewidth=.7)
    for j,key in enumerate(keys):
        M=[mean(h['groups']['changed'][key][1] for h in R[k]) for k in REGIMES]
        ax[0].bar(np.arange(2)+(j-2)*.14,M,.125,color=colors[j])
    ax[0].set(xticks=[0,1],xticklabels=['Familiar','Combined'],ylabel='Mean late elbow RMSE (deg)')
    y=np.arange(5)
    for j,k in enumerate(REGIMES):
        d=[h['incumbent_gap_deg'] for h in R[k]]
        r=[-h['R68_changed_advantage_deg'] for h in R[k]]
        ax[1].plot(d,y+(.13 if j else -.13),'o' if j else 's',mfc=colors[3],mec='white',markersize=7.)
        ax[1].plot(r,y+(.13 if j else -.13),'o' if j else 's',mfc=colors[2],mec='white',markersize=7.)
    ax[1].axvline(0.,ls='--',color=colors[1],lw=.95)
    ax[1].text(.03,.02,'Square: familiar  /  Circle: combined',transform=ax[1].transAxes,size=8,va='bottom')
    ax[1].set(yticks=y,yticklabels=[str(s) for s in SEEDS],ylim=(4.63,-.52),xlabel='R77b minus reference late elbow (deg)')
    G=[(r,k) for r in REGIMES for k in ('sham0','shamL')]
    for j,(key,c) in enumerate(zip(keys,colors)):
        if j==0:continue
        M=[mean(h['groups'][k][key][1] for h in R[r]) for r,k in G]
        ax[2].bar(np.arange(4)+(j-2.5)*.17,M,.15,color=c)
    ax[2].set(xticks=range(4),xticklabels=['Fam.\nunloaded','Fam.\nloaded','Comb.\nunloaded','Comb.\nloaded'],
              ylabel='Mean late elbow RMSE (deg)')
    f.legend(handles=[Patch(color=c,label=n) for c,n in zip(colors,names)],ncols=5,bbox_to_anchor=(.50,.132),
             loc='center',frameon=False)
    for ext in ('png','svg'):f.savefig(D/f'R77C-figure.{ext}',dpi=180,facecolor='white')
    plt.close(f)

if __name__=='__main__':result()
