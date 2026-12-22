"""R78a independent archive analysis, no simulation or fitting."""
from collections import defaultdict
from io import BytesIO
from statistics import mean
from zipfile import ZipFile
import csv
import importlib.util
import json
import sys
import numpy as np
from run_r78a import (D,P,W,rc,fr,SEEDS,COLUMNS,LEVELS,N_B,N_CASE,schema,open_lock,frozen,load,save,sha,bundle,a)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def original_audit():
    # Use the exact previous raw physical score audit; no evaluation-controller methods called.
    p=W/'r77c'/'audit_report.py'
    spec=importlib.util.spec_from_file_location('r77c_raw_audit',p)
    r=importlib.util.module_from_spec(spec)
    old=sys.modules.get('experiment')
    try:
        sys.modules['experiment']=rc
        spec.loader.exec_module(r)
    finally:
        if old is not None:sys.modules['experiment']=old
        else:del sys.modules['experiment']
    return r

def independent():
    L=frozen();open_lock()
    phys=original_audit()
    C={r['id']:r for r in load(D/'test-cases.json')}
    R=[];seen=set();steps=0;z=0;archives=[];maxpower={l:0. for l in LEVELS}
    for i in range(N_B):
        p=P/f'R78A-test-block-{i}.zip'
        with ZipFile(p) as f:
            assert f.testzip() is None
            assert f.read('run/frozen.json')==(D/'frozen.json').read_bytes()
            assert f.read('run/test-lock.json')==(D/'test-lock.json').read_bytes()
            assert f.read('run/test-fits.json')==(D/'test-fits.json').read_bytes()
            o=json.loads(f.read(f'run/test-{i}.json'))
            with np.load(BytesIO(f.read(f'run/test-{i}-traces.npz')),allow_pickle=False) as t:
                arr,arms,ids,lev=t['steps'],t['arms'],t['case_ids'],t['levels']
            assert o['trace_columns']==list(COLUMNS) and arr.shape==(N_CASE*len(LEVELS)*len(schema()),200,len(COLUMNS))
            B=o['rows'];nphys=0
            for y,arm,cid,l,r in zip(arr,arms,ids,lev,B,strict=True):
                key=(arm,cid,l);assert key not in seen;seen.add(key)
                assert key==(r['arm'],r['case_id'],r['friction_level_offline_only'])
                c=C[cid];n=r['steps'];v=y[:n]
                assert n>0 and np.isnan(y[n:]).all()
                assert r['plant']==c['plant'] and r['route_kind']==c['route']['kind'] and r['event_step_offline_only']==c['event_step']
                z+=phys.metrics(v[:,:20],r,c,{'gain':{}})
                vel=v[:,5:7];d=fr.resist(vel,fr.LEVELS[l]);pp=np.sum(vel*d,axis=1)
                np.testing.assert_array_equal(v[:,20:22],d)
                np.testing.assert_array_equal(v[:,22],pp)
                assert np.all(pp>=0.) and np.all(abs(d)<=np.asarray(fr.LEVELS[l].low_speed_cap_nm)+1e-14)
                if l=='familiar':assert np.all(v[:,20:]==0.)
                maxpower[l]=max(maxpower[l],float(np.max(pp)))
                nphys+=n
            assert nphys==o['physical_decisions']
            R.extend(B);steps+=nphys
        archives.append({'filename':p.name,'sha256':sha(p),'bytes':p.stat().st_size})
    assert len(R)==len(seen)==64*len(LEVELS)*len(schema())
    return R,{'rollouts':len(R),'complete':sum(x['complete'] for x in R),'physical_decisions':steps,
              'exact_DOB_zero_residual_steps':z,'maximum_sampled_dissipated_power_W':maxpower,
              'has_paired_shared_fit_hash':sha(D/'test-fits.json'),'new_simulations_done_in_audit':0,'raw_shards':archives}

def grouped(R):
    Z={m:a.summarize_arms([r for r in R if r['friction_level_offline_only']==m]) for m in LEVELS}
    return Z

def acceptance(arms,s):
    U=arms[f'u-{s}'];B=arms['dob'];C=arms[f'inc-{s}'];R=arms['r68']
    x=a.evaluate(arms,f'u-{s}',s)
    x['R77a_late_changed_gap_deg']=U['changed']['late'][1]-C['changed']['late'][1]
    x['R77a_noninferiority']=x['R77a_late_changed_gap_deg']<=.025
    x['confirmation_pass']=x['pass'] and x['R77a_noninferiority']
    gap=R['changed']['late'][1]-U['changed']['late'][1]
    check={f'{k}-late-J1':U[k]['late'][0]<=R[k]['late'][0]+.10 for k in ('rest','moving','sham0','shamL')}
    check|={f'{k}-late-J2':U[k]['late'][1]<=R[k]['late'][1]+.10 for k in ('sham0','shamL')}
    check|={f'{k}-full-J{j+1}':U[k]['full'][j]<=R[k]['full'][j]+.10 for k in ('sham0','shamL') for j in (0,1)}
    check|={f'{k}-effort':sum(U[k]['motor_effort'])<=1.05*sum(R[k]['motor_effort']) for k in ('rest','moving','sham0','shamL')}
    check['same_or_fewer_failures']=(U['all']['n']-U['all']['complete'])<=(R['all']['n']-R['all']['complete'])
    need=max(.015,.05*R['changed']['late'][1])
    x.update(R68_robust_comparison_pass=gap>=need and all(check.values()),R68_goal=need,R68_late_changed_gain_deg=gap,R68_failure_guards=[k for k,v in check.items() if not v])
    x['groups']={g:{name:v[g] for name,v in {'utility':U,'R65':B,'R77a':C,'R68':R,
                        'adaptive':arms['adaptive'],'always':arms[f'on-{s}']}.items()}
                  for g in ('sham0','shamL','changed','rest','moving','all')}
    return x

def row_value(r,k,j):return (r[k] or [20.,20.])[j]

def diagnostics(R):
    B={(r['case_id'],r['friction_level_offline_only']):r for r in R if r['arm']=='dob'}
    paired={(r['case_id'],r['arm'],r['friction_level_offline_only']):r for r in R}
    warnings=[];changes=[];ag=defaultdict(list)
    full=['level','arm','case_id','signed_class','route','noise','time','condition_group','completed',
          'early_J1_deg','early_J2_deg','late_J1_deg','late_J2_deg','full_J1_deg','full_J2_deg','sustained','end_band',
          'motor1_effort_Nm2_s','motor2_effort_Nm2_s','motor1_near_sat','motor2_near_sat','residual_energy_Nm2_s']
    with (D/'R78A-strata.csv').open('w',newline='') as F:
        w=csv.writer(F);w.writerow(full)
        for r in sorted(R,key=lambda v:(v['friction_level_offline_only'],v['plant'],v['case_id'],v['arm'])):
            s=r['friction_level_offline_only'];c=r['case_id'];arm=r['arm'];group=r['plant'] if r['plant'].startswith('sham') else 'changed'
            w.writerow([s,arm,c,r['plant'],r['route_kind'],r['noise'],r['tier'],group,r['complete'],
                *(r['early'] or [None,None]),*(r['late'] or [None,None]),*(r['rmse'] or [None,None]),r['sustained'],r['finish_band'],
                *r['motor_effort'],*r['near_motor'],r['residual_energy_total']])
            b1=B[c,s];other=paired[c,arm,'familiar']
            for metric in ('late','rmse'):
                for j in (0,1):
                    who={'arm':arm,'level':s,'case_id':c,'signed_class':r['plant'],'route':r['route_kind'],
                         'noise':r['noise'],'timing':r['tier'],'group':group,'joint':j+1,
                         'window':'late' if metric=='late' else 'full'}
                    v=row_value(r,metric,j);ref=row_value(b1,metric,j);own=row_value(other,metric,j)
                    if arm.startswith('u-') and v-ref>.10:
                        warnings.append(who|{'excess_over_DOB_deg':v-ref,'R77b_deg':v,'DOB_deg':ref})
                    if s!='familiar':
                        changes.append(who|{'paired_level_minus_familiar_deg':v-own})
                        ag[arm,s,group,who['window'],j+1].append(v-own)
    with (D/'R78A-paired.csv').open('w',newline='') as F:
        keys=list(changes[0]);w=csv.DictWriter(F,fieldnames=keys);w.writeheader();w.writerows(changes)
    pp=[dict(arm=k[0],level=k[1],group=k[2],window=k[3],joint=k[4],n=len(v),
             mean_paired_physics_shift_deg=float(mean(v))) for k,v in sorted(ag.items())]
    warnings.sort(key=lambda q:q['excess_over_DOB_deg'],reverse=True)
    save(D/'R78A-warnings.json',warnings)
    return pp,warnings

def result():
    R,logs=independent()
    A=grouped(R)
    V={l:[acceptance(A[l],s) for s in SEEDS] for l in LEVELS}
    P2,W2=diagnostics(R)
    p={l:sum(x['confirmation_pass'] for x in V[l]) for l in LEVELS}
    q={l:sum(x['R68_robust_comparison_pass'] for x in V[l]) for l in LEVELS}
    H={'confirmation_pass':sum(p.values())==15,'all_pass_count':sum(p.values()),'seed_passes_by_level':p,
       'R68_strict_pass_count_by_level':q,'frozen_tracking_checks':V,'paired_physics_differences':P2,
       'warning_count_per_level':{l:sum(w['level']==l for w in W2) for l in LEVELS},
       'warning_count_detailed':{l:{k:sum(w['level']==l and w['window']==k for w in W2) for k in ('late','full')}
                                 for l in LEVELS},
       'worst_cell_warnings':W2[:15],'audit':logs,'no_static_timing_attribution_attempt':True,
       'exact_R77b_candidate_no_train':True,'smooth_plant_friction_dissipates':True}
    save(D/'R78A-audit.json',logs);save(D/'R78A-summary.json',H)
    render(H);chart(H)
    F=[P/x for x in ('PROTOCOL.md','REPLAY.md','requirements.txt','friction.py','bank.py','run_r78a.py',
        'audit_r78a.py','R78A-report.fa.md','R78A-preflight.zip','R78A-test-locked.zip')]
    F += [D/x for x in ('R78A-audit.json','R78A-summary.json','R78A-strata.csv','R78A-paired.csv','R78A-warnings.json',
                       'R78A-figure.png','R78A-figure.svg','frozen.json','split-audit.json')]
    F += sorted(P.glob('R78A-test-block-*.zip'))
    bundle(P/'R78A-results-audited.zip',[(f,str(f.relative_to(P))) for f in F])
    print('FINAL',{'complete':logs['complete'],'rollouts':logs['rollouts'],'decisions':logs['physical_decisions'],
        'confirm':p,'R68_guard':q,'warnings':H['warning_count_per_level']},flush=True)

def num(x):return f'{float(x):.3f}'

def values(H,level,group,window,axis=1):
    return {k:float(mean(x['groups'][group][k][window][axis] for x in H['frozen_tracking_checks'][level]))
            for k in ('R65','R77a','utility','R68','adaptive','always')}

def render(x):
    labels={'familiar':'اصطکاک ویسکوز قبلی','modest':'افزودهٔ ملایم','elevated':'افزودهٔ شدیدتر'}
    q=x['seed_passes_by_level'];s=x['R68_strict_pass_count_by_level'];A=x['audit']
    T=['# R78a | آزمون همان R77b با اصطکاک غیرخطیِ هموار','',
       f"**{x['all_pass_count']} از ۱۵ بررسی بذر و سطح اصطکاک** معیار کاملِ از پیش ثبت‌شده را گذراندند. "
       f"{A['complete']:,} از {A['rollouts']:,} اجرای شبیه‌سازی، روی ۶۴ سناریوی مشترک و سه سطح اصطکاک، کامل شدند.",'',
       '## هدف و روش','',
       'می‌خواستیم بفهمیم دقت روش پس از افزودن اصطکاکی که در مدلِ کنترل‌کننده پیش‌بینی نشده، چقدر حفظ می‌شود. وزن‌ها، دروازهٔ R77b، تخمین‌گر، حسگر، فرمان مرجع، نمونه‌برداری و محدودیت گشتاور برای همه ثابت ماندند. هر آزمایش سه بار با شرایط اولیه، نوار نویز، فیت اولیه و زمان رخداد یکسان انجام شد: مدلِ قبل، اصطکاک افزودهٔ ملایم و اصطکاک افزودهٔ شدیدتر. خودِ فیت اولیه برای هر سه در مدل قبلی انجام شد. پس نتیجه، اثر مواجهه با اصطکاک مدل‌نشده پس از این کالیبراسیون را می‌سنجد. در هر گام شبیه‌ساز گشتاور افزوده خلاف حرکت و در سرعت صفر دقیقاً صفر است؛ این مدل هموار، گیرکردن ایستای واقعی یا رفتار وابسته به حافظه نیست.','',
       'کران گشتاور افزوده در سطح ملایم برای دو مفصل به‌ترتیب ۰٫۰۴۰ و ۰٫۰۲۸۸ نیوتن‌متر و برای سطح شدیدتر ۰٫۰۹۶ و ۰٫۰۵۷۶ نیوتن‌متر بود. مقادیر برای سناریوی شبیه‌سازی انتخاب شده‌اند، نه از اندازه‌گیری بازوی واقعی. ایدهٔ هموارکردن اصطکاک چرخشی از مستند [Rotational Friction در MathWorks](https://www.mathworks.com/help/simscape/ref/rotationalfriction.html) الهام گرفته شده است. این آزمون، بازتولید مدل دینامیکیِ [LuGre، Canudas de Wit و همکاران](https://doi.org/10.1109%2F9.376053) نیست.','',
       '## خطای دیرهنگام آرنج پس از تغییر','',
       '| اصطکاک شبیه‌ساز | R65 DOB (°) | R77a (°) | R68 پیش‌بینِ ترکیبی (°) | تطبیقی بدون DOB (°) | R77b ثابت (°) | بذرِ قبول |',
       '|---|---:|---:|---:|---:|---:|:---:|']
    for l in LEVELS:
        v=values(x,l,'changed','late')
        T.append('| '+labels[l]+' | '+' | '.join(num(v[k]) for k in ('R65','R77a','R68','adaptive','utility'))+f' | {q[l]}/5 |')
    T+=['','R68 یک مقایسه‌گر پیش‌بینِ ترکیبی است که از سیاست DDPG قدیمی و پیش‌نمایش مسیر مرجع شناخته‌شده استفاده می‌کند. کنترل تطبیقی بدون DOB و مقایسه‌گر R65 هیچ سیاست یادگیری تقویتی در خروجی‌شان ندارند. این آزمایش تنها تفاوت عملکرد روش‌های مشخص را می‌سنجد.','',
          '## شاهدهای بدون رخداد و خطای تمام اجرا','',
          '| اصطکاک | شاهد | R65، J1 / J2 (°) | R68، J1 / J2 (°) | R77b، J1 / J2 (°) |',
          '|---|---|---:|---:|---:|']
    for l in LEVELS:
        for grup,g in (('شاهد بی‌بار','sham0'),('شاهد باردار','shamL')):
            v0=values(x,l,g,'full',0);v1=values(x,l,g,'full',1)
            T.append('| '+labels[l]+' | '+grup+' | '+' | '.join(num(v0[k])+' / '+num(v1[k]) for k in ('R65','R68','utility'))+' |')
    T+=['','## تفکیک بذرها و دلیل رد','',
         '| اصطکاک | بذر | بهبود آرنج نسبت به R65 (°) | تفاوت با R77a (°، مثبت یعنی بدتر) | همهٔ قیود قبول |',
         '|---|---:|---:|---:|:---:|']
    for l in LEVELS:
        for p in x['frozen_tracking_checks'][l]:
            T.append(f"| {labels[l]} | {p['seed']} | {num(p['elbow_gain_deg'])} | {num(p['R77a_late_changed_gap_deg'])} | {'بله' if p['confirmation_pass'] else 'خیر'} |")
        fails=[f"{p['seed']}: "+', '.join(p['failed_safety']+
            ([] if p['elbow_pass'] else ['کاهش ناکافی خطای آرنج'])+
            ([] if p['R77a_noninferiority'] else ['اختلاف بیشتر از حد مجاز با R77a']))
            for p in x['frozen_tracking_checks'][l] if not p['confirmation_pass']]
        if fails:T+=['',f"- علت‌های رد در {labels[l]}: "+'؛ '.join(fails)+'.','']
    T+=['',f"تعداد بذرهایی که معیار سخت‌گیرانهٔ مقایسه با R68 را گذراندند: {s['familiar']}/۵ در اصطکاک قبلی، {s['modest']}/۵ در سطح ملایم و {s['elevated']}/۵ در سطح شدیدتر. نتیجهٔ بهتر در یک میانگین، جای رد قیود شانه، تلاش گشتاور یا دو شاهد را نمی‌گیرد.",
       '',
       '## هشدارهای تک‌سناریو و تفاوت جفت‌شده','']
    for l in LEVELS:
        w=x['warning_count_detailed'][l]
        T.append(f"- {labels[l]}: {w['late']} هشدار در بازهٔ دیرهنگام و {w['full']} هشدار در کل اجرا؛ هر هشدار یعنی بیش از ۰٫۱۰ درجه خطای بیشتر از R65 در یک بذر، مفصل و سناریو.")
    if x['worst_cell_warnings']:
        v=x['worst_cell_warnings'][0]
        T+=['',f"بزرگ‌ترین اضافه‌خطا {num(v['excess_over_DOB_deg'])}° در بذر {v['arm'].split('-')[-1]}، مفصل {v['joint']}، کلاس {v['signed_class']}، {labels[v['level']]} و پنجرهٔ {v['window']} بود."]
    T+=['','فایل R78A-paired.csv تغییر خطای هر روش روی همان سناریو هنگام تغییر قانون اصطکاک را نگه می‌دارد. جدول بالا میانگین است و هشدارهای موردی را حذف نمی‌کند. برای رد یا تأیید نقشِ مستقل زمان‌بندی، آزمون تازه‌ای در این مرحله انجام نشد.','',
       f"ممیزی مستقل هر {A['physical_decisions']:,} تصمیم آزمون را از روی دادهٔ خام بازشماری و بررسی کرد؛ گشتاور موتور، سقف‌ها و بدون‌اصلاح‌های دقیق با امتیازها تطبیق داده شدند. نقطهٔ ورود بازپخش run_r78a.py و راهنما REPLAY.md است. آزمون محدود به شبیه‌سازی روی CPU است. سخت‌افزار، کار روی لپ‌تاپ دانشجو، پایداری ریاضی، اصطکاک ایستای حقیقی و برتری عمومی یادگیری تقویتی بررسی نشده‌اند.",'']
    (P/'R78A-report.fa.md').write_text('\n'.join(T),encoding='utf-8')

def chart(x):
    keys=['R65','R77a','R68','utility'];cols=['#283D53','#76659C','#C47E40','#12785F']
    names=['Exact R65 DOB','R77a magnitude gate','R68 predictive hybrid','R77b unchanged']
    stages=['Native viscous','Smooth modest','Smooth elevated']
    Q=x['seed_passes_by_level'];A=x['audit']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#D7E0E9',
        'axes.labelcolor':'#23384A','xtick.color':'#23384A','ytick.color':'#23384A','text.color':'#182C3E','svg.fonttype':'none'})
    f,ax=plt.subplots(1,3,figsize=(15.4,5.25));f.subplots_adjust(left=.055,bottom=.263,right=.975,top=.75,wspace=.31)
    f.text(.055,.949,'R78a  /  One new plant-friction factor',size=19,weight='bold',va='top')
    f.text(.055,.877,'Same R77b actors and selector  •  Shared scenarios, noise and calibration  •  No retraining',
           size=11,color='#316D92',va='top')
    f.text(.055,.078,f"{A['complete']:,}/{A['rollouts']:,} complete. Fixed aggregate checks: "+ 
           " / ".join(f"{Q[k]}/5" for k in LEVELS)+".  Scope: simulation only.",size=9)
    f.text(.055,.043,'Left and middle: lower is better. Right: scoped pairwise change versus each actor’s own native-friction baseline.',
           size=9,weight='bold')
    for u,title in zip(ax,['A  /  Tracking after simulated changes','B  /  Loaded sham, full episode','C  /  Paired change in late elbow error']):
        u.set_title(title,loc='left',size=10.6,weight='bold',pad=11)
        u.set_axisbelow(True);u.grid(axis='y',color='#DDE4EB',linewidth=.7)
    t=np.arange(3)
    for idx,(mode,c) in enumerate(zip(keys,cols)):
        for fig,group,window in ((0,'changed','late'),(1,'shamL','full')):
            ax[fig].bar(t+(idx-1.5)*.19,[values(x,l,group,window)[mode] for l in LEVELS],.169,color=c)
    for j in (0,1):
        ax[j].set(xticks=t,xticklabels=stages,ylabel='Mean elbow RMSE (deg)')
        ax[j].tick_params(axis='x',labelsize=9)
    native=x['frozen_tracking_checks']['familiar']
    for i,lev in enumerate(LEVELS[1:]):
        z=x['frozen_tracking_checks'][lev]
        for j,k in enumerate(keys):
            u=[q['groups']['changed'][k]['late'][1]-p['groups']['changed'][k]['late'][1] for p,q in zip(native,z)]
            y=np.arange(5)+(.15 if i else -.15)
            ax[2].plot(u,y,'o' if i else 's',mfc=cols[j],mec='white',markersize=7.)
    ax[2].axvline(0.,ls='--',color=cols[0],lw=.95)
    ax[2].text(.03,.02,'Square: modest  /  Circle: elevated',transform=ax[2].transAxes,size=8,va='bottom')
    ax[2].set(yticks=np.arange(5),yticklabels=[str(s) for s in SEEDS],ylim=(4.63,-.52),xlabel='Nonlinear minus native (deg)')
    from matplotlib.patches import Patch
    f.legend(handles=[Patch(color=c,label=n) for c,n in zip(cols,names)],ncols=4,bbox_to_anchor=(.50,.16),
             loc='center',frameon=False)
    for ext in ('png','svg'):f.savefig(D/f'R78A-figure.{ext}',dpi=180,facecolor='white')
    plt.close(f)

if __name__=='__main__':result()
