"""R78b independent read-only score recomputation and report; no controller runs."""
from collections import defaultdict
from io import BytesIO
from statistics import mean
from zipfile import ZipFile
import csv
import importlib.util
import json
import sys
import numpy as np
from run_r78b import (D,P,W,rc,dz,SEEDS,COLUMNS,LEVELS,N_B,N_CASE,schema,open_lock,frozen,load,save,sha,bundle,a)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def original_audit():
    p=W/'r77c'/'audit_report.py'
    spec=importlib.util.spec_from_file_location('r77c_raw_audit_b',p)
    r=importlib.util.module_from_spec(spec);old=sys.modules.get('experiment')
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
    R=[];seen=set();steps=0;z=0;integrations=0;archives=[]
    for i in range(N_B):
        p=P/f'R78B-test-block-{i}.zip'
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
                assert key==(r['arm'],r['case_id'],r['actuator_level_offline_only'])
                c=C[cid];n=r['steps'];v=y[:n]
                assert n>0 and np.isnan(y[n:]).all()
                assert r['plant']==c['plant'] and r['route_kind']==c['route']['kind'] and r['posture']==c['route']['posture']
                z+=phys.metrics(v[:,:20],r,c,{'gain':{}})
                cmd=v[:,7:9];dt=v[:,16];out=v[:,20:22];sub=v[:,22]
                d=np.asarray(dz.LIMITS[l]);ab=np.abs(cmd)
                expected=np.sign(cmd)*np.maximum(0,(ab-d)/(1-d/dz.CAP))
                np.testing.assert_allclose(out,expected,rtol=0,atol=5e-14)
                assert np.all(abs(out)<=abs(cmd)+1e-14) and np.all(abs(out)<=dz.CAP+1e-14)
                if l=='native':np.testing.assert_array_equal(out,cmd)
                assert np.all(np.where(abs(cmd)<=d,out==0.,True))
                assert np.all((sub>=1)&(sub<=10)) and np.all(sub==np.rint(sub))
                np.testing.assert_allclose(sub*.002,dt,rtol=0,atol=2e-15)
                assert int(np.sum(sub))==r['n_verified_RK4_substeps']
                np.testing.assert_array_equal(np.sum(dt[:,None]*cmd**2,axis=0),r['command_effort_Nm2_s'])
                np.testing.assert_array_equal(np.sum(dt[:,None]*out**2,axis=0),r['delivered_effort_Nm2_s'])
                np.testing.assert_array_equal(np.mean(abs(out)>=.99*dz.CAP,axis=0),r['delivered_near_limit'])
                np.testing.assert_array_equal(np.sum((abs(cmd)>1e-12)&(out==0.),axis=0),r['extinguished_nonzero_commands'])
                integrations+=int(np.sum(sub));nphys+=n
            assert nphys==o['physical_decisions'];R.extend(B);steps+=nphys
        archives.append({'filename':p.name,'sha256':sha(p),'bytes':p.stat().st_size})
    assert len(R)==len(seen)==64*len(LEVELS)*len(schema())
    return R,{'rollouts':len(R),'complete':sum(x['complete'] for x in R),'physical_decisions':steps,
              'meter_verified_RK4_substeps':integrations,'motor_side_exact_DOB_zero_residual_steps':z,
              'has_paired_shared_fit_hash':sha(D/'test-fits.json'),'new_simulations_done_in_audit':0,'raw_shards':archives}

def stat(rows):
    v=a.summarize(rows)
    v['delivered_effort']=np.mean([r['delivered_effort_Nm2_s'] for r in rows],axis=0).tolist()
    v['delivered_near_limit']=np.mean([r['delivered_near_limit'] for r in rows],axis=0).tolist()
    v['extinguished_nonzero_commands']=np.sum([r['extinguished_nonzero_commands'] for r in rows],axis=0).tolist()
    v['steps']=sum(r['steps'] for r in rows)
    return v

def grouped(rows):
    A=defaultdict(list)
    for r in rows:A[r['arm']].append(r)
    B={}
    for k,t in A.items():
        w={i:stat(a.select_rows(t,plant=i) if i.startswith('sham') else a.select_rows(t,tier=i))
           for i in ('sham0','shamL','rest','moving','changed')}
        w['all']=stat(t);B[k]=w
    return B

def acceptance(arms,s):
    U=arms[f'u-{s}'];B=arms['dob'];C=arms[f'inc-{s}'];H=arms['r68']
    x=a.evaluate(arms,f'u-{s}',s)
    x['R77a_late_changed_gap_deg']=U['changed']['late'][1]-C['changed']['late'][1]
    x['R77a_noninferiority']=x['R77a_late_changed_gap_deg']<=.025
    Dgr={k:sum(U[k]['delivered_effort'])<=1.05*sum(B[k]['delivered_effort']) for k in ('rest','moving','sham0','shamL')}
    x['delivered_effort_failed_guards']=[k for k,v in Dgr.items() if not v]
    x['confirmation_pass']=x['pass'] and x['R77a_noninferiority'] and all(Dgr.values())
    gap=H['changed']['late'][1]-U['changed']['late'][1]
    check={f'{k}-late-J1':U[k]['late'][0]<=H[k]['late'][0]+.10 for k in ('rest','moving','sham0','shamL')}
    check|={f'{k}-late-J2':U[k]['late'][1]<=H[k]['late'][1]+.10 for k in ('sham0','shamL')}
    check|={f'{k}-full-J{j+1}':U[k]['full'][j]<=H[k]['full'][j]+.10 for k in ('sham0','shamL') for j in (0,1)}
    check|={f'{k}-command-effort':sum(U[k]['motor_effort'])<=1.05*sum(H[k]['motor_effort']) for k in ('rest','moving','sham0','shamL')}
    check['same_or_fewer_failures']=(U['all']['n']-U['all']['complete'])<=(H['all']['n']-H['all']['complete'])
    test={k:sum(U[k]['delivered_effort'])<=1.05*sum(H[k]['delivered_effort']) for k in ('rest','moving','sham0','shamL')}
    need=max(.015,.05*H['changed']['late'][1])
    x.update(R68_robust_comparison_pass=gap>=need and all(check.values()),R68_goal=need,R68_late_changed_gain_deg=gap,
             R68_failure_guards=[k for k,v in check.items() if not v],
             R68_separate_delivered_effort_failed=[k for k,v in test.items() if not v])
    x['groups']={g:{name:v[g] for name,v in {'utility':U,'R65':B,'R77a':C,'R68':H,
                     'adaptive':arms['adaptive'],'always':arms[f'on-{s}']}.items()}
                 for g in ('sham0','shamL','changed','rest','moving','all')}
    return x

def row_value(r,k,j):return (r[k] or [20.,20.])[j]

def diagnostics(R):
    B={(r['case_id'],r['actuator_level_offline_only']):r for r in R if r['arm']=='dob'}
    paired={(r['case_id'],r['arm'],r['actuator_level_offline_only']):r for r in R}
    warnings=[];changes=[];ag=defaultdict(list);hits=defaultdict(lambda:np.zeros(2,dtype=np.int64));step_h=defaultdict(int)
    full=['level','arm','case_id','signed_class','route','posture','noise','time','condition_group','completed',
          'early_J1_deg','early_J2_deg','late_J1_deg','late_J2_deg','full_J1_deg','full_J2_deg',
          'sustained','end_band','command_effort_J1_Nm2_s','command_effort_J2_Nm2_s',
          'delivered_effort_J1_Nm2_s','delivered_effort_J2_Nm2_s',
          'near_command_limit1','near_command_limit2','near_delivered_limit1','near_delivered_limit2',
          'extinguished_command_count1','extinguished_command_count2']
    with (D/'R78B-strata.csv').open('w',newline='') as F:
        w=csv.writer(F);w.writerow(full)
        for r in sorted(R,key=lambda v:(v['actuator_level_offline_only'],v['plant'],v['case_id'],v['arm'])):
            s=r['actuator_level_offline_only'];c=r['case_id'];arm=r['arm'];group=r['plant'] if r['plant'].startswith('sham') else 'changed'
            w.writerow([s,arm,c,r['plant'],r['route_kind'],r['posture'],r['noise'],r['tier'],group,r['complete'],
                *(r['early'] or [None,None]),*(r['late'] or [None,None]),*(r['rmse'] or [None,None]),r['sustained'],r['finish_band'],
                *r['command_effort_Nm2_s'],*r['delivered_effort_Nm2_s'],*r['near_motor'],*r['delivered_near_limit'],
                *r['extinguished_nonzero_commands']])
            b1=B[c,s];other=paired[c,arm,'native']
            hits[s,arm,r['posture']]+=r['extinguished_nonzero_commands'];step_h[s,arm,r['posture']]+=r['steps']
            for metric in ('late','rmse'):
                for j in (0,1):
                    who={'arm':arm,'level':s,'case_id':c,'signed_class':r['plant'],'route':r['route_kind'],'posture':r['posture'],
                         'noise':r['noise'],'timing':r['tier'],'group':group,'joint':j+1,'window':'late' if metric=='late' else 'full'}
                    v=row_value(r,metric,j);ref=row_value(b1,metric,j);own=row_value(other,metric,j)
                    if arm.startswith('u-') and v-ref>.10:
                        warnings.append(who|{'excess_over_DOB_deg':v-ref,'R77b_deg':v,'DOB_deg':ref})
                    if s!='native':
                        changes.append(who|{'paired_level_minus_native_deg':v-own})
                        for posture in (r['posture'],'all'):
                            ag[arm,s,posture,group,who['window'],j+1].append(v-own)
    with (D/'R78B-paired.csv').open('w',newline='') as F:
        keys=list(changes[0]);w=csv.DictWriter(F,fieldnames=keys);w.writeheader();w.writerows(changes)
    pp=[dict(arm=k[0],level=k[1],posture=k[2],group=k[3],window=k[4],joint=k[5],n=len(v),
             mean_paired_physics_shift_deg=float(mean(v))) for k,v in sorted(ag.items())]
    warnings.sort(key=lambda q:q['excess_over_DOB_deg'],reverse=True)
    save(D/'R78B-warnings.json',warnings)
    return pp,warnings,[{'level':k[0],'arm':k[1],'posture':k[2],'extinguished_commands_by_joint':v.tolist(),'total_decisions':step_h[k]}
                         for k,v in sorted(hits.items())]

def result():
    R,logs=independent()
    A={l:grouped([r for r in R if r['actuator_level_offline_only']==l]) for l in LEVELS}
    V={l:[acceptance(A[l],s) for s in SEEDS] for l in LEVELS}
    P2,W2,coverage=diagnostics(R)
    p={l:sum(x['confirmation_pass'] for x in V[l]) for l in LEVELS}
    q={l:sum(x['R68_robust_comparison_pass'] for x in V[l]) for l in LEVELS}
    k={l:sum(not x['delivered_effort_failed_guards'] for x in V[l]) for l in LEVELS}
    r68_del={l:sum(not x['R68_separate_delivered_effort_failed'] for x in V[l]) for l in LEVELS}
    H={'confirmation_pass':sum(p.values())==15,'all_pass_count':sum(p.values()),'seed_passes_by_level':p,
       'R68_strict_command_side_pass_count_by_level':q,'delivered_effort_passes_vs_DOB_by_level':k,
       'R68_separate_delivered_effort_passes':r68_del,'frozen_tracking_checks':V,'paired_physics_differences':P2,
       'extinguished_profile_route_arm_counts':coverage,'warning_count_per_level':{l:sum(w['level']==l for w in W2) for l in LEVELS},
       'warning_count_detailed':{l:{k:sum(w['level']==l and w['window']==k for w in W2) for k in ('late','full')}
                                 for l in LEVELS},'worst_cell_warnings':W2[:15],'audit':logs,
       'no_static_timing_attribution_attempt':True,'exact_R77b_candidate_no_train':True,
       'observable_motor_side_telemetry_only':True,'native_viscous_no_friction_from_R78a':True}
    save(D/'R78B-audit.json',logs);save(D/'R78B-summary.json',H)
    render(H);chart(H)
    F=[P/x for x in ('PROTOCOL.md','REPLAY.md','requirements.txt','deadzone.py','bank_b.py','run_r78b.py',
        'audit_r78b.py','R78B-report.fa.md','R78B-preflight.zip','R78B-test-locked.zip')]
    F += [D/x for x in ('R78B-audit.json','R78B-summary.json','R78B-strata.csv','R78B-paired.csv','R78B-warnings.json',
                       'R78B-figure.png','R78B-figure.svg','frozen.json','split-audit.json')]
    F += sorted(P.glob('R78B-test-block-*.zip'))
    bundle(P/'R78B-results-audited.zip',[(f,str(f.relative_to(P))) for f in F])
    print('FINAL',{'complete':logs['complete'],'rollouts':logs['rollouts'],'decisions':logs['physical_decisions'],
        'confirm':p,'R68_guard':q,'delivered_vs_DOB_guard':k,'warnings':H['warning_count_per_level']},flush=True)

def num(v):return f'{float(v):.3f}'

def values(H,l,g,k,j=1):
    return {m:mean(x['groups'][g][m][k][j] for x in H['frozen_tracking_checks'][l])
            for m in ('R65','R77a','utility','R68','adaptive','always')}

def coverage(H,l,p,method,j):
    q=[x for x in H['extinguished_profile_route_arm_counts']
       if x['level']==l and x['posture']==p and (x['arm']=='dob' if method=='R65' else x['arm'].startswith('u-'))]
    return 100*sum(x['extinguished_commands_by_joint'][j] for x in q)/sum(x['total_decisions'] for x in q)

def render(x):
    labels={'native':'بدون ناحیهٔ بی‌پاسخ','modest':'ناحیهٔ ملایم','elevated':'ناحیهٔ بزرگ‌تر'}
    A=x['audit'];q=x['seed_passes_by_level'];s=x['R68_strict_command_side_pass_count_by_level']
    G=x['delivered_effort_passes_vs_DOB_by_level'];X=x['R68_separate_delivered_effort_passes']
    T=['# R78b | آزمون ناحیهٔ بی‌پاسخِ عملگر، بدون تنظیم دوبارهٔ کنترل‌کننده','',
       f"**{x['all_pass_count']} از ۱۵ بررسی بذر و پروفایل** همهٔ معیارهای عملکردی و محدودیت تلاشِ از پیش ثبت‌شده را گذراندند. "
       f"{A['complete']:,} از {A['rollouts']:,} اجرای شبیه‌سازی، روی ۶۴ سناریوی مشترک و سه پروفایل عملگر، کامل شدند.",'',
       '## هدف و روش','',
       'می‌خواستیم بفهمیم اگر یک فرمان گشتاور کوچک اصلاً به مفصل نرسد، آیا R77b بدون یادگیری یا تنظیم تازه همچنان دقیق می‌ماند. یک ناحیهٔ بی‌پاسخ بعد از نقطه‌ای قرار گرفت که فرمان گشتاورِ سمت موتور ثبت می‌شود. در نتیجه همهٔ کنترل‌کننده‌ها، از جمله ناظر اغتشاش، همان فرمان سمت موتور را می‌دیدند و هیچ‌یک به گشتاور تحویلیِ سمت مفصل یا پهنای ناحیه دسترسی نداشتند. اختلاف این دو گشتاور فقط برای ممیزی ذخیره شد. شیوهٔ اعمال و فیزیک ویسکوز قبلی ثابت ماندند و اصطکاک غیرخطی R78a به این آزمایش اضافه نشد.','',
       'بازهٔ خاموشیِ ملایم برای محورهای ۱ و ۲ برابر ±۰٫۱۲ و ±۰٫۰۶ نیوتن‌متر، و در حالت بزرگ‌تر ±۰٫۳۸ و ±۰٫۱۶ نیوتن‌متر بود. بیرون بازه، قدرمطلق خروجی از قدرمطلق فرمان بیشتر نمی‌شود و سقف‌های واقعی ±۲۰ و ±۸ نیوتن‌متر تغییر نمی‌کنند. این مقادیر برای آزمایش انتخاب شده‌اند، نه از اندازه‌گیری بازوی واقعی. تعریف ناحیهٔ صفر از مستند [Dead Zone در Simulink](https://www.mathworks.com/help/simulink/slref/deadzone.html) الهام گرفته شده؛ نرمال‌سازیِ سقف گشتاور در این مطالعه تعریف جداگانه‌ای دارد.','',
       'یکی از دو مسیر نزدیک وضعیت عمودی است تا فرمان‌های کوچک واقعاً دیده شوند؛ مسیر دیگر بار گرانشی معمول دارد. برای هر مسیر، سه پروفایل فرمان روی همان شرایط اولیه، مرجع، نوار نویز، فیت اولیه و رخداد مقایسه شده‌اند. عدد اجراهای بالا تکرارهای مستقلِ سخت‌افزاری نیست.','',
       '## خطای دیرهنگام آرنج پس از تغییر','',
       '| پروفایل عملگر | R65 DOB (°) | R77a (°) | R68 ترکیبی (°) | تطبیقی بدون DOB (°) | R77b ثابت (°) | بذرِ قبول |',
       '|---|---:|---:|---:|---:|---:|:---:|']
    for l in LEVELS:
        v=values(x,l,'changed','late')
        T.append('| '+labels[l]+' | '+' | '.join(num(v[m]) for m in ('R65','R77a','R68','adaptive','utility'))+f' | {q[l]}/5 |')
    T+=['','R68 روش **ترکیبی**ِ پیش‌بین با سیاست یادگیری قدیمی و پیش‌نمایش مسیر مرجع شناخته‌شده است، نه یک روش کلاسیک خالص. R65 DOB و نسخهٔ گشتاور محاسباتیِ تطبیقی در این ارزیابی، فرمان یادگرفته‌شده ندارند.','',
          '## شاهدهای بدون رخداد: خطای کل اجرا، هر دو مفصل','',
          '| پروفایل | شاهد | R65، J1 / J2 (°) | R68، J1 / J2 (°) | R77b، J1 / J2 (°) |',
          '|---|---|---:|---:|---:|']
    for l in LEVELS:
        for title,g in (('بی‌بار','sham0'),('باردار','shamL')):
            v0=values(x,l,g,'full',0);v1=values(x,l,g,'full',1)
            T.append('| '+labels[l]+' | '+title+' | '+' | '.join(num(v0[m])+' / '+num(v1[m]) for m in ('R65','R68','utility'))+' |')
    T+=['','## آیا واقعاً وارد ناحیهٔ بی‌پاسخ شدیم؟','',
         '| پروفایل | مسیر | فرمانِ غیرصفر که در مفصل صفر شد، R65 محور ۱ / ۲ | همان، R77b محور ۱ / ۲ |',
         '|---|---|---:|---:|']
    for l in LEVELS[1:]:
        for label,p in [('بار گرانشی','gravity-loaded'),('نزدیک عمودی','near-vertical')]:
            T.append(f"| {labels[l]} | {label} | {coverage(x,l,p,'R65',0):.2f}٪ / {coverage(x,l,p,'R65',1):.2f}٪ | {coverage(x,l,p,'utility',0):.2f}٪ / {coverage(x,l,p,'utility',1):.2f}٪ |")
    T+=['','مخرج، تعداد تصمیم‌های اجراشده در همان مسیر و روش است. در مسیرهایی که فرمان تقریباً هیچ‌وقت صفر نشده، تفاوت نتیجه را باید به تغییر کلی رابطهٔ فرمان و گشتاور نسبت داد؛ آن مسیر به‌تنهایی آزمون پُرقدرتی برای ناحیهٔ صفر نیست.','',
        '## تفکیک بذرها، هشدارها و تلاش گشتاور','',
        '| پروفایل | بذر | بهبود آرنج نسبت به R65 (°) | فاصله از R77a (°، مثبت یعنی بدتر) | همهٔ قیود قبول |',
        '|---|---:|---:|---:|:---:|']
    for l in LEVELS:
        for p in x['frozen_tracking_checks'][l]:
            T.append(f"| {labels[l]} | {p['seed']} | {num(p['elbow_gain_deg'])} | {num(p['R77a_late_changed_gap_deg'])} | {'بله' if p['confirmation_pass'] else 'خیر'} |")
        fails=[f"{p['seed']}: "+', '.join(p['failed_safety']+
              [v+'-delivered-effort' for v in p['delivered_effort_failed_guards']]+
              ([] if p['elbow_pass'] else ['کاهش ناکافی خطای آرنج'])+
              ([] if p['R77a_noninferiority'] else ['اختلاف بیشتر از حد مجاز با R77a']))
               for p in x['frozen_tracking_checks'][l] if not p['confirmation_pass']]
        if fails:T+=['',f"- علت‌های رد در {labels[l]}: "+'؛ '.join(fails)+'.','']
    T+=['',f"تعداد بذرهای قبول در معیار سخت‌گیرانهٔ مقایسه با R68، بر پایهٔ تلاش فرمان: {s['native']}/۵، {s['modest']}/۵، {s['elevated']}/۵. معیار جداگانهٔ تلاشِ تحویل‌شده نسبت به R68: {X['native']}/۵، {X['modest']}/۵، {X['elevated']}/۵. معیار تلاشِ تحویل‌شده نسبت به R65: {G['native']}/۵، {G['modest']}/۵، {G['elevated']}/۵.",
       '', 'تلاش در این سند، انتگرال مربع گشتاور است؛ مصرف برق یا انرژی مکانیکی نیست. تفکیک گشتاور فرمان‌داده‌شده، گشتاور تحویلی و فراوانی نزدیکی به سقف هر دو در فایل R78B-strata.csv ثبت شده است.','']
    for l in LEVELS:
        w=x['warning_count_detailed'][l]
        T.append(f"- {labels[l]}: {w['late']} هشدار در بازهٔ دیرهنگام و {w['full']} هشدار در کل اجرا؛ هر هشدار یعنی بیش از ۰٫۱۰ درجه خطای بیشتر از R65 در یک بذر، مفصل و سناریو.")
    if x['worst_cell_warnings']:
        v=x['worst_cell_warnings'][0]
        T+=['',f"بزرگ‌ترین اضافه‌خطا {num(v['excess_over_DOB_deg'])}° در بذر {v['arm'].split('-')[-1]}، مفصل {v['joint']}، کلاس {v['signed_class']}، {labels[v['level']]} و پنجرهٔ {v['window']} بود."]
    T+=['','## تغییر جفت‌شده نسبت به عملگرِ بدون ناحیه','',
        '| پروفایل | تغییرِ دیرهنگام آرنج R65 (°) | تغییر R77a (°) | تغییر R68 (°) | تغییر R77b (°) |',
        '|---|---:|---:|---:|---:|']
    for l in LEVELS[1:]:
        v0=values(x,'native','changed','late');v1=values(x,l,'changed','late')
        T.append('| '+labels[l]+' | '+' | '.join(f'{v1[m]-v0[m]:+.3f}' for m in ('R65','R77a','R68','utility'))+' |')
    T+=['','میانگین‌ها، تفاوتِ زوجِ همان سناریو و روش‌اند. هر دو مسیر و تمام ترکیب‌های بذر، مفصل و پنجره در R78B-paired.csv ثبت شده‌اند. این مطالعه سهم مستقل زمان‌بندی را برآورد نمی‌کند.',
       '',
       f"ممیزی مستقل هر {A['physical_decisions']:,} تصمیم و {A['meter_verified_RK4_substeps']:,} زیرگام ثبت‌شده را بررسی کرد. نقطهٔ ورود بازپخش run_r78b.py و راهنما REPLAY.md است. آزمون محدود به شبیه‌سازی CPU است و سخت‌افزار، مقدار واقعی ناحیهٔ بی‌پاسخ، پایداری ریاضی، اجرای لپ‌تاپ دانشجو، و برتری عمومی یادگیری تقویتی را تأیید نمی‌کند.",'']
    (P/'R78B-report.fa.md').write_text('\n'.join(T),encoding='utf-8')

def chart(x):
    keys=['R65','R77a','R68','utility'];cols=['#283D53','#76659C','#C47E40','#12785F']
    names=['Exact R65 DOB','R77a magnitude gate','R68 predictive hybrid','R77b unchanged']
    stages=['Native','Modest','Elevated']
    Q=x['seed_passes_by_level'];A=x['audit']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#D7E0E9',
        'axes.labelcolor':'#23384A','xtick.color':'#23384A','ytick.color':'#23384A','text.color':'#182C3E','svg.fonttype':'none'})
    f,ax=plt.subplots(1,3,figsize=(15.4,5.25));f.subplots_adjust(left=.055,bottom=.263,right=.975,top=.75,wspace=.31)
    f.text(.055,.949,'R78b  /  One downstream actuator dead-band factor',size=19,weight='bold',va='top')
    f.text(.055,.877,'Exact same observer input  •  Full-scale torque caps preserved  •  No output-torque feedback',
           size=11,color='#316D92',va='top')
    f.text(.055,.078,f"{A['complete']:,}/{A['rollouts']:,} complete. Fixed aggregate checks: "+ 
           " / ".join(f"{Q[k]}/5" for k in LEVELS)+".  Scope: simulation only.",size=9)
    f.text(.055,.043,'Left/middle: lower is better. Right: physical dead-band exposure, not a tracking performance score.',
           size=9,weight='bold')
    for u,title in zip(ax,['A  /  Tracking after simulated changes','B  /  Loaded sham, full episode','C  /  Nonzero command delivered as zero']):
        u.set_title(title,loc='left',size=10.6,weight='bold',pad=11)
        u.set_axisbelow(True);u.grid(axis='y',color='#DDE4EB',linewidth=.7)
    t=np.arange(3)
    for idx,(mode,c) in enumerate(zip(keys,cols)):
        for fig,group,window in ((0,'changed','late'),(1,'shamL','full')):
            ax[fig].bar(t+(idx-1.5)*.19,[values(x,l,group,window)[mode] for l in LEVELS],.169,color=c)
    for j in (0,1):
        ax[j].set(xticks=t,xticklabels=stages,ylabel='Mean elbow RMSE (deg)')
        ax[j].tick_params(axis='x',labelsize=9)
    p=[(l,k) for l in LEVELS[1:] for k in ('gravity-loaded','near-vertical')]
    u=np.arange(4)
    for j,(mode,axis,color,hatch) in enumerate([('R65',0,cols[0],None),('R65',1,cols[0],'///'),
            ('utility',0,cols[3],None),('utility',1,cols[3],'///')]):
        ax[2].bar(u+(j-1.5)*.17,[coverage(x,l,k,mode,axis) for l,k in p],.153,
                  color=color,hatch=hatch,edgecolor='white' if hatch else 'none')
    ax[2].set(xticks=u,xticklabels=['Mod. gravity','Mod. vertical','Elev. gravity','Elev. vertical'],
              ylabel='Share of decisions (%)')
    ax[2].tick_params(axis='x',labelsize=8,rotation=16)
    ax[2].text(.03,.94,'Solid: joint 1  /  Hatched: joint 2',transform=ax[2].transAxes,size=8,va='top')
    from matplotlib.patches import Patch
    f.legend(handles=[Patch(color=c,label=n) for c,n in zip(cols,names)],ncols=4,bbox_to_anchor=(.50,.156),
             loc='center',frameon=False)
    for ext in ('png','svg'):f.savefig(D/f'R78B-figure.{ext}',dpi=180,facecolor='white')
    plt.close(f)

if __name__=='__main__':result()
