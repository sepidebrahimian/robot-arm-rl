"""R79 independent read-only score recomputation and report; no controller runs."""
from collections import defaultdict
from io import BytesIO
from statistics import mean
from zipfile import ZipFile
import csv
import importlib.util
import json
import sys
import numpy as np
from run_r79 import (D,P,W,rc,lag,SEEDS,COLUMNS,LEVELS,N_B,N_CASE,schema,open_lock,frozen,load,save,sha,bundle,a)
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
        p=P/f'R79-test-block-{i}.zip'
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
                cmd=v[:,7:9];dt=v[:,16];out=v[:,20:22];sub=v[:,22];origin=v[:,23]
                d=lag.LEVELS[l]
                expected=np.zeros_like(cmd)
                if n>d:expected[d:]=cmd[:n-d]
                lag.bits(out,expected)
                np.testing.assert_array_equal(origin,np.arange(n)-d)
                assert np.all(abs(out)<=lag.CAP+1e-14)
                if l=='native':lag.bits(out,cmd)
                assert np.all((sub>=1)&(sub<=10)) and np.all(sub==np.rint(sub))
                np.testing.assert_allclose(sub*.002,dt,rtol=0,atol=2e-15)
                assert int(np.sum(sub))==r['n_verified_RK4_substeps']
                assert int(np.sum(origin<0))==r['n_initial_zero_buffer_intervals']
                np.testing.assert_array_equal(np.sum(dt[:,None]*cmd**2,axis=0),r['command_effort_Nm2_s'])
                np.testing.assert_array_equal(np.sum(dt[:,None]*out**2,axis=0),r['delivered_effort_Nm2_s'])
                if r['complete']:
                    np.testing.assert_allclose(np.sum(dt[:,None]*out**2,axis=0),
                        np.sum(dt[:n-d,None]*cmd[:n-d]**2,axis=0),rtol=0,atol=3e-13)
                np.testing.assert_array_equal(np.mean(abs(out)>=.99*lag.CAP,axis=0),r['delivered_near_limit'])
                np.testing.assert_array_equal(np.sum((abs(out-cmd)>.02)&(origin[:,None]>=0),axis=0),
                                              r['after_fill_receipt_gap_above_0p02_Nm'])
                for key,lo,hi,N,col,factor in [('startup_full_window_rmse_deg',.02,.12,6,slice(1,3),180/np.pi),
                       ('terminal_full_window_rmse_deg',3.80,4.,11,slice(1,3),180/np.pi),
                       ('terminal_full_window_speed_rad_s',3.80,4.,11,slice(5,7),1.)]:
                    view=v[np.flatnonzero((v[:,0]>=lo-1e-10)&(v[:,0]<=hi+1e-10)),col]
                    if len(view)!=N:assert r[key] is None
                    else:np.testing.assert_allclose(np.sqrt(np.mean(view**2,axis=0))*factor,r[key],rtol=0,atol=3e-13)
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
    v['after_fill_receipt_gap_above_0p02_Nm']=np.sum([r['after_fill_receipt_gap_above_0p02_Nm'] for r in rows],axis=0).tolist()
    v['steps']=sum(r['steps'] for r in rows)
    for key in ('startup_full_window_rmse_deg','terminal_full_window_rmse_deg','terminal_full_window_speed_rad_s'):
        values=[r[key] for r in rows if r[key] is not None]
        v[key+'_n']=len(values);v[key]=np.mean(values,axis=0).tolist() if values else None
    return v

def grouped(rows):
    A=defaultdict(list)
    for r in rows:A[r['arm']].append(r)
    B={}
    for k,t in A.items():
        w={i:stat(a.select_rows(t,plant=i) if i.startswith('sham') else a.select_rows(t,tier=i))
           for i in ('sham0','shamL','rest','moving','changed')}
        for name in ('gravity-loaded','near-vertical'):
            for g in ('sham0','shamL','rest','moving','changed','all'):
                m=[r for r in t if r['posture']==name]
                q= m if g=='all' else a.select_rows(m,plant=g) if g.startswith('sham') else a.select_rows(m,tier=g)
                w[name+':'+g]=stat(q)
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
                 for g in U}
    return x

def row_value(r,k,j):return (r[k] or [20.,20.])[j]

def diagnostics(R):
    B={(r['case_id'],r['actuator_level_offline_only']):r for r in R if r['arm']=='dob'}
    paired={(r['case_id'],r['arm'],r['actuator_level_offline_only']):r for r in R}
    warnings=[];changes=[];ag=defaultdict(list);hits=defaultdict(lambda:np.zeros(2,dtype=np.int64));step_h=defaultdict(int);fill_h=defaultdict(int)
    full=['level','arm','case_id','signed_class','route','posture','noise','time','condition_group','completed',
          'early_J1_deg','early_J2_deg','late_J1_deg','late_J2_deg','full_J1_deg','full_J2_deg',
          'sustained','end_band','command_effort_J1_Nm2_s','command_effort_J2_Nm2_s',
          'delivered_effort_J1_Nm2_s','delivered_effort_J2_Nm2_s',
          'near_command_limit1','near_command_limit2','near_delivered_limit1','near_delivered_limit2',
          'after_fill_command_minus_delivery_gt_0p02_count1','after_fill_command_minus_delivery_gt_0p02_count2',
          'zero_buffer_intervals','startup_J1_deg','startup_J2_deg','terminal_J1_deg','terminal_J2_deg',
          'terminal_speed_J1_rad_s','terminal_speed_J2_rad_s']
    with (D/'R79-strata.csv').open('w',newline='') as F:
        w=csv.writer(F);w.writerow(full)
        for r in sorted(R,key=lambda v:(v['actuator_level_offline_only'],v['plant'],v['case_id'],v['arm'])):
            s=r['actuator_level_offline_only'];c=r['case_id'];arm=r['arm'];group=r['plant'] if r['plant'].startswith('sham') else 'changed'
            w.writerow([s,arm,c,r['plant'],r['route_kind'],r['posture'],r['noise'],r['tier'],group,r['complete'],
                *(r['early'] or [None,None]),*(r['late'] or [None,None]),*(r['rmse'] or [None,None]),r['sustained'],r['finish_band'],
                *r['command_effort_Nm2_s'],*r['delivered_effort_Nm2_s'],*r['near_motor'],*r['delivered_near_limit'],
                *r['after_fill_receipt_gap_above_0p02_Nm'],r['n_initial_zero_buffer_intervals'],
                *(r['startup_full_window_rmse_deg'] or [None,None]),*(r['terminal_full_window_rmse_deg'] or [None,None]),
                *(r['terminal_full_window_speed_rad_s'] or [None,None])])
            b1=B[c,s];other=paired[c,arm,'native']
            hits[s,arm,r['posture']]+=r['after_fill_receipt_gap_above_0p02_Nm'];step_h[s,arm,r['posture']]+=r['steps'];fill_h[s,arm,r['posture']]+=r['n_initial_zero_buffer_intervals']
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
    with (D/'R79-paired.csv').open('w',newline='') as F:
        keys=list(changes[0]);w=csv.DictWriter(F,fieldnames=keys);w.writeheader();w.writerows(changes)
    pp=[dict(arm=k[0],level=k[1],posture=k[2],group=k[3],window=k[4],joint=k[5],n=len(v),
             mean_paired_physics_shift_deg=float(mean(v))) for k,v in sorted(ag.items())]
    warnings.sort(key=lambda q:q['excess_over_DOB_deg'],reverse=True)
    save(D/'R79-warnings.json',warnings)
    return pp,warnings,[{'level':k[0],'arm':k[1],'posture':k[2],'after_fill_receipt_gap_above_0p02_Nm_by_joint':v.tolist(),'total_decisions':step_h[k],'post_fill_decisions':step_h[k]-fill_h[k]}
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
       'delay_exposure_profile_route_arm_counts':coverage,'warning_count_per_level':{l:sum(w['level']==l for w in W2) for l in LEVELS},
       'warning_count_detailed':{l:{k:sum(w['level']==l and w['window']==k for w in W2) for k in ('late','full')}
                                 for l in LEVELS},'worst_cell_warnings':W2[:15],'audit':logs,
       'no_static_timing_attribution_attempt':True,'exact_R77b_candidate_no_train':True,
       'actuator_arrival_delays_ms':{k:v*20 for k,v in lag.LEVELS.items()},'startup_prebuffer_Nm':[0.,0.],
       'completion_by_profile':{l:{arm:g['all']['complete'] for arm,g in A[l].items()} for l in LEVELS},
       'ending_early_cases':[{'case_id':r['case_id'],'arm':r['arm'],'level':r['actuator_level_offline_only'],'steps':r['steps'],
             'last_time_s':r.get('last_time_s'),'plant':r['plant'],'reason':r.get('end_reason')} for r in R if not r['complete']],
       'observable_motor_side_telemetry_only':True,'native_viscous_no_friction_from_R78a_or_R78b_deadzone':True}
    save(D/'R79-audit.json',logs);save(D/'R79-summary.json',H)
    render(H);chart(H)
    F=[P/x for x in ('PROTOCOL.md','REPLAY.md','requirements.txt','delay.py','bank.py','run_r79.py',
        'audit_r79.py','R79-report.fa.md','R79-preflight.zip','R79-test-locked.zip')]
    F += [D/x for x in ('R79-audit.json','R79-summary.json','R79-strata.csv','R79-paired.csv','R79-warnings.json',
                       'R79-figure.png','R79-figure.svg','frozen.json','split-audit.json')]
    F += sorted(P.glob('R79-test-block-*.zip'))
    bundle(P/'R79-results-audited.zip',[(f,str(f.relative_to(P))) for f in F])
    print('FINAL',{'complete':logs['complete'],'rollouts':logs['rollouts'],'decisions':logs['physical_decisions'],
        'confirm':p,'R68_guard':q,'delivered_vs_DOB_guard':k,'warnings':H['warning_count_per_level']},flush=True)

def num(v):return f'{float(v):.3f}'

def values(H,l,g,k,j=1):
    return {m:mean(x['groups'][g][m][k][j] for x in H['frozen_tracking_checks'][l])
            for m in ('R65','R77a','utility','R68','adaptive','always')}

def coverage(H,l,p,method,j):
    q=[x for x in H['delay_exposure_profile_route_arm_counts']
       if x['level']==l and x['posture']==p and (x['arm']=='dob' if method=='R65' else x['arm'].startswith('u-'))]
    return 100*sum(x['after_fill_receipt_gap_above_0p02_Nm_by_joint'][j] for x in q)/sum(x['total_decisions'] for x in q)

def render(x):
    labels={'native':'بدون تأخیر','lag20':'۲۰ میلی‌ثانیه','lag40':'۴۰ میلی‌ثانیه'}
    A=x['audit'];q=x['seed_passes_by_level'];s=x['R68_strict_command_side_pass_count_by_level']
    G=x['delivered_effort_passes_vs_DOB_by_level'];X=x['R68_separate_delivered_effort_passes']
    T=['# R79 | اثر تأخیر گشتاور روی بازوی دو‌مفصلیِ شبیه‌سازی‌شده','',
       f"**{x['all_pass_count']} از ۱۵ بررسی بذر و تأخیر** همهٔ معیارهای عملکردی و محدودیت تلاشِ از پیش ثبت‌شده را گذراندند. "
       f"{A['complete']:,} از {A['rollouts']:,} اجرا کامل شد؛ توقف فیزیکی احتمالی از جدول حذف نشده است.",'',
       '## سؤال و روش','',
       'اگر گشتاور واقعی ۲۰ یا ۴۰ میلی‌ثانیه دیرتر از فرمان به مفصل برسد، آیا R77b بدون یادگیری یا تنظیم تازه همچنان دقیق می‌ماند؟ فقط یک صف پس از ثبت فرمان گشتاور گذاشتیم. در نتیجه هر کنترل‌کننده و ناظر همان اطلاعات سمت موتور را داشت؛ گشتاور رسیده، اندازهٔ تأخیر و داخل صف فقط برای ممیزی در دسترس بودند. در ابتدای اجرا صف خالی بود: تا رسیدن اولین فرمان، گشتاور دریافتی صفر است. حالت بدون تأخیر دقیقاً همان فرمان اولیه را به انتگرال‌گیر می‌دهد. اعداد ۲۰ و ۴۰ میلی‌ثانیه یک یا دو نمونه در نرخ ۵۰ هرتز هستند، نه اندازه‌گیری بازوی واقعی. تعریف تأخیر گسسته با [مستند اصلی Simulink](https://www.mathworks.com/help/simulink/slref/delay.html) سازگار است.','',
       'هیچ‌کدام از ناحیهٔ بی‌پاسخ R78b، اصطکاک غیرخطی R78a، تأخیر حسگر، تنظیم پاداش یا تغییر الگوریتم وارد نشد. هر ۶۴ حالت پایه در هر سه تأخیر و همهٔ روش‌ها با مرجع، حالت شروع، تغییر یا شاهد، نوار نویز و تخمین اولیهٔ مشترک اجرا شد. سه مشخصهٔ تأخیر، به معنی سه تکرار مستقل سخت‌افزاری نیست.','',
       '## پس از تغییر بار یا اصطکاک ویسکوز: خطای دیرهنگام آرنج','',
       '| تأخیر | R65 DOB (°) | R77a (°) | R68 ترکیبی (°) | تطبیقی بدون DOB (°) | R77b بدون تنظیم (°) | بذر قبول |',
       '|---|---:|---:|---:|---:|---:|:---:|']
    for l in LEVELS:
        v=values(x,l,'changed','late')
        T.append('| '+labels[l]+' | '+' | '.join(num(v[m]) for m in ('R65','R77a','R68','adaptive','utility'))+f' | {q[l]}/5 |')
    T+=['','R68 روش ترکیبیِ پیش‌بین با خبرهٔ یادگرفته‌شده و پیش‌نمایش مسیر مرجع شناخته‌شده است؛ کلاسیک خالص نیست. R65 DOB و گشتاور محاسباتی تطبیقی این مقایسه، فرمان یادگرفته‌شده ندارند.','',
          '## شاهدهای بدون رخداد: خطای کل اجرا، هر دو مفصل','',
          '| تأخیر | شاهد | R65، J1 / J2 (°) | R68، J1 / J2 (°) | R77b، J1 / J2 (°) |',
          '|---|---|---:|---:|---:|']
    for l in LEVELS:
        for title,g in (('بی‌بار','sham0'),('باردار','shamL')):
            v0=values(x,l,g,'full',0);v1=values(x,l,g,'full',1)
            T.append('| '+labels[l]+' | '+title+' | '+' | '.join(num(v0[m])+' / '+num(v1[m]) for m in ('R65','R68','utility'))+' |')
    T+=['','## تفکیک بذرها و رسیدن به معیار انتهای مسیر','',
        'معیار انتهای مسیر: هر دو مفصل در تمام نمونه‌های ۳٫۸۰ تا ۴٫۰۰ ثانیه حداکثر ۰٫۷۵ درجه خطا داشته باشند. این معیار با کامل‌شدن حلگر یکی نیست. هدف، حداقل ۷۵٪ پایانِ قابل‌قبول در هر گروه تغییر حین سکون یا حرکت است.','',
        '| تأخیر | بذر | بهبود آرنج نسبت به R65 (°) | فاصله از R77a (°) | پایان R65 ← R77b، سکون / حرکت | همه قیود |',
        '|---|---:|---:|---:|---:|:---:|']
    for l in LEVELS:
        for p in x['frozen_tracking_checks'][l]:
            gg=p['groups']; ratios=[]
            for g in ('rest','moving'):
                n=gg[g]['R65']['n']
                ratios.append(f"{round(gg[g]['R65']['finish']*n)}/{n} ← {round(gg[g]['utility']['finish']*n)}/{n}")
            T.append(f"| {labels[l]} | {p['seed']} | {num(p['elbow_gain_deg'])} | {num(p['R77a_late_changed_gap_deg'])} | {' / '.join(ratios)} | {'بله' if p['confirmation_pass'] else 'خیر'} |")
        fails=[f"{p['seed']}: "+', '.join(p['failed_safety']+
              [v+'-delivered-effort' for v in p['delivered_effort_failed_guards']]+
              ([] if p['elbow_pass'] else ['کاهش ناکافی خطای آرنج'])+
              ([] if p['R77a_noninferiority'] else ['اختلاف بیشتر از حد مجاز با R77a']))
               for p in x['frozen_tracking_checks'][l] if not p['confirmation_pass']]
        if fails:T+=['',f"- علت‌های رد در {labels[l]}: "+'؛ '.join(fails)+'.','']
    T+=['','راهنمای نام قیود: finish رسیدن به معیار انتهای مسیر؛ sustained ماندن هر دو مفصل در باند خطا در پنجرهٔ بازیابی؛ sham0 و shamL شاهد بی‌بار و باردار؛ rest و moving تغییر حین مکث یا حرکت؛ late و full خطای دیرهنگام یا کل اجرا؛ J1 شانه، J2 آرنج.','',
       '## عوارض، تلاش گشتاور و شاهد فعال‌بودن تأخیر','',
       f"در مقایسهٔ سخت‌گیرانهٔ R68 تعداد بذر قبول بر پایهٔ تلاش فرمان: {s['native']}/۵، {s['lag20']}/۵، {s['lag40']}/۵. معیار جداگانهٔ تلاش تحویل‌شده نسبت به R68: {X['native']}/۵، {X['lag20']}/۵، {X['lag40']}/۵؛ نسبت به R65: {G['native']}/۵، {G['lag20']}/۵، {G['lag40']}/۵.",
       '', 'تلاش، انتگرال مربع گشتاور است؛ مصرف برق یا انرژی مکانیکی نیست. جابه‌جایی زمانیِ گشتاور به معنی تغییر حد گشتاور نیست. در افق ثابت هیچ فرمانی پس از پایان آزمایش به زور به بازو نمی‌رسد و در خروجی‌های زودرس، تلاش کم دلیلی برای بهتر بودن نیست.','',
       '| تأخیر | تعداد توقف زودرس کل | هشدار دیرهنگام هر مفصل | هشدار کل اجرا هر مفصل | بیش از ۰٫۰۲ N·m اختلاف فرمان و تحویل پس از پر شدن صف، R77b J1 / J2 |',
       '|---|---:|---:|---:|---:|']
    for l in LEVELS:
        w=x['warning_count_detailed'][l]
        early=sum(1 for r in x['ending_early_cases'] if r['level']==l)
        rr=[r for r in x['delay_exposure_profile_route_arm_counts'] if r['level']==l and r['arm'].startswith('u-')]
        def pct(k):return 100*sum(r['after_fill_receipt_gap_above_0p02_Nm_by_joint'][k] for r in rr)/sum(r['post_fill_decisions'] for r in rr)
        rates=[pct(0),pct(1)]
        T.append(f"| {labels[l]} | {early} | {w['late']} | {w['full']} | {rates[0]:.1f}٪ / {rates[1]:.1f}٪ |")
    T+=['','هشدار یعنی خطای R77b در یک بذر، سناریو، مفصل و پنجره بیش از ۰٫۱۰ درجه بالاتر از R65 بود. یک اجرای خاص ممکن است در چند پنجره یا مفصل هشدار بگیرد.','']
    if x['worst_cell_warnings']:
        v=x['worst_cell_warnings'][0]
        T.append(f"بزرگ‌ترین اضافه‌خطا {num(v['excess_over_DOB_deg'])}° برای بذر {v['arm'].split('-')[-1]}، مفصل {v['joint']}، شرط {v['signed_class']}، {labels[v['level']]} و پنجرهٔ {v['window']} بود.")
    T+=['','## تفاوت جفت‌شده با اجرای همان روش بدون تأخیر','',
        '| تأخیر | تغییر دیرهنگام آرنج R65 (°) | R77a (°) | R68 (°) | R77b (°) |',
        '|---|---:|---:|---:|---:|']
    for l in LEVELS[1:]:
        v0=values(x,'native','changed','late');v1=values(x,l,'changed','late')
        T.append('| '+labels[l]+' | '+' | '.join(f'{v1[m]-v0[m]:+.3f}' for m in ('R65','R77a','R68','utility'))+' |')
    T+=['','در محاسبهٔ بالا، همان مرجع، پارامترها و نوار نویز با حالت بدون تأخیر جفت شده‌اند. تفکیک مسیر عمودی و گرانشی، خطای ۱۲۰ میلی‌ثانیهٔ ابتدایی و سرعت و خطای انتهایی هر مفصل در R79-strata.csv ثبت شده است. این آزمون، اثر فیزیکی رسیدن دیرهنگام فرمان است، نه اثبات اثر مستقل زمان‌بندی گزینش اصلاح R77b.','',
       f"حین اجرا بر {A['meter_verified_RK4_substeps']:,} زیرگام واقعی نظارت شد؛ ممیزی جداگانه {A['physical_decisions']:,} تصمیم ذخیره‌شده را از روی گشتاورها، شمارهٔ فرمان مبدا و شمار زیرگام‌ها بازحساب کرد. حالت پیوستهٔ هر زیرگام در آزمون نهایی دوباره شبیه‌سازی نشده است. منبع روی CPU اجرا شد؛ دادهٔ سخت‌افزار، تأخیر کسری، نوسان زمانی و پایداری ریاضی تأیید نشده‌اند.",'']
    (P/'R79-report.fa.md').write_text('\n'.join(T),encoding='utf-8')

def chart(x):
    keys=['R65','R77a','R68','utility'];cols=['#283D53','#76659C','#C47E40','#12785F']
    names=['Exact R65 DOB','R77a magnitude gate','R68 predictive hybrid','R77b unchanged']
    stages=['0 ms','20 ms','40 ms']
    Q=x['seed_passes_by_level'];A=x['audit']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#D7E0E9',
        'axes.labelcolor':'#23384A','xtick.color':'#23384A','ytick.color':'#23384A','text.color':'#182C3E','svg.fonttype':'none'})
    f,ax=plt.subplots(1,3,figsize=(15.4,5.25));f.subplots_adjust(left=.055,bottom=.263,right=.975,top=.75,wspace=.31)
    f.text(.055,.949,'R79  /  Isolated post-drive command latency',size=19,weight='bold',va='top')
    f.text(.055,.877,'0, 1 or 2 control holds  •  Cold FIFO  •  Same upstream feedback on every controller',
           size=11,color='#316D92',va='top')
    f.text(.055,.078,f"{A['complete']:,}/{A['rollouts']:,} complete. Fixed aggregate checks: "+ 
           " / ".join(f"{Q[k]}/5" for k in LEVELS)+".  Scope: simulation only.",size=9)
    f.text(.055,.043,'Left/middle: lower is better. Right: average terminal-band rate across all five frozen policies.',
           size=9,weight='bold')
    for u,title in zip(ax,['A  /  Tracking after simulated changes','B  /  Loaded sham, full episode','C  /  Changed-case terminal settling']):
        u.set_title(title,loc='left',size=10.6,weight='bold',pad=11)
        u.set_axisbelow(True);u.grid(axis='y',color='#DDE4EB',linewidth=.7)
    t=np.arange(3)
    for idx,(mode,c) in enumerate(zip(keys,cols)):
        for fig,group,window in ((0,'changed','late'),(1,'shamL','full')):
            ax[fig].bar(t+(idx-1.5)*.19,[values(x,l,group,window)[mode] for l in LEVELS],.169,color=c)
        finish=lambda l: 100*mean(q['groups']['changed'][mode]['finish'] for q in x['frozen_tracking_checks'][l])
        ax[2].bar(t+(idx-1.5)*.19,[finish(l) for l in LEVELS],.169,color=c)
    for j in (0,1):ax[j].set(xticks=t,xticklabels=stages,ylabel='Mean elbow RMSE (deg)')
    ax[2].set(xticks=t,xticklabels=stages,ylabel='End-band pass (%)',ylim=(0,106))
    ax[2].axhline(75.,c='#708493',linewidth=.9,ls=':')
    from matplotlib.patches import Patch
    f.legend(handles=[Patch(color=c,label=n) for c,n in zip(cols,names)],ncols=4,bbox_to_anchor=(.50,.156),
             loc='center',frameon=False)
    for ext in ('png','svg'):f.savefig(D/f'R79-figure.{ext}',dpi=180,facecolor='white')
    plt.close(f)

if __name__=='__main__':result()
