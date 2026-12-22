"""Read-only raw audit and preregistered R81 route-cluster attribution decision."""
from collections import Counter,defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import mean
from zipfile import ZipFile
import csv,json
import numpy as np
from run_r81 import D,P,W,BLOCK,shards,open_lock,frozen,load,save,sha,bundle,m,plan,stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def raw():
    frozen();LK=open_lock()
    bank={r['id']:r for r in load(D/'test-cases.json')}
    seen=set();rows=[];meta=[];decisions=0; rk=0
    for i,arch in enumerate(shards('test')):
        with ZipFile(arch) as Z:
            assert Z.testzip() is None
            for f in ('frozen.json','test-lock.json','test-fits.json'):
                assert Z.read('run/'+f)==(D/f).read_bytes()
            p=json.loads(Z.read(f'run/test-{i:02d}.json'))
            with np.load(BytesIO(Z.read(f'run/test-{i:02d}-traces.npz')),allow_pickle=False) as t:
                arr,K=t['steps'],t['keys']
            n=16*len(m.PROFILES)*len(LK['canonical_test_jobs'])
            assert len(p['rows'])==n and arr.shape==(n,200,len(m.COLUMNS)) and p['trace_columns']==list(m.COLUMNS)
            for x,key,r in zip(arr,K,p['rows'],strict=True):
                c,a,l=key
                assert (c,a,l)==(r['case_id'],r['arm'],r['actuator_level_offline_only']) and (c,a,l) not in seen
                seen.add((c,a,l))
                cas=bank[c];assert r['independent_route']==cas['route']['family'] and r['posture']==cas['route']['posture']
                n=r['steps'];v=x[:n]
                assert n>0 and np.isnan(x[n:]).all()
                t=v[:,0];E=np.rad2deg(v[:,1:3])
                np.testing.assert_allclose(np.sqrt(np.mean(E*E,axis=0)),r['rmse'],atol=2e-12,rtol=0.)
                tt=t-cas['event_step']*.02;late=(tt>1.+1e-9)&(tt<=2.4+1e-9)
                if late.any():np.testing.assert_allclose(np.sqrt(np.mean(E[late]**2,axis=0)),r['late'],atol=2e-12,rtol=0.)
                else:assert r['late'] is None
                finish=t>=3.80-1e-10;sustain=(tt>=2.2-1e-10)&(tt<=2.4+1e-10)
                assert (finish.sum()==11 and np.max(np.abs(E[finish]))<=.75+1e-12)==r['finish_band']
                assert (sustain.sum()==11 and np.max(np.abs(E[sustain]))<=.75+1e-12)==r['sustained']
                assert not r['complete'] or (n==200 and abs(t[-1]-4.)<1e-8)
                dt=v[:,16];u=v[:,7:9];d=v[:,9:11];y=v[:,20:22];src=v[:,23];arrived=v[:,24:26];y0=v[:,26:28];sub=v[:,22]
                k,db=m.act.PROFILES[l]
                np.testing.assert_array_equal(src,np.arange(n)-k)
                prec=np.zeros_like(u);base=np.zeros_like(d)
                if n>k:prec[k:]=u[:n-k];base[k:]=d[:n-k]
                np.testing.assert_array_equal(arrived,prec)
                filt=lambda z:np.sign(z)*np.maximum(0,(np.abs(z)-np.asarray(db))/(1-np.asarray(db)/m.LIM))
                np.testing.assert_allclose(y,filt(prec),atol=5e-14,rtol=0.)
                np.testing.assert_allclose(y0,filt(base),atol=5e-14,rtol=0.)
                np.testing.assert_allclose(dt,.002*sub,rtol=0.,atol=2e-15)
                assert np.all((sub>=1)&(sub<=10)&(sub==np.rint(sub))) and sum(sub)==r['n_verified_RK4_substeps']
                for field,Z1 in [('command_effort_Nm2_s',u),('delivered_effort_Nm2_s',y),
                                 ('command_dose_Nm2_s',u-d),('delivered_dose_Nm2_s',y-y0)]:
                    np.testing.assert_array_equal(np.sum(dt[:,None]*Z1**2,axis=0),r[field])
                assert np.all(abs(u)<=m.LIM+1e-12) and np.all(abs(y)<=m.LIM+1e-12)
                du=np.diff(u,axis=0) if n>1 else np.zeros((1,2))
                np.testing.assert_array_equal(np.mean(abs(du),axis=0),r['mean_abs_delta_command_Nm'])
                np.testing.assert_array_equal(np.sum(du**2,axis=0),r['sumsq_delta_command_Nm2'])
                if r['mode'] in ('proposal','utility'):
                    ready=min(n,m.rb.READY);g=v[:,11];utility=v[:,13];beta=v[:,14]
                    assert r['candidate_options_per_eligible_decision']==1 and r['known_reference_preview']==0
                    assert r['nominal_forecast_calls']==n-ready and np.isfinite(utility[ready:]).all() and np.isnan(utility[:ready]).all()
                    x=np.clip(utility[ready:]/m.rb.WIDTH,0.,1.);target=m.rb.PROBE_GAIN*x*x*(3.-2.*x)
                    np.testing.assert_allclose(g[ready:],target,rtol=0.,atol=2e-15)
                    np.testing.assert_array_equal(beta[ready:]*g[ready:],v[ready:,15])
                    assert np.all(u[g==0.]==d[g==0.])
                decisions+=n;rk+=int(sum(sub));rows.append(r)
            assert p['physical_outer_decisions']==sum(r['steps'] for r in p['rows'])
        meta.append(dict(name=arch.name,bytes=arch.stat().st_size,sha256=sha(arch)))
    assert len(rows)==len(seen)==192*len(m.PROFILES)*len(LK['canonical_test_jobs'])
    return rows,dict(rollouts=len(rows),completed=sum(r['complete'] for r in rows),decisions=decisions,physical_substeps=rk,
        role_count=len(LK['canonical_test_jobs']),rows_with_late_or_full_failure_penalty=sum(not r['complete'] for r in rows),
        locked_cases=192,independent_routes=12,raw_shards=meta,additional_simulations_done=0)

def tail(rs,w,j):
    vals=[stats.err(r,w,j) for r in rs]
    return dict(mean=float(mean(vals)),p95=float(np.quantile(vals,.95)),max=max(vals),n=len(vals))

def describe(rows):
    by=stats.banks(rows)
    out={}
    for arm,vals in by.items():
        d={}
        for p in m.PROFILES:
            d[p]={}
            for g in stats.GROUPS:
                rs=[r for r in vals if stats.group(r)==g and r['actuator_level_offline_only']==p]
                d[p][g]={'completed':sum(r.get('complete_flag_all_fixed_actors',r['complete']) for r in rs),
                        'terminal_rate':float(mean(r['finish_band'] for r in rs)),
                        'sustained_rate':float(mean(r['sustained'] for r in rs)),
                        'windows':{w:{str(j+1):tail(rs,w,j) for j in (0,1)} for w in stats.WINDOW}}
        out[arm]=d
    worst={}
    for p in m.PROFILES:
        worst[p]={}
        for g in stats.GROUPS:
            worst[p][g]={}
            for w in stats.WINDOW:
                worst[p][g][w]={}
                for j in ('1','2'):
                    q=max(stats.RL,key=lambda k:out[k][p][g]['windows'][w][j]['mean'])
                    worst[p][g][w][j]={'worst_arm':q,**out[q][p][g]['windows'][w][j]}
    return by,out,worst

def warn(by):
    weak={(r['case_id'],r['actuator_level_offline_only']):r for r in by['R65']}
    rows=[]
    for arm,rs in by.items():
        if arm in ('RLmean','R65'):continue
        for r in rs:
            q=weak[r['case_id'],r['actuator_level_offline_only']]
            for w in stats.WINDOW:
                for j in range(2):
                    v,b=stats.err(r,w,j),stats.err(q,w,j)
                    if v-b>.10:
                        rows.append(dict(arm=arm,case_id=r['case_id'],group=stats.group(r),noise=r['noise'],
                          timing=r['tier'],route=r['independent_route'],posture=r['posture'],
                          profile=r['actuator_level_offline_only'],window=w,joint=j+1,RMSE=v,R65=b,difference=v-b,
                          stopped_early=not r['complete']))
    rows.sort(key=lambda x:x['difference'],reverse=True)
    save(D/'R81-warnings.json',rows)
    return rows

def write_rows(R):
    table=[]
    for r in R:
        a={f:r[f] for f in ('arm','mode','case_id','independent_route','posture','route_kind','plant','noise','tier','actuator_level_offline_only',
             'complete','steps','finish_band','sustained','nominal_forecast_calls','candidate_options_per_eligible_decision','known_reference_preview')}
        a.update(condition_group=stats.group(r),termination_reason=r.get('end_reason'),last_time_s=r.get('last_time_s'))
        for w in stats.WINDOW:
            for j in range(2):
                k=stats.WINDOW[w]
                a[f'observed_{w}_J{j+1}_deg']=r[k][j] if r[k] is not None else None
                a[f'analysis_{w}_J{j+1}_deg']=stats.err(r,w,j)
        for k in stats.EFFORT+stats.DOSE+('mean_abs_delta_command_Nm','sumsq_delta_command_Nm2','near_motor','delivered_near_limit'):
            for j in (0,1):a[f'{k}_J{j+1}']=r[k][j]
        table.append(a)
    out=D/'R81-rollouts.csv'
    with out.open('w',newline='') as F:
        w=csv.DictWriter(F,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    return out

def valid_superiority(d):
    return all(d[w]['mean_deg']<=-plan.PRACTICAL_DEG and d[w]['simultaneous98p75_marginal_deg'][1]<0. for w in stats.WINDOW)
def valid_inferiority(d):
    return all(d[w]['mean_deg']>=plan.PRACTICAL_DEG and d[w]['simultaneous98p75_marginal_deg'][0]>0. for w in stats.WINDOW)
def valid_equivalence(d):
    return all(-plan.PRACTICAL_DEG<d[w]['simultaneous98p75_marginal_deg'][0] and d[w]['simultaneous98p75_marginal_deg'][1]<plan.PRACTICAL_DEG
               for w in stats.WINDOW)

def analysis(by,lock):
    pr=lock['roles']['proposal'];ct=lock['roles']['classical']
    A=by['RLmean'];names={'strong_classical':ct['best_error'],'one_proposal_performance':pr['best_error'],
        'one_proposal_dose':pr['dose'],'sign_fixed':pr['sign'],'pd_dev':pr['pd'],'classical_eligible':ct['guard_eligible']}
    pairs={}
    for role,arm in names.items():
        if arm is not None:
            v=stats.contrasts(A,by[arm]);fails,eff=stats.compare(A,by[arm])
            pairs[role]={'arm':arm,'two_window_contrast_RL_minus_comparator':v,
                         'per_route_guard_failures_RL_vs_comparator':fails,'per_route_guard_effort_RL_vs_comparator':eff}
    ds=stats.dose(by[pr['dose']],A)
    v={k:pairs[k]['two_window_contrast_RL_minus_comparator'] for k in pairs}
    sd={}
    for arm in stats.RL:
        sd[arm]={}
        for k in ('one_proposal_performance','one_proposal_dose','strong_classical'):
            s=stats.contrasts(by[arm],by[names[k]])
            sd[arm][k]={w:s[w]['mean_deg'] for w in stats.WINDOW}
    joint_seed_count=sum(all(sd[a][k][w]<=-plan.PRACTICAL_DEG for k in ('one_proposal_performance','one_proposal_dose','strong_classical') for w in stats.WINDOW) for a in stats.RL)
    qualified_dose=lock['dose_matched_in_dev'] and ds['all_match']
    clearance=not any(pairs[k]['per_route_guard_failures_RL_vs_comparator'] for k in ('one_proposal_performance','one_proposal_dose','strong_classical'))
    if qualified_dose and clearance and joint_seed_count>=4 and all(valid_superiority(v[k]) for k in ('one_proposal_performance','one_proposal_dose','strong_classical')):
        decision='learned_increment_supported_under_registered_simulation'
    elif qualified_dose and valid_equivalence(v['one_proposal_dose']):
        decision='practical_equivalence_of_proposals_with_matched_dose'
    elif valid_inferiority(v['one_proposal_performance']) or valid_inferiority(v['strong_classical']):
        decision='specified_nonlearner_outperforms_hybrid_in_both_windows'
    else:
        decision='inconclusive_or_window_tradeoff_no_unique_learning_claim'
    return dict(paired_route_cluster_bootstrap=plan.BOOTS,bootstrap_seed=plan.BOOT_SEED,route_cluster_count=12,
                profiles_pooled_equally=True,decision=decision,heldout_dose=ds,interpretable_equal_dose=qualified_dose,
                broad_guard_clear=clearance,per_seed_directions=sd,joint_seed_margin_pass_count=joint_seed_count,
                comparisons=pairs,not_a_timing_causal_or_pure_DDPG_proof=True)

def report(log,S,H,W0,lock):
    T=['# R81 | سهم شبکه یا سهم کنترل و دروازه؟','',
       f"**{log['completed']:,} از {log['rollouts']:,} اجرا کامل شد.** آزمون روی ۱۲ مسیر تازه و {log['locked_cases']} حالت پایه بود. همهٔ انتخاب‌ها از هشت مسیر توسعه آمدند و در آزمون تغییر نکردند. هیچ شبکه‌ای دوباره آموزش ندید.",'',
       'روی پایهٔ یکسانِ R65، شبکه را با یک پیشنهاد علامتی و یک پیشنهاد تناسبی‌ـ‌مشتقی جایگزین کردیم. هر بار یک پیشنهاد از همان پیش‌بین ۱۰۰ میلی‌ثانیه‌ای، همان دروازهٔ تدریجی و همان محدودیت عملگر می‌گذشت. جداگانه ۱۵ تنظیم غیرآموختهٔ DOB را ارزیابی کردیم. چهار وضعیت عملگر همان حالت سالم، ناحیهٔ بی‌پاسخ ملایم، تأخیر ۲۰ میلی‌ثانیه و ترکیب بودند. R68 برای زمینهٔ مقایسه آمده و استفادهٔ اصلی‌اش از چهار نمونهٔ آیندهٔ مرجع معلوم تغییر نکرد؛ مرجع اصلی انتساب نیست.']
    display={'learned_increment_supported_under_registered_simulation':'در همین شبیه‌سازی، سهم افزودهٔ شبکه با قیود پیش‌ثبت تأیید شد.',
             'practical_equivalence_of_proposals_with_matched_dose':'با میزان اصلاح همسان، تفاوت پیشنهادها در هر دو پنجرهٔ خطای آرنج داخل حاشیهٔ معادل‌بودن عملی قرار گرفت؛ این حکم به معنی برابری همهٔ قیود نیست.',
             'specified_nonlearner_outperforms_hybrid_in_both_windows':'دست‌کم یکی از روش‌های غیرآموختهٔ از پیش منتخب، سامانهٔ ترکیبی را در هر دو پنجره پشت سر گذاشت.',
             'inconclusive_or_window_tradeoff_no_unique_learning_claim':'مزیت مستقل شبکه تأیید نشد؛ نتیجه بین پنجره‌ها فرق دارد یا بازه‌ها برای حکم قطعی کافی نیستند.'}
    T+=['','## حکم پیش‌ثبت‌شده','',display[H['decision']],
        f"همسانی میزانِ اصلاح پس از عملگر در توسعه و آزمون: {'تأیید' if H['interpretable_equal_dose'] else 'تأیید نشد'}؛ تعداد بذرهای گذرنده از حد عملی همهٔ مقایسه‌های اصلی: {H['joint_seed_margin_pass_count']}/5.",
        'اگر میزان اصلاح همسان نشده باشد، نتیجه مقایسهٔ روش‌هاست؛ منبع بهبود را به‌تنهایی به وزن‌های شبکه یا میزان مداخله نسبت نمی‌دهیم.','',
        '| مقایسه با R77b | شناسهٔ روشِ قفل‌شده | اختلاف دیرهنگام (°) [بازهٔ مسیر] | اختلاف کل اجرا (°) [بازهٔ مسیر] | شمار ردهای قید در مسیر |',
        '|---|---|---:|---:|---:|']
    for k,v in H['comparisons'].items():
        a=v['two_window_contrast_RL_minus_comparator']
        fmt=lambda w:f"{a[w]['mean_deg']:+.3f} [{a[w]['simultaneous98p75_marginal_deg'][0]:+.3f}, {a[w]['simultaneous98p75_marginal_deg'][1]:+.3f}]"
        T.append(f"| {k} | {v['arm']} | {fmt('late')} | {fmt('full')} | {len(v['per_route_guard_failures_RL_vs_comparator'])} |")
    T+=['','منفی یعنی R77b کم‌خطاتر است. بازه‌ها با بازنمونه‌گیری از مسیر کامل، جدا در دو وضعیت هندسی، ساخته شده‌اند؛ نه از اجرای تکراری یا بذر شبکه. حذف تک‌به‌تک مسیرها و تفکیک خانواده‌های مرجع در داده‌ها آمده. دامنهٔ استنتاج به همین خانوادهٔ گیاه و نمونهٔ محدود مسیرهای شبیه‌سازی‌شده مربوط است.','',
        '## هر پروفایل، دو پنجرهٔ اصلی، و شاهد باردار','',
        '| پروفایل | بازو | دیرهنگام J2 پس از تغییر (°) | کل اجرای J2 پس از تغییر (°) | کل اجرای J2 شاهد باردار (°) | رسیدن به باند پایان پس از تغییر |',
        '|---|---|---:|---:|---:|---:|']
    names=list(dict.fromkeys(['R65','RLmean',lock['roles']['classical']['best_error'],lock['roles']['proposal']['best_error'],lock['roles']['proposal']['dose'],'R68']))
    for p in m.PROFILES:
        for name in names:
            d=S[name][p];ch=d['changed']['windows'];L=d['shamL']['windows']['full']['2']['mean']
            T.append(f"| {p} | {name} | {ch['late']['2']['mean']:.3f} | {ch['full']['2']['mean']:.3f} | {L:.3f} | {100*d['changed']['terminal_rate']:.1f}٪ |")
    T+=['','اخطار موردی یعنی بیش از ۰٫۱۰° خطای بیشتر از R65 در یک سناریو، مفصل و پنجره. شمار اخطارها جای میانگین یا معیار پذیرش را نمی‌گیرد. شانه، شاهد بی‌بار و باردار، صدک ۹۵ / بیشینه / بدترین بذر، انرژی درجه‌دوم گشتاور و تلاطم به تفکیک مسیر در خروجی‌های خام و خلاصهٔ ممیزی موجودند. انرژی درجه‌دوم گشتاور، مصرف برق یا کار مکانیکی نیست.','']
    for p in m.PROFILES:
        rows=[r for r in W0 if r['profile']==p and r['arm'] in stats.RL]
        T.append(f"- {p}: {len(rows)} اخطارِ پنجره/مفصل برای بذرهای ثابت R77b (شاهدها: {sum(r['group']!='changed' for r in rows)}).")
    T+=['',f"تعداد تصمیم‌ها: {log['decisions']:,}؛ تعداد زیرگام‌های فیزیک ثبت‌شده: {log['physical_substeps']:,}. با دادهٔ خام گشتاور و شاخص مبدأ، مسیر تحویل و میزان اصلاح دوباره حساب شد؛ تک‌تک حالت‌های پیوسته با یک حلگر دیگر بازحل نشدند. آزمون زمان‌بندیِ گیت، بازطراحی آستانه، پیش‌نمایش R68، جبران ۴۰ میلی‌ثانیه و اجرای سخت‌افزار در R81 انجام نشدند.",'']
    (P/'R81-report.fa.md').write_text('\n'.join(T),encoding='utf-8')

def figure(S,H):
    C=H['comparisons'];names=['strong_classical','one_proposal_performance','one_proposal_dose']
    f,ax=plt.subplots(1,2,figsize=(12.8,5.25));f.subplots_adjust(top=.76,bottom=.18,wspace=.35,left=.13,right=.975)
    f.text(.13,.96,'R81  /  Does the learned proposal add independent value?',ha='left',va='top',fontsize=17,weight='bold',color='#17354b')
    f.text(.13,.875,'Twelve held-out routes  •  Full and late elbow error kept separate',fontsize=11,color='#317897')
    y=np.arange(3)
    for j,w in enumerate(('late','full')):
        a=ax[j];a.set_title(('Late after change' if j==0 else 'Full episode')+' / elbow RMSE',loc='left',fontsize=11,weight='bold')
        a.axvline(0,c='#587286',ls=':',linewidth=.9);a.axvspan(-.025,.025,color='#e7f2f6',alpha=.7)
        a.grid(axis='y',color='#dae4e9')
        a.set(yticks=y,yticklabels=['Tuned DOB','One proposal (best dev)','One proposal (dose)'],xlabel='R77b minus comparator (degrees)')
        for k,name in enumerate(names):
            z=C[name]['two_window_contrast_RL_minus_comparator'][w]
            meanv=z['mean_deg'];lo,hi=z['simultaneous98p75_marginal_deg']
            a.plot([lo,hi],[k,k],color='#2a6e8d',linewidth=2.2)
            a.scatter(meanv,k,s=30,c='#184860',zorder=3)
    f.text(.13,.055,'Negative favors R77b; intervals resample complete routes. Shaded area is ±0.025°; earlier benchmarks are not test cases.',fontsize=9)
    for ext in ('png','svg'):f.savefig(D/f'R81-figure.{ext}',dpi=180,facecolor='white')
    plt.close(f)

def main():
    R,log=raw();K=open_lock()
    by,S,worst=describe(R);ha=analysis(by,K);wr=warn(by);csvp=write_rows(R)
    J=dict(audit=log,locked_roles=K['roles'],per_profile_arm_summary=S,worst_frozen_RL_seed=worst,attribution=ha,
           warning_counts={k:dict(Counter(r['group'] for r in wr if r['arm']==k)) for k in sorted(by) if k!='RLmean'})
    save(D/'R81-audit.json',log);save(D/'R81-summary.json',J)
    report(log,S,ha,wr,K);figure(S,ha)
    main_files=[P/f for f in ('R81-report.fa.md','R81-protocol-frozen.zip','R81-R80-replay-audit.zip',
        'R81-preflight.zip','R81-development-selected.zip','R81-test-locked.zip','PROTOCOL.md','REPLAY.md')]
    main_files += [D/x for x in ('R81-summary.json','R81-audit.json','R81-warnings.json',csvp.name,'R81-figure.png','R81-figure.svg','test-fits.json')]
    bundle(P/'R81-results-and-replay.zip',[(f,str(f.relative_to(P))) for f in main_files])
    print('R81_FINAL',log['completed'],log['rollouts'],ha['decision'],'matched_dose',ha['interpretable_equal_dose'],
           'actual_test_raw_shards',len(log['raw_shards']),flush=True)

if __name__=='__main__':main()
