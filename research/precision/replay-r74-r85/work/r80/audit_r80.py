"""R80 independent read-only score recomputation and report; no controller runs."""
from collections import defaultdict
from io import BytesIO
from statistics import mean
from zipfile import ZipFile
import csv
import importlib.util
import json
import sys
import numpy as np
from run_r80 import (D,P,W,rc,act,SEEDS,COLUMNS,LEVELS,N_B,N_CASE,schema,open_lock,frozen,load,save,sha,bundle,a)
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
        p=P/f'R80-test-block-{i}.zip'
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
                cmd=v[:,7:9];dt=v[:,16];out=v[:,20:22];sub=v[:,22];origin=v[:,23];arrived=v[:,24:26]
                d,de=act.PROFILES[l]
                expected=np.zeros_like(cmd)
                if n>d:expected[d:]=cmd[:n-d]
                act.bits(arrived,expected)
                np.testing.assert_array_equal(origin,np.arange(n)-d)
                delta=np.asarray(de)
                expected_magnitude=np.maximum(0,(np.abs(arrived)-delta)/(1-delta/act.CAP))
                expected_out=np.sign(arrived)*expected_magnitude
                np.testing.assert_allclose(out,expected_out,rtol=0,atol=5e-14)
                assert np.all(abs(out)<=act.CAP+1e-14) and np.all(abs(out)<=abs(arrived)+1e-14)
                assert np.all(np.where(abs(arrived)<=delta,out==0.,True))
                if l=='native':act.bits(out,cmd)
                if l=='lag20':act.bits(out,arrived)
                assert np.all((sub>=1)&(sub<=10)) and np.all(sub==np.rint(sub))
                np.testing.assert_allclose(sub*.002,dt,rtol=0,atol=2e-15)
                assert int(np.sum(sub))==r['n_verified_RK4_substeps']
                assert int(np.sum(origin<0))==r['n_initial_zero_buffer_intervals']
                np.testing.assert_array_equal(np.sum(dt[:,None]*cmd**2,axis=0),r['command_effort_Nm2_s'])
                np.testing.assert_array_equal(np.sum(dt[:,None]*arrived**2,axis=0),r['arrived_effort_Nm2_s'])
                np.testing.assert_array_equal(np.sum(dt[:,None]*out**2,axis=0),r['delivered_effort_Nm2_s'])
                if r['complete']:
                    from math import fsum
                    assert np.all(sub==10.)
                    dt_exact=float(sub[0])*act.PHYSICS_DT_S
                    for j in (0,1):
                        assert fsum(dt_exact*float(x)**2 for x in arrived[:,j])==fsum(dt_exact*float(x)**2 for x in cmd[:n-d,j])
                np.testing.assert_array_equal(np.mean(abs(out)>=.99*act.CAP,axis=0),r['delivered_near_limit'])
                np.testing.assert_array_equal(np.sum((abs(arrived-cmd)>.02)&(origin[:,None]>=0),axis=0),
                                              r['after_fill_receipt_gap_above_0p02_Nm'])
                np.testing.assert_array_equal(np.sum((abs(arrived)>1e-12)&(out==0.),axis=0),r['arrived_nonzero_extinguished'])
                for key,lo,hi,N,col,factor in [('startup_full_window_rmse_deg',.02,.12,6,slice(1,3),180/np.pi),
                       ('terminal_full_window_rmse_deg',3.80,4.,11,slice(1,3),180/np.pi),
                       ('terminal_full_window_speed_rad_s',3.80,4.,11,slice(5,7),1.)]:
                    view=v[np.flatnonzero((v[:,0]>=lo-1e-10)&(v[:,0]<=hi+1e-10)),col]
                    if len(view)!=N:assert r[key] is None
                    else:np.testing.assert_allclose(np.sqrt(np.mean(view**2,axis=0))*factor,r[key],rtol=0,atol=3e-13)
                integrations+=int(np.sum(sub));nphys+=n
            assert nphys==o['physical_decisions'];R.extend(B);steps+=nphys
        archives.append({'filename':p.name,'sha256':sha(p),'bytes':p.stat().st_size})
    assert len(R)==len(seen)==80*len(LEVELS)*len(schema())
    return R,{'rollouts':len(R),'complete':sum(x['complete'] for x in R),'physical_decisions':steps,
              'meter_verified_RK4_substeps':integrations,'motor_side_exact_DOB_zero_residual_steps':z,
              'has_paired_shared_fit_hash':sha(D/'test-fits.json'),'new_simulations_done_in_audit':0,'raw_shards':archives}

def stat(rows):
    v=a.summarize(rows)
    v['delivered_effort']=np.mean([r['delivered_effort_Nm2_s'] for r in rows],axis=0).tolist()
    v['delivered_near_limit']=np.mean([r['delivered_near_limit'] for r in rows],axis=0).tolist()
    v['after_fill_receipt_gap_above_0p02_Nm']=np.sum([r['after_fill_receipt_gap_above_0p02_Nm'] for r in rows],axis=0).tolist()
    v['arrived_effort']=np.mean([r['arrived_effort_Nm2_s'] for r in rows],axis=0).tolist()
    v['arrived_nonzero_extinguished']=np.sum([r['arrived_nonzero_extinguished'] for r in rows],axis=0).tolist()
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
    warnings=[];changes=[];ag=defaultdict(list);hits=defaultdict(lambda:np.zeros(2,dtype=np.int64));step_h=defaultdict(int);fill_h=defaultdict(int);band_hits=defaultdict(lambda:np.zeros(2,dtype=np.int64))
    full=['level','arm','case_id','signed_class','route','posture','noise','time','condition_group','completed',
          'early_J1_deg','early_J2_deg','late_J1_deg','late_J2_deg','full_J1_deg','full_J2_deg',
          'sustained','end_band','command_effort_J1_Nm2_s','command_effort_J2_Nm2_s',
          'delivered_effort_J1_Nm2_s','delivered_effort_J2_Nm2_s',
          'near_command_limit1','near_command_limit2','near_delivered_limit1','near_delivered_limit2',
          'after_fill_command_minus_arrival_gt_0p02_count1','after_fill_command_minus_arrival_gt_0p02_count2',
          'arriving_nonzero_to_zero_count1','arriving_nonzero_to_zero_count2','arrived_effort_J1_Nm2_s','arrived_effort_J2_Nm2_s',
          'zero_buffer_intervals','startup_J1_deg','startup_J2_deg','terminal_J1_deg','terminal_J2_deg',
          'terminal_speed_J1_rad_s','terminal_speed_J2_rad_s']
    with (D/'R80-strata.csv').open('w',newline='') as F:
        w=csv.writer(F);w.writerow(full)
        for r in sorted(R,key=lambda v:(v['actuator_level_offline_only'],v['plant'],v['case_id'],v['arm'])):
            s=r['actuator_level_offline_only'];c=r['case_id'];arm=r['arm'];group=r['plant'] if r['plant'].startswith('sham') else 'changed'
            w.writerow([s,arm,c,r['plant'],r['route_kind'],r['posture'],r['noise'],r['tier'],group,r['complete'],
                *(r['early'] or [None,None]),*(r['late'] or [None,None]),*(r['rmse'] or [None,None]),r['sustained'],r['finish_band'],
                *r['command_effort_Nm2_s'],*r['delivered_effort_Nm2_s'],*r['near_motor'],*r['delivered_near_limit'],
                *r['after_fill_receipt_gap_above_0p02_Nm'],*r['arrived_nonzero_extinguished'],*r['arrived_effort_Nm2_s'],r['n_initial_zero_buffer_intervals'],
                *(r['startup_full_window_rmse_deg'] or [None,None]),*(r['terminal_full_window_rmse_deg'] or [None,None]),
                *(r['terminal_full_window_speed_rad_s'] or [None,None])])
            b1=B[c,s];other=paired[c,arm,'native']
            hits[s,arm,r['posture']]+=r['after_fill_receipt_gap_above_0p02_Nm'];step_h[s,arm,r['posture']]+=r['steps'];fill_h[s,arm,r['posture']]+=r['n_initial_zero_buffer_intervals']
            band_hits[s,arm,r['posture']]+=r['arrived_nonzero_extinguished']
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
    with (D/'R80-paired.csv').open('w',newline='') as F:
        keys=list(changes[0]);w=csv.DictWriter(F,fieldnames=keys);w.writeheader();w.writerows(changes)
    pp=[dict(arm=k[0],level=k[1],posture=k[2],group=k[3],window=k[4],joint=k[5],n=len(v),
             mean_paired_physics_shift_deg=float(mean(v))) for k,v in sorted(ag.items())]
    warnings.sort(key=lambda q:q['excess_over_DOB_deg'],reverse=True)
    save(D/'R80-warnings.json',warnings)
    return pp,warnings,[{'level':k[0],'arm':k[1],'posture':k[2],'after_fill_receipt_gap_above_0p02_Nm_by_joint':v.tolist(),'arrived_nonzero_extinguished_by_joint':band_hits[k].tolist(),'total_decisions':step_h[k],'post_fill_decisions':step_h[k]-fill_h[k]}
                         for k,v in sorted(hits.items())]

def profile_interaction(v):return (v['both']-v['band'])-(v['lag20']-v['native'])

def spread(v):
    assert len(v)>1
    leave=[mean(v[:i]+v[i+1:]) for i in range(len(v))]
    return dict(n_independent_matched_draws=len(v),mean_deg=mean(v),median_deg=float(np.median(v)),
        min_deg=min(v),max_deg=max(v),positive_draws=sum(x>0. for x in v),negative_draws=sum(x<0. for x in v),
        leave_one_draw_out_range_deg=[min(leave),max(leave)])

def interactions(R):
    by=defaultdict(dict)
    for r in R:
        k=(r['case_id'],r['arm']);l=r['actuator_level_offline_only'];assert l not in by[k]
        by[k][l]=r
    manifests={r['id']:r for r in load(D/'test-cases.json')}
    A=[];pair_rows=defaultdict(list);strata=defaultdict(list);per_seed=defaultdict(list)
    for (cid,arm),r in sorted(by.items()):
        assert set(r)==set(LEVELS)
        c=manifests[cid];group=c['plant'] if c['plant'].startswith('sham') else 'changed'
        method=next((m for prefix,m in [('u-','R77b'),('inc-','R77a'),('on-','always')] if arm.startswith(prefix)),arm)
        for window,metric in [('late','late'),('full','rmse')]:
            for joint in (0,1):
                vals={l:row_value(r[l],metric,joint) for l in LEVELS}
                I=profile_interaction(vals)
                rows=dict(arm=arm,method=method,case_id=cid,timing_pair=c['pair'],timing=c['tier'],
                    posture=c['route']['posture'],noise=c['noise'],signed_class=c['plant'],group=group,window=window,joint=joint+1,
                    e00_native_deg=vals['native'],e10_band_deg=vals['band'],e01_delay_deg=vals['lag20'],e11_both_deg=vals['both'],
                    interaction_deg=I)
                pair_rows[method,group,window,joint+1,c['pair']].append(rows)
                if group=='changed' and window=='late' and joint==1:
                    if method=='R77b':per_seed[arm].append(rows)
                    strata[method,'posture',rows['posture']].append(rows)
                    strata[method,'noise',rows['noise']].append(rows)
                    strata[method,'timing',rows['timing']].append(rows)
                    strata[method,'signed_class',rows['signed_class']].append(rows)
                A.append(rows)
    with (D/'R80-interactions.csv').open('w',newline='') as F:
        w=csv.DictWriter(F,fieldnames=list(A[0]));w.writeheader();w.writerows(A)
    pair_means=defaultdict(list)
    unit_values=[]
    for k,data in sorted(pair_rows.items()):
        assert {r['timing'] for r in data}=={'rest','moving'}
        n_seeds=5 if k[0] in ('R77b','R77a','always') else 1
        assert len(data)==2*n_seeds and len({(r['arm'],r['timing']) for r in data})==len(data)
        value=mean(mean(r['interaction_deg'] for r in data if r['timing']==t) for t in ('rest','moving'))
        pair_means[k[:4]].append(value)
        unit_values.append(dict(method=k[0],group=k[1],window=k[2],joint=k[3],timing_pair=k[4],mean_fixed_arms_and_timings_deg=value))
    metrics=[]
    for (method,group,window,joint),units in sorted(pair_means.items()):
        assert len(units)==(24 if group=='changed' else 8)
        metrics.append(dict(method=method,group=group,window=window,joint=joint)|spread(units))
    primary=next(x for x in metrics if (x['method'],x['group'],x['window'],x['joint'])==('R77b','changed','late',2))
    def from_rows(rows):
        v=defaultdict(list)
        for r in rows:v[r['timing_pair']].append(r['interaction_deg'])
        return spread([mean(x) for x in v.values()])
    return {'contrast':'e11-e10-e01+e00 (RMSE in degrees), positive worse than arithmetic addition',
        'primary_R77b_changed_late_elbow':primary,'paired_aggregate_by_method_group_window_joint':metrics,
        'primary_metric_strata':[dict(method=k[0],dimension=k[1],setting=k[2])|from_rows(v) for k,v in sorted(strata.items())],
        'fixed_R77b_per_seed_primary':[dict(arm=k)|from_rows(v) for k,v in sorted(per_seed.items())],
        'independent_unit_values':unit_values,'no_inferential_or_pass_threshold':True,
        'independent_unit':'one matched trajectory/tape/plant draw, with its paired rest/moving change or placebo and fixed policies averaged first'}

def result():
    R,logs=independent()
    A={l:grouped([r for r in R if r['actuator_level_offline_only']==l]) for l in LEVELS}
    V={l:[acceptance(A[l],s) for s in SEEDS] for l in LEVELS}
    P2,W2,coverage=diagnostics(R)
    p={l:sum(x['confirmation_pass'] for x in V[l]) for l in LEVELS}
    q={l:sum(x['R68_robust_comparison_pass'] for x in V[l]) for l in LEVELS}
    k={l:sum(not x['delivered_effort_failed_guards'] for x in V[l]) for l in LEVELS}
    r68_del={l:sum(not x['R68_separate_delivered_effort_failed'] for x in V[l]) for l in LEVELS}
    H={'confirmation_pass':sum(p.values())==20,'all_pass_count':sum(p.values()),'seed_passes_by_level':p,
       'R68_strict_command_side_pass_count_by_level':q,'delivered_effort_passes_vs_DOB_by_level':k,
       'R68_separate_delivered_effort_passes':r68_del,'frozen_tracking_checks':V,'paired_physics_differences':P2,
       'joint_transfer_profile_route_arm_counts':coverage,'warning_count_per_level':{l:sum(w['level']==l for w in W2) for l in LEVELS},
       'warning_count_detailed':{l:{k:sum(w['level']==l and w['window']==k for w in W2) for k in ('late','full')}
                                 for l in LEVELS},'worst_cell_warnings':W2[:15],'audit':logs,
       'no_static_timing_attribution_attempt':True,'exact_R77b_candidate_no_train':True,
       'registered_factorial_profiles':act.PROFILES,'startup_prebuffer_Nm':[0.,0.],
       'combined_profile_all_pass':p['both']==5,'factorial_interaction':interactions(R),
       'completion_by_profile':{l:{arm:g['all']['complete'] for arm,g in A[l].items()} for l in LEVELS},
       'ending_early_cases':[{'case_id':r['case_id'],'arm':r['arm'],'level':r['actuator_level_offline_only'],'steps':r['steps'],
             'last_time_s':r.get('last_time_s'),'plant':r['plant'],'reason':r.get('end_reason')} for r in R if not r['complete']],
       'observable_motor_side_telemetry_only':True,'native_viscous_no_friction_from_R78a':True}
    save(D/'R80-audit.json',logs);save(D/'R80-summary.json',H)
    render(H);chart(H)
    F=[P/x for x in ('PROTOCOL.md','REPLAY.md','requirements.txt','actuator.py','bank.py','run_r80.py',
        'audit_r80.py','R80-report.fa.md','R80-preflight.zip','R80-test-locked.zip')]
    F += [D/x for x in ('R80-audit.json','R80-summary.json','R80-strata.csv','R80-paired.csv','R80-warnings.json',
                       'R80-interactions.csv','R80-figure.png','R80-figure.svg','frozen.json','split-audit.json')]
    F += sorted(P.glob('R80-test-block-*.zip'))
    bundle(P/'R80-results-audited.zip',[(f,str(f.relative_to(P))) for f in F])
    print('FINAL',{'complete':logs['complete'],'rollouts':logs['rollouts'],'decisions':logs['physical_decisions'],
        'confirm':p,'R68_guard':q,'delivered_vs_DOB_guard':k,'warnings':H['warning_count_per_level']},flush=True)

def num(v):return f'{float(v):.3f}'

def values(H,l,g,k,j=1):
    return {m:mean(x['groups'][g][m][k][j] for x in H['frozen_tracking_checks'][l])
            for m in ('R65','R77a','utility','R68','adaptive','always')}

def render(x):
    labels={'native':'هیچ‌کدام','band':'فقط ناحیهٔ بی‌پاسخ','lag20':'فقط تأخیر ۲۰ ms','both':'هر دو با هم'}
    H=x['audit'];q=x['seed_passes_by_level'];s=x['R68_strict_command_side_pass_count_by_level']
    G=x['delivered_effort_passes_vs_DOB_by_level'];ie=x['factorial_interaction'];e=ie['primary_R77b_changed_late_elbow']
    verdict='هر پنج بذر قیود حالت ترکیبی را گذراندند.' if x['combined_profile_all_pass'] else 'حالت ترکیبی در همهٔ بذرها تأیید نشد.'
    T=['# R80 | تلاقی دو نقص کوچک عملگر در بازوی شبیه‌سازی‌شده','',
       f"**{verdict}** مجموع قبولی: {x['all_pass_count']} از ۲۰ بررسی بذر و پروفایل. "
       f"{H['complete']:,} از {H['rollouts']:,} اجرای شبیه‌سازی به افق کامل زمانی رسیدند.",'',
       '## سؤال و روش','',
       'در R78b و R79، اثر ناحیهٔ بی‌پاسخ و تأخیر را جداگانه اندازه گرفتیم. در R80 می‌خواستیم بفهمیم آیا کنار هم قرارگرفتنِ همان دو سطح ملایم، اشتباه بیشتری از حاصل جمع اثرهای مستقل ایجاد می‌کند. کنترل‌کننده‌ها، تخمین اولیه، حسگرها، مسیر مشترک و سقف‌های گشتاور ±۲۰ و ±۸ نیوتن‌متر را عوض نکردیم. ابتدا فرمان از صف می‌گذرد، سپس در صورت فعال بودن، ناحیهٔ بی‌پاسخ ±۰٫۱۲ یا ±۰٫۰۶ نیوتن‌متر گشتاورهای کوچک را صفر می‌کند. تأخیر فعال یک نگه‌داری ۲۰ میلی‌ثانیه‌ای است و پیش از نخستین خروجی صف، گشتاور صفر است. از تأخیر ۴۰ میلی‌ثانیه، اصطکاک غیرخطی R78a و هرگونه تنظیم دوباره صرف‌نظر شد. گشتاور واقعی فقط توسط ممیزی خوانده شد، نه ناظر یا کنترل‌کننده.','',
       'در چهار پروفایل، ۸۰ سناریوی پایهٔ تازه داشتیم: ۴۸ تغییر، ۱۶ شاهد بدون بار و ۱۶ شاهد باردار؛ دو زمان سکون/حرکت در هر جفت، نوار نویز و پارامتر مشترک داشتند. مسیر چندفرکانسی با بار گرانشی و مسیر نقطه‌به‌نقطهٔ نزدیک عمودی را جدا گزارش کردیم. معنای [تأخیر گسسته](https://www.mathworks.com/help/simulink/slref/delay.html) و [ناحیهٔ بی‌پاسخ](https://www.mathworks.com/help/simulink/slref/deadzone.html) در این مدل از مستندات اصلی است؛ مقادیر آزمایشی‌اند و اندازه‌گیری دستگاه نیستند.','',
       '## خطای دیرهنگام آرنج پس از تغییر','',
       '| پروفایل | R65 DOB (°) | R77a (°) | R68 ترکیبی (°) | تطبیقی بدون DOB (°) | R77b ثابت (°) | همهٔ قیود، بذرهای قبول |',
       '|---|---:|---:|---:|---:|---:|:---:|']
    for l in LEVELS:
        v=values(x,l,'changed','late')
        T.append('| '+labels[l]+' | '+' | '.join(num(v[m]) for m in ('R65','R77a','R68','adaptive','utility'))+f' | {q[l]}/5 |')
    T+=['','R68 کنترل پیش‌بین ترکیبی با خبرهٔ یادگرفته‌شده و پیش‌نمایش مسیر مرجع شناخته‌شده است؛ یک روش کلاسیک خالص نیست. R65 DOB و گشتاور محاسباتی تطبیقیِ این مقایسه، گشتاور یادگرفته‌شده تولید نمی‌کنند.','',
        '## آیا ترکیب بدتر از جمع دو اثر شد؟','',
        'برای همان سناریو و همان کنترل‌کننده، I = خطای «هر دو» − «فقط ناحیه» − «فقط تأخیر» + «هیچ‌کدام». مثبت یعنی وضعیت ترکیبی بدتر از جمع سادهٔ اثرهاست، نه لزوماً خطای مطلق بالا. منفی هم لزوماً نشانهٔ قبول بودن کنترل نیست.','',
        f"تعامل اصلی R77b در خطای دیرهنگام آرنج پس از تغییر: **{e['mean_deg']:+.4f}°**. میانه {e['median_deg']:+.4f}°؛ در {e['positive_draws']} از {e['n_independent_matched_draws']} جفتِ مستقل مثبت و در {e['negative_draws']} جفت منفی بود. "
        f"میانگین در حذف تک‌به‌تک جفت‌ها بین {e['leave_one_draw_out_range_deg'][0]:+.4f}° تا {e['leave_one_draw_out_range_deg'][1]:+.4f}° ماند. "
        'در هر جفت، ابتدا پنج بذر ثابت و سپس دو زمان تغییر وزن برابر دارند. این بازه توصیفی است؛ فاصلهٔ اطمینان سخت‌افزار یا آزمون معنی‌داری نیست.','',
        '| روش | تعامل میانگین دیرهنگام آرنج (°) | جفت مثبت از ۲۴ | میدان فردی جفت‌ها (°) |',
        '|---|---:|---:|---:|']
    for name in ('dob','R77a','r68','adaptive','R77b'):
        r=next(i for i in ie['paired_aggregate_by_method_group_window_joint'] if (i['method'],i['group'],i['window'],i['joint'])==(name,'changed','late',2))
        T.append(f"| {name} | {r['mean_deg']:+.4f} | {r['positive_draws']} | {r['min_deg']:+.4f} تا {r['max_deg']:+.4f} |")
    T+=['','تعامل در شانه و کل اجرا و هر شاهد، به تفکیک مسیر و بذر، در فایل R80-interactions.csv آمده است. پذیرش روش از جدول مستقل قیود می‌آید، نه از علامت تعامل.','',
        '## شاهدهای بدون رخداد: خطای کل اجرا، هر دو مفصل','',
        '| پروفایل | شاهد | R65، J1 / J2 (°) | R68، J1 / J2 (°) | R77b، J1 / J2 (°) |',
        '|---|---|---:|---:|---:|']
    for l in LEVELS:
        for title,g in (('بی‌بار','sham0'),('باردار','shamL')):
            v0=values(x,l,g,'full',0);v1=values(x,l,g,'full',1)
            T.append('| '+labels[l]+' | '+title+' | '+' | '.join(num(v0[m])+' / '+num(v1[m]) for m in ('R65','R68','utility'))+' |')
    T+=['','## تفکیک بذرها، انتهای مسیر، تلاش گشتاور','',
        'پایان قابل‌قبول یعنی هر دو مفصل در تک‌تک نمونه‌های ۳٫۸۰ تا ۴٫۰۰ ثانیه حداکثر ۰٫۷۵ درجه خطا داشته باشند. این معیار با کامل‌شدن حلگر یکی نیست.','',
        '| پروفایل | بذر | بهبود آرنج نسبت به R65 (°) | پایان R65 ← R77b، تغییر در سکون / حرکت | همه قیود |',
        '|---|---:|---:|---:|:---:|']
    for l in LEVELS:
        for p in x['frozen_tracking_checks'][l]:
            gg=p['groups'];ratios=[]
            for g in ('rest','moving'):
                n=gg[g]['R65']['n']
                ratios.append(f"{round(gg[g]['R65']['finish']*n)}/{n} ← {round(gg[g]['utility']['finish']*n)}/{n}")
            T.append(f"| {labels[l]} | {p['seed']} | {num(p['elbow_gain_deg'])} | {' / '.join(ratios)} | {'بله' if p['confirmation_pass'] else 'خیر'} |")
        fails=[f"{p['seed']}: "+', '.join(p['failed_safety']+
              [v+'-delivered-effort' for v in p['delivered_effort_failed_guards']]+
              ([] if p['elbow_pass'] else ['کاهش ناکافی خطای آرنج'])+
              ([] if p['R77a_noninferiority'] else ['اختلاف بیشتر از حد مجاز با R77a']))
               for p in x['frozen_tracking_checks'][l] if not p['confirmation_pass']]
        if fails:T+=['',f"- علت‌های رد در {labels[l]}: "+'؛ '.join(fails)+'.','']
    T+=['','راهنما: finish معیار انتهای مسیر، sustained معیار ماندن در باند خطا در بازیابی، sham0/shamL شاهد بدون بار/باردار، rest/moving تغییر در سکون/حرکت، J1 شانه و J2 آرنج.','',
       'تلاش، انتگرال مربع گشتاور است و مصرف مکانیکی یا برق را اندازه نمی‌گیرد. گشتاور در سه نقطهٔ فرمان، بعد از صف و بعد از ناحیهٔ بی‌پاسخ ثبت شد. تعداد قبولی مقایسهٔ سخت‌گیرانهٔ R68 به ترتیب چهار پروفایل: '+ ' / '.join(f"{s[k]}/۵" for k in LEVELS)+'. '
       'تعداد قبولی تلاشِ تحویل‌شده نسبت به R65: '+ ' / '.join(f"{G[k]}/۵" for k in LEVELS)+'.','',
       '| پروفایل | هشدار دیرهنگام | هشدار کل اجرا | سهم خاموشیِ فرمان رسیده در مسیر عمودی، R77b J1 / J2 |',
       '|---|---:|---:|---:|']
    for l in LEVELS:
        w=x['warning_count_detailed'][l]
        rr=[r for r in x['joint_transfer_profile_route_arm_counts'] if r['level']==l and r['posture']=='near-vertical' and r['arm'].startswith('u-')]
        rates=[100*sum(r['arrived_nonzero_extinguished_by_joint'][j] for r in rr)/sum(r['post_fill_decisions'] for r in rr) for j in (0,1)]
        T.append(f"| {labels[l]} | {w['late']} | {w['full']} | {rates[0]:.1f}٪ / {rates[1]:.1f}٪ |")
    T+=['','هشدار یعنی خطای R77b در یک بذر، مفصل و پنجره بیش از ۰٫۱۰ درجه بالاتر از R65 بود. یک اجرای خاص ممکن است چند هشدار داشته باشد.','']
    if x['worst_cell_warnings']:
        v=x['worst_cell_warnings'][0]
        T.append(f"بزرگ‌ترین اضافه‌خطا {num(v['excess_over_DOB_deg'])}° برای بذر {v['arm'].split('-')[-1]}، مفصل {v['joint']}، شرط {v['signed_class']}، {labels[v['level']]} و پنجرهٔ {v['window']} بود.")
    T+=['','حین اجرا بر زیرگام‌های فیزیک نظارت شده و ممیزی جداگانه '+f"{H['physical_decisions']:,} تصمیم و شمار {H['meter_verified_RK4_substeps']:,} زیرگام را با گشتاورهای نگه‌داشته‌شده بازبینی کرد. حالت پیوستهٔ هر زیرگام دوباره شبیه‌سازی نشده است. این آزمون، شبیه‌سازی CPU با عدم قطعیت‌های تعریف‌شده است و پایداری ریاضی، کاربرد موفق سخت‌افزار یا برتری عمومی یادگیری تقویتی را اثبات نمی‌کند.",'']
    (P/'R80-report.fa.md').write_text('\n'.join(T),encoding='utf-8')

def chart(x):
    keys=['R65','R77a','R68','utility'];cols=['#283D53','#76659C','#C47E40','#12785F']
    names=['Exact R65 DOB','R77a magnitude gate','R68 predictive hybrid','R77b unchanged']
    stages=['Native','Band','20 ms','Both']
    Q=x['seed_passes_by_level'];A=x['audit']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#D7E0E9',
        'axes.labelcolor':'#23384A','xtick.color':'#23384A','ytick.color':'#23384A','text.color':'#182C3E','svg.fonttype':'none'})
    f,ax=plt.subplots(1,3,figsize=(15.4,5.25));f.subplots_adjust(left=.055,bottom=.263,right=.975,top=.75,wspace=.31)
    f.text(.055,.949,'R80  /  Crossing two modest actuator uncertainties',size=19,weight='bold',va='top')
    f.text(.055,.877,'Four matched profiles  •  Same upstream signals and caps  •  No retraining',
           size=11,color='#316D92',va='top')
    f.text(.055,.078,f"{A['complete']:,}/{A['rollouts']:,} complete. Fixed aggregate checks: "+ 
           " / ".join(f"{Q[k]}/5" for k in LEVELS)+".  Scope: simulation only.",size=9)
    f.text(.055,.043,'Left/middle: lower is better. Right: dots are 24 independent matched changed-condition pairs, not error bars.',
           size=9,weight='bold')
    for u,title in zip(ax,['A  /  Tracking after simulated changes','B  /  Loaded sham, full episode','C  /  Interaction, changed elbow']):
        u.set_title(title,loc='left',size=10.6,weight='bold',pad=11)
        u.set_axisbelow(True);u.grid(axis='y',color='#DDE4EB',linewidth=.7)
    t=np.arange(4)
    for idx,(mode,c) in enumerate(zip(keys,cols)):
        for fig,group,window in ((0,'changed','late'),(1,'shamL','full')):
            ax[fig].bar(t+(idx-1.5)*.19,[values(x,l,group,window)[mode] for l in LEVELS],.169,color=c)
        which={'R65':'dob','R77a':'R77a','R68':'r68','utility':'R77b'}[mode]
        I=[v['mean_fixed_arms_and_timings_deg'] for v in x['factorial_interaction']['independent_unit_values']
              if (v['method'],v['group'],v['window'],v['joint'])==(which,'changed','late',2)]
        ax[2].scatter(idx+np.linspace(-.11,.11,len(I)),sorted(I),s=14,alpha=.52,c=c,linewidth=0)
        ax[2].scatter(idx,mean(I),s=51,marker='D',c=c,zorder=5,edgecolor='white',linewidth=.8)
    for j in (0,1):ax[j].set(xticks=t,xticklabels=stages,ylabel='Mean elbow RMSE (deg)')
    ax[2].set(xticks=t,xticklabels=['R65','R77a','R68','R77b'],ylabel='Additive interaction (deg)')
    ax[2].axhline(0.,c='#708493',linewidth=.9,ls=':')
    from matplotlib.patches import Patch
    f.legend(handles=[Patch(color=c,label=n) for c,n in zip(cols,names)],ncols=4,bbox_to_anchor=(.50,.156),
             loc='center',frameon=False)
    for ext in ('png','svg'):f.savefig(D/f'R80-figure.{ext}',dpi=180,facecolor='white')
    plt.close(f)

if __name__=='__main__':result()
