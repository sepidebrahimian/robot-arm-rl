"""Read-only custody, causal-input score reconstruction, matched headroom, and Persian report."""
from collections import defaultdict,Counter
from io import BytesIO
from math import exp,log
from pathlib import Path
from statistics import mean
from zipfile import ZipFile
import csv,json
import numpy as np
from run_r82 import D,P,W,B,shards,test_lock,frozen,load,save,sha,bundle,m,q,p,stats,expand
from metrics82 import score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def check_selector(T,j):
    n=len(T); a=int(j['values'][3]);h,margin,dwell=j['selector']
    alpha=1.-exp(log(.5)/h);S=None;since=-100;vote=-1;votes=0
    inp=T[:,7:9]
    for k in range(n):
        if S is None:assert np.isnan(T[k,11:14]).all()
        else:np.testing.assert_allclose(T[k,11:14],S,rtol=0.,atol=2e-15)
        switched=False;exc=0.;challenger=-1;abstaining=True
        if k>=p.READY:
            sets=[inp[j] if j>=0 else np.zeros(2) for j in (k-1,k-2,k-3)]
            exc=float(np.max(np.ptp(np.stack(sets)/q.CAP,axis=0)))
            challenger=int(np.argmin(S))
            winning=(a!=challenger and S[a]-S[challenger]>=margin*max(.25,S[a]) and exc>=p.EXCITE_FRACTION)
            if winning:
                votes=votes+1 if vote==challenger else 1;vote=challenger
            else:vote=-1;votes=0
            if winning and votes>=p.PERSIST and k-since>=dwell:
                a=challenger;since=k;switched=True;vote=-1;votes=0
            abstaining=not switched and (challenger!=a or exc<p.EXCITE_FRACTION)
        assert (T[k,10],T[k,14],T[k,15],T[k,16],T[k,41])==(a,exc,float(switched),float(abstaining),challenger)
        predicted=T[k,25:37].reshape(3,4);public_next=T[k,37:41]
        assert np.isfinite(predicted).all() and np.isfinite(public_next).all()
        loss=np.mean(np.minimum(((public_next-predicted)/np.array(p.SCORE_WIDTH))**2,p.LOSS_CAP),axis=1)
        S=loss if S is None else (1-alpha)*S+alpha*loss
    return n

def raw():
    frozen();L=test_lock();J={a['name']:a for a in L['jobs']}
    C={r['id']:r for r in load(D/'test-cases.json')};seen=set();R=[]
    measured=0;verified=0;sel=0;archives=[];mode=Counter()
    for i,f in enumerate(shards('test')):
        with ZipFile(f) as z:
            assert z.testzip() is None
            for n in ('frozen.json','test-lock.json','test-fits.json'):assert z.read('run/'+n)==(D/n).read_bytes()
            Z=json.loads(z.read(f'run/test-{i:02d}.json'))
            with np.load(BytesIO(z.read(f'run/test-{i:02d}-traces.npz')),allow_pickle=False) as t:
                arr,K=t['steps'],t['keys']
            n=32*len(J);assert len(Z['rows'])==n and arr.shape==(n,200,len(m.COL)) and Z['columns']==list(m.COL)
            for x,key,r in zip(arr,K,Z['rows'],strict=True):
                cid,arm=key;assert (cid,arm)==(r['case_id'],r['arm']) and (cid,arm) not in seen;seen.add((cid,arm))
                case=C[cid];role=J[arm];N=r['steps'];v=x[:N]
                assert N>0 and np.isnan(x[N:]).all()
                assert np.isfinite(v[:,:11]).all() and np.isfinite(v[:,14:25]).all() if role['mode']=='causal' else np.isfinite(v[:,:11]).all()
                cmd=v[:,7:9];ap=v[:,17:19];ds=np.array(expand(case)[:N]);ids=v[:,19].astype(int)
                np.testing.assert_array_equal(ds,v[:,24])
                assert np.all(abs(ap)<=q.CAP+1e-12) and np.all(abs(cmd)<=q.CAP+1e-12)
                step=np.arange(N);I=step[:,None];A=step+ds
                # A packet is eligible if it has really arrived now or earlier, never if issued later.
                V=(A[None,:]<=I)&(step[None,:]<=I)
                source=np.max(np.where(V,step[None,:],-1),axis=1)
                np.testing.assert_array_equal(source,ids);assert np.all(np.diff(ids)>=0)
                picked=np.zeros_like(cmd);j=ids>=0;picked[j]=cmd[ids[j]]
                q.bits(picked,ap)
                prior=np.r_[-1,ids[:-1]];num=np.sum(A[None,:]==I,axis=1)
                np.testing.assert_array_equal(v[:,20],num)
                np.testing.assert_array_equal(v[:,21],num-(ids>prior))
                np.testing.assert_array_equal(v[:,22],ids==prior)
                np.testing.assert_array_equal(v[:,42],np.where(j,step-ids,-1))
                sub=v[:,23];dt=v[:,9];assert np.all(sub==np.rint(sub)) and np.all((sub>=1)&(sub<=10))
                np.testing.assert_allclose(sub*.002,dt,rtol=0.,atol=2e-15)
                assert int(sum(sub))==r['n_substeps']
                if r['complete']:assert N==200 and abs(v[-1,0]-4.)<1e-9 and sum(sub)==2000
                kind=role['mode'];mode[kind]+=N
                if kind=='causal':sel+=check_selector(v,role)
                elif kind=='fixed':assert np.all(v[:,10]==role['values'][3]) and np.all(v[:,15]==0.)
                else:np.testing.assert_array_equal(v[:,10],ds)
                assert r['only_upstream_torque_and_measurement_inference']==(kind in ('fixed','causal'))
                assert r['privileged_current_issue_metadata']==(kind in ('label','receipt')) and r['privileged_applied_receipt']==(kind=='receipt')
                # Recompute metrics from raw values, not the serialized summary.
                T=score({k:r[k] for k in ('arm','mode','case_id','pair','route','route_type','posture','noise','group','stream','plant_class','steps',
                     'complete','end_reason','n_substeps','only_upstream_torque_and_measurement_inference',
                     'privileged_current_issue_metadata','privileged_applied_receipt')},x,case)
                assert T==r,(cid,arm)
                measured+=N;verified+=int(sum(sub));R.append(T)
            assert Z['physical_outer_decisions']==sum(r['steps'] for r in Z['rows'])
        archives.append(dict(name=f.name,bytes=f.stat().st_size,sha256=sha(f)))
    assert len(R)==len(seen)==384*len(J)
    return R,dict(rollouts=len(R),complete=sum(r['complete'] for r in R),matched_route_clusters=12,
        stream_cases=384,outer_decisions=measured,verified_physics_substeps=verified,
        independently_reconstructed_causal_picker_decisions=sel,decisions_by_information_interface=dict(mode),
        raw_archives=archives,no_new_simulation_in_audit=True)

def csvs(R):
    values=[];segments=[]
    for r in R:
        K={k:r[k] for k in ('arm','mode','case_id','route','route_type','posture','noise','group','stream','plant_class',
            'complete','steps','final_band','recovery_rate','end_reason','steady_decisions','steady_issued_label_matches',
            'steady_delivered_age_matches','mode_switches','abstentions','hold_intervals','ignored_packets')}
        for field in ('full_rmse','late_rmse','transient_issue_rmse','transient_actual_rmse','command_effort_Nm2_s',
                      'delivered_effort_Nm2_s','mean_abs_delta_command_Nm','sumsq_delta_command_Nm2'):
            for j in (0,1):K[f'{field}_J{j+1}']=(r[field] or [None,None])[j]
        values.append(K)
        for seg in r['timing_windows']:
            t={k:K[k] for k in ('arm','mode','case_id','route','posture','noise','group','stream')}
            for k,v in seg.items():
                if isinstance(v,list):t.update({k+'_J1':v[0],k+'_J2':v[1]})
                elif k.endswith('_rmse'):t.update({k+'_J1':None,k+'_J2':None})
                else:t[k]=v
            segments.append(t)
    pp=(D/'R82-rollouts.csv',D/'R82-transitions.csv')
    for o,x in zip(pp,(values,segments),strict=True):
        with o.open('w',newline='') as F:
            w=csv.DictWriter(F,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
    return pp

def report(Z,A,L):
    feat=Z['headroom_windows_switch_cases']; base=Z['primary_fixed']; opt=Z['privileged_receipt_reference']
    flags={'no_R83_feasible_fixed_and_privileged_reference_not_both_validated':'ورود به آموزش توجیه نشد؛ زوج مرجع ثابت و ممتاز به‌عنوان روش عملیاتی هر دو تأیید نشدند.',
      'no_R83_practical_privileged_headroom_not_shown_in_both_windows':'فضای بهبود عملیِ دانستن تأخیر در هر دو پنجره تأیید نشد؛ آموزش تازه توجیه ندارد.',
      'no_R83_causal_classical_fills_at_least_80_percent':'انتخاب‌گر کلاسیک علّی دست‌کم ۸۰٪ فضای بهبود هر دو پنجره را پر کرد؛ آموزش تازه توجیه ندارد.',
      'R83_eligible_for_root_review_not_automatic':'فضای بهبود عملی پس از مقایسهٔ کلاسیک باقی ماند؛ بررسی مرحلهٔ بعد توجیه علمی دارد، نه آغاز خودکار آموزش.',
      'no_R83_operational_or_identifiability_endpoints_blocked':'ورود به آموزش محدود شد: قید عملیاتی، تشخیص‌پذیری از حسگرهای موجود یا آزمون کنترل منفی کافی نبود.'}
    doc=['# R82 | ارزش دانستنِ تأخیرِ متغیر، قبل از هر آموزش','',
       f"**{flags[Z['R83_gate']]}**",'',
       f"{A['complete']:,} از {A['rollouts']:,} اجرا در ۱۲ مسیر تازه و ۳۸۴ حالت مسیر/جریان به پایان شبیه‌سازی رسید. این عدد با رسیدن بازو به باند پایان یکی نیست.",'',
       'به هر بستهٔ گشتاور در لحظهٔ ارسال یک تأخیر صفر، ۲۰ یا ۴۰ میلی‌ثانیه دادیم. تأخیر بستهٔ قبلی با تغییر تنظیم عوض نمی‌شود؛ تازه‌ترین شمارهٔ بستهٔ رسیده معتبر است و بستهٔ قدیمی‌تر دور ریخته می‌شود. در نبود بستهٔ تازه همان فرمان قبلی نگه داشته شد. ناظر حقیقی در بازوهای اصلی فقط تاریخچهٔ فرمان‌های صادرشده و حسگر را دید. معیار ممتاز، اطلاعات تأخیر یا رسید واقعی را دارد و کران تضمینی نیست. فیزیک گیاه، سقف‌های گشتاور، و شروع سرد یکسان بودند؛ ناحیهٔ بی‌پاسخ، تأخیر سنسور و آموزش وجود نداشت.','',
       '## اول: آیا دانستن تأخیر در سناریوهای تغییرِ تأخیر مفید بود؟','',
       '| پنجرهٔ خطای آرنج پس از تغییرِ تأخیر | ثابت قفل‌شده | ممتاز با رسید | علّی کلاسیک | فضای بهبود ممتاز نسبت به ثابت | سهم پرشده با روش علّی |',
       '|---|---:|---:|---:|---:|---:|']
    for w in ('late_rmse','full_rmse'):
        x=feat[w];fill=x['fraction_causal_recovered'];lab='بازهٔ تثبیت پس از تعویض' if w=='late_rmse' else 'کل اجرا'
        doc.append(f"| {lab} | {x['fixed']:.3f}° | {x['privileged']:.3f}° | {x['causal']:.3f}° | {x['headroom']:+.3f}° | "+(f'{100*fill:.1f}٪' if fill is not None else 'فضای بهبود مثبت نبود')+' |')
    doc+=['','عددِ «سهم» فقط نسبت اختلاف میانگین‌ها روی همان حالت‌هاست. وقتی مرجع عملیاتی نباشد، این نسبت گواهی کارکرد نیست. بازه‌های جفت‌شده از مسیر کامل بازنمونه‌گیری شده‌اند.','',
          '| پنجره | ثابت منهای ممتاز (°)، بازهٔ ۹۷٫۵٪ | ثابت منهای علّی (°)، بازهٔ ۹۷٫۵٪ |',
          '|---|---:|---:|']
    def fmt(x):return f"{x['mean']:+.3f} [{x['cluster97p5'][0]:+.3f}، {x['cluster97p5'][1]:+.3f}]"
    for w in ('late_rmse','full_rmse'):
        doc.append(f"| {w} | {fmt(Z['paired_reference_minus_privileged'][w])} | {fmt(Z['paired_reference_minus_causal'][w])} |")
    doc+=['','## دوم: قیود و شاهدهای تشخیص اشتباه','',
       '| بازو | رد قید در گروه‌های وضعیت هندسی/رخداد | پایان در باند برای تغییر تأخیر | خطای گذرای ۰٫۳ ثانیه پس از اولین فرمان رسیدهٔ جدید، J1 / J2 |',
       '|---|---:|---:|---:|']
    for arm in list(dict.fromkeys([base,Z['accuracy_only_fixed'],'causal','label-oracle',opt])):
        s=Z['summaries'][arm]['switch:all'];V=s['tracking']['transient_actual_rmse']
        doc.append(f"| {arm} | {len(Z['per_arm_operational'][arm]['coarse_failures'])} | {s['mean_final_band']*100:.1f}٪ | {V['1']['mean']:.3f}° / {V['2']['mean']:.3f}° |")
    C=Z['per_arm_operational']['causal']['diagnostics']
    doc+=['',f"تطبیق برچسب تأخیرِ زمان ارسال در بخش‌های تثبیت‌شدهٔ جریان‌های متغیر: {C['switch_stream_steady_issued_delay_accuracy']*100:.1f}٪؛ بهترین برچسب همواره ثابتِ پسینی {C['fixed_current_d_label_best_possible_shiftless_accuracy']*100:.1f}٪. تغییرِ حالت انتخاب‌گر پس از تغییر بار/اصطکاک بدون تغییر تأخیر: {C['negative_switch_near_event_rate']*100:.1f}٪؛ شاهد جفت‌شدهٔ بدون تغییر فیزیک: {C['matched_no_plant_switch_near_event_rate']*100:.1f}٪.",
          '', 'برچسب تأخیرِ لحظهٔ ارسال با سن بستهٔ واقعاً تحویل‌شده یکی نیست؛ هر دو و گذرای پس از رسیدن بسته، جدا ذخیره شدند. شکست قیود به‌معنی خرابی حلگر نیست. معیار تلاش، مربع گشتاور انتگرال‌گرفته‌شده است، نه برق یا کار مکانیکی. جزئیات دو مفصل، پایان در باند، تلاطم، بسته‌های حذف‌شده و اثر مسیر، در داده‌های همراه آمده است.',
          '', 'کل نتیجه در شبیه‌سازی و قیود همین بازو معتبر است. مرحلهٔ تازه به‌صورت خودکار آغاز نشده است.','']
    (P/'R82-report.fa.md').write_text('\n'.join(doc),encoding='utf-8')

def figure(Z):
    keys=list(dict.fromkeys([Z['primary_fixed'],Z['accuracy_only_fixed'],'causal','label-oracle','receipt-oracle']))
    title=['Dev fixed (guard first)' if k==Z['primary_fixed'] else 'Dev fixed (error only)' if k==Z['accuracy_only_fixed'] else
           'Causal selector' if k=='causal' else 'Privileged label' if k=='label-oracle' else 'Privileged receipt' for k in keys]
    c=['#234F67','#7493A1','#39795E','#9878A0','#C28448'][:len(keys)]
    f,ax=plt.subplots(1,2,figsize=(13.2,6.1));f.subplots_adjust(top=.74,bottom=.23,left=.075,right=.97,wspace=.31)
    f.text(.075,.95,'R82  /  Is there useful headroom under changing latency?',size=17.8,weight='bold',va='top',color='#17354B')
    f.text(.075,.872,'Twelve test routes  ·  No new learning  ·  Privileged timing is not deployable',size=10.4,color='#3A758C')
    x=np.arange(len(keys))
    for j,w in enumerate(('late_rmse','full_rmse')):
        a=ax[j];a.bar(x,[Z['summaries'][k]['switch:all']['tracking'][w]['2']['mean'] for k in keys],color=c)
        a.set_xticks(x,labels=title,rotation=14,ha='right',fontsize=8)
        a.set_title('Settled segment elbow' if j==0 else 'Full-episode elbow',loc='left',size=11,weight='bold')
        a.set_ylabel('RMSE (degrees)')
        a.spines['top'].set_visible(False);a.spines['right'].set_visible(False)
        a.set_axisbelow(True);a.grid(axis='y',color='#DFE8ED',linewidth=.75)
    f.text(.075,.076,'After real delay switches; equal routes. Lower is better for tracking only, not for safety/resource dominance.',
           size=9.0,color='#304E5F')
    for ext in ('png','svg'):f.savefig(D/f'R82-figure.{ext}',dpi=180,facecolor='white')
    plt.close(f)

def main():
    R,A=raw();K=test_lock();Z=stats.decision(stats.by_arm(R,12),K)
    save(D/'R82-audit.json',A);save(D/'R82-summary.json',Z)
    tab=csvs(R)
    report(Z,A,K);figure(Z)
    files=[P/k for k in ('R82-report.fa.md','R82-protocol-frozen.zip','R82-preflight.zip','R82-fixed-selected.zip',
         'R82-selector-selected.zip','R82-test-locked.zip','R82-test-shared-fit.zip')]
    files += list(tab)+[D/k for k in ('R82-audit.json','R82-summary.json','R82-figure.png','R82-figure.svg','split-audit.json')]
    bundle(P/'R82-results-and-replay.zip',[(f,str(f.relative_to(P))) for f in files])
    print('R82_FINAL',A['complete'],A['rollouts'],Z['R83_gate'],
          'physical decisions',A['outer_decisions'],'metred 2ms substeps',A['verified_physics_substeps'],flush=True)

if __name__=='__main__':main()
