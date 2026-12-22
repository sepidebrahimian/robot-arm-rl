"""R81 provenance sentinel on immutable R80 only. Scores are not used in R81 tuning."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[v]='1'
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import mean
from zipfile import ZipFile
from io import BytesIO
import csv,importlib.metadata as md,json,multiprocessing as mp,sys
P=Path(__file__).resolve().parent
W=P.parent
D=P/'run'
sys.path.insert(0,str(W/'r80'))
import run_r80 as upstream
np=upstream.np

def old_span():
    seen={}
    chosen=[]
    cases=upstream.load(W/'r80'/'run'/'test-cases.json')
    # Before reading any archived scores, stratify by signed class and alternating route, noise, timing.
    for i,k in enumerate(upstream.rc.CLASSES):
        posture=('gravity-loaded','near-vertical')[i%2]
        noise=('mild','stress')[(i//2)%2]
        timing=('rest','moving')[(i//4+i)%2]
        pool=[c for c in cases if (c['plant'],c['route']['posture'],c['noise'],c['tier'])==(k,posture,noise,timing)]
        chosen.append(min(pool,key=lambda c:sha256(c['id'].encode()).hexdigest()))
    assert len({c['id'] for c in chosen})==8
    types={'dob','r68','u-70101'}
    for i in range(10):
        p=W/'r80'/f'R80-test-block-{i}.zip'
        with ZipFile(p) as z:
            o=json.loads(z.read(f'run/test-{i}.json'))
            with np.load(BytesIO(z.read(f'run/test-{i}-traces.npz')),allow_pickle=False) as t:
                arr=t['steps'];ids=t['case_ids'];arms=t['arms'];levels=t['levels']
            for T,c,a,l,S in zip(arr,ids,arms,levels,o['rows'],strict=True):
                if c in {b['id'] for b in chosen} and a in types:
                    assert (c,a,l) not in seen;seen[c,a,l]=(S,T.copy())
    assert len(seen)==8*3*4
    return chosen,types,seen

def late_transform_audit():
    rows=list(csv.DictReader((W/'r80'/'run'/'R80-interactions.csv').open()))
    a=[r for r in rows if r['method']=='R77b' and r['group']=='changed' and r['joint']=='2' and r['window']=='late']
    fields=('e00_native_deg','e10_band_deg','e01_delay_deg','e11_both_deg')
    assert len(a)==48*5
    pair=defaultdict(list);posture={}
    for r in a:
        x=np.array([float(r[k]) for k in fields])
        I=lambda z:float(z[3]-z[1]-z[2]+z[0])
        key=r['timing_pair'];posture[key]=r['posture']
        pair[key].append([I(x),I(x**2),I(np.log(x))])
    assert len(pair)==24 and set(map(len,pair.values()))=={10}
    unit={k:np.mean(v,axis=0) for k,v in pair.items()}
    return {p:{'matched_tape_pairs':len(t),'mean':[float(x) for x in np.mean(t,axis=0)],
               'units_in_order':['RMSE_deg','MSE_deg2','natural_log_RMSE_log_ratio']}
        for p in ('all','gravity-loaded','near-vertical') for t in [[v for k,v in unit.items() if p=='all' or p==posture[k]]]}

def main():
    F=upstream.frozen(); upstream.open_lock()
    v={k:md.version(k) for k in ('numpy','scipy','gymnasium','torch','stable-baselines3','matplotlib','pandas')}
    expected={'numpy':'2.3.5','scipy':'1.17.0','gymnasium':'1.2.1','torch':'2.8.0+cpu','stable-baselines3':'2.7.1','matplotlib':'3.10.8','pandas':'2.2.3'}
    assert v==expected,(v,expected)
    cases,names,old=old_span()
    fits=upstream.load(W/'r80'/'run'/'test-fits.json')
    jobs=[j for j in upstream.schema() if j[0] in names]
    rows=[]
    with ProcessPoolExecutor(max_workers=6,mp_context=mp.get_context('fork'),initializer=upstream.context,
                             initargs=(F['weights'],fits,jobs)) as pool:
        for i,X in enumerate(pool.map(upstream.run_case,cases,chunksize=1)):
            for S,T in X:
                key=S['case_id'],S['arm'],S['actuator_level_offline_only'];base,prior=old[key]
                n=S['steps'];assert S==base,(key,'row differs',S['rmse'],base['rmse'])
                exact=np.array_equal(T,prior,equal_nan=True)
                assert exact,key
                rows.append(dict(case_id=key[0],arm=key[1],profile=key[2],decisions=n,match_numeric_trace_exact_including_nan_pattern=exact))
            print('REPLAYED',i+1,len(cases),len(rows),flush=True)
    obj={'passed':len(rows)==96,'runs':len(rows),'outer_decisions':sum(r['decisions'] for r in rows),
         'trace_and_scored_row_exact_matches':len(rows),'versions':v,'python':sys.version.split()[0],
         'archived_frozen_sha256':upstream.sha(W/'r80'/'R80-protocol-frozen.zip'),
         'archived_test_lock_sha256':upstream.sha(W/'r80'/'run'/'test-lock.json'),'rows':rows,
         'posthoc_R80_only_scale_sensitivity_not_used_for_R81_tuning':late_transform_audit(),
         'fresh_R81_holdout_unopened':True}
    f=D/'r80-replay-audit.json';upstream.save(f,obj)
    paper=P/'R81-replay-notes.fa.md'
    v=obj['posthoc_R80_only_scale_sensitivity_not_used_for_R81_tuning']
    paper.write_text('# ممیزی بازپخش R80، پیش از R81\n\n'+
       f"در محیط CPU با نسخه‌های اصلی، هر ۹۶ اجرای از پیش انتخاب‌شده (۱۹٬۲۰۰ تصمیم، ۸ حالت پایه، سه بازو و چهار پروفایل) با ردیف‌های اصلی و تمام ستون‌های عددی ردپا دقیقاً برابر بودند. این نمونه برای بررسی بازتولید بود، نه برای تنظیم کنترل‌کننده یا افزودن شواهد مستقل جدید. هیچ فایل بستهٔ فریز R80 دست‌کاری نشد.\n\n"+
       'نکتهٔ آماری: حساسیت تعامل به مقیاس از روی تک‌اجراهای کامل و بعد با جمع کردن داخل هر جفت سنجیده شد؛ مربعِ میانگین RMSE را به‌عنوان MSE جا نزدیم.\n\n'+
       '| مسیر | تعامل RMSE (°) | تعامل MSE (°²) | تعامل لگاریتم RMSE |\n|---|---:|---:|---:|\n'+
       '\n'.join('| '+k+' | '+' | '.join(f'{x:+.6f}' for x in o['mean'])+' |' for k,o in v.items())+
       '\n\nروی این بانک فقط دو مسیر داریم. این بازتحلیل پسینی دلیلی برای تعمیم یا حکمی دربارهٔ علت فیزیکیِ اثر نیست؛ نتایج آن به انتخاب پارامتر R81 وارد نمی‌شوند.\n',encoding='utf-8')
    upstream.bundle(P/'R81-R80-replay-audit.zip',[(f,'run/'+f.name),(paper,paper.name),(Path(__file__),Path(__file__).name)])
    print('REPLAY_PASS',obj['runs'],obj['outer_decisions'],upstream.sha(f),flush=True)

if __name__=='__main__':main()
