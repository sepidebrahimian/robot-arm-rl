"""Durable staged runner. Holdout is scored in a single registered pass."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import argparse,json,io,sys,csv,platform
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from multiprocessing import get_context
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import controller86 as s
import analysis86 as a

P=s.P; W=s.W; D=P/'run'
V='r86-locked-factorial-v1'
HOLDOUT_SHA='7dfc99eee8c658317e0e7642b00d8d24455147db71f1232ba1461504a991e40d'
R85_PROOF_SHA='408abad299fe5f57af0d24f4b2a4df2e2f2f813793aa0e494276cf1c82ebccac'
ASSET={
 'r82/R82-protocol-frozen.zip':'9f9be8d400979fa375658cc7f0856e64e38c4a82619fa9ed53a8b12e075f833a',
 'r82/launch_r82.py':'a34777918088e60972685a84fd0ff11f5b7eef2b5fbed90176f2d4d1aba96669',
 'r82/R82-import-compatibility.zip':'38992b67885e9a14438bd8cd56e112c343302afa1d753c97f4077d0c18e11b32',
 'r82/R82-execution-edge-v3.zip':'45102abc4e37ec579f535fd1565b05c0689b18d4d917d29bd3c8a8e1185a5ceb',
 'r50/r50.py':'f9eaf29e01200263d2c62c644bb223d8f86e1c0170b957f73e8991b2293a6ea6',
 'r85/R85-complete-audited.zip':'f485659929557f175f4b479b4f4b976607b0c202ed90ac4d2c35a4ad7c186f68',
 'r85/R85-protocol-frozen.zip':'0b13b12de7c405386f3fe296c390cce79f46872182afbef3935b607c7638dfa8',
 'r85/R85-preflight.zip':'0faffe7ebd969df6f37080bae6e654eb48ff5b183c81a87812472927cd39ddff',
 'r85/R85-unopened-independent-manifest.json':R85_PROOF_SHA,
 'r85/run/test-cases.json':HOLDOUT_SHA}
INP=('PROTOCOL.md','REPLAY.md','controller86.py','analysis86.py','run_r86.py','requirements-lock.txt',
     'run/r85-sealed-test-cases.json','run/r85-unopened-independent-manifest.json','run/r86-fixture-cases.json')
sha=s.r85.orig.sha
def load(p):return json.loads(Path(p).read_text())
def save(f,x):
    tmp=f.with_suffix(f.suffix+'.tmp')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False,sort_keys=True)+'\n')
    os.replace(tmp,f)
def zipfiles(target,files):
    tmp=target.with_suffix('.tmp')
    with ZipFile(tmp,'w',ZIP_DEFLATED,compresslevel=5) as z:
        for f,arc in files:z.write(f,arc)
    with ZipFile(tmp) as z: assert z.testzip() is None
    os.replace(tmp,target)
    return dict(name=target.name,bytes=target.stat().st_size,sha256=sha(target))
def exact_assets():
    for k,d in ASSET.items():assert sha(W/k)==d,k
    q=load(W/'r85'/'R85-unopened-independent-manifest.json')
    assert q['frozen_case_count']==864 and not q['physical_test_shards'] and not q['test_execution_lock_present']
    assert not q['test_fit_or_outcome_accessed'] and not q['test_shared_fit_present']
    assert q['frozen_case_manifest_sha256']==HOLDOUT_SHA
    with ZipFile(W/'r85'/'R85-protocol-frozen.zip') as z:
        assert z.read('work/r85/run/test-cases.json')==(W/'r85/run/test-cases.json').read_bytes()

def runtime_paths():
    # Digest the exact loaded immutable ancestors and their reference/plant inputs.
    dirs=('r42/pinned','r44a-restored','r49','r50','r54','r55','r56','r57','r58','r59','r60','r65','r66','r67',
          'r68','r70','r71','r76a','r76b','r77a','r77b','r77c','r78a','r78b','r79','r80','r81','r82','r83','r84','r85')
    items=[x for f in dirs for x in (W/f).rglob('*.py') if x.is_file()]
    items+=[W/'r42/pinned/configs/study.json',W/'r82/R82-protocol-frozen.zip']
    # Preserve all the specific, meaningful replay edge files, not unrelated data.
    items += list((W/'r82').glob('R82-*-compatibility.json'))+list((W/'r82').glob('R82-qa-*.json'))
    return sorted(set(items))

def freeze():
    f=D/'frozen.json';assert not f.exists() and not list(P.glob('R86-test-block-*.zip'))
    exact_assets()
    target=W/'r85/run/test-cases.json'
    C=load(target); assert len(C)==864
    assert len({c['id'] for c in C})==864 and len({c['route']['family'] for c in C})==12 and len({c['pair'] for c in C})==96
    assert all(c['schedule']==[[0,c['delay']]] for c in C)
    Q=load(W/'r85/run/fixture-cases.json')
    keys=sorted({(c['route']['family'],c['start_context']) for c in Q})
    sel={min(c['pair'] for c in Q if (c['route']['family'],c['start_context'])==k) for k in keys}
    QA=[c for c in Q if c['pair'] in sel]
    assert len(sel)==4 and len(QA)==36 and {r['id'] for r in C}.isdisjoint(x['id'] for x in QA)
    assert {r['test_seed'] for r in C}.isdisjoint(x['test_seed'] for x in QA)
    out=D/'r85-sealed-test-cases.json';out.write_bytes(target.read_bytes())
    (D/'r85-unopened-independent-manifest.json').write_bytes((W/'r85/R85-unopened-independent-manifest.json').read_bytes())
    save(D/'r86-fixture-cases.json',QA)
    deps=runtime_paths()
    A=zipfiles(P/'R86-runtime-pinned.zip',[(x,'work/'+str(x.relative_to(W))) for x in deps])
    rec=dict(version=V,time_utc=datetime.now(timezone.utc).isoformat(),platform=platform.python_version(),
        authored_code_and_manifests={p:sha(P/p) for p in INP},
        runtime_python_enabled={str(x.relative_to(W)):sha(x) for x in deps},runtime_zip=A,
        prior_archive_anchors=ASSET,
        no_tuning=True,no_training=True,no_sealed_fit_or_trajectory_before_freeze=True,
        r85_same_byte_holdout_sha=HOLDOUT_SHA,prior_unopened_proof_sha=R85_PROOF_SHA,
        fixture_cases=len(QA),test_cases=len(C),routes=12,matched_routes_cells=24,roles=s.ARMS,
        gains=s.r85.GAINS,dt=s.DT,substep=s.q.H,caps=s.CAP.tolist(),
        reset=dict(threshold_Nm=s.LIMIT,strict=True,persistence=s.PERSIST,refractory=s.COOLDOWN,window=s.WINDOW),
        forecast_filter=dict(tau_s=s.TAU,alpha=s.ALPHA,scope='virtual only'),
        evidence_gate=list(a.METRIC_KEYS),terminal=dict(primary_floor=.75,margin=.05,relative_only_sensitivity=True))
    save(f,rec)
    B=zipfiles(P/'R86-protocol-frozen.zip',[(P/n,n) for n in INP]+[(f,'run/frozen.json')])
    print('R86_FREEZE',sha(f), B, A,flush=True)

def frozen():
    L=load(D/'frozen.json')
    assert L['version']==V
    assert all(sha(P/k)==d for k,d in L['authored_code_and_manifests'].items())
    assert all(sha(W/k)==d for k,d in L['runtime_python_enabled'].items())
    assert sha(P/'R86-runtime-pinned.zip')==L['runtime_zip']['sha256']
    assert sha(D/'r85-sealed-test-cases.json')==HOLDOUT_SHA
    assert sha(D/'r85-unopened-independent-manifest.json')==R85_PROOF_SHA
    with ZipFile(P/'R86-protocol-frozen.zip') as z:
        assert z.read('run/frozen.json')==(D/'frozen.json').read_bytes()
    return L

def QA():
    F0=load(W/'r85/run/fixture-fits.json')
    t0=[]; S=load(D/'r86-fixture-cases.json'); ids={x['id'] for x in S}
    for i in (0,1):
        with ZipFile(W/f'r85/R85-fixture-block-{i:02d}.zip') as z:
            assert z.testzip() is None
            fit=json.loads(z.read('run/fixture-fits.json'));assert fit==F0
            doc=json.loads(z.read(f'run/fixture-{i:02d}.json'))
            with np.load(io.BytesIO(z.read(f'run/fixture-{i:02d}-traces.npz')),allow_pickle=False) as t:
                for meta,T in zip(doc['rows'],t['physical'],strict=True):
                    if meta['case_id'] in ids and meta['arm']=='original':
                        t0.append((meta['case_id'],T.copy()))
    olds=dict(t0)
    assert len(olds)==36 and set(olds)==ids
    f=D/'fixture-lock.json'
    assert not f.exists() and not (D/'test-lock.json').exists()
    s.bind()
    TC={}
    sums=Counter();qa_meta=[];qa_x=[];qa_v=[]
    by=defaultdict(list)
    for c in sorted(S,key=lambda c:(c['route']['family'],c['pair'],c['delay'],c['group'])):
        fit=F0[c['id']]['fit']; H={}
        for arm in s.ARMS:
            m,T,Vv=s.simulate(c,fit,arm)
            n=s.validate(c,m,T,Vv)
            assert m['complete'] and n==200
            r,_=s.check_replay(c,fit,arm,T,Vv,n)
            sums['rollouts']+=1;sums['holds']+=n;sums['substeps']+=m['n_substeps']
            sums['reset_count']+=len(r)
            qa_meta.append(m);qa_x.append(T);qa_v.append(Vv)
            if arm=='original':s.q.bits(olds[c['id']],T);sums['exact_old_original_holds']+=n
            if arm!='oracle_params':
                by[c['pair'],c['delay'],arm].append((c,m,T,Vv))
                H[arm]=(T,Vv)
        assert tuple(H)==s.ARMS[:4]
        if c['delay']==0:
            s.q.bits(H['original'][0],H['filter80'][0]);s.q.bits(H['original'][1],H['filter80'][1])
            s.q.bits(H['reset'][0],H['reset_filter80'][0]);s.q.bits(H['reset'][1],H['reset_filter80'][1])
            sums['zero_delay_filter_exact_cases']+=1
        for arm in ('filter80','reset','reset_filter80'):
            s.q.bits(H[arm][0][:s.WINDOW],H['original'][0][:s.WINDOW])
        sums['cold_hold_exact_episodes']+=1
    for (_,d,arm),Z in by.items():
        assert len(Z)==3
        k=Z[0][0]['event_step'];assert all(x[0]['event_step']==k for x in Z)
        for (_,_,T,Vv) in Z[1:]:
            s.q.bits(Z[0][2][:k],T[:k]);s.q.bits(Z[0][3][:k+1],Vv[:k+1])
        if not (d==2 and arm=='reset_filter80'):continue
        pos=next((x for x in Z if x[0]['group']=='tip-up'),None)
        sham=next((x for x in Z if x[0]['group']=='sham0'),None)
        if pos is None:continue
        pa,pm,pt,pv=pos;sc,sm,st,sv=sham
        assert np.max(abs(pt[k+1:k+5,3:7]-st[k+1:k+5,3:7]))>1e-4
        noise=pt.copy();noise[k:,37:41]+=1.7
        zz,yy=s.check_replay(pa,F0[pa['id']]['fit'],arm,noise,pv,pm['steps'],stop=k+1)
        ww,xx=s.check_replay(sc,F0[sc['id']]['fit'],arm,st,sv,sm['steps'],stop=k+1)
        assert zz==ww;s.q.bits(xx,yy);sums['future_event_noise_equal_prefix_holds']+=len(yy)
    assert sums['exact_old_original_holds']==7200 and sums['reset_count']>0
    assert sums['zero_delay_filter_exact_cases']==12 and sums['future_event_noise_equal_prefix_holds']>0
    S=s.R83.sign_fixtures();assert len(S)==6
    numerical=[]
    for freq in (2,5,10,20):
        w=2*np.pi*freq*s.DT;k=np.arange(360)
        x=np.sin(w*k);y=[];prev=0.
        for value in x:prev=s.RHO*prev+s.ALPHA*value;y.append(prev)
        g=2*abs(np.mean(np.asarray(y[100:300])*np.exp(-1j*w*k[100:300])))
        target=s.ALPHA/abs(1-s.RHO*np.exp(-1j*w))
        assert abs(g-target)<1e-10
        numerical.append((freq,float(g),float(target)))
    record=dict(qualified=True,frozen_sha=sha(D/'frozen.json'),
            fixture_fit_sha=sha(W/'r85/run/fixture-fits.json'),checked=dict(sums),physical_signed_residual_fixtures=S,
            digital_80ms_frequency_response=numerical,zero_delay_filter_identity=True,
            prior_controls_bitwise=True,no_test_fit_or_score=True)
    save(f,record)
    fp=D/'fixture-raw.npz'
    np.savez_compressed(fp,physical=np.stack(qa_x),diagnostic=np.stack(qa_v))
    meta=D/'fixture-raw.json';save(meta,dict(rows=qa_meta,physical_columns=s.m.COL,diagnostic_columns=s.A_COL))
    A=zipfiles(P/'R86-preflight.zip',[(x,'run/'+x.name) for x in (D/'frozen.json',f,fp,meta,D/'r86-fixture-cases.json')])
    print('R86_FIXTURE_PASS',dict(sums),A,flush=True)
def fixture_lock():
    a=load(D/'fixture-lock.json')
    assert a['qualified'] and a['frozen_sha']==sha(D/'frozen.json') and a['no_test_fit_or_score']
    return a
def lock():
    f=D/'test-lock.json';assert not f.exists() and not (D/'test-fits.json').exists() and not list(P.glob('R86-test-block-*.zip'))
    G=fixture_lock()
    H={n:sha(D/n) for n in ('frozen.json','fixture-lock.json','r85-sealed-test-cases.json','r85-unopened-independent-manifest.json')}
    save(f,dict(version=V,qualified=True,hashes=H,fresh_r85_outcomes_unseen=True,planned_total=4320,planned_route_shards=12,
                all_arms_run_before_analysis=True,no_parameter_change=True,freeze_sha=G['frozen_sha']))
    A=zipfiles(P/'R86-test-locked.zip',[(D/n,'run/'+n) for n in [*H,f.name]])
    print('R86_HOLDOUT_LOCK', A,flush=True)
def test_lock():
    a=load(D/'test-lock.json')
    assert a['qualified'] and a['fresh_r85_outcomes_unseen'] and a['no_parameter_change']
    assert a['freeze_sha']==sha(D/'frozen.json')
    assert all(sha(D/f)==x for f,x in a['hashes'].items())
    return a
def authorize_fit(library_id,package_sha):
    A=test_lock()
    assert library_id.startswith('libfile_') and sha(P/'R86-test-locked.zip')==package_sha
    f=D/'lock-durable-receipt.json';assert not f.exists()
    save(f,dict(authorized_by_durable_holdout_lock=True,locked_zip_sha=package_sha,private_library_id=library_id,
                test_lock_sha=sha(D/'test-lock.json')))
def durable_lock():
    A=test_lock();d=load(D/'lock-durable-receipt.json')
    assert d['authorized_by_durable_holdout_lock'] and d['test_lock_sha']==sha(D/'test-lock.json')
    assert d['locked_zip_sha']==sha(P/'R86-test-locked.zip')
    return A

def bank():
    return load(D/'r85-sealed-test-cases.json')
def fit_one(c):
    F=s.b.r55.calibrate([c])[c['id']];assert F['complete']
    return c['pair'],F
def fitting(w):
    durable_lock()
    f=D/'test-fits.json';assert not f.exists() and not list(P.glob('R86-test-block-*.zip'))
    rows=bank();base=sorted({c['pair']:c for c in rows if c['group'] in ('sham0','shamL') and c['delay']==0}.items())
    assert len(base)==96
    s.bind()
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork')) as E:
        F=dict(E.map(fit_one,[c for _,c in base],chunksize=2))
    save(f,{c['id']:F[c['pair']] for c in rows})
    rep=zipfiles(P/'R86-test-shared-fit.zip',[(D/n,'run/'+n) for n in ('frozen.json','test-lock.json','test-fits.json')])
    print('R86_NATIVE_FITS',len(base),len(rows),sha(f),rep,flush=True)
def fit_receipt(library_id,package_sha):
    A=durable_lock();f=D/'fit-durable-receipt.json';assert not f.exists()
    assert library_id.startswith('libfile_') and sha(P/'R86-test-shared-fit.zip')==package_sha
    save(f,dict(private_library_id=library_id,fit_zip_sha=package_sha,fit_json_sha=sha(D/'test-fits.json')))
def effective_test():
    durable_lock()
    F=load(D/'fit-durable-receipt.json')
    assert sha(D/'test-fits.json')==F['fit_json_sha'] and sha(P/'R86-test-shared-fit.zip')==F['fit_zip_sha']
def datablock(i):
    B=sorted(bank(),key=lambda c:(c['route']['family'],c['pair'],c['delay'],c['group']))
    cs=B[i*72:(i+1)*72]
    assert type(i) is int and len(cs)==72 and len({c['route']['family'] for c in cs})==1
    return cs
F={}
def worker(fits):
    global F
    F=fits
    s.bind()
def path(c):
    out=[]
    for arm in s.ARMS:
        m,T,Vv=s.simulate(c,F[c['id']]['fit'],arm)
        s.validate(c,m,T,Vv)
        M=m|{'quality':s.prior.metrics(c,m,T),'reset_diagnostics':a.trace_stats(c,Vv,m['steps'])}
        out.append((M,T,Vv))
    return out
def block(i,w):
    effective_test()
    target=P/f'R86-test-block-{i:02d}.zip';assert not target.exists()
    cs=datablock(i);name=cs[0]['route']['family']
    fits=load(D/'test-fits.json')
    print('R86_PHYSICAL_START test',i,72,360,name,flush=True)
    z=[]; x=[]; v=[]
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork'),initializer=worker,initargs=(fits,)) as E:
        for j,cY in enumerate(zip(cs,E.map(path,cs,chunksize=1),strict=True),1):
            c,Y=cY
            assert tuple(m['arm'] for m,T,Vv in Y)==s.ARMS
            for m,T,Vv in Y:
                assert m['case_id']==c['id']; z.append(m);x.append(T);v.append(Vv)
            if j%18==0:print('R86_PROGRESS',i,j,len(z),flush=True)
    assert len(z)==len({(r['case_id'],r['arm']) for r in z})==360
    out=D/f'test-{i:02d}.json';A=D/f'test-{i:02d}-raw.npz'
    save(out,dict(stage='test',block=i,route=name,physical_columns=s.m.COL,diagnostic_columns=s.A_COL,
                  fit_sha=sha(D/'test-fits.json'),test_lock_sha=sha(D/'test-lock.json'),rows=z))
    np.savez_compressed(A,physical=np.stack(x),diagnostic=np.stack(v))
    R=zipfiles(target,[(f,'run/'+f.name) for f in (out,A,D/'frozen.json',D/'test-lock.json')])
    print('R86_PHYSICAL_CLOSED',i,len(z),sum(r['complete'] for r in z),sum(r['steps'] for r in z),R,flush=True)
def extract_rows(i):
    target=P/f'R86-test-block-{i:02d}.zip'
    cs=datablock(i);C={x['id']:x for x in cs}
    with ZipFile(target) as z:
        assert z.testzip() is None
        for f in ('frozen.json','test-lock.json'):assert z.read('run/'+f)==(D/f).read_bytes()
        j=json.loads(z.read(f'run/test-{i:02d}.json'))
        assert j['stage']=='test' and j['block']==i and j['fit_sha']==sha(D/'test-fits.json')
        assert j['test_lock_sha']==sha(D/'test-lock.json')
        assert j['physical_columns']==list(s.m.COL) and j['diagnostic_columns']==list(s.A_COL)
        with np.load(io.BytesIO(z.read(f'run/test-{i:02d}-raw.npz')),allow_pickle=False) as t:
            return [(C[M['case_id']],M,X,Vv) for M,X,Vv in zip(j['rows'],t['physical'],t['diagnostic'],strict=True)]
def audit_one(i):
    Z=extract_rows(i);assert len(Z)==360
    R=[];u=Counter();ab=defaultdict(dict);same=defaultdict(list)
    for c,m,T,Vv in Z:
        n=s.validate(c,m,T,Vv)
        assert s.prior.metrics(c,m,T)==m['quality']
        assert a.trace_stats(c,Vv,n)==m['reset_diagnostics']
        arm=m['arm']
        resets,_=s.check_replay(c,F[c['id']]['fit'],arm,T,Vv,n)
        u['exact_replayed_command_holds']+=n
        u['solver_substeps']+=m['n_substeps']
        u['resets_replayed']+=len(resets)
        u['recovered_runs']+=1
        if arm!='oracle_params':
            ab[c['id']][arm]=(T,Vv,n,c['delay'])
            same[c['pair'],c['delay'],arm].append((T[:c['event_step']],Vv[:c['event_step']+1],n,c['event_step']))
        R.append(m)
    for K in ab.values():
        assert set(K)==set(s.ARMS[:4])
        d=K['original'][-1]
        if d==0:
            for a0,b0 in (('original','filter80'),('reset','reset_filter80')):
                X,Y=K[a0],K[b0]
                s.q.bits(X[0],Y[0]);s.q.bits(X[1],Y[1])
                u['zero_delay_filter_noop_pairs']+=1
                u['zero_delay_filter_noop_holds']+=X[2]
        for j in ('filter80','reset','reset_filter80'):
            s.q.bits(K['original'][0][:s.WINDOW],K[j][0][:s.WINDOW])
            u['cold_noop_holds']+=s.WINDOW
    for Z in same.values():
        assert len(Z)==3
        for T,Vv,n,k in Z[1:]:
            assert n>k and Z[0][2]>k and Z[0][3]==k
            s.q.bits(T,Z[0][0]);s.q.bits(Vv,Z[0][1])
            u['event_label_blind_matched_prefix_holds']+=k
    return R,dict(u)
def score(w):
    effective_test()
    out=D/'R86-summary.json';assert not out.exists()
    K=[]
    for i in range(12):
        f=P/f'R86-test-block-{i:02d}.zip';assert f.exists()
        K.append(dict(name=f.name,bytes=f.stat().st_size,sha256=sha(f)))
    rows=[];U=Counter()
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork'),initializer=worker,initargs=(load(D/'test-fits.json'),)) as E:
        for i,(R,B) in enumerate(E.map(audit_one,range(12),chunksize=1)):
            rows+=R;U.update(B);print('R86_AUDITED_BLOCK',i,B,flush=True)
    assert len(rows)==len({(x['case_id'],x['arm']) for x in rows})==4320
    H={'manifest_sha':sha(D/'frozen.json'),'test_lock_sha':sha(D/'test-lock.json'),'physical_checks':dict(U),
       'checked_archive_parts':K,'independent_command_replay':True,'states_not_reintegrated_in_audit':True,
       'output_has_no_new_training_or_additional_physics':True}
    report=a.evaluate(rows)
    assert report['physical_holds']==U['exact_replayed_command_holds'] and report['actual_physical_substeps']==U['solver_substeps']
    save(D/'R86-audit.json',H)
    save(out,report)
    f=D/'R86-rollouts.csv'
    with f.open('w',newline='') as csvf:
        w=csv.writer(csvf)
        w.writerow(('id','route','posture','group','noise','delay_ms','arm','complete','holds','J1_full_RMSE_deg','J2_full_RMSE_deg',
                    'J1_late_RMSE_deg','J2_late_RMSE_deg','terminal_band','reset_count','pre_or_same_event_resets','first_reset_after_event_ms',
                    'J1_issued_p95_rate_Nm_s','J2_issued_p95_rate_Nm_s','J1_delivered_p95_rate_Nm_s','J2_delivered_p95_rate_Nm_s'))
        for m in rows:
            h=m['reset_diagnostics'];q=m['quality']
            w.writerow([m['case_id'],m['route'],m['posture'],m['group'],m['noise'],20*m['delay'],m['arm'],m['complete'],m['steps'],
                        *[s.prior.R(m,y,j) for y in ('full','late') for j in (0,1)],q['terminal_band'],
                        h['reset_count'],h['pre_or_same_event_resets'],h['first_reset_after_event_ms'],
                        *q['controls']['issued']['p95_rate_Nm_per_s'],*q['controls']['delivered']['p95_rate_Nm_per_s']])
    print('R86_SCIENCE_CLOSED',report['attempts'],report['completed'],report['registered_reset_attribution_gate'],
          report['operational_candidate'],flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('freeze','preflight','lock-test','record-test-lock','fit-test','record-test-fit','test','audit'))
    p.add_argument('--block',type=int);p.add_argument('--workers',type=int,default=6)
    p.add_argument('--library-id');p.add_argument('--zip-sha')
    A=p.parse_args()
    if A.stage=='freeze': freeze();return
    frozen()
    if A.stage=='preflight':QA()
    if A.stage=='lock-test':lock()
    if A.stage=='record-test-lock':authorize_fit(A.library_id,A.zip_sha)
    if A.stage=='fit-test':fitting(A.workers)
    if A.stage=='record-test-fit':fit_receipt(A.library_id,A.zip_sha)
    if A.stage=='test':block(A.block,A.workers)
    if A.stage=='audit':score(A.workers)
if __name__=='__main__':main()

