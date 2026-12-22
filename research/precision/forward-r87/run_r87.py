"""R87 one frozen evaluation, no training or selection."""
import os
for t in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[t]='1'
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from multiprocessing import get_context
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import argparse,csv,json
import numpy as np
import plant87 as z
import bank87 as b
import analysis87 as a
import run_r86 as prior_runner

P=z.P;W=z.W;D=P/'run'
V='r87-nonpayload-falsification-locked-v1'
H={'r86/R86-protocol-frozen.zip':'5c7d2218962b090d596a485f239637b23e519953f15b32d1b5572eb12706792a',
   'r86/R86-runtime-pinned.zip':'53dae277d99581859cdffbfab8ffceb0e7bf5f57cbb2a36674f6aefe1658828f',
   'r86/run/R86-summary.json':'daa30f049b1b1c3040bac39098bbbb683acffbb7be960b24bf8475d981a2d40c',
   'r86/run/R86-audit.json':'c880cdb55cc9602025ebf7c968cf19240a0ddcfbd235198a1a06321d6063f1e6'}
INP=('PROTOCOL.md','REPLAY.md','run_r87.py','analysis87.py','bank87.py','plant87.py',
     'run/fixture-cases.json','run/test-cases.json','run/split-audit.json')
sha=prior_runner.sha;load=prior_runner.load;save=prior_runner.save;zipfiles=prior_runner.zipfiles

def sources():
    for k,h in H.items():assert sha(W/k)==h,k
    q=prior_runner.frozen();assert q['version']=='r86-locked-factorial-v1'
    r=load(W/'r86/run/R86-summary.json')
    assert r['registered_reset_attribution_gate'] and r['operational_pass_roles']==['filter80']
    assert z.s.Causal.__module__=='controller86'
def freeze():
    lock=D/'frozen.json';assert not lock.exists()
    sources()
    B={phase:b.bank(phase) for phase in ('fixture','test')}
    batches={s:X[0] for s,X in B.items()}
    rc=z.m.rc
    history=rc.historical()
    for name in ('r77c','r78a','r78b','r79','r80','r81','r82','r83','r84','r85'):
        history[name]={f.stem:load(f) for f in (W/name/'run').glob('*-cases.json')}
        assert history[name],name
    history['r86']={'sealed':load(W/'r86/run/r85-sealed-test-cases.json')}
    old=[rc.signature(r) for i in history.values() for r in i.values()]
    T={n:rc.signature(c) for n,c in batches.items()}
    for n,k in T.items():
        others=old+[x for o,x in T.items() if o!=n]
        assert all(not(l&h) for i in others for l,h in zip(k,i)),n
    ft=batches['fixture']
    selected={min(c['pair'] for c in ft if (c['route']['family'],c['start_context'])==g)
              for g in {(c['route']['family'],c['start_context']) for c in ft}}
    ft=[c for c in ft if c['pair'] in selected]
    assert len(ft)==32 and len(batches['test'])==768
    save(D/'fixture-cases.json',ft);save(D/'test-cases.json',batches['test'])
    save(D/'split-audit.json',dict(previous_signatures=len(old),prior_studies=sorted(history),
        disjoint_numeric_plant_tape_reference_signatures=True,lock_before_new_fit_or_simulation=True,
        fixture_selection='one lexically first tape per combination of fixture route and starting load',
        test_routes=B['test'][1],fixture_routes=B['fixture'][1],fresh_routes=12,matched_tapes=96))
    f=dict(version=V,time_utc=datetime.now(timezone.utc).isoformat(),
           prior_inputs=H,file_hashes={n:sha(P/n) for n in INP},fixed_delays=(0,2),
           pulse=dict(net_external_J2_Nm_magnitude=b.PULSE_NM,holds=b.PULSE_HOLDS,never_changes_payload=True),
           ramp=dict(holds=b.RAMP_HOLDS,linear=True,active_after_50_holds=True),
           expected_physics_role_count=3072,roles=z.ARMS,always_frozen_R86_algorithms=True,
           arms_promoted=0,prediction=dict(falsification_role='reset_filter80',known_delay_ms=40,
                                           posture='gravity-loaded',false_reset_ppt=10,
                                           sustained_absolute_mass_offset_kg=.03))
    save(lock,f)
    Q=zipfiles(P/'R87-protocol-frozen.zip',[(P/n,n) for n in INP]+[(lock,'run/frozen.json')])
    print('R87_FREEZE',sha(lock),Q,flush=True)
def frozen():
    L=load(D/'frozen.json');assert L['version']==V and L['prior_inputs']==H
    assert all(sha(P/n)==h for n,h in L['file_hashes'].items())
    sources()
    with ZipFile(P/'R87-protocol-frozen.zip') as q:
        assert q.read('run/frozen.json')==(D/'frozen.json').read_bytes()
    return L

F={}
def worker(fit):
    global F
    F=fit;z.bind()
def fit_tape(c):
    F=z.s.b.r55.calibrate([c])[c['id']]
    assert F['complete']
    return c['pair'],F
def case_bank(stage):return load(D/f'{stage}-cases.json')
def fit(stage,w):
    if stage=='test':durable('lock')
    else:assert stage=='fixture' and not (D/'test-lock.json').exists()
    x=case_bank(stage)
    A={r['pair']:r for r in x if r['delay']==0 and r['stimulus']=='sham'}
    assert len(x)==8*len(A) and len(A)==(4 if stage=='fixture' else 96)
    out=D/f'{stage}-fits.json';assert not out.exists()
    z.bind()
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork')) as E:
        F=dict(E.map(fit_tape,[r for _,r in sorted(A.items())],chunksize=2))
    save(out,{r['id']:F[r['pair']] for r in x})
    names=[out,D/'frozen.json']+([D/'test-lock.json'] if stage=='test' else [])
    meta=zipfiles(P/f'R87-{stage}-shared-fit.zip',[(n,'run/'+n.name) for n in names])
    print('R87_FITS',stage,len(A),len(x),sha(out),meta,flush=True)

def simulate(c):
    R=[]
    for arm in z.ARMS:
        M,T,Vv,E=z.run(c,F[c['id']]['fit'],arm)
        n=z.s.validate(c,M,T,Vv)
        assert np.isfinite(E[:n]).all() and np.isnan(E[n:]).all()
        R.append((M|{'quality':z.s.prior.metrics(c,M,T),'diagnostics':a.stats(c,M,Vv)},T,Vv,E))
    return R
def block(i,w,stage):
    if stage=='test':durable('fit')
    else:assert stage=='fixture' and i==0 and not (D/'test-lock.json').exists()
    target=P/f'R87-{stage}-block-{i:02d}.zip';assert not target.exists()
    B=sorted(case_bank(stage),key=lambda c:(c['route']['family'],c['pair'],c['delay'],c['stimulus']))
    rows=B if stage=='fixture' else B[64*i:64*(i+1)]
    assert len(rows)==(32 if stage=='fixture' else 64)
    if stage=='test':assert len({r['route']['family'] for r in rows})==1
    F=load(D/f'{stage}-fits.json')
    m=[]; x=[]; v=[]; ext=[]
    print('R87_PHYSICAL_START',stage,i,len(rows),4*len(rows),flush=True)
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork'),initializer=worker,initargs=(F,)) as E:
        for j,(c,R) in enumerate(zip(rows,E.map(simulate,rows,chunksize=1),strict=True),1):
            assert [r[0]['arm'] for r in R]==list(z.ARMS)
            for M,T,Vi,Ex in R:
                assert M['case_id']==c['id'];m.append(M);x.append(T);v.append(Vi);ext.append(Ex)
            if j%16==0:print('R87_PROGRESS',stage,i,j,len(m),flush=True)
    d=D/f'{stage}-{i:02d}.json'
    f=D/f'{stage}-{i:02d}-raw.npz'
    save(d,{'stage':stage,'shard_index':i,'rows':m,'physical_columns':z.m.COL,'estimator_columns':z.s.A_COL,
            'plant_columns':z.COL,'fit_sha':sha(D/f'{stage}-fits.json'),
            'freeze_sha':sha(D/'frozen.json'),'test_lock_sha':sha(D/'test-lock.json') if stage=='test' else None})
    np.savez_compressed(f,physical=np.stack(x),estimator=np.stack(v),plant_extra=np.stack(ext))
    names=[d,f,D/'frozen.json']+([D/'test-lock.json'] if stage=='test' else [])
    T=zipfiles(target,[(n,'run/'+n.name) for n in names])
    print('R87_PHYSICAL_CLOSED',stage,i,len(m),sum(r['complete'] for r in m),sum(r['steps'] for r in m),T,flush=True)
def read_raw(i,stage):
    rows={r['id']:r for r in case_bank(stage)}
    with ZipFile(P/f'R87-{stage}-block-{i:02d}.zip') as Q:
        assert Q.testzip() is None
        for n in ('frozen.json',)+(('test-lock.json',) if stage=='test' else ()):
            assert Q.read('run/'+n)==(D/n).read_bytes()
        field=json.loads(Q.read(f'run/{stage}-{i:02d}.json'))
        assert field['stage']==stage and field['shard_index']==i and field['fit_sha']==sha(D/f'{stage}-fits.json')
        assert field['freeze_sha']==sha(D/'frozen.json')
        assert field['test_lock_sha']==(sha(D/'test-lock.json') if stage=='test' else None)
        assert field['physical_columns']==list(z.m.COL) and field['estimator_columns']==list(z.s.A_COL)
        assert field['plant_columns']==list(z.COL)
        with np.load(BytesIO(Q.read(f'run/{stage}-{i:02d}-raw.npz')),allow_pickle=False) as rec:
            return [(rows[M['case_id']],M,T,X,E) for M,T,X,E in zip(field['rows'],rec['physical'],rec['estimator'],rec['plant_extra'],strict=True)]
def group(Z,i,stage):
    R=[]; groups=defaultdict(dict);alpha=Counter()
    for c,M,T,Vv,E in Z:
        n,phys=z.audit_plant(c,M,T,Vv,E)
        assert M['quality']==z.s.prior.metrics(c,M,T) and M['diagnostics']==a.stats(c,M,Vv)
        ret,_=z.s.check_replay(c,F[c['id']]['fit'],M['arm'],T,Vv,n)
        alpha['exact_controller_hold_replays']+=n;alpha['replayed_reset_holds']+=len(ret)
        alpha['raw_physical_substeps']+=M['n_substeps'];alpha['independent_subset_RK4_substeps']+=phys
        alpha['verified_pulse_outer_holds']+=np.count_nonzero(E[:n,2])
        alpha['episodes']+=1
        alpha['fully_completed']+=M['complete']
        K=(c['pair'],c['delay'],M['arm']);assert c['stimulus'] not in groups[K]
        groups[K][c['stimulus']]=(c,M,T,Vv,E)
        R.append(M)
    sums=[]
    for key,B in groups.items():
        assert set(B)==set(b.KINDS)
        k=B['sham'][0]['event_step'];_,qm,x,v,e=B['sham']
        for c,R1,T,Vv,E in B.values():
            assert c['event_step']==k and c['before']==B['sham'][0]['before']
            assert qm['steps']>k and R1['steps']>k
            z.q.bits(x[:k],T[:k]);z.q.bits(v[:k+1],Vv[:k+1]);z.q.bits(e[:k],E[:k])
            z.q.bits(x[k,7:9],T[k,7:9])
            if c['stimulus']!='sham':
                assert np.max(abs(x[k:k+5,3:7]-T[k:k+5,3:7]))>1e-8
                alpha['matched_causal_prefix_holds']+=k+1
        sums.append(a.comparisons({k:H[0] for k,H in B.items()},{k:H[1:] for k,H in B.items()}))
    return R,sums,dict(alpha)
def qualify():
    out=D/'fixture-lock.json';assert not out.exists() and not (D/'test-lock.json').exists()
    worker(load(D/'fixture-fits.json'))
    Q=read_raw(0,'fixture');assert len(Q)==128
    R,p,control=group(Q,0,'fixture');assert control['fully_completed']==128
    # Compare exact unmodified plant paths when external torque is absent and they are literal step/sham.
    count=0
    for c,M,T,Vv,E in Q:
        if M['arm']!='original' or c['stimulus'] not in ('sham','step'):continue
        M0,T0,V0=z.s.simulate(c,F[c['id']]['fit'],'original')
        z.q.bits(T0,T);z.q.bits(V0,Vv);assert M0['steps']==M['steps']
        count+=M['steps']
    x=next((c,M,T,Vv,E) for c,M,T,Vv,E in Q if c['stimulus']=='pulse' and c['delay']==2 and M['arm']=='reset_filter80')
    c,M,T,Vv,E=x
    k=c['event_step'];clone=T.copy();clone[k:,37:41]+=1.7;clone[k+1:,7:9]-=.37
    A,J=z.s.check_replay(c,F[c['id']]['fit'],'reset_filter80',T,Vv,M['steps'],stop=k+1)
    B,K=z.s.check_replay(c,F[c['id']]['fit'],'reset_filter80',clone,Vv,M['steps'],stop=k+1)
    assert A==B;z.q.bits(J,K);control['future_noise_command_prefix_probe_holds']=k+1
    assert count==3200 and control['verified_pulse_outer_holds']==160
    record=dict(qualified=True,frozen_sha=sha(D/'frozen.json'),physical_fixtures=control,
                exact_R86_step_sham_native_holds=count,no_holdout_fit_or_physics=True,
                pulse_is_postmotor_no_metadata=True,pulse_payload_constancy_checked=True)
    save(out,record)
    Z=zipfiles(P/'R87-preflight.zip',[(n,'run/'+n.name) for n in (D/'frozen.json',out,D/'fixture-fits.json')]+[(P/'R87-fixture-block-00.zip','raw/R87-fixture-block-00.zip')])
    print('R87_QUALIFIED',record,Z,flush=True)
def lock():
    f=D/'test-lock.json';v=load(D/'fixture-lock.json')
    assert v['qualified'] and v['frozen_sha']==sha(D/'frozen.json')
    assert not f.exists() and not (D/'test-fits.json').exists() and not list(P.glob('R87-test-block-*.zip'))
    fs=('frozen.json','fixture-lock.json','test-cases.json')
    save(f,dict(version=V,qualified=True,no_outcome_seen=True,all_arms_one_pass=True,
                planned_physics_attempts=3072,files={n:sha(D/n) for n in fs}))
    L=zipfiles(P/'R87-test-locked.zip',[(D/n,'run/'+n) for n in (*fs,f.name)])
    print('R87_TEST_LOCK',L,flush=True)
def checked_lock():
    a=load(D/'test-lock.json');assert a['version']==V and a['qualified'] and a['no_outcome_seen']
    assert all(sha(D/f)==h for f,h in a['files'].items())
def note(kind,library,pack_sha):
    checked_lock()
    if kind=='fit':durable('lock')
    target=P/('R87-test-locked.zip' if kind=='lock' else 'R87-test-shared-fit.zip')
    f=D/f'durable-{kind}.json'
    assert not f.exists() and library.startswith('libfile_') and sha(target)==pack_sha
    save(f,dict(private_library_id=library,zip_sha=pack_sha,source_sha=sha(D/('test-lock.json' if kind=='lock' else 'test-fits.json'))))
def durable(kind):
    checked_lock()
    rr=load(D/f'durable-{kind}.json')
    assert rr['private_library_id'].startswith('libfile_')
    if kind=='fit':assert rr['source_sha']==sha(D/'test-fits.json') and rr['zip_sha']==sha(P/'R87-test-shared-fit.zip')
    else:assert rr['source_sha']==sha(D/'test-lock.json') and rr['zip_sha']==sha(P/'R87-test-locked.zip')
def audit1(i):return group(read_raw(i,'test'),i,'test')
def audit(w):
    durable('fit')
    summary=D/'R87-summary.json';assert not summary.exists()
    F=load(D/'test-fits.json')
    out=[];v=[];T=Counter()
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork'),initializer=worker,initargs=(F,)) as E:
        for i,(R,B,D0) in enumerate(E.map(audit1,range(12),chunksize=1)):
            assert len(R)==256
            out+=R;v+=B;T.update(D0)
            print('R87_AUDIT_SHARD',i,D0,flush=True)
    assert len(out)==3072 and len(v)==768
    X=a.summarize(out,v)
    assert X['physical_holds']==T['exact_controller_hold_replays'] and X['physical_substeps']==T['raw_physical_substeps']
    save(D/'R87-audit.json',dict(exact_preregistered_protocol=sha(D/'frozen.json'),test_lock_sha=sha(D/'test-lock.json'),counts=dict(T),
        manual_RK4_substeps_subset_offline=True,run_index=[dict(name=x.name,bytes=x.stat().st_size,sha256=sha(x)) for x in sorted(P.glob('R87-test-block-*.zip'))]))
    save(summary,X)
    save(D/'R87-matched-pairs.json',v)
    with (D/'R87-paired-pulse.csv').open('w',newline='') as f:
        keys=list(dict.fromkeys(k for r in v for k in r))
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(v)
    print('R87_SCIENCE_CLOSED',X['attempts'],X['completed'],X['primary_false_reset_case_rate_point_delta'],X['primary_persistent_bias_abs_kg'],flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('freeze','fit-fixture','fixture','qualify','lock-test','record-test-lock','fit-test','record-test-fit','test','audit'))
    p.add_argument('--block',type=int,default=0);p.add_argument('--workers',type=int,default=6)
    p.add_argument('--library-id');p.add_argument('--zip-sha')
    args=p.parse_args()
    if args.stage=='freeze':freeze();return
    frozen()
    if args.stage=='fit-fixture':fit('fixture',args.workers)
    if args.stage=='fixture':block(0,args.workers,'fixture')
    if args.stage=='qualify':qualify()
    if args.stage=='lock-test':lock()
    if args.stage=='record-test-lock':note('lock',args.library_id,args.zip_sha)
    if args.stage=='fit-test':fit('test',args.workers)
    if args.stage=='record-test-fit':note('fit',args.library_id,args.zip_sha)
    if args.stage=='test':block(args.block,args.workers,'test')
    if args.stage=='audit':audit(args.workers)
if __name__=='__main__':main()

