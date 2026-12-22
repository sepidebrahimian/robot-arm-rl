"""One pass R88: preregister/freeze, verify fixtures, lock, simulate and audit."""
import os
for t in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[t]='1'
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from multiprocessing import get_context
from zipfile import ZipFile
from io import BytesIO
import argparse,csv,json
import numpy as np
import sensor88 as z
import bank88 as b
import analysis88 as a
import run_r86 as prior_runner

P=z.P;W=z.W;D=P/'run'
V='r88-known-delay-observation-structural-v1'
H={'r86/R86-protocol-frozen.zip':'5c7d2218962b090d596a485f239637b23e519953f15b32d1b5572eb12706792a',
   'r86/R86-runtime-pinned.zip':'53dae277d99581859cdffbfab8ffceb0e7bf5f57cbb2a36674f6aefe1658828f',
   'r86/run/R86-summary.json':'daa30f049b1b1c3040bac39098bbbb683acffbb7be960b24bf8475d981a2d40c',
   'r86/run/R86-audit.json':'c880cdb55cc9602025ebf7c968cf19240a0ddcfbd235198a1a06321d6063f1e6',
   'r87/R87-protocol-frozen.zip':'e88aced2b275e871ae9e4e51c7f132aae23539f48b25b21dcee45c8d38128780',
   'r87/R87-results-and-replay.zip':'b8caf884ae2e37814d7cfd8f92fc962a6d5c63142d45005d75da611b50ea4c3f'}
INP=('PROTOCOL.md','REPLAY.md','run_r88.py','analysis88.py','bank88.py','sensor88.py',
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
    rc=z.m.rc;history=rc.historical()
    for name in ('r77c','r78a','r78b','r79','r80','r81','r82','r83','r84','r85','r86','r87'):
        history[name]={f.stem:load(f) for f in (W/name/'run').glob('*-cases.json')}
        assert history[name],name
    with ZipFile(W/'r87/R87-protocol-frozen.zip') as h:
        for phase in ('fixture','test'):
            n=phase+'-cases.json'
            assert h.read('run/'+n)==(W/'r87/run'/n).read_bytes()
    old=[rc.signature(r) for i in history.values() for r in i.values()]
    T={n:rc.signature(c) for n,c in batches.items()}
    for n,k in T.items():
        others=old+[x for o,x in T.items() if o!=n]
        assert all(not(l&h) for i in others for l,h in zip(k,i)),n
    ft=batches['fixture']
    assert len(ft)==16 and len(batches['test'])==384
    save(D/'fixture-cases.json',ft);save(D/'test-cases.json',batches['test'])
    save(D/'split-audit.json',dict(previous_signatures=len(old),prior_studies=sorted(history),
        disjoint_numeric_plant_tape_reference_signatures=True,lock_before_new_fit_or_simulation=True,
        fixture_selection='one preregistered tape per fixture route and starting load, mild/stress balanced across routing',
        test_routes=B['test'][1],fixture_routes=B['fixture'][1],fresh_routes=12,matched_tapes=96))
    f=dict(version=V,time_utc=datetime.now(timezone.utc).isoformat(),
           prior_inputs=H,file_hashes={n:sha(P/n) for n in INP},fixed_delays=(0,2),
           generic_encoder_bits=12,code_step_rad=z.DELTA,causal_derivative_EWM_tau_s=z.TAU,
           tau_is_two_hold_choice_no_tuning=True,sensors=z.SENSORS,
           qder_never_consumes_direct_velocity_or_velocity_noise=True,fit_sensor='native',candidate_promotion=False,
           expected_physics_role_count=4608,roles=z.ARMS,always_frozen_R86_algorithms=True,
           primary=dict(outcome='late J2 truth RMSE, QDer minus QDirect',
                       fixed_role='filter80',known_delay_ms=40,posture='gravity-loaded',signed=True,paired=48,
                       route_clusters=6,material_threshold_deg=.10,direction_required=5,bootstrap_seed=a.BOOT_SEED))
    save(lock,f)
    Q=zipfiles(P/'R88-protocol-frozen.zip',[(P/n,n) for n in INP]+[(lock,'run/frozen.json')])
    print('R88_FREEZE',sha(lock),Q,flush=True)
def frozen():
    L=load(D/'frozen.json');assert L['version']==V and L['prior_inputs']==H
    assert all(sha(P/n)==h for n,h in L['file_hashes'].items())
    sources()
    with ZipFile(P/'R88-protocol-frozen.zip') as q:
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
    assert len(x)==4*len(A) and len(A)==(4 if stage=='fixture' else 96)
    out=D/f'{stage}-fits.json';assert not out.exists()
    z.bind()
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork')) as E:
        F=dict(E.map(fit_tape,[r for _,r in sorted(A.items())],chunksize=2))
    save(out,{r['id']:F[r['pair']] for r in x})
    names=[out,D/'frozen.json']+([D/'test-lock.json'] if stage=='test' else [])
    meta=zipfiles(P/f'R88-{stage}-shared-fit.zip',[(n,'run/'+n.name) for n in names])
    print('R88_FITS',stage,len(A),len(x),sha(out),meta,flush=True)

def simulate(c):
    R=[]
    for sen in z.SENSORS:
        for arm in z.ARMS:
            M,T,Vv=z.simulate(c,F[c['id']]['fit'],sen,arm)
            n=z.s.validate(c,M,T,Vv)
            obs,x=z.measure_from_true(c,T,n,sen)
            z.q.bits(obs[1:],T[:n,37:41])
            R.append((M|{'quality':z.s.prior.metrics(c,M,T),'diagnostics':a.stats(c,M,Vv,obs,x)},T,Vv))
    return R
def block(i,w,stage):
    if stage=='test':durable('fit')
    else:assert stage=='fixture' and i==0 and not (D/'test-lock.json').exists()
    target=P/f'R88-{stage}-block-{i:02d}.zip';assert not target.exists()
    B=sorted(case_bank(stage),key=lambda c:(c['route']['family'],c['delay'],c['pair'],c['stimulus']))
    rows=B if stage=='fixture' else B[16*i:16*(i+1)]
    assert len(rows)==16
    if stage=='test':assert len({(r['route']['family'],r['delay']) for r in rows})==1
    F=load(D/f'{stage}-fits.json')
    M=[];X=[];Vv=[]
    print('R88_PHYSICAL_START',stage,i,len(rows),12*len(rows),flush=True)
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork'),initializer=worker,initargs=(F,)) as E:
        for j,(c,R) in enumerate(zip(rows,E.map(simulate,rows,chunksize=1),strict=True),1):
            assert [(r[0]['sensor'],r[0]['arm']) for r in R]==[(s,a) for s in z.SENSORS for a in z.ARMS]
            for N,T,Vi in R:
                assert N['case_id']==c['id'];M.append(N);X.append(T);Vv.append(Vi)
            if j%4==0:print('R88_PROGRESS',stage,i,j,len(M),flush=True)
    d=D/f'{stage}-{i:02d}.json'
    f=D/f'{stage}-{i:02d}-raw.npz'
    save(d,{'stage':stage,'shard_index':i,'rows':M,'physical_columns':z.m.COL,'estimator_columns':z.s.A_COL,
            'fit_sha':sha(D/f'{stage}-fits.json'),
            'freeze_sha':sha(D/'frozen.json'),'test_lock_sha':sha(D/'test-lock.json') if stage=='test' else None})
    np.savez_compressed(f,physical=np.stack(X),estimator=np.stack(Vv))
    names=[d,f,D/'frozen.json']+([D/'test-lock.json'] if stage=='test' else [])
    Z=zipfiles(target,[(n,'run/'+n.name) for n in names])
    assert Z['bytes']<10_000_000, Z
    print('R88_PHYSICAL_CLOSED',stage,i,len(M),sum(r['complete'] for r in M),sum(r['steps'] for r in M),Z,flush=True)
def read_raw(i,stage):
    rows={r['id']:r for r in case_bank(stage)}
    with ZipFile(P/f'R88-{stage}-block-{i:02d}.zip') as Q:
        assert Q.testzip() is None
        for n in ('frozen.json',)+(('test-lock.json',) if stage=='test' else ()):
            assert Q.read('run/'+n)==(D/n).read_bytes()
        field=json.loads(Q.read(f'run/{stage}-{i:02d}.json'))
        assert field['stage']==stage and field['shard_index']==i and field['fit_sha']==sha(D/f'{stage}-fits.json')
        assert field['freeze_sha']==sha(D/'frozen.json')
        assert field['test_lock_sha']==(sha(D/'test-lock.json') if stage=='test' else None)
        assert field['physical_columns']==list(z.m.COL) and field['estimator_columns']==list(z.s.A_COL)
        with np.load(BytesIO(Q.read(f'run/{stage}-{i:02d}-raw.npz')),allow_pickle=False) as rec:
            return [(rows[M['case_id']],M,T,X) for M,T,X in zip(field['rows'],rec['physical'],rec['estimator'],strict=True)]
def group(Z,i,stage):
    R=[]; groups=defaultdict(dict);alpha=Counter()
    for c,M,T,Vv in Z:
        n=z.s.validate(c,M,T,Vv);sen=M['sensor']
        obs,x=z.measure_from_true(c,T,n,sen)
        z.q.bits(obs[1:],T[:n,37:41])
        assert M['quality']==z.s.prior.metrics(c,M,T) and M['diagnostics']==a.stats(c,M,Vv,obs,x)
        ret,_=z.replay_from_observed(c,F[c['id']]['fit'],sen,M['arm'],T,Vv,obs[0],n)
        alpha['exact_policy_hold_replays']+=n;alpha['replayed_reset_holds']+=len(ret)
        alpha['exact_observation_output_rechecks_including_initial']+=n+1
        alpha['raw_physical_substeps']+=M['n_substeps']
        alpha['independent_subset_RK4_substeps']+=z.audit_plant(c,T,n,x[0])
        alpha['episodes']+=1;alpha['fully_completed']+=int(M['complete'])
        K=(c['pair'],c['delay'],sen,M['arm']);assert c['stimulus'] not in groups[K]
        groups[K][c['stimulus']]=(c,M,T,Vv);R.append(M)
    for K,bb in groups.items():
        assert set(bb)=={'sham','step'}
        cs,A,Ts,Vs=bb['sham'];cr,B,Tr,Vr=bb['step']
        assert len({cs['event_step'],cr['event_step']})==1 and cs['before']==cs['after']==cr['before'] and cr['before']!=cr['after']
        k=cs['event_step'];m=min(A['steps'],B['steps']);prefix=min(k,m)
        z.q.bits(Ts[:prefix],Tr[:prefix]);z.q.bits(Vs[:min(m,k+1)],Vr[:min(m,k+1)])
        if m>k:
            z.q.bits(Ts[k,7:9],Tr[k,7:9])
            if stage=='fixture':assert np.max(abs(Ts[k:k+4,3:7]-Tr[k:k+4,3:7]))>1e-8
        else:assert A['steps']==B['steps'] and A['end_reason']==B['end_reason']
        alpha['matched_sham_step_policy_prefix_holds']+=min(m,k+1)
    return R,dict(alpha)
def qualify():
    out=D/'fixture-lock.json';assert not out.exists() and not (D/'test-lock.json').exists()
    analytic=z.algebra_fixture()
    worker(load(D/'fixture-fits.json'))
    Q=read_raw(0,'fixture');assert len(Q)==192
    R,control=group(Q,0,'fixture');assert control['fully_completed']==192
    count=0;native_runs=0;positive_motion_velocity_mismatch_actions=0
    by=defaultdict(dict)
    for c,M,T,Vv in Q:
        by[c['id'],M['arm']][M['sensor']]=T
        if M['sensor']!='native':continue
        M0,T0,V0=z.s.simulate(c,F[c['id']]['fit'],M['arm'])
        z.q.bits(T0,T);z.q.bits(V0,Vv);assert M0['steps']==M['steps']
        count+=M['steps'];native_runs+=1
    for A in by.values():
        positive_motion_velocity_mismatch_actions+=int(np.sum(np.any(A['qdirect'][:,39:41]!=A['qder'][:,39:41],axis=1)))
    assert count==12800 and native_runs==64 and positive_motion_velocity_mismatch_actions>0
    X=next((c,M,T,Vv) for c,M,T,Vv in Q if c['stimulus']=='step' and c['delay']==2 and M['arm']=='reset_filter80' and M['sensor']=='qder')
    c,M,T,Vv=X
    k=c['event_step'];n=M['steps'];ref,tape,_=z.init(c)
    A,x=z.measure_from_true(c,T,n,'qder')
    other=tape.copy();other[:,2:]+=[.81,-.74];other[k+1:,:2]+=[.097,-.084]
    B,_=z.measure_from_true(c,T,n,'qder',noise_override=other)
    z.q.bits(A[:k+1],B[:k+1]);assert np.any(A[k+1:]!=B[k+1:])
    clone=T.copy();clone[:n,37:41]=B[1:];clone[k+1:,7:9]-=.37
    ev,J=z.replay_from_observed(c,F[c['id']]['fit'],'qder','reset_filter80',T,Vv,A[0],n,stop=k+1)
    er,K=z.replay_from_observed(c,F[c['id']]['fit'],'qder','reset_filter80',clone,Vv,B[0],n,stop=k+1)
    assert ev==er;z.q.bits(J,K);control['future_noise_command_prefix_probe_holds']=k+1
    record=dict(qualified=True,frozen_sha=sha(D/'frozen.json'),physical_fixtures=control,
                exact_R86_native_holds=count,exact_R86_native_episodes=native_runs,no_holdout_fit_or_physics=True,
                qdirect_vs_qder_distinct_velocity_holds=positive_motion_velocity_mismatch_actions,
                causality_and_encoder_algebra=analytic)
    save(out,record)
    Z=zipfiles(P/'R88-preflight.zip',[(n,'run/'+n.name) for n in (D/'frozen.json',out,D/'fixture-fits.json')]+[(P/'R88-fixture-block-00.zip','raw/R88-fixture-block-00.zip')])
    print('R88_QUALIFIED',record,Z,flush=True)
def lock():
    f=D/'test-lock.json';v=load(D/'fixture-lock.json')
    assert v['qualified'] and v['frozen_sha']==sha(D/'frozen.json')
    assert not f.exists() and not (D/'test-fits.json').exists() and not list(P.glob('R88-test-block-*.zip'))
    fs=('frozen.json','fixture-lock.json','test-cases.json')
    save(f,dict(version=V,qualified=True,no_outcome_seen=True,all_arms_one_pass=True,
                planned_physics_attempts=4608,files={n:sha(D/n) for n in fs}))
    L=zipfiles(P/'R88-test-locked.zip',[(D/n,'run/'+n) for n in (*fs,f.name)])
    print('R88_TEST_LOCK',L,flush=True)
def checked_lock():
    a=load(D/'test-lock.json');assert a['version']==V and a['qualified'] and a['no_outcome_seen']
    assert all(sha(D/f)==h for f,h in a['files'].items())
def note(kind,library,pack_sha):
    checked_lock()
    if kind=='fit':durable('lock')
    target=P/('R88-test-locked.zip' if kind=='lock' else 'R88-test-shared-fit.zip')
    f=D/f'durable-{kind}.json'
    assert not f.exists() and library.startswith('libfile_') and sha(target)==pack_sha
    save(f,dict(private_library_id=library,zip_sha=pack_sha,source_sha=sha(D/('test-lock.json' if kind=='lock' else 'test-fits.json'))))
def durable(kind):
    checked_lock()
    rr=load(D/f'durable-{kind}.json')
    assert rr['private_library_id'].startswith('libfile_')
    if kind=='fit':assert rr['source_sha']==sha(D/'test-fits.json') and rr['zip_sha']==sha(P/'R88-test-shared-fit.zip')
    else:assert rr['source_sha']==sha(D/'test-lock.json') and rr['zip_sha']==sha(P/'R88-test-locked.zip')
def audit1(i):return group(read_raw(i,'test'),i,'test')
def audit(w):
    durable('fit')
    summary=D/'R88-summary.json';assert not summary.exists()
    F=load(D/'test-fits.json')
    out=[];T=Counter()
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork'),initializer=worker,initargs=(F,)) as E:
        for i,(R,D0) in enumerate(E.map(audit1,range(24),chunksize=1)):
            assert len(R)==192
            out+=R;T.update(D0)
            print('R88_AUDIT_SHARD',i,D0,flush=True)
    assert len(out)==4608
    X,pair=a.summaries(out)
    assert X['physical_holds']==T['exact_policy_hold_replays'] and X['physical_substeps']==T['raw_physical_substeps']
    save(D/'R88-audit.json',dict(exact_preregistered_protocol=sha(D/'frozen.json'),test_lock_sha=sha(D/'test-lock.json'),counts=dict(T),
        independent_selected_RK4_substep_replay=True,run_index=[dict(name=x.name,bytes=x.stat().st_size,sha256=sha(x)) for x in sorted(P.glob('R88-test-block-*.zip'))]))
    save(summary,X)
    with (D/'R88-paired-results.csv').open('w',newline='') as f:
        keys=list(dict.fromkeys(k for r in pair for k in r))
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(pair)
    print('R88_SCIENCE_CLOSED',X['attempts'],X['completed'],X['primary_registered'],flush=True)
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
