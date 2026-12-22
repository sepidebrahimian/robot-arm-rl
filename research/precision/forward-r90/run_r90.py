"""R90 terminal experiment: seal, qualify, then audit the same-trajectory passive factorial."""
import os
for t in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[t]='1'
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from multiprocessing import get_context
from zipfile import ZipFile
from io import BytesIO
import argparse,csv,json
import numpy as np
import passive90 as z
import bank90 as b
import analysis90 as a
import run_r86 as prior_runner

P=z.P;W=z.W;D=P/'run'
V='r90-terminal-same-motion-passive-measurement-factorial-v1'
H={'r86/R86-protocol-frozen.zip':'5c7d2218962b090d596a485f239637b23e519953f15b32d1b5572eb12706792a',
   'r86/R86-runtime-pinned.zip':'53dae277d99581859cdffbfab8ffceb0e7bf5f57cbb2a36674f6aefe1658828f',
   'r86/run/R86-summary.json':'daa30f049b1b1c3040bac39098bbbb683acffbb7be960b24bf8475d981a2d40c',
   'r86/run/R86-audit.json':'c880cdb55cc9602025ebf7c968cf19240a0ddcfbd235198a1a06321d6063f1e6',
   'r87/R87-protocol-frozen.zip':'e88aced2b275e871ae9e4e51c7f132aae23539f48b25b21dcee45c8d38128780',
   'r87/R87-results-and-replay.zip':'b8caf884ae2e37814d7cfd8f92fc962a6d5c63142d45005d75da611b50ea4c3f',
   'r88/R88-protocol-frozen.zip':'d4e48967ce08c0d4f619943965fbb804ffdf9a5358cd236200d56b7c25428dc3',
   'r88/R88-results-and-replay.zip':'5d8854d733a543dbe11d3f6a0b5b3ae646341853bfeda845d7618b7d10e9019d',
   'r89/R89-protocol-frozen.zip':'04ffe897016b073aa927134d77ccf5167e0fd8a2e19cd924176ed321a0d246d6',
   'r89/R89-results-and-replay.zip':'fdc7547dad6340ae1f1de369d497f67e80353ec4792069416dce5bc6d51a457e'}
INP=('PROTOCOL.md','REPLAY.md','run_r90.py','analysis90.py','bank90.py','passive90.py',
     'run/fixture-cases.json','run/test-cases.json','run/split-audit.json')
sha=prior_runner.sha;load=prior_runner.load;save=prior_runner.save;zipfiles=prior_runner.zipfiles

def sources():
    for k,h in H.items():assert sha(W/k)==h,k
    q=prior_runner.frozen();assert q['version']=='r86-locked-factorial-v1'
    assert z.previous.simulate.__module__=='sensor88' and z.s.Causal.__module__=='controller86'
    with ZipFile(W/'r88/R88-protocol-frozen.zip') as archive:
        f=archive.read('run/frozen.json')
        assert f==(W/'r88/run/frozen.json').read_bytes()
        lock=json.loads(f)
        assert lock['file_hashes']['sensor88.py']==sha(W/'r88/sensor88.py')
    for day in (88,89):
        with ZipFile(W/f'r{day}/R{day}-results-and-replay.zip') as archive:
            x=json.loads(archive.read(f'run/R{day}-audit.json'))
            assert x['counts']['episodes']==(4608 if day==88 else 3072)

def freeze():
    lock=D/'frozen.json';assert not lock.exists()
    sources()
    analytic=z.analytic_fixtures()
    B={phase:b.bank(phase) for phase in ('fixture','test')}
    batches={s:X[0] for s,X in B.items()}
    rc=z.m.rc;history=rc.historical()
    for name in ('r77c','r78a','r78b','r79','r80','r81','r82','r83','r84','r85','r86','r87','r88','r89'):
        history[name]={f.stem:load(f) for f in (W/name/'run').glob('*-cases.json')}
        assert history[name],name
    for historical in ('r87','r88','r89'):
        with ZipFile(W/historical/f'{historical.upper()}-protocol-frozen.zip') as h:
            for phase in ('fixture','test'):
                n=phase+'-cases.json'
                assert h.read('run/'+n)==(W/historical/'run'/n).read_bytes()
    old=[rc.signature(r) for i in history.values() for r in i.values()]
    T={n:rc.signature(c) for n,c in batches.items()}
    for n,k in T.items():
        others=old+[x for o,x in T.items() if o!=n]
        assert all(not(l&h) for i in others for l,h in zip(k,i)),n
    ft=batches['fixture']
    assert len(ft)==16 and len(batches['test'])==384
    D.mkdir(exist_ok=True)
    save(D/'fixture-cases.json',ft);save(D/'test-cases.json',batches['test'])
    save(D/'split-audit.json',dict(previous_signatures=len(old),prior_studies=sorted(history),
        disjoint_numeric_plant_tape_reference_signatures=True,lock_before_new_fit_or_simulation=True,
        fixture_selection='one preregistered tape per fixture route and starting load, mild/stress balanced across routing',
        test_routes=B['test'][1],fixture_routes=B['fixture'][1],fresh_routes=12,matched_tapes=96))
    f=dict(version=V,time_utc=datetime.now(timezone.utc).isoformat(),
           prior_inputs=H,file_hashes={n:sha(P/n) for n in INP},fixed_delays=(0,2),
           frozen_gain_preset=(64.,16.,.60),virtual_deficit_filter_ms=80,fit_sensor='native',donor_sensor='native',donor_role=z.ARM,
           simulated_closed_loop_exposures_per_case=1,offline_velocity_variants_N_Q_S=z.CODES,
           pure_measurement_formula=dict(hold_s=z.DT,quant_rad=z.DELTA,ewm_rho=z.RHO,ewm_tau_ms=40,initial_derivative=0.),
           no_more_experiments_after_R90=True,no_promotion=True,no_hyperparameter_tuning=True,no_training=True,
           expected_physics_count=384,expected_passive_variants=3072,
           primary=dict(outcome='velocity MSE same-motion decomposition and net smoothing; offline only',
                        posture='gravity-loaded',group=('tip-up','tip-down'),delay_ms=40,joint='J2',window='late',
                        paired=48,route_clusters=6,contrasts=a.CONTRASTS,direction_required=5,bootstrap_seed=a.BOOT_SEED,
                        bootstrap_draws=a.DRAWS),non_physics_analytical_preflight=analytic)
    save(lock,f)
    Q=zipfiles(P/'R90-protocol-frozen.zip',[(P/n,n) for n in INP]+[(lock,'run/frozen.json')])
    print('R90_FREEZE',sha(lock),Q,flush=True)

def frozen():
    L=load(D/'frozen.json');assert L['version']==V and L['prior_inputs']==H
    assert all(sha(P/n)==h for n,h in L['file_hashes'].items())
    sources()
    with ZipFile(P/'R90-protocol-frozen.zip') as q:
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
    else:
        durable('frozen')
        assert stage=='fixture' and not (D/'test-lock.json').exists()
    x=case_bank(stage)
    A={r['pair']:r for r in x if r['delay']==0 and r['stimulus']=='sham'}
    assert len(x)==4*len(A) and len(A)==(4 if stage=='fixture' else 96)
    out=D/f'{stage}-fits.json';assert not out.exists()
    z.bind()
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork')) as E:
        F=dict(E.map(fit_tape,[r for _,r in sorted(A.items())],chunksize=2))
    save(out,{r['id']:F[r['pair']] for r in x})
    names=[out,D/'frozen.json']+([D/'test-lock.json'] if stage=='test' else [])
    meta=zipfiles(P/f'R90-{stage}-shared-fit.zip',[(n,'run/'+n.name) for n in names])
    print('R90_FITS',stage,len(A),len(x),sha(out),meta,flush=True)

def simulate(c):
    # Exactly one unchanged physical execution of the original donor. All passive paths below
    # run only AFTER the driver returns; they are unable to observe or modify its live state.
    M,T,E=z.previous.simulate(c,F[c['id']]['fit'],'native',z.ARM)
    n=z.s.validate(c,M,T,E)
    assert M['sensor']=='native' and M['arm']==z.ARM
    X,tape=z.trajectory(c,T,n)
    observed=X+tape
    z.q.bits(observed[1:],T[:n,37:41])
    Y,C,closure=z.measurements(X,tape)
    ident=z.digest(T,E,n)
    K=np.full((201,4),np.nan);K[:n+1]=tape
    J=np.full((201,8,2),np.nan);J[:n+1]=Y
    B=np.full((201,5,2),np.nan);B[:n+1]=C
    M.update(physical_sha=ident,passive_variant_physical_sha={i:ident for i in z.CODES},passive_issue_count=0,
             closure_rad_s=closure,true_initial_state=X[0].tolist())
    return M,T,E,K,J,B

def block(i,w,stage):
    if stage=='test':durable('fit')
    else:
        assert stage=='fixture' and i==0 and not (D/'test-lock.json').exists()
        durable('frozen')
    target=P/f'R90-{stage}-block-{i:02d}.zip';assert not target.exists()
    B=sorted(case_bank(stage),key=lambda c:(c['route']['family'],c['delay'],c['pair'],c['stimulus']))
    rows=B if stage=='fixture' else B[32*i:32*(i+1)]
    assert len(rows)==(16 if stage=='fixture' else 32)
    if stage=='test':assert len({r['route']['family'] for r in rows})==1
    F=load(D/f'{stage}-fits.json')
    M=[];T=[];E=[];K=[];J=[];X=[]
    print('R90_PHYSICAL_START',stage,i,len(rows),flush=True)
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork'),initializer=worker,initargs=(F,)) as pool:
        for j,(c,out) in enumerate(zip(rows,pool.map(simulate,rows,chunksize=1),strict=True),1):
            N,*A=out
            assert N['case_id']==c['id'];M.append(N)
            for L,n in zip((T,E,K,J,X),A,strict=True):L.append(n)
            if j%8==0:print('R90_PROGRESS',stage,i,j,flush=True)
    d=D/f'{stage}-{i:02d}.json'
    f=D/f'{stage}-{i:02d}-raw.npz'
    save(d,{'stage':stage,'shard_index':i,'rows':M,'physical_columns':z.m.COL,'estimator_columns':z.s.A_COL,
            'noise_columns':['n_q1','n_q2','n_v1','n_v2'],'variant_N_Q_S':z.CODES,'error_components':z.COMP,
            'fit_sha':sha(D/f'{stage}-fits.json'),'freeze_sha':sha(D/'frozen.json'),
            'test_lock_sha':sha(D/'test-lock.json') if stage=='test' else None})
    np.savez_compressed(f,physical=np.stack(T),estimator=np.stack(E),input_tape=np.stack(K),passive_velocity=np.stack(J),components=np.stack(X))
    names=[d,f,D/'frozen.json']+([D/'test-lock.json'] if stage=='test' else [])
    Z=zipfiles(target,[(n,'run/'+n.name) for n in names])
    assert Z['bytes']<10_000_000, Z
    print('R90_PHYSICAL_CLOSED',stage,i,len(M),sum(r['complete'] for r in M),sum(r['steps'] for r in M),Z,flush=True)

def read_raw(i,stage):
    rows={r['id']:r for r in case_bank(stage)}
    with ZipFile(P/f'R90-{stage}-block-{i:02d}.zip') as Q:
        assert Q.testzip() is None
        for n in ('frozen.json',)+(('test-lock.json',) if stage=='test' else ()):
            assert Q.read('run/'+n)==(D/n).read_bytes()
        field=json.loads(Q.read(f'run/{stage}-{i:02d}.json'))
        assert field['stage']==stage and field['shard_index']==i and field['fit_sha']==sha(D/f'{stage}-fits.json')
        assert field['freeze_sha']==sha(D/'frozen.json')
        assert field['test_lock_sha']==(sha(D/'test-lock.json') if stage=='test' else None)
        assert field['physical_columns']==list(z.m.COL) and field['estimator_columns']==list(z.s.A_COL)
        assert field['variant_N_Q_S']==list(z.CODES) and field['error_components']==list(z.COMP)
        assert field['noise_columns']==['n_q1','n_q2','n_v1','n_v2']
        with np.load(BytesIO(Q.read(f'run/{stage}-{i:02d}-raw.npz')),allow_pickle=False) as rec:
            keys=('physical','estimator','input_tape','passive_velocity','components')
            return [(rows[M['case_id']],M,*A) for M,*A in zip(field['rows'],*(rec[k] for k in keys),strict=True)]

def group(data,i,stage):
    R=[]; groups=defaultdict(dict);alpha=Counter()
    for c,M,T,E,K,Y,C in data:
        n=z.s.validate(c,M,T,E)
        assert M['sensor']=='native' and M['arm']==z.ARM and M['passive_issue_count']==0
        ident=z.digest(T,E,n)
        assert ident==M['physical_sha'] and M['passive_variant_physical_sha']==dict.fromkeys(z.CODES,ident)
        X,tape=z.trajectory(c,T,n)
        z.q.bits(X[0],np.array(M['true_initial_state']))
        z.q.bits(tape,K[:n+1])
        for array in (K,Y,C):assert np.isfinite(array[:n+1]).all() and np.isnan(array[n+1:]).all()
        Vy,Cy,eps=z.measurements(X,tape)
        assert eps==M['closure_rad_s']
        z.q.bits(Y[:n+1],Vy);z.q.bits(C[:n+1],Cy)
        donor=z.independent_check(c,T,n,X,tape,Vy)
        ret,_=z.previous.replay_from_observed(c,F[c['id']]['fit'],'native',z.ARM,T,E,donor[0],n)
        assert ret==[]
        alpha['exact_policy_hold_replays']+=n;alpha['replayed_reset_holds']+=len(ret)
        alpha['exact_native_observation_rechecks_including_initial']+=n+1
        alpha['exact_original_QDer_sensor_velocity_rechecks_including_initial']+=n+1
        alpha['archived_passive_variant_samples_including_initial']+=8*(n+1)
        alpha['revalidated_identical_donor_variant_digests']+=8
        alpha['raw_physical_substeps']+=M['n_substeps']
        alpha['independent_subset_RK4_substeps']+=z.previous.audit_plant(c,T,n,X[0])
        alpha['episodes']+=1;alpha['fully_completed']+=int(M['complete'])
        k=(c['pair'],c['delay']);assert c['stimulus'] not in groups[k]
        groups[k][c['stimulus']]=(c,M,T,E,Y)
        if stage=='test':
            R.append(M|{'windows':a.metric(c,M,X,donor,Vy,Cy)})
    for k,bb in groups.items():
        assert set(bb)=={'sham','step'}
        cs,A,Ts,Vs,Ys=bb['sham'];cr,B,Tr,Vr,Yr=bb['step']
        assert len({cs['event_step'],cr['event_step']})==1 and cs['before']==cs['after']==cr['before'] and cr['before']!=cr['after']
        e=cs['event_step'];m=min(A['steps'],B['steps']);prefix=min(e,m)
        z.q.bits(Ts[:prefix],Tr[:prefix]);z.q.bits(Vs[:min(m,e+1)],Vr[:min(m,e+1)])
        z.q.bits(Ys[:prefix+1],Yr[:prefix+1])
        if m>e:
            z.q.bits(Ts[e,7:9],Tr[e,7:9])
            if stage=='fixture':assert np.max(abs(Ts[e:e+4,3:7]-Tr[e:e+4,3:7]))>1e-8
        else:assert A['steps']==B['steps'] and A['end_reason']==B['end_reason']
        alpha['matched_sham_step_policy_prefix_holds']+=min(m,e+1)
        alpha['matched_sham_step_passive_prefix_samples_per_variant']+=prefix+1
    return R,dict(alpha)

def qualify():
    out=D/'fixture-lock.json';assert not out.exists() and not (D/'test-lock.json').exists()
    worker(load(D/'fixture-fits.json'))
    Q=read_raw(0,'fixture');assert len(Q)==16
    _,control=group(Q,0,'fixture');assert control['fully_completed']==16
    count=0
    for c,M,T,E,K,Y,C in Q:
        M0,T0,E0=z.s.simulate(c,F[c['id']]['fit'],z.ARM)
        z.q.bits(T0,T);z.q.bits(E0,E);assert M0['steps']==M['steps']
        count+=M['steps']
    assert count==3200
    c,M,T,E,K,Y,C=next(x for x in Q if x[0]['stimulus']=='step' and x[0]['delay']==2)
    k=c['event_step'];n=M['steps'];x,tape=z.trajectory(c,T,n)
    changed=x.copy();other=tape.copy();changed[k+1:,:]+=[.14,-.27,.14,-.27]
    other[k+1:,:]+=[.097,-.084,.81,-.74]
    future,comp,_=z.measurements(changed,other)
    z.q.bits(Y[:k+1],future[:k+1]);z.q.bits(C[:k+1],comp[:k+1])
    assert np.any(Y[k+1:n+1]!=future[k+1:])
    native,_=z.previous.measure_from_true(c,T,n,'native')
    clone=T.copy();clone[:n,37:41]=(x+other)[1:];clone[k+1:,7:9]-=.37
    J0,J=z.previous.replay_from_observed(c,F[c['id']]['fit'],'native',z.ARM,T,E,native[0],n,stop=k+1)
    K0,K=z.previous.replay_from_observed(c,F[c['id']]['fit'],'native',z.ARM,clone,E,(x+other)[0],n,stop=k+1)
    assert J0==K0==[];z.q.bits(J,K);control['future_noise_command_prefix_probe_holds']=k+1
    record=dict(qualified=True,frozen_sha=sha(D/'frozen.json'),physical_fixtures=control,
                exact_R86_native_filter80_holds=count,exact_R86_native_filter80_episodes=16,no_holdout_fit_or_physics=True,
                analytic=z.analytic_fixtures(),no_passive_control_actions=True)
    save(out,record)
    Z=zipfiles(P/'R90-preflight.zip',[(n,'run/'+n.name) for n in (D/'frozen.json',out,D/'fixture-fits.json',D/'durable-frozen.json')]
                +[(P/'R90-fixture-block-00.zip','raw/R90-fixture-block-00.zip')])
    print('R90_QUALIFIED',record,Z,flush=True)

def lock():
    f=D/'test-lock.json';v=load(D/'fixture-lock.json')
    assert v['qualified'] and v['frozen_sha']==sha(D/'frozen.json')
    assert not f.exists() and not (D/'test-fits.json').exists() and not list(P.glob('R90-test-block-*.zip'))
    fs=('frozen.json','fixture-lock.json','test-cases.json')
    save(f,dict(version=V,qualified=True,no_outcome_seen=True,all_arms_one_pass=True,
                planned_physics_attempts=384,planned_passive_variants=3072,files={n:sha(D/n) for n in fs}))
    L=zipfiles(P/'R90-test-locked.zip',[(D/n,'run/'+n) for n in (*fs,f.name)])
    print('R90_TEST_LOCK',L,flush=True)
def checked_lock():
    a=load(D/'test-lock.json');assert a['version']==V and a['qualified'] and a['no_outcome_seen']
    assert all(sha(D/f)==h for f,h in a['files'].items())
def pin(kind):
    if kind=='frozen':return P/'R90-protocol-frozen.zip',D/'frozen.json'
    if kind=='lock':return P/'R90-test-locked.zip',D/'test-lock.json'
    if kind=='fit':return P/'R90-test-shared-fit.zip',D/'test-fits.json'
    raise ValueError(kind)
def note(kind,library,pack_sha):
    if kind in ('lock','fit'):checked_lock()
    if kind=='fit':durable('lock')
    target,source=pin(kind)
    f=D/f'durable-{kind}.json'
    assert not f.exists() and library.startswith('libfile_') and sha(target)==pack_sha
    save(f,dict(private_library_id=library,zip_sha=pack_sha,source_sha=sha(source)))
def durable(kind):
    if kind!='frozen':
        durable('frozen')
        checked_lock()
    if kind=='fit':durable('lock')
    rr=load(D/f'durable-{kind}.json')
    assert rr['private_library_id'].startswith('libfile_')
    target,source=pin(kind)
    assert rr['source_sha']==sha(source) and rr['zip_sha']==sha(target)
def audit1(i):return group(read_raw(i,'test'),i,'test')
def audit(w):
    durable('fit')
    summary=D/'R90-summary.json';assert not summary.exists()
    F=load(D/'test-fits.json')
    out=[];T=Counter()
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork'),initializer=worker,initargs=(F,)) as E:
        for i,(R,D0) in enumerate(E.map(audit1,range(12),chunksize=1)):
            assert len(R)==32
            out+=R;T.update(D0)
            print('R90_AUDIT_SHARD',i,D0,flush=True)
    assert len(out)==384 and T['revalidated_identical_donor_variant_digests']==3072
    X,pair=a.summarize(out)
    assert X['physical_hold_count']==T['exact_policy_hold_replays'] and X['physical_substep_count']==T['raw_physical_substeps']
    save(D/'R90-audit.json',dict(exact_preregistered_protocol=sha(D/'frozen.json'),test_lock_sha=sha(D/'test-lock.json'),counts=dict(T),
        independent_selected_RK4_substep_replay=True,no_passive_actuation=True,
        run_index=[dict(name=x.name,bytes=x.stat().st_size,sha256=sha(x)) for x in sorted(P.glob('R90-test-block-*.zip'))]))
    save(summary,X)
    with (D/'R90-paired-results.csv').open('w',newline='') as f:
        keys=list(dict.fromkeys(k for r in pair for k in r))
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(pair)
    print('R90_SCIENCE_CLOSED',X['n_donor_physical_cases'],X['complete'],X['primary']['paired_uncertainty'],flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('freeze','record-frozen','fit-fixture','fixture','qualify','lock-test','record-test-lock','fit-test','record-test-fit','test','audit'))
    p.add_argument('--block',type=int,default=0);p.add_argument('--workers',type=int,default=6)
    p.add_argument('--library-id');p.add_argument('--zip-sha')
    args=p.parse_args()
    if args.stage=='freeze':freeze();return
    frozen()
    if args.stage=='record-frozen':note('frozen',args.library_id,args.zip_sha)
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
