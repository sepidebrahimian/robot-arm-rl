"""R92 oracle diagnostics on exact donor traces; no closed-loop modification."""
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
import passive92 as z
import bank92 as b
import analysis92 as a
import run_r86 as prior_runner

P=z.P;W=z.W;D=P/'run'
V='r92-passive-endpoint-oracle-factorial-v1'
H={'r86/R86-protocol-frozen.zip':'5c7d2218962b090d596a485f239637b23e519953f15b32d1b5572eb12706792a',
   'r86/R86-runtime-pinned.zip':'53dae277d99581859cdffbfab8ffceb0e7bf5f57cbb2a36674f6aefe1658828f',
   'r86/run/R86-summary.json':'daa30f049b1b1c3040bac39098bbbb683acffbb7be960b24bf8475d981a2d40c',
   'r86/run/R86-audit.json':'c880cdb55cc9602025ebf7c968cf19240a0ddcfbd235198a1a06321d6063f1e6',
   'r87/R87-protocol-frozen.zip':'e88aced2b275e871ae9e4e51c7f132aae23539f48b25b21dcee45c8d38128780',
   'r87/R87-results-and-replay.zip':'b8caf884ae2e37814d7cfd8f92fc962a6d5c63142d45005d75da611b50ea4c3f',
   'r88/R88-protocol-frozen.zip':'d4e48967ce08c0d4f619943965fbb804ffdf9a5358cd236200d56b7c25428dc3',
   'r88/R88-results-and-replay.zip':'5d8854d733a543dbe11d3f6a0b5b3ae646341853bfeda845d7618b7d10e9019d',
   'r89/R89-protocol-frozen.zip':'04ffe897016b073aa927134d77ccf5167e0fd8a2e19cd924176ed321a0d246d6',
   'r89/R89-results-and-replay.zip':'fdc7547dad6340ae1f1de369d497f67e80353ec4792069416dce5bc6d51a457e',
   'r90/R90-protocol-frozen.zip':'43ce167ca89a83d8a4af2ae3ea15ff2bbf81ed20ea8e34e931c63c71091b392a',
   'r90/R90-results-and-replay.zip':'75060bac2bfbce238f6e2f32f874d422e0a9376b07fdd69b4bc9ba2e5d05d67b',
   'r91/R91-protocol-frozen.zip':'00bf601387e677347a9480cb94c34b2f555dc9dc25a9c94309a2ba2a12d2182b',
   'r91/R91-results-and-replay.zip':'6855177e25a53cf01bf95812ff303c8c7e3349e717003ea41ecc492e8ea672ef'}
INP=('PROTOCOL.md','REPLAY.md','run_r92.py','analysis92.py','bank92.py','passive92.py',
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
    for day in (88,89,90,91):
        with ZipFile(W/f'r{day}/R{day}-results-and-replay.zip') as archive:
            x=json.loads(archive.read(f'run/R{day}-audit.json'))
            assert x['counts']['episodes']=={88:4608,89:3072,90:384,91:576}[day]

    with ZipFile(W/'r91/R91-protocol-frozen.zip') as archive:
        f=archive.read('run/frozen.json')
        assert f==(W/'r91/run/frozen.json').read_bytes()
        lock=json.loads(f)
        assert lock['file_hashes']['passive91.py']==sha(W/'r91/passive91.py')

def freeze():
    lock=D/'frozen.json';assert not lock.exists()
    sources()
    analytic=z.analytic_fixtures()
    B={phase:b.bank(phase) for phase in ('fixture','test')}
    batches={s:X[0] for s,X in B.items()}
    rc=z.m.rc;history=rc.historical()
    for name in ('r77c','r78a','r78b','r79','r80','r81','r82','r83','r84','r85','r86','r87','r88','r89','r90','r91'):
        history[name]={f.stem:load(f) for f in (W/name/'run').glob('*-cases.json')}
        assert history[name],name
    for historical in ('r87','r88','r89','r90','r91'):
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
    assert len(ft)==16 and len(batches['test'])==576
    D.mkdir(exist_ok=True)
    save(D/'fixture-cases.json',ft);save(D/'test-cases.json',batches['test'])
    save(D/'split-audit.json',dict(previous_signatures=len(old),prior_studies=sorted(history),
        disjoint_numeric_plant_tape_reference_signatures=True,lock_before_new_fit_or_simulation=True,
        fixture_selection='one preregistered tape per fixture route and starting load, mild/stress balanced across routing',
        test_routes=B['test'][1],fixture_routes=B['fixture'][1],fresh_routes=18,matched_tapes=144))
    f=dict(version=V,time_utc=datetime.now(timezone.utc).isoformat(),
           prior_inputs=H,file_hashes={n:sha(P/n) for n in INP},fixed_delays=(0,2),
           frozen_gain_preset=(64.,16.,.60),virtual_deficit_filter_ms=80,fit_sensor='native',donor_sensor='native',donor_role=z.ARM,
           simulated_closed_loop_exposures_per_case=1,offline_velocity_channels=z.ARM_NAMES,
           measurement_formula=dict(hold_s=z.DT,quant_rad=z.DELTA,ewm_rho=z.RHO,ewm_tau_ms=40,initial_derivative=0.,
               nominal_params=dict((k,getattr(z.MODEL,k)) for k in ('L1','L2','m1','m2','b1','b2','g','mp')),
               offline_truth_factorial=z.FACTOR_LANES,shadow_R50_forgetting=.88,nominal_mass_for_shadow_only=True),
           no_more_experiments_without_scope_review=True,no_promotion=True,no_hyperparameter_tuning=True,no_training=True,no_oracle_actuation=True,
           expected_physics_count=576,expected_passive_channels=6912,
           primary=dict(outcome='true endpoint velocity MSE, offline diagnosis only',
                        posture='gravity-loaded',group=('tip-up',),delay_ms=40,joint='J2',window='late',
                        paired=48,route_clusters=12,contrast_order=a.CONTRASTS,direction_required=a.MIN_ROUTES,
                        minimum_practical_mse_margin=a.PRACTICAL_MSE_MARGIN,Bonferroni_family_alpha=a.ALPHA_FWER,
                        exact_headroom_minimum_point_fraction=a.HEADROOM_FRACTION,bootstrap_seed=a.BOOT_SEED,bootstrap_draws=a.DRAWS),
           non_physics_analytical_preflight=analytic)
    save(lock,f)
    Q=zipfiles(P/'R92-protocol-frozen.zip',[(P/n,n) for n in INP]+[(lock,'run/frozen.json')])
    print('R92_FREEZE',sha(lock),Q,flush=True)

def frozen():
    L=load(D/'frozen.json');assert L['version']==V and L['prior_inputs']==H
    assert all(sha(P/n)==h for n,h in L['file_hashes'].items())
    sources()
    with ZipFile(P/'R92-protocol-frozen.zip') as q:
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
    assert len(x)==4*len(A) and len(A)==(4 if stage=='fixture' else 144)
    out=D/f'{stage}-fits.json';assert not out.exists()
    z.bind()
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork')) as E:
        F=dict(E.map(fit_tape,[r for _,r in sorted(A.items())],chunksize=2))
    save(out,{r['id']:F[r['pair']] for r in x})
    names=[out,D/'frozen.json']+([D/'test-lock.json'] if stage=='test' else [])
    meta=zipfiles(P/f'R92-{stage}-shared-fit.zip',[(n,'run/'+n.name) for n in names])
    print('R92_FITS',stage,len(A),len(x),sha(out),meta,flush=True)

def simulate(c):
    # Only the existing baseline sees a live plant. All oracle calculations happen after it returns.
    M,T,E=z.previous.simulate(c,F[c['id']]['fit'],'native',z.ARM)
    n=z.s.validate(c,M,T,E)
    assert M['sensor']=='native' and M['arm']==z.ARM
    X,tape=z.trajectory(c,T,n)
    observed,theta,V,H,R,err=z.measurements(c,X,tape,T[:n,7:9].copy())
    z.q.bits(observed[1:],T[:n,37:41])
    ident=z.digest(T,E,n)
    K=np.full((201,4),np.nan);K[:n+1]=tape
    J=np.full((201,len(z.ARM_NAMES),2),np.nan);J[:n+1]=V
    Theta=np.full((201,2),np.nan);Theta[:n+1]=theta
    Mod=np.full((201,len(z.FIELDS)),np.nan);Mod[:n+1]=H
    C=np.full((201,len(z.COMP),2),np.nan);C[:n+1]=R
    M.update(physical_sha=ident,passive_channel_physical_sha={i:ident for i in z.ARM_NAMES},passive_issue_count=0,
             valid_samples_by_role=dict(zip(z.ARM_NAMES,np.sum(np.isfinite(V).all(axis=2),axis=0).tolist(),strict=True)),
             true_initial_state=X[0].tolist(),closure_rad_s=err)
    return M,T,E,K,Theta,J,Mod,C

def block(i,w,stage):
    if stage=='test':durable('fit')
    else:
        assert stage=='fixture' and i==0 and not (D/'test-lock.json').exists()
        durable('frozen')
    target=P/f'R92-{stage}-block-{i:02d}.zip';assert not target.exists()
    B=sorted(case_bank(stage),key=lambda c:(c['route']['family'],c['delay'],c['pair'],c['stimulus']))
    rows=B if stage=='fixture' else B[32*i:32*(i+1)]
    assert len(rows)==(16 if stage=='fixture' else 32)
    if stage=='test':assert len({r['route']['family'] for r in rows})==1
    F=load(D/f'{stage}-fits.json')
    M=[];T=[];E=[];K=[];Theta=[];J=[];X=[];C=[]
    print('R92_PHYSICAL_START',stage,i,len(rows),flush=True)
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork'),initializer=worker,initargs=(F,)) as pool:
        for j,(c,out) in enumerate(zip(rows,pool.map(simulate,rows,chunksize=1),strict=True),1):
            N,*A=out
            assert N['case_id']==c['id'];M.append(N)
            for L,n in zip((T,E,K,Theta,J,X,C),A,strict=True):L.append(n)
            if j%8==0:print('R92_PROGRESS',stage,i,j,flush=True)
    d=D/f'{stage}-{i:02d}.json'
    f=D/f'{stage}-{i:02d}-raw.npz'
    save(d,{'stage':stage,'shard_index':i,'rows':M,'physical_columns':z.m.COL,'estimator_columns':z.s.A_COL,
            'noise_columns':['n_q1','n_q2','n_v1','n_v2'],'passive_velocity_roles':z.ARM_NAMES,'model_telemetry_fields':z.FIELDS,
            'residual_components':z.COMP, 'fit_sha':sha(D/f'{stage}-fits.json'),'freeze_sha':sha(D/'frozen.json'),
            'test_lock_sha':sha(D/'test-lock.json') if stage=='test' else None})
    np.savez_compressed(f,physical=np.stack(T),estimator=np.stack(E),input_tape=np.stack(K),quantized_angles=np.stack(Theta),passive_velocity=np.stack(J),model_telemetry=np.stack(X),residual_components=np.stack(C))
    names=[d,f,D/'frozen.json']+([D/'test-lock.json'] if stage=='test' else [])
    Z=zipfiles(target,[(n,'run/'+n.name) for n in names])
    assert Z['bytes']<10_000_000, Z
    print('R92_PHYSICAL_CLOSED',stage,i,len(M),sum(r['complete'] for r in M),sum(r['steps'] for r in M),Z,flush=True)

def read_raw(i,stage):
    rows={r['id']:r for r in case_bank(stage)}
    with ZipFile(P/f'R92-{stage}-block-{i:02d}.zip') as Q:
        assert Q.testzip() is None
        for n in ('frozen.json',)+(('test-lock.json',) if stage=='test' else ()):
            assert Q.read('run/'+n)==(D/n).read_bytes()
        field=json.loads(Q.read(f'run/{stage}-{i:02d}.json'))
        assert field['stage']==stage and field['shard_index']==i and field['fit_sha']==sha(D/f'{stage}-fits.json')
        assert field['freeze_sha']==sha(D/'frozen.json')
        assert field['test_lock_sha']==(sha(D/'test-lock.json') if stage=='test' else None)
        assert field['physical_columns']==list(z.m.COL) and field['estimator_columns']==list(z.s.A_COL)
        assert field['passive_velocity_roles']==list(z.ARM_NAMES) and field['model_telemetry_fields']==list(z.FIELDS)
        assert field['residual_components']==list(z.COMP)
        assert field['noise_columns']==['n_q1','n_q2','n_v1','n_v2']
        with np.load(BytesIO(Q.read(f'run/{stage}-{i:02d}-raw.npz')),allow_pickle=False) as rec:
            keys=('physical','estimator','input_tape','quantized_angles','passive_velocity','model_telemetry','residual_components')
            return [(rows[M['case_id']],M,*A) for M,*A in zip(field['rows'],*(rec[k] for k in keys),strict=True)]

def group(data,i,stage):
    R=[]; groups=defaultdict(dict);alpha=Counter()
    for c,M,T,E,K,Theta,Y,H,C in data:
        n=z.s.validate(c,M,T,E)
        assert M['sensor']=='native' and M['arm']==z.ARM and M['passive_issue_count']==0
        ident=z.digest(T,E,n)
        assert ident==M['physical_sha'] and M['passive_channel_physical_sha']==dict.fromkeys(z.ARM_NAMES,ident)
        X,tape=z.trajectory(c,T,n)
        z.q.bits(X[0],np.array(M['true_initial_state']))
        z.q.bits(tape,K[:n+1])
        for array in (K,Theta,Y,H,C):assert np.isnan(array[n+1:]).all()
        _,th,V,H0,R0,err=z.measurements(c,X,tape,T[:n,7:9].copy())
        z.q.bits(Theta[:n+1],th);z.q.bits(Y[:n+1],V);z.q.bits(H[:n+1],H0);z.q.bits(C[:n+1],R0)
        assert M['closure_rad_s']==err
        valid=np.sum(np.isfinite(V).all(axis=2),axis=0).tolist()
        assert M['valid_samples_by_role']==dict(zip(z.ARM_NAMES,valid,strict=True))
        donor=z.independent_check(c,T,n,X,tape,th,V,H0)
        ret,_=z.previous.replay_from_observed(c,F[c['id']]['fit'],'native',z.ARM,T,E,donor[0],n)
        assert ret==[]
        alpha['exact_policy_hold_replays']+=n;alpha['replayed_reset_holds']+=len(ret)
        alpha['exact_native_observation_rechecks_including_initial']+=n+1
        alpha['exact_original_QDer_sensor_velocity_rechecks_including_initial']+=n+1
        alpha['exact_R91_endpoint_NE_rechecks_including_initial']+=n+1
        alpha['exact_offline_reconstructed_issued_receipt_checks']+=n
        alpha['archived_passive_channel_samples_including_initial']+=len(z.ARM_NAMES)*(n+1)
        alpha['revalidated_identical_donor_variant_digests']+=len(z.ARM_NAMES)
        alpha['raw_physical_substeps']+=M['n_substeps']
        alpha['independent_subset_RK4_substeps']+=z.previous.audit_plant(c,T,n,X[0])
        alpha['episodes']+=1;alpha['fully_completed']+=int(M['complete'])
        k=(c['pair'],c['delay']);assert c['stimulus'] not in groups[k]
        groups[k][c['stimulus']]=(c,M,T,E,Y)
        if stage=='test':
            R.append(M|{'windows':a.metric(c,M,X,V,H0,R0)})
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
        alpha['matched_sham_step_passive_prefix_samples_per_channel']+=prefix+1
    return R,dict(alpha)

def qualify():
    out=D/'fixture-lock.json';assert not out.exists() and not (D/'test-lock.json').exists()
    worker(load(D/'fixture-fits.json'))
    Q=read_raw(0,'fixture');assert len(Q)==16
    _,control=group(Q,0,'fixture');assert control['fully_completed']==16
    count=0
    for c,M,T,E,K,Theta,Y,H,C in Q:
        M0,T0,E0=z.s.simulate(c,F[c['id']]['fit'],z.ARM)
        z.q.bits(T0,T);z.q.bits(E0,E);assert M0['steps']==M['steps']
        assert all(M['valid_samples_by_role'][arm]==M['steps']+1 for arm in z.ARM_NAMES)
        count+=M['steps']
    assert count==3200
    c,M,T,E,K,Theta,Y,H,C=next(x for x in Q if x[0]['stimulus']=='step' and x[0]['delay']==2)
    k=c['event_step'];n=M['steps'];x,tape=z.trajectory(c,T,n)
    changed=x.copy();other=tape.copy();changed[k+1:,:]+=[.14,-.27,.14,-.27]
    other[k+1:,:]+=[.097,-.084,.81,-.74]
    U=T[:n,7:9].copy();U[k:]*=-.37
    _,_,future,diag,parts,eps=z.measurements(c,changed,other,U)
    z.q.bits(Y[:k+1],future[:k+1]);z.q.bits(H[:k+1],diag[:k+1]);z.q.bits(C[:k+1],parts[:k+1])
    assert np.any(Y[k+1:n+1]!=future[k+1:])
    only_vel=tape.copy();only_vel[:,2:]+=[.95,-.37]
    _,_,Vdirect,Hdirect,Cdirect,err=z.measurements(c,x,only_vel,T[:n,7:9].copy())
    z.q.bits(Y[:n+1,1:],Vdirect[:,1:]);z.q.bits(H[:n+1],Hdirect);z.q.bits(C[:n+1],Cdirect)
    assert np.any(Y[:n+1,0]!=Vdirect[:,0])
    native,_=z.previous.measure_from_true(c,T,n,'native')
    clone=T.copy();clone[:n,37:41]=(x+other)[1:];clone[k+1:,7:9]-=.37
    J0,J=z.previous.replay_from_observed(c,F[c['id']]['fit'],'native',z.ARM,T,E,native[0],n,stop=k+1)
    K0,K=z.previous.replay_from_observed(c,F[c['id']]['fit'],'native',z.ARM,clone,E,(x+other)[0],n,stop=k+1)
    assert J0==K0==[];z.q.bits(J,K);control['future_noise_command_prefix_probe_holds']=k+1
    control['direct_velocity_channel_omission_probe_candidate_samples']=n+1
    record=dict(qualified=True,frozen_sha=sha(D/'frozen.json'),physical_fixtures=control,
                exact_R86_native_filter80_holds=count,exact_R86_native_filter80_episodes=16,no_holdout_fit_or_physics=True,
                analytic=z.analytic_fixtures(),no_passive_control_actions=True)
    save(out,record)
    Z=zipfiles(P/'R92-preflight.zip',[(n,'run/'+n.name) for n in (D/'frozen.json',out,D/'fixture-fits.json',D/'durable-frozen.json')]
                +[(P/'R92-fixture-block-00.zip','raw/R92-fixture-block-00.zip')])
    print('R92_QUALIFIED',record,Z,flush=True)

def lock():
    f=D/'test-lock.json';v=load(D/'fixture-lock.json')
    assert v['qualified'] and v['frozen_sha']==sha(D/'frozen.json')
    assert not f.exists() and not (D/'test-fits.json').exists() and not list(P.glob('R92-test-block-*.zip'))
    fs=('frozen.json','fixture-lock.json','test-cases.json')
    save(f,dict(version=V,qualified=True,no_outcome_seen=True,all_arms_one_pass=True,
                planned_physics_attempts=576,planned_passive_channels=6912,files={n:sha(D/n) for n in fs}))
    L=zipfiles(P/'R92-test-locked.zip',[(D/n,'run/'+n) for n in (*fs,f.name)])
    print('R92_TEST_LOCK',L,flush=True)
def checked_lock():
    a=load(D/'test-lock.json');assert a['version']==V and a['qualified'] and a['no_outcome_seen']
    assert all(sha(D/f)==h for f,h in a['files'].items())
def pin(kind):
    if kind=='frozen':return P/'R92-protocol-frozen.zip',D/'frozen.json'
    if kind=='lock':return P/'R92-test-locked.zip',D/'test-lock.json'
    if kind=='fit':return P/'R92-test-shared-fit.zip',D/'test-fits.json'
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
    summary=D/'R92-summary.json';assert not summary.exists()
    F=load(D/'test-fits.json')
    out=[];T=Counter()
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork'),initializer=worker,initargs=(F,)) as E:
        for i,(R,D0) in enumerate(E.map(audit1,range(18),chunksize=1)):
            assert len(R)==32
            out+=R;T.update(D0)
            print('R92_AUDIT_SHARD',i,D0,flush=True)
    assert len(out)==576 and T['revalidated_identical_donor_variant_digests']==6912
    X,pair=a.summarize(out)
    assert X['physical_hold_count']==T['exact_policy_hold_replays'] and X['physical_substep_count']==T['raw_physical_substeps']
    save(D/'R92-audit.json',dict(exact_preregistered_protocol=sha(D/'frozen.json'),test_lock_sha=sha(D/'test-lock.json'),counts=dict(T),
        independent_selected_RK4_substep_replay=True,no_passive_actuation=True,
        run_index=[dict(name=x.name,bytes=x.stat().st_size,sha256=sha(x)) for x in sorted(P.glob('R92-test-block-*.zip'))]))
    save(summary,X)
    with (D/'R92-paired-results.csv').open('w',newline='') as f:
        keys=list(dict.fromkeys(k for r in pair for k in r))
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(pair)
    print('R92_SCIENCE_CLOSED',X['physical_cases'],X['complete'],
      {k:{'mean':v.get('mean'),'interval':v.get('interval'),'verdict':v['verdict']}
       for k,v in X['primary']['contrasts'].items()},
      'exact-headroom-diagnostic',X['primary']['raw_angle_chain_decisive_offline_headroom_both_noise_strata'],flush=True)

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
