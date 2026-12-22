"""One frozen R93 route pipeline: qualification, development dose, sealed test, replay."""
import os
for t in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[t]='1'
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from multiprocessing import get_context
from zipfile import ZipFile
from io import BytesIO
from pathlib import Path
import argparse,csv,json,math
import numpy as np
import plant93 as z
import bank93 as b
import analysis93 as a
import replay93 as r
import controller93 as g
import run_r86 as prior_runner

P=g.P; W=g.W; D=P/'run'
V='r93-native-control-graded-memory-perturbation-v1'
H={'r86/R86-protocol-frozen.zip':'5c7d2218962b090d596a485f239637b23e519953f15b32d1b5572eb12706792a',
   'r86/R86-runtime-pinned.zip':'53dae277d99581859cdffbfab8ffceb0e7bf5f57cbb2a36674f6aefe1658828f',
   'r87/R87-protocol-frozen.zip':'e88aced2b275e871ae9e4e51c7f132aae23539f48b25b21dcee45c8d38128780',
   'r87/R87-results-and-replay.zip':'b8caf884ae2e37814d7cfd8f92fc962a6d5c63142d45005d75da611b50ea4c3f',
   'r88/R88-protocol-frozen.zip':'d4e48967ce08c0d4f619943965fbb804ffdf9a5358cd236200d56b7c25428dc3',
   'r88/R88-results-and-replay.zip':'5d8854d733a543dbe11d3f6a0b5b3ae646341853bfeda845d7618b7d10e9019d',
   'r89/R89-protocol-frozen.zip':'04ffe897016b073aa927134d77ccf5167e0fd8a2e19cd924176ed321a0d246d6',
   'r89/R89-results-and-replay.zip':'fdc7547dad6340ae1f1de369d497f67e80353ec4792069416dce5bc6d51a457e',
   'r90/R90-protocol-frozen.zip':'43ce167ca89a83d8a4af2ae3ea15ff2bbf81ed20ea8e34e931c63c71091b392a',
   'r90/R90-results-and-replay.zip':'75060bac2bfbce238f6e2f32f874d422e0a9376b07fdd69b4bc9ba2e5d05d67b',
   'r91/R91-protocol-frozen.zip':'00bf601387e677347a9480cb94c34b2f555dc9dc25a9c94309a2ba2a12d2182b',
   'r91/R91-results-and-replay.zip':'6855177e25a53cf01bf95812ff303c8c7e3349e717003ea41ecc492e8ea672ef',
   'r92/R92-protocol-frozen.zip':'1a22f1442a6e23bb7a0eebe085a45d8879a35afc7ee442fe9238325307daf03a',
   'r92/R92-results-and-replay.zip':'98cb50af8c9d960d1a74c71df259939f1b91700c4629f69ef78393fd947162da'}
PHASE=('fixture','dev','test')
INP=('PROTOCOL.md','REPLAY.md','run_r93.py','analysis93.py','bank93.py','plant93.py','controller93.py','replay93.py',
     'run/fixture-cases.json','run/dev-cases.json','run/test-cases.json','run/split-audit.json')
sha=prior_runner.sha;load=prior_runner.load;save=prior_runner.save;zipfiles=prior_runner.zipfiles

def sources():
    for k,h in H.items():assert sha(W/k)==h,k
    q=prior_runner.frozen();assert q['version']=='r86-locked-factorial-v1'
    assert g.s.Causal.__module__=='controller86'
    for day,n in ((87,3072),(88,4608),(89,3072),(90,384),(91,576),(92,576)):
        with ZipFile(W/f'r{day}/R{day}-results-and-replay.zip') as archive:
            x=json.loads(archive.read(f'run/R{day}-audit.json'))
            assert x['counts']['episodes']==n

def freeze():
    lock=D/'frozen.json';assert not lock.exists()
    sources()
    analytic=g.algebra()
    B={phase:b.bank(phase) for phase in PHASE}
    batches={s:X[0] for s,X in B.items()}
    rc=z.m.rc;history=rc.historical()
    for name in ('r77c','r78a','r78b','r79','r80','r81','r82','r83','r84','r85','r86','r87','r88','r89','r90','r91','r92'):
        history[name]={f.stem:load(f) for f in (W/name/'run').glob('*-cases.json')}
        assert history[name],name
    for historical in ('r87','r88','r89','r90','r91','r92'):
        with ZipFile(W/historical/f'{historical.upper()}-protocol-frozen.zip') as h:
            for phase in ('fixture','test'):
                n=phase+'-cases.json'
                assert h.read('run/'+n)==(W/historical/'run'/n).read_bytes()
    old=[rc.signature(r) for i in history.values() for r in i.values()]
    T={n:rc.signature(c) for n,c in batches.items()}
    for n,k in T.items():
        others=old+[x for o,x in T.items() if o!=n]
        assert all(not(l&h) for i in others for l,h in zip(k,i)),n
    assert {s:len(B) for s,B in batches.items()}=={'fixture':96,'dev':288,'test':864}
    D.mkdir(exist_ok=True)
    for k,X in batches.items():save(D/(k+'-cases.json'),X)
    save(D/'split-audit.json',dict(previous_signatures=len(old),prior_studies=sorted(history),
        disjoint_numeric_plant_tape_reference_signatures=True,lock_before_new_fit_or_simulation=True,
        stages={j:{'route_kinematics':r[1],'routes':b.N[j],'matched_tapes':4*b.N[j],
            'matched_case_rows':len(r[0]),'repeated_profiles':list(b.KINDS),'fixed_d':b.DELAYS} for j,r in B.items()}))
    f=dict(version=V,time_utc=datetime.now(timezone.utc).isoformat(),
           prior_inputs=H,file_hashes={n:sha(P/n) for n in INP},fixed_delays=b.DELAYS,roles=g.ROLE,
           dev_roles=g.ROLE[:3],expected_dev_physics=864,expected_holdout_physics=3456,
           nominal_gains=list(z.s.r85.GAINS),physical_torque_caps_Nm=z.s.CAP.tolist(),measurement='exact native R86',
           drive_tau_s=.10,evidence_threshold_Nm=.40,R50_original_forget=.88,min_graded_forget=.44,
           original_absolute_R85_guards=True,abs_terminal_frac=.75,source_single_factor_estimator_only=True,
           primary_inference=dict(bootstrap_seed=a.SEED,bootstrap_draws=a.NBOOT,cluster_count=12,thresholds=
              dict(false_action_lower_benefit_pp=a.DETECT_LOWER_PP,false_action_max_graded_upper_pp=a.GRADE_EXCESS_UPPER_PP,
                   persistent_mass_max_upper=a.POST_MASS_UPPER_KG,hard_step_late_rms_margin=a.HARD_NI_DEG,
                   same_dose_max_relative=a.DOSE_MAX_REL,requires_positive_route_count=a.SIGN)),
           no_more_experiments_without_scope_review=True,no_promotion=True,no_hyperparameter_tuning=True,no_training=True,
           non_physics_analytical_preflight=analytic)
    save(lock,f)
    Z=zipfiles(P/'R93-protocol-frozen.zip',[(P/n,n) for n in INP]+[(lock,'run/frozen.json')])
    print('R93_FREEZE',sha(lock),Z,flush=True)

def frozen():
    L=load(D/'frozen.json');assert L['version']==V and L['prior_inputs']==H
    assert all(sha(P/n)==h for n,h in L['file_hashes'].items())
    sources()
    with ZipFile(P/'R93-protocol-frozen.zip') as q:
        assert q.read('run/frozen.json')==(D/'frozen.json').read_bytes()
    return L

F={};FIX=.88
def worker(fit,fixed):
    global F,FIX
    F=fit;FIX=fixed;z.bind()
def fit_tape(c):
    F=z.s.b.r55.calibrate([c])[c['id']]
    assert F['complete']
    return c['pair'],F

def case_bank(stage):return load(D/f'{stage}-cases.json')

def fit(stage,w):
    if stage=='test':durable('lock')
    elif stage=='dev':durable('preflight')
    else:
        durable('frozen');assert stage=='fixture' and not (D/'test-lock.json').exists()
    x=case_bank(stage)
    A={r['pair']:r for r in x if r['delay']==0 and r['stimulus']=='sham'}
    assert len(x)==12*len(A) and len(A)==4*b.N[stage]
    out=D/f'{stage}-fits.json';assert not out.exists()
    z.bind()
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork')) as E:
        f=dict(E.map(fit_tape,[r for _,r in sorted(A.items())],chunksize=2))
    save(out,{r['id']:f[r['pair']] for r in x})
    names=[out,D/'frozen.json']+([D/'test-lock.json'] if stage=='test' else [])
    meta=zipfiles(P/f'R93-{stage}-shared-fit.zip',[(n,'run/'+n.name) for n in names])
    print('R93_FITS',stage,len(A),len(x),sha(out),meta,flush=True)

def sim_batch(arg):
    c,roles=arg
    data=[]
    for arm in roles:
        M,T,V,E,W=z.simulate(c,F[c['id']]['fit'],arm,FIX)
        assert M['case_id']==c['id']
        data.append((M,T,V,E,W))
    return data

def fixed_value(stage):
    return load(D/'dev-selection.json')['static_lambda'] if stage=='test' else .88

def block(i,w,stage):
    if stage=='test':durable('test-fit')
    elif stage=='dev':durable('dev-fit')
    else:durable('frozen');assert stage=='fixture' and not (D/'test-lock.json').exists()
    target=P/f'R93-{stage}-block-{i:02d}.zip';assert not target.exists()
    B=sorted(case_bank(stage),key=lambda c:(c['route']['family'],c['delay'],c['pair'],c['stimulus']))
    rows=B[48*i:48*(i+1)]
    assert len(rows)==48 and len({c['route']['family'] for c in rows})==1
    roles=g.ROLE[:3] if stage=='dev' else g.ROLE
    f=load(D/f'{stage}-fits.json')
    M=[];T=[];E=[];Q=[];K=[]
    print('R93_PHYSICAL_START',stage,i,len(rows),len(rows)*len(roles),flush=True)
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork'),initializer=worker,initargs=(f,fixed_value(stage))) as pool:
        for j,(c,out) in enumerate(zip(rows,pool.map(sim_batch,[(c,roles) for c in rows],chunksize=1),strict=True),1):
            assert [r[0]['arm'] for r in out]==list(roles)
            for meta,A,B,C,U in out:
                M.append(meta);T.append(A);E.append(B);Q.append(C);K.append(U)
            if j%8==0:print('R93_PROGRESS',stage,i,j,len(M),flush=True)
    d=D/f'{stage}-{i:02d}.json'
    f=D/f'{stage}-{i:02d}-raw.npz'
    save(d,{'stage':stage,'shard_index':i,'rows':M,'physical_columns':z.m.COL,'estimator_columns':z.s.A_COL,
            'out_of_policy_plant_columns':z.COL,'causal_memory_columns':g.COL,
            'fit_sha':sha(D/f'{stage}-fits.json'),'freeze_sha':sha(D/'frozen.json'),
            'dev_selection_sha':sha(D/'dev-selection.json') if stage=='test' else None,
            'test_lock_sha':sha(D/'test-lock.json') if stage=='test' else None})
    np.savez_compressed(f,physical=np.stack(T),estimator=np.stack(E),out_of_policy_plant=np.stack(Q),memory=np.stack(K))
    names=[d,f,D/'frozen.json']+([D/'test-lock.json',D/'dev-selection.json'] if stage=='test' else [])
    Z=zipfiles(target,[(n,'run/'+n.name) for n in names])
    assert Z['bytes']<10_000_000, Z
    print('R93_PHYSICAL_CLOSED',stage,i,len(M),sum(r['complete'] for r in M),sum(r['steps'] for r in M),Z,flush=True)

def read_raw(i,stage):
    rows={r['id']:r for r in case_bank(stage)}
    with ZipFile(P/f'R93-{stage}-block-{i:02d}.zip') as Q:
        assert Q.testzip() is None
        for n in ('frozen.json',)+(('test-lock.json','dev-selection.json') if stage=='test' else ()):
            assert Q.read('run/'+n)==(D/n).read_bytes()
        field=json.loads(Q.read(f'run/{stage}-{i:02d}.json'))
        assert field['stage']==stage and field['shard_index']==i and field['fit_sha']==sha(D/f'{stage}-fits.json')
        assert field['freeze_sha']==sha(D/'frozen.json')
        assert field['test_lock_sha']==(sha(D/'test-lock.json') if stage=='test' else None)
        assert field['dev_selection_sha']==(sha(D/'dev-selection.json') if stage=='test' else None)
        assert field['physical_columns']==list(z.m.COL) and field['estimator_columns']==list(z.s.A_COL)
        assert field['out_of_policy_plant_columns']==list(z.COL) and field['causal_memory_columns']==list(g.COL)
        with np.load(BytesIO(Q.read(f'run/{stage}-{i:02d}-raw.npz')),allow_pickle=False) as rec:
            keys=('physical','estimator','out_of_policy_plant','memory')
            return [(rows[M['case_id']],M,*A) for M,*A in zip(field['rows'],*(rec[k] for k in keys),strict=True)]
def group(data,i,stage):
    R=[]; groups=defaultdict(dict);alpha=Counter()
    for c,M,T,V,E,W in data:
        n,checks,y0=z.audit_plant(c,M,T,V,E,W)
        a0=M['arm']
        fixed=FIX if M['arm']=='static_dose' else .88
        if M['arm']=='static_dose':assert M['fixed_dose_lambda']==fixed
        ret,_=r.reproduce(c,F[c['id']]['fit'],a0,fixed,T,V,W,y0,n)
        assert len(ret)==int(np.sum(V[:n,10]))
        alpha['exact_policy_hold_replays']+=n;alpha['replayed_hard_reset_holds']+=len(ret)
        alpha['exact_native_observation_rechecks_including_initial']+=n+1
        alpha['exact_bounded_memory_update_replays']+=int(W[:n,3].sum())
        alpha['exact_nonzero_extra_forgetting_updates']+=int(np.sum(W[:n,5]>0))
        alpha['raw_physical_substeps']+=M['n_substeps']
        alpha['independent_subset_RK4_substeps']+=checks
        alpha['episodes']+=1;alpha['fully_completed']+=int(M['complete'])
        k=(c['pair'],c['delay'],a0);assert c['stimulus'] not in groups[k]
        memo=a.episode(c,M,T,V,E,W)
        groups[k][c['stimulus']]=(c,M,T,V,E,W,memo)
    for k,bb in groups.items():
        assert set(bb)==set(b.KINDS)
        cs,A,Ts,Vs,Es,Ws,_=bb['sham']
        e=cs['event_step']
        for name,(cr,B,Tr,Vr,Er,Wr,Memo) in bb.items():
            assert cr['event_step']==e and cr['before']==cs['before']
            m=min(A['steps'],B['steps']);p=min(e,m)
            z.q.bits(Ts[:p],Tr[:p]);z.q.bits(Vs[:min(m,e+1)],Vr[:min(m,e+1)])
            z.q.bits(Es[:p],Er[:p]);z.q.bits(Ws[:min(m,e+1)],Wr[:min(m,e+1)])
            if m>e:z.q.bits(Ts[e,7:9],Tr[e,7:9])
            alpha['matched_sham_event_policy_prefix_holds']+=min(m,e+1)
            mass=a.paired_mass(cr,B,Vr,cs,A,Vs)
            R.append(B|Memo|{'paired_mass_vs_sham':mass})
        c1,M1,T1,V1,E1,W1,_=bb['pulse-short']
        c2,M2,T2,V2,E2,W2,_=bb['pulse-long']
        z.q.bits(np.array(M1['raw_external_pulse_Nm']),np.array(M2['raw_external_pulse_Nm']))
        n=min(M1['steps'],M2['steps']);k=min(n,e+b.DUR['pulse-short'])
        end=min(n,e+b.DUR['pulse-short']+1)
        z.q.bits(T1[:k],T2[:k]);z.q.bits(E1[:k],E2[:k]);z.q.bits(V1[:end],V2[:end]);z.q.bits(W1[:end],W2[:end])
        if n>e+5:assert not np.array_equal(E1[e+5,3:5],E2[e+5,3:5])
        alpha['exact_matched_pulse_length_policy_prefix_holds']+=end
    return R,dict(alpha)

def qualify():
    out=D/'fixture-lock.json';assert not out.exists() and not (D/'test-lock.json').exists()
    worker(load(D/'fixture-fits.json'),.88)
    Q=read_raw(0,'fixture')+read_raw(1,'fixture');assert len(Q)==384
    _,control=group(Q,0,'fixture');assert control['fully_completed']==384
    count=0;inert=0;base={}
    for c,M,T,V,E,W in Q:
        role=M['arm']
        if role=='filter80':base[c['id']]=(T,V,E,W)
        if role not in ('filter80','hard_reset') or c['stimulus'] not in ('step','sham'):continue
        L,T0,V0=z.s.simulate(c,F[c['id']]['fit'],g.BASE_MODEL[role])
        z.q.bits(T0,T);z.q.bits(V0,V);assert L['steps']==M['steps']
        count+=M['steps']
    for c,M,T,V,E,W in Q:
        if M['arm']!='static_dose':continue
        T0,V0,E0,W0=base[c['id']]
        z.q.bits(T0,T);z.q.bits(V0,V);z.q.bits(E0,E);z.q.bits(W0,W)
        inert+=M['steps']
    assert count==12800 and inert==19200
    c,M,T,V,E,W=next(x for x in Q if x[0]['stimulus']=='step' and x[0]['delay']==2 and x[1]['arm']=='graded')
    k=c['event_step'];n=M['steps'];_,t,p,z0=z.initial(c);y0=z0+t[0]
    clone=T.copy();clone[k+1:,37:41]+=[.02,-.04,.45,-.55];clone[k+1:,7:9]*=-.53
    J0,J=r.reproduce(c,F[c['id']]['fit'],'graded',.88,T,V,W,y0,n,stop=k+1)
    K0,K=r.reproduce(c,F[c['id']]['fit'],'graded',.88,clone,V,W,y0,n,stop=k+1)
    assert J0==K0;z.q.bits(J,K);control['future_noise_command_prefix_probe_holds']=k+1
    record=dict(qualified=True,frozen_sha=sha(D/'frozen.json'),physical_fixtures=control,
                exact_R86_step_sham_native_policy_holds=count,exact_static_dose_088_native_holds=inert,
                no_holdout_fit_or_physics=True,analytic=g.algebra(),no_new_training_or_receipt=True,fixture_raw_index=index('fixture'))
    save(out,record)
    Z=zipfiles(P/'R93-preflight.zip',[(n,'run/'+n.name) for n in (D/'frozen.json',out,D/'fixture-fits.json',D/'durable-frozen.json')])
    print('R93_QUALIFIED',record,Z,flush=True)

def dev_select(w):
    durable('dev-fit')
    assert not (D/'test-lock.json').exists() and not (D/'dev-selection.json').exists()
    T,RR=batch_audit('dev',w)
    assert len(RR)==T['episodes']==864
    U=[r for r in RR if r['arm']=='graded']
    assert len(U)==288
    doses=[r['memory']['full_extra_log_dose'] for r in U]
    updates=sum(r['memory']['snapshot_updates'] for r in U)
    assert updates>0 and all(np.isfinite(doses))
    total=float(math.fsum(doses))
    fixed=g.REF_LAMBDA*math.exp(-total/updates)
    assert .44<=fixed<=.88
    # Arithmetic and audit only: no dev score can influence the candidate.
    record=dict(frozen_sha=sha(D/'frozen.json'),arms=list(g.ROLE[:3]),clinical_or_hardware_action=False,selection='Mean development extra log-dose per existing statistics update, one arithmetic scalar.',
                attempts=len(RR),complete=T['fully_completed'],development_only=True,pulse_parameters_unchanged=True,
                graded_cases=len(U),total_extra_log_dose=total,graded_eligible_updates=updates,
                static_lambda=fixed,timing_unexcited=total==0.,fit_sha=sha(D/'dev-fits.json'),counts=dict(T),
                raw_index=index('dev'))
    save(D/'dev-selection.json',record)
    Z=zipfiles(P/'R93-dev-dose-selection.zip',[(D/n,'run/'+n) for n in ('frozen.json','dev-fits.json','dev-selection.json')])
    print('R93_DEV_SELECTION',record,Z,flush=True)

def lock():
    durable('dev-selection')
    f=D/'test-lock.json';v=load(D/'fixture-lock.json')
    assert v['qualified'] and v['frozen_sha']==sha(D/'frozen.json')
    assert not f.exists() and not (D/'test-fits.json').exists() and not list(P.glob('R93-test-block-*.zip'))
    fs=('frozen.json','fixture-lock.json','test-cases.json','dev-selection.json')
    save(f,dict(version=V,qualified=True,no_outcome_seen=True,all_arms_one_pass=True,
                planned_physics_attempts=3456,paired_cases=864,physical_tapes=72,files={n:sha(D/n) for n in fs}))
    L=zipfiles(P/'R93-test-locked.zip',[(D/n,'run/'+n) for n in (*fs,f.name)])
    print('R93_TEST_LOCK',L,flush=True)
def checked_lock():
    a=load(D/'test-lock.json');assert a['version']==V and a['qualified'] and a['no_outcome_seen']
    assert all(sha(D/f)==h for f,h in a['files'].items())
def pin(kind):
    names={'frozen':('R93-protocol-frozen.zip','frozen.json'),
           'preflight':('R93-preflight.zip','fixture-lock.json'),
           'dev-fit':('R93-dev-shared-fit.zip','dev-fits.json'),
           'dev-selection':('R93-dev-dose-selection.zip','dev-selection.json'),
           'lock':('R93-test-locked.zip','test-lock.json'),
           'test-fit':('R93-test-shared-fit.zip','test-fits.json')}
    f,z=names[kind]
    return P/f,D/z
DEP={'frozen':(),'preflight':('frozen',),'dev-fit':('preflight',),'dev-selection':('dev-fit',),
     'lock':('dev-selection',),'test-fit':('lock',)}
def note(kind,library,pack_sha):
    for sub in DEP[kind]:durable(sub)
    if kind in ('lock','test-fit'):checked_lock()
    target,source=pin(kind)
    f=D/f'durable-{kind}.json'
    assert not f.exists() and library.startswith('libfile_') and sha(target)==pack_sha
    save(f,dict(private_library_id=library,zip_sha=pack_sha,source_sha=sha(source)))
def durable(kind):
    for sub in DEP[kind]:durable(sub)
    if kind in ('lock','test-fit'):checked_lock()
    rr=load(D/f'durable-{kind}.json')
    assert rr['private_library_id'].startswith('libfile_')
    target,source=pin(kind)
    assert rr['source_sha']==sha(source) and rr['zip_sha']==sha(target)
def audit1(key):
    i,stage=key
    return group(read_raw(i,stage),i,stage)
def index(stage):
    return [dict(name=x.name,bytes=x.stat().st_size,sha256=sha(x)) for x in sorted(P.glob(f'R93-{stage}-block-*.zip'))]
def batch_audit(stage,w):
    f=load(D/f'{stage}-fits.json')
    out=[];T=Counter()
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork'),initializer=worker,initargs=(f,fixed_value(stage))) as E:
        for i,(R,D0) in enumerate(E.map(audit1,[(i,stage) for i in range(b.N[stage])],chunksize=1)):
            assert len(R)==48*(3 if stage=='dev' else 4)
            out+=R;T.update(D0)
            print('R93_AUDIT_SHARD',stage,i,D0,flush=True)
    return T,out

def audit(w):
    durable('test-fit')
    summary=D/'R93-summary.json';assert not summary.exists()
    T,out=batch_audit('test',w)
    assert len(out)==3456 and T['episodes']==3456
    dev=load(D/'dev-selection.json')
    X=a.summarize(out,dev,dev['static_lambda'])
    assert X['physical_holds']==T['exact_policy_hold_replays'] and X['physical_substeps']==T['raw_physical_substeps']
    save(D/'R93-audit.json',dict(exact_preregistered_protocol=sha(D/'frozen.json'),test_lock_sha=sha(D/'test-lock.json'),counts=dict(T),
        independent_selected_RK4_substep_replay=True,no_alternate_policy_receipts=True,
        run_index=index('test'),dev_raw_index=index('dev') or dev['raw_index']))
    save(summary,X)
    with (D/'R93-study-episode-results.csv').open('w',newline='') as f:
        keys=list(dict.fromkeys(k for row in out for k in row))
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for row in out:
            w.writerow({k:json.dumps(v,sort_keys=True,separators=(',',':')) if isinstance(v,(dict,list)) else v for k,v in row.items()})
    print('R93_SCIENCE_CLOSED',len(out),X['completed'],X['primary_specificity']['pass_false_activation'],
          X['graded_operational_thresholds_pass'],X['timing_attribution_supported'],flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('freeze','record-frozen','fit-fixture','fixture','qualify','record-preflight',
        'fit-dev','record-dev-fit','dev','dev-select','record-dev-selection','lock-test','record-test-lock','fit-test','record-test-fit','test','audit'))
    p.add_argument('--block',type=int,default=0);p.add_argument('--workers',type=int,default=6)
    p.add_argument('--library-id');p.add_argument('--zip-sha')
    args=p.parse_args()
    x=args.stage
    if x=='freeze':freeze();return
    frozen()
    if x.startswith('record-'):note(x[7:] if x!='record-test-lock' else 'lock',args.library_id,args.zip_sha)
    elif x.startswith('fit-'):fit(x[4:],args.workers)
    elif x in PHASE:block(args.block,args.workers,x)
    elif x=='qualify':qualify()
    elif x=='dev-select':dev_select(args.workers)
    elif x=='lock-test':lock()
    elif x=='audit':audit(args.workers)
if __name__=='__main__':main()
