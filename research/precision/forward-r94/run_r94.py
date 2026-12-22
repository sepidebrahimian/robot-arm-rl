"""Immutable R94 driver: private checkpoints, validation selection and one qualification."""
import os
for t in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[t]='1'
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from multiprocessing import get_context
from zipfile import ZipFile
from io import BytesIO
from pathlib import Path
import math,csv,argparse,json
import numpy as np
import plant94 as p
import bank94 as b
import train94 as t
import evaluate94 as e
import analysis94 as a
import run_r86 as prior

P=p.P;W=p.W;D=P/'run'
V='r94-fixed-native-bounded-residual-ddpg-v1'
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
   'r92/R92-results-and-replay.zip':'98cb50af8c9d960d1a74c71df259939f1b91700c4629f69ef78393fd947162da',
   'r93/R93-protocol-frozen.zip':'cc686815b9690642f0ad1583fd007f65c14f799297134f7eea0ed8f7bf308571',
   'r93/R93-results-and-replay.zip':'428d4d268f85392b5bdf5c640c9a22cf17c284ff69719520c395efa37d427ab1'}
PHASE=('fixture','train','validation','test')
SOURCE=('PROTOCOL.md','REPLAY.md','run_r94.py','analysis94.py','evaluate94.py','bank94.py','plant94.py','train94.py')
CORE=SOURCE+tuple(f'run/{k}-cases.json' for k in PHASE)+('run/split-audit.json',)
sha=prior.sha;load=prior.load;save=prior.save;zipfiles=prior.zipfiles
ROLES=p.CONTEXT+tuple(f'ddpg_{k}' for k in b.TRAIN_SEEDS)

def sources():
    for k,h in H.items():assert sha(W/k)==h,k
    q=prior.frozen();assert q['version']=='r86-locked-factorial-v1'
    for k in ('plant93.py','controller93.py','replay93.py'):
        with ZipFile(W/'r93/R93-protocol-frozen.zip') as ar:
            F=json.loads(ar.read('run/frozen.json'))
            assert F['file_hashes'][k]==sha(W/'r93'/k)
def bank(stage):return load(D/(stage+'-cases.json'))

def freeze():
    lock=D/'frozen.json';assert not lock.exists()
    sources()
    checks=p.algebra()
    B={phase:b.bank(phase) for phase in PHASE}
    batches={s:X[0] for s,X in B.items()}
    rc=p.m.rc
    history=rc.historical()
    for name in ('r77c','r78a','r78b','r79','r80','r81','r82','r83','r84','r85','r86','r87','r88','r89','r90','r91','r92','r93'):
        history[name]={f.stem:load(f) for f in (W/name/'run').glob('*-cases.json')}
        assert history[name],name
    for old in ('r87','r88','r89','r90','r91','r92','r93'):
        with ZipFile(W/old/f'{old.upper()}-protocol-frozen.zip') as h:
            for phase in ('fixture','test'):
                n=phase+'-cases.json'
                assert h.read('run/'+n)==(W/old/'run'/n).read_bytes()
    old=[rc.signature(r) for i in history.values() for r in i.values()]
    T={n:rc.signature(c) for n,c in batches.items()}
    for n,k in T.items():
        others=old+[x for o,x in T.items() if o!=n]
        assert all(not(l&h) for i in others for l,h in zip(k,i)),n
    assert {s:len(B) for s,B in batches.items()}=={'fixture':112,'train':672,'validation':336,'test':1008}
    D.mkdir(exist_ok=True)
    for k,X in batches.items():save(D/(k+'-cases.json'),X)
    save(D/'split-audit.json',dict(previous_signatures=len(old),prior_studies=sorted(history),
        disjoint_numeric_plant_tape_reference_signatures=True,lock_before_new_fit_or_simulation=True,
        stages={j:{'route_kinematics':r[1],'routes':b.N[j],'matched_tapes':4*b.N[j],
         'matched_case_rows':len(r[0]),'repeated_profiles':list(b.KINDS),'fixed_d':b.DELAYS} for j,r in B.items()}))
    f=dict(version=V,time_utc=datetime.now(timezone.utc).isoformat(),
           prior_inputs=H,file_hashes={n:sha(P/n) for n in CORE},fixed_delays=b.DELAYS,qualification_roles=ROLES,
           profiles=b.KINDS,training_exposure_strata=28,independent_qualification_tapes=72,qualification_cases=1008,
           qualification_trials=9072,known_motor_caps_Nm=p.s.CAP.tolist(),joint_residual_limits_Nm=[p.MAX_J1,p.MAX_J2],
           causal_features=p.FEATURES,comparator_grid=p.GRID,training_seeds=b.TRAIN_SEEDS,study_HPs=t.HP,
           time_steps_each=48000,checkpoint_segment_steps=12000,validation_only_selection=True,training_must_not_see_test=True,
           no_automatic_R95=True,analytical_preflight=checks)
    save(lock,f)
    Z=zipfiles(P/'R94-protocol-frozen.zip',[(P/n,n) for n in CORE]+[(lock,'run/frozen.json')])
    print('R94_FREEZE',sha(lock),Z,flush=True)

def frozen():
    L=load(D/'frozen.json');assert L['version']==V and L['prior_inputs']==H
    assert all(sha(P/n)==h for n,h in L['file_hashes'].items())
    sources()
    with ZipFile(P/'R94-protocol-frozen.zip') as q:
        assert q.read('run/frozen.json')==(D/'frozen.json').read_bytes()
    return L

FILES={
 'frozen':('R94-protocol-frozen.zip','frozen.json'),
 'lock':('R94-qualification-locked.zip','qualification-lock.json'),
 'fixture':('R94-preflight.zip','preflight.json'),
 'development':('R94-development-inputs.zip','development-inputs.json'),
 'selection':('R94-validation-selection.zip','validation-selection.json'),
 'test-fit':('R94-qualification-fits.zip','test-fits.json')}
DEP={'frozen':(),'lock':('frozen',),'fixture':('lock',),'development':('fixture',),
     'selection':('development',),'test-fit':('selection',)}
def durable(k):
    for dep in DEP[k]:durable(dep)
    n,s=FILES[k];q=load(D/f'durable-{k}.json')
    assert q['library_id'].startswith('libfile_')
    assert q['zip_sha']==sha(P/n) and q['source_sha']==sha(D/s)
def note(k,library,pack_sha):
    for dep in DEP[k]:durable(dep)
    n,s=FILES[k];q=D/f'durable-{k}.json'
    assert not q.exists() and library.startswith('libfile_') and sha(P/n)==pack_sha
    save(q,dict(library_id=library,zip_sha=pack_sha,source_sha=sha(D/s)))

def qualification_lock():
    durable('frozen')
    out=D/'qualification-lock.json'
    assert not out.exists() and not (D/'test-fits.json').exists()
    assert not list(P.glob('R94-seed-*-step-*.zip')) and not (D/'validation-selection.json').exists()
    names=('frozen.json','test-cases.json','split-audit.json')
    save(out,dict(version=V,locked_before_training=True,qualification_fits_prohibited_before_validation_selection=True,
             layout=(18,72,1008,9,9072),files={k:sha(D/k) for k in names}))
    Z=zipfiles(P/'R94-qualification-locked.zip',[(D/k,'run/'+k) for k in (*names,out.name)])
    print('R94_QUALIFICATION_LOCK',Z,flush=True)

def fit_one(c):
    F=p.s.b.r55.calibrate([c])[c['id']]
    assert F['complete']
    return c['pair'],F

def fit(stage,w):
    if stage=='fixture':durable('lock')
    elif stage in ('train','validation'):durable('fixture')
    elif stage=='test':
        durable('selection')
        assert len(load(D/'validation-selection.json')['actors'])==5
    else:raise ValueError(stage)
    X=bank(stage)
    U={q['pair']:q for q in X if q['delay']==0 and q['stimulus']=='sham'}
    assert len(X)==14*len(U) and len(U)==4*b.N[stage]
    out=D/(stage+'-fits.json');assert not out.exists()
    p.bind()
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork')) as E:
        f=dict(E.map(fit_one,[c for _,c in sorted(U.items())],chunksize=2))
    save(out,{r['id']:f[r['pair']] for r in X})
    print('R94_FIT',stage,len(U),len(X),sha(out),flush=True)
    if stage=='test':
        f=zipfiles(P/'R94-qualification-fits.zip',[(D/n,'run/'+n) for n in (out.name,'qualification-lock.json','validation-selection.json')])
        print('R94_QUALIFICATION_FIT_ARCHIVE',f,flush=True)

def preflight():
    durable('lock')
    X=bank('fixture');F=load(D/'fixture-fits.json')
    assert not (D/'preflight.json').exists() and not (D/'test-fits.json').exists()
    p.bind()
    ids=sorted({c['route']['family'] for c in X})
    static=[];exact=0; replay=0; substeps=0; pulse_prefix=0
    for i,rs in enumerate(ids):
        pool=[q for q in X if q['route']['family']==rs and q['direction']==('up' if i==0 else 'down') and q['noise']=='mild']
        assert len(pool)==14
        for c in pool:
            m,T,V,E,U=e.sim(c,F[c['id']]['fit'],'zero')
            n,ticks=e.check(c,m,T,V,E,U,F[c['id']]['fit'])
            replay+=n;substeps+=ticks
            assert m['complete'] and n==200
            if c['stimulus'] in ('step','sham','compound','visc'):
                _,p0,w0=p.s.simulate(c,F[c['id']]['fit'],'filter80')
                p.q.bits(T,p0);p.q.bits(V,w0);exact+=n
            if c['stimulus']=='compound':
                prob=c['event_step']
                assert E[prob,0]==c['after'] and E[prob,1]==c['fr_after'][0] and E[prob,2]==c['fr_after'][1]
            if c['stimulus'] in ('pulse-short','pulse-long'):
                static.append((c,T,V,E))
            if c['stimulus']=='step':
                for arm,code in (('deterministic','t00'),('hard_reset',None),('strong',None)):
                    m1,T1,V1,E1,U1=e.sim(c,F[c['id']]['fit'],arm,code=code)
                    n1,j=e.check(c,m1,T1,V1,E1,U1,F[c['id']]['fit'],code=code)
                    assert m1['complete']
                    if arm=='deterministic':assert np.any(abs(U1[:,8:10])>0.)
                    replay+=n1;substeps+=j
    fifo={}
    for c,T,V,E in static:
        key=(c['pair'],c['delay']);fifo.setdefault(key,{})[c['stimulus']]=(c,T,V,E)
    for k,r in fifo.items():
        c,L,Lv,Le=r['pulse-short'];_,R,Rv,Re=r['pulse-long']
        j=c['event_step']+5
        p.q.bits(L[:j],R[:j]);p.q.bits(Lv[:j+1],Rv[:j+1]);p.q.bits(Le[:j],Re[:j]);pulse_prefix+=j+1
    assert exact==3200 and len(fifo)==4
    actor=t.qualification_checkpoint(X,F)
    Z=dict(qualified=True,frozen_sha=sha(D/'frozen.json'),qualification_lock_sha=sha(D/'qualification-lock.json'),
        exact_existing_native_zero_case_holds=exact,exact_policy_observation_actuation_replays=replay,
        independent_plant_substeps=substeps,exact_pulse_prefix_holds=pulse_prefix,
        causal_action_box_and_geometry=p.algebra(),tiny_separate_fixture_checkpoint=actor,no_real_training_seed_used=True)
    save(D/'preflight.json',Z)
    Q=zipfiles(P/'R94-preflight.zip',[(D/n,'run/'+n) for n in ('preflight.json','fixture-fits.json','frozen.json')])
    print('R94_PREFLIGHT',Z,Q,flush=True)

def dev_bundle():
    durable('fixture')
    n=('train-fits.json','validation-fits.json','preflight.json','frozen.json','qualification-lock.json')
    out=D/'development-inputs.json';assert not out.exists()
    assert not (D/'test-fits.json').exists()
    save(out,dict(frozen_sha=sha(D/'frozen.json'),files={k:sha(D/k) for k in n},training_partition_rows=672,
                  validation_partition_rows=336,test_bank_locked_not_opened=True))
    Z=zipfiles(P/'R94-development-inputs.zip',[(D/k,'run/'+k) for k in (*n,out.name)])
    print('R94_DEVELOPMENT_BUNDLE',Z,flush=True)

def ckpt(seed,segment):
    assert seed in b.TRAIN_SEEDS and 0<=segment<4
    return P/f'R94-seed-{seed}-step-{(segment+1)*t.BUDGET}.zip'
def receipt(seed,seg):
    f=ckpt(seed,seg)
    d=load(D/(f.stem+'-receipt.json'))
    assert d['library_id'].startswith('libfile_') and d['zip_sha']==sha(f) and d['frozen_sha']==sha(D/'frozen.json')
    return d
def record_ckpt(seed,seg,id,h):
    f=ckpt(seed,seg);r=D/(f.stem+'-receipt.json')
    assert not r.exists() and id.startswith('libfile_') and sha(f)==h
    m=t.meta_for(f,h)
    assert m['frozen_sha']==sha(D/'frozen.json') and m['seed']==seed and m['segment_index']==seg
    assert m['timesteps_end']==(seg+1)*t.BUDGET and m['boundary']['closed_step_count']==t.BUDGET
    save(r,dict(library_id=id,zip_sha=h,bytes=f.stat().st_size,frozen_sha=sha(D/'frozen.json'),end=m['timesteps_end']))
def train(seed,seg):
    durable('development')
    assert not (D/'validation-selection.json').exists() and not (D/'test-fits.json').exists()
    target=ckpt(seed,seg);assert not target.exists()
    # Claim only this segment lock. A stale claim must be investigated rather than starting duplicate training.
    lock=D/(target.stem+'.running')
    lock.mkdir(exist_ok=False)
    try:
        if seg:
            rec=receipt(seed,seg-1);pre=ckpt(seed,seg-1);h=rec['zip_sha']
        else:pre=h=None
        ms=dict(frozen_sha=sha(D/'frozen.json'),development_archive_sha=sha(P/'R94-development-inputs.zip'),
                fit_sha=sha(D/'train-fits.json'),training_cases_sha=sha(D/'train-cases.json'))
        t.train_chunk(bank('train'),load(D/'train-fits.json'),seed,seg,target,ms,pre,h)
    finally:
        lock.rmdir()
    assert target.exists()

F={}; MODELS={}; TARGET=None
def worker(fit,actors,det):
    global F,MODELS,TARGET
    F=fit;MODELS={k:t.actor(P/x['file'],x['sha']) for k,x in actors.items()};TARGET=det
    p.bind()
def call_sim(arg):
    c,k=arg
    model=MODELS.get(k)
    fix=TARGET if k=='deterministic' else None
    return e.sim(c,F[c['id']]['fit'],k,model=model,code=fix)
def val_case(arg):
    c,k,probe=arg
    M,T,V,E,U=call_sim((c,k))
    if probe:
        e.check(c,M,T,V,E,U,F[c['id']]['fit'],model=MODELS.get(k))
    else:p.s.validate(c,M|{'arm':p.FORECAST[M['role_base']]},T,V)
    return M|{'quality':a.quality(c,M,T,U)}
def poolctx():
    return get_context('fork')

def validate(w):
    durable('development')
    assert not (D/'test-fits.json').exists()
    out=D/'validation-selection.json'
    assert not out.exists()
    X=bank('validation');fit=load(D/'validation-fits.json')
    ms={f'ddpg_{seed}_seg{seg}':{'file':ckpt(seed,seg).name,'sha':receipt(seed,seg)['zip_sha'],
                                'seed':seed,'segment':seg} for seed in b.TRAIN_SEEDS for seg in range(4)}
    configs=['zero',*sorted(p.GRID),*sorted(ms)]
    # Stream configs separately. All names/candidates are frozen, state/actuator rules identical.
    valrows=D/'validation-case-metrics.jsonl'
    assert not valrows.exists()
    rank={};baseline=None
    with valrows.open('w') as dst, ProcessPoolExecutor(max_workers=w,mp_context=poolctx(),initializer=worker,initargs=(fit,ms,None)) as E:
        for i,k in enumerate(configs):
            B=list(E.map(val_case,[(c,k,j%56==0) for j,c in enumerate(X)],chunksize=2))
            assert len(B)==336
            if k=='zero':baseline=B
            else:
                rank[k]=a.val_rank(baseline,B,k)
                print('R94_VALIDATION_RANK',i,k,rank[k]['key'][:2],flush=True)
            for x in B:dst.write(json.dumps(x,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n')
    det=min(p.GRID,key=lambda k:rank[k]['key'])
    choices={}
    for seed in b.TRAIN_SEEDS:
        k=min([n for n in ms if ms[n]['seed']==seed], key=lambda j:rank[j]['key'])
        choices[str(seed)]=ms[k]|{'validation_key':k,'rank':rank[k]}
    ordered=sorted((int(k) for k in choices),key=lambda k:choices[str(k)]['rank']['key'])
    S=dict(frozen_sha=sha(D/'frozen.json'),fixed_qualification_lock_sha=sha(D/'qualification-lock.json'),
       deterministic_code=det,deterministic_rank=rank[det],actors=choices,named_validation_median_seed=ordered[2],
       rank_by_seed=ordered,all_prespecified_validation_ranks=rank,Singletest_selection_forbidden=True,
       validation_case_metrics_sha=sha(valrows),validation_episode_count=336*len(configs),qualification_has_not_been_opened=True)
    save(out,S)
    Z=zipfiles(P/'R94-validation-selection.zip',[(D/n,'run/'+n) for n in ('validation-selection.json','qualification-lock.json','frozen.json','validation-fits.json')])
    print('R94_VALIDATION_SELECTION',det,ordered,[(k,v['segment']) for k,v in choices.items()],Z,flush=True)
def selected():
    S=load(D/'validation-selection.json')
    ms={}
    for k,v in S['actors'].items():
        R=receipt(int(k),v['segment'])
        assert R['zip_sha']==v['sha']
        ms[f'ddpg_{k}']=v
    assert len(ms)==5
    return S,ms

def block(i,w):
    durable('test-fit');S,actors=selected()
    assert 0<=i<36
    target=P/f'R94-test-block-{i:02d}.zip';assert not target.exists()
    B=sorted(bank('test'),key=lambda c:(c['route']['family'],c['delay'],c['pair'],c['stimulus']))
    rows=B[28*i:28*(i+1)]
    assert len(rows)==28 and len({(c['route']['family'],c['delay']) for c in rows})==1
    F=load(D/'test-fits.json')
    M=[];T=[];V0=[];Q=[];U=[]
    print('R94_QUALIFICATION_PHYSICAL_START',i,len(rows)*len(ROLES),flush=True)
    with ProcessPoolExecutor(max_workers=w,mp_context=poolctx(),initializer=worker,initargs=(F,actors,S['deterministic_code'])) as E:
        for j,(A,B,C,H,L) in enumerate(E.map(call_sim,[(c,r) for c in rows for r in ROLES],chunksize=2),1):
            M.append(A);T.append(B);V0.append(C);Q.append(H);U.append(L)
            if j%54==0:print('R94_QUALIFICATION_PROGRESS',i,j,flush=True)
    meta=D/f'test-{i:02d}.json'
    data=D/f'test-{i:02d}-raw.npz'
    save(meta,dict(index=i,rows=M,source_roles=ROLES,holdout_fit_sha=sha(D/'test-fits.json'),frozen_sha=sha(D/'frozen.json'),
        selection_sha=sha(D/'validation-selection.json'),physical_columns=p.m.COL,controller_columns=p.s.A_COL,plant_columns=p.prior.COL,residual_columns=p.COL))
    np.savez_compressed(data,physical=np.stack(T),controller=np.stack(V0),plant=np.stack(Q),residual=np.stack(U))
    files=[meta,data,D/'qualification-lock.json',D/'validation-selection.json',D/'frozen.json']
    Z=zipfiles(target,[(n,'run/'+n.name) for n in files])
    assert Z['bytes']<10_000_000,Z
    print('R94_QUALIFICATION_CLOSED',i,len(M),sum(r['complete'] for r in M),Z,flush=True)
def audit_one(i):
    B={c['id']:c for c in bank('test')};R=[]
    C=Counter()
    with ZipFile(P/f'R94-test-block-{i:02d}.zip') as Q:
        assert Q.testzip() is None
        for k in ('qualification-lock.json','validation-selection.json','frozen.json'):
            assert Q.read('run/'+k)==(D/k).read_bytes()
        meta=json.loads(Q.read(f'run/test-{i:02d}.json'))
        assert meta['index']==i and meta['source_roles']==list(ROLES)
        assert meta['holdout_fit_sha']==sha(D/'test-fits.json')
        assert meta['selection_sha']==sha(D/'validation-selection.json') and meta['frozen_sha']==sha(D/'frozen.json')
        assert meta['physical_columns']==list(p.m.COL) and meta['residual_columns']==list(p.COL)
        assert meta['controller_columns']==list(p.s.A_COL) and meta['plant_columns']==list(p.prior.COL)
        with np.load(BytesIO(Q.read(f'run/test-{i:02d}-raw.npz')),allow_pickle=False) as data:
            D0=[data[j] for j in ('physical','controller','plant','residual')]
        for M,T,V,E,U in zip(meta['rows'],*D0,strict=True):
            c=B[M['case_id']];k=M['arm']
            n,sub=e.check(c,M,T,V,E,U,F[c['id']]['fit'],model=MODELS.get(k),code=TARGET if k=='deterministic' else None)
            C['episodes']+=1; C['fully_completed']+=int(M['complete'])
            C['exact_policy_hold_replays']+=n;C['exact_native_obs_including_initial']+=n+1
            C['exact_residual_and_state_feature_replays']+=n
            C['raw_physical_substeps']+=M['n_substeps'];C['independent_subset_RK4_substeps']+=sub
            R.append(M|{'quality':a.quality(c,M,T,U)})
    assert len(R)==252
    return R,dict(C)
def audit(w):
    durable('test-fit');S,actors=selected()
    summary=D/'R94-summary.json';assert not summary.exists()
    out=[];C=Counter()
    with ProcessPoolExecutor(max_workers=w,mp_context=poolctx(),initializer=worker,initargs=(load(D/'test-fits.json'),actors,S['deterministic_code'])) as E:
        for i,(R,Z) in enumerate(E.map(audit_one,range(36),chunksize=1)):
            out+=R;C.update(Z);print('R94_AUDIT_SHARD',i,Z,flush=True)
    assert len(out)==9072 and C['episodes']==9072
    X=a.evaluate(out,ROLES,S)
    assert X['physical_holds']==C['exact_policy_hold_replays'] and X['physical_substeps']==C['raw_physical_substeps']
    raw=[dict(name=k.name,sha256=sha(k),bytes=k.stat().st_size) for k in sorted(P.glob('R94-test-block-*.zip'))]
    save(D/'R94-audit.json',dict(frozen_sha=sha(D/'frozen.json'),selection_sha=sha(D/'validation-selection.json'),counts=dict(C),run_index=raw))
    save(summary,X)
    with (D/'R94-episode-results.jsonl').open('w') as f:
        for x in out:f.write(json.dumps(x,allow_nan=False,separators=(',',':'),sort_keys=True)+'\n')
    print('R94_AUDITED',X['completed'],X['passed_qualified_roles'],X['subject_eligible_for_root_review'],flush=True)
def main():
    q=argparse.ArgumentParser()
    q.add_argument('stage',choices=['freeze','record','lock','fit','preflight','development','train',
                'record-checkpoint','validate','test','audit'])
    q.add_argument('--kind');q.add_argument('--library-id');q.add_argument('--zip-sha')
    q.add_argument('--seed',type=int);q.add_argument('--segment',type=int)
    q.add_argument('--block',type=int);q.add_argument('--workers',type=int,default=5)
    x=q.parse_args()
    if x.stage=='freeze':freeze();return
    frozen()
    if x.stage=='record':note(x.kind,x.library_id,x.zip_sha)
    elif x.stage=='lock':qualification_lock()
    elif x.stage=='fit':fit(x.kind,x.workers)
    elif x.stage=='preflight':preflight()
    elif x.stage=='development':dev_bundle()
    elif x.stage=='train':train(x.seed,x.segment)
    elif x.stage=='record-checkpoint':record_ckpt(x.seed,x.segment,x.library_id,x.zip_sha)
    elif x.stage=='validate':validate(x.workers)
    elif x.stage=='test':block(x.block,x.workers)
    elif x.stage=='audit':audit(x.workers)
if __name__=='__main__':main()
