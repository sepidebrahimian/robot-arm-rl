"""Immutable R95 freeze, independently blocked dose calibration and closed trace audit."""
import os
for t in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[t]='1'
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from multiprocessing import get_context
from zipfile import ZipFile,ZIP_DEFLATED
from io import BytesIO
from pathlib import Path
import math,argparse,json
import numpy as np
import policy95 as p
import bank95 as b
import analysis95 as a
import run_r94 as prev

P=p.P;W=p.W;D=P/'run';R=P/'raw';DV=P/'dev'
VER='r95-fixed-causal-abstention-v1'
H94={'R94-protocol-frozen.zip':'0a9bb1bcf6b3793d5407b374e13dec426583682520ad8ede2d9b62be25c85b77',
     'R94-results-and-replay.zip':'e07e213ecd6c1a4a82902186233626e67753c7dcc9a9d6f9647af7bf7349c753',
     'R94-durable-archive-manifest.json':'6f90aa7d2f6127d954e6ca4b5a02513aeceb2b8bd7b5b498e5e2efa48eed1d8d',
     'run/validation-selection.json':'89f12c27091bf4510a295103d13d17e99c8e40acc4b622459a8096e27fd929b4'}
ST=('fixture','dev','test')
FILES=('PROTOCOL.md','REPLAY.md','bank95.py','policy95.py','analysis95.py','run_r95.py')
CORE=FILES+(*('run/'+k+'-cases.json' for k in ST),'run/split-audit.json')
sha=prev.sha;load=prev.load;save=prev.save;pack=prev.zipfiles
NAMES={'frozen':('R95-protocol-frozen.zip','frozen.json'),
       'lock':('R95-qualification-locked.zip','qualification-lock.json'),
       'preflight':('R95-preflight.zip','preflight.json'),
       'dev-fit':('R95-development-fits.zip','dev-fits.json'),
       'selection':('R95-dose-selection.zip','dose-selection.json'),
       'test-fit':('R95-qualification-fits.zip','test-fits.json')}
DEP={'frozen':(),'lock':('frozen',),'preflight':('lock',),'dev-fit':('preflight',),
     'selection':('dev-fit',),'test-fit':('selection',)}
KEYS=('physical','controller','plant','r94-residual','causal-gate')
C0=1
def prior():
    K=W/'r94'; F=prev.frozen(); assert F['version']=='r94-fixed-native-bounded-residual-ddpg-v1'
    for k,h in H94.items():assert sha(K/k)==h,k
    A=load(K/'R94-durable-archive-manifest.json')
    assert A['archive_only_entrypoint_replayed']['all_four_primary_and_reader_digests_byte_equal'] and len(A['qualification_raw_route_delay'])==36
    for z in ('policy_weight_and_optimizer_sha256','replay_filled_buffers_sha256'):
        assert z not in p.p.FEATURES
    S,ms=prev.selected()
    assert S['deterministic_code'] in p.p.GRID and S['named_validation_median_seed'] in p.SEEDS
    assert set(S['actors'])=={str(k) for k in p.SEEDS}
    kept={k:ms['ddpg_'+k] for k in S['actors']}
    for k,v in kept.items(): assert sha(K/v['file'])==v['sha']
    with ZipFile(K/'R94-results-and-replay.zip') as ar:
        for x in ('run/validation-selection.json',*('run/'+k+'-cases.json' for k in ('fixture','train','validation','test'))):
            assert ar.read(x)==(K/x).read_bytes()
    return S,kept
def bank(k):return load(D/(k+'-cases.json'))
def freeze():
    f=D/'frozen.json';assert not f.exists()
    S,M=prior()
    B={phase:b.bank(phase) for phase in ST}
    T={k:x[0] for k,x in B.items()}
    rc=p.p.m.rc
    history=rc.historical()
    for name in ('r77c','r78a','r78b','r79','r80','r81','r82','r83','r84','r85','r86','r87','r88','r89','r90','r91','r92','r93','r94'):
        history[name]={f.stem:load(f) for f in (W/name/'run').glob('*-cases.json')}
        assert history[name],name
    old=[rc.signature(r) for i in history.values() for r in i.values()]
    q={n:rc.signature(c) for n,c in T.items()}
    for n,k in q.items():
        others=old+[x for o,x in q.items() if o!=n]
        assert all(not(l&h) for i in others for l,h in zip(k,i)),n
    assert {s:len(B) for s,B in T.items()}=={'fixture':112,'dev':336,'test':1008}
    for k,v in T.items():save(D/(k+'-cases.json'),v)
    save(D/'split-audit.json',dict(previous_signatures=len(old),prior_studies=sorted(history),
        disjoint_numeric_plant_tape_reference_signatures=True,lock_before_new_fit_or_simulation=True,
        stages={j:{'route_kinematics':r[1],'routes':b.N[j],'matched_tapes':4*b.N[j],
         'case_rows':len(r[0]),'repeated_profiles':list(b.KINDS),'fixed_d':b.DELAYS} for j,r in B.items()}))
    F=dict(version=VER,time_utc=datetime.now(timezone.utc).isoformat(),
       exact_r94_owners_artifacts=H94,file_hashes={k:sha(P/k) for k in CORE},
       ancestral_R94_checkpoint_map=M,named_validation_seed=S['named_validation_median_seed'],
       unchanged_deterministic=S['deterministic_code'],raw_case_matched_roles=p.ROLES,
       development_fixed_roles=p.DEV_ROLES,scale_calibration_grid=p.GRID,active_actor_features=p.p.FEATURES,
       only_command_modification='scalar causal ramp, no training or new state resets',
       independent_diagnostic_and_fixed_guards=True,registered_protection_thresholds_version='R85/R94 unchanged',
       gate_test=p.algebra(),expected_test_runs=a.PHYS_TEST_ROWS,expected_development_runs=a.DEV_ROWS,
       no_promotion=True,no_R96=True)
    save(f,F)
    z=pack(P/'R95-protocol-frozen.zip',[(P/k,k) for k in CORE]+[(f,'run/frozen.json')])
    print('R95_FREEZE',sha(f),z,flush=True)
def frozen():
    F=load(D/'frozen.json');assert F['version']==VER
    assert all(sha(P/k)==v for k,v in F['file_hashes'].items())
    S,M=prior()
    assert F['ancestral_R94_checkpoint_map']==M and F['named_validation_seed']==S['named_validation_median_seed']
    with ZipFile(P/'R95-protocol-frozen.zip') as z:assert z.read('run/frozen.json')==(D/'frozen.json').read_bytes()
    return F
def durable(k):
    for w in DEP[k]:durable(w)
    n,s=NAMES[k];z=load(D/f'durable-{k}.json')
    assert z['library_id'].startswith('libfile_') and z['zip_sha']==sha(P/n) and z['metadata_sha']==sha(D/s)
def note(k,l,h):
    for w in DEP[k]:durable(w)
    n,s=NAMES[k];dest=D/f'durable-{k}.json'
    assert not dest.exists() and sha(P/n)==h and l.startswith('libfile_')
    save(dest,dict(library_id=l,zip_sha=h,metadata_sha=sha(D/s)))
def lock():
    durable('frozen');out=D/'qualification-lock.json'
    assert not any(D.glob('*-fits.json')) and not out.exists() and not list(DV.glob('*.zip')) and not list(R.glob('*.zip'))
    names=('frozen.json','split-audit.json','test-cases.json')
    save(out,dict(version=VER,qualification_case_bank_locked=True,require_durable_selection_before_any_test_fit=True,
         sharing_same_cases_across_roles=True,test_design=(18,72,1008,19,19152),file_hashes={f:sha(D/f) for f in names}))
    z=pack(P/'R95-qualification-locked.zip',[(D/k,'run/'+k) for k in (*names,out.name)])
    print('R95_TEST_LOCK',z,flush=True)
def fit(phase,w):
    if phase=='fixture':durable('lock')
    elif phase=='dev':durable('preflight')
    elif phase=='test':durable('selection')
    else: raise ValueError(phase)
    g=bank(phase);controls={x['pair']:x for x in g if x['delay']==0 and x['stimulus']=='sham'}
    assert len(controls)==b.N[phase]*4 and len(g)==len(controls)*14
    f=D/f'{phase}-fits.json';assert not f.exists()
    p.p.bind()
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork')) as E:
        fits=dict(E.map(prev.fit_one,[x for _,x in sorted(controls.items())],chunksize=2))
    save(f,{r['id']:fits[r['pair']] for r in g})
    print('R95_SHAM_FIT',phase,len(controls),len(g),sha(f),flush=True)
    if phase!='fixture':
        s='dev-fit' if phase=='dev' else 'test-fit'
        n,_=NAMES[s]
        names=['frozen.json','qualification-lock.json',f.name,'preflight.json' if phase=='dev' else 'dose-selection.json']
        z=pack(P/n,[(D/k,'run/'+k) for k in names])
        print('R95_SHARED_FIT_ARCHIVE',phase,z,flush=True)
F0={};MODELS={};FIXD={};DET_CODE=''
def init(fits,ms,fixed,det):
    global F0,MODELS,FIXD,DET_CODE
    F0=fits;MODELS={k:prev.t.actor(W/'r94'/v['file'],v['sha']) for k,v in ms.items()};FIXD=fixed;DET_CODE=det
    p.p.bind()
def roll(z):
    c,k=z
    return p.sim(c,F0[c['id']]['fit'],k,MODELS,FIXD,DET_CODE)
def verified(c,res):
    M,T,V,E,U,X=res
    return p.check(c,M,T,V,E,U,X,F0[c['id']]['fit'],MODELS,FIXD,DET_CODE)
def metric(c,res):
    M,T,V,E,U,X=res
    return M|dict(quality=p.metrics(c,M,T,U,X))
def preflight():
    durable('lock');F=frozen();Z=load(D/'fixture-fits.json');X=bank('fixture')
    out=D/'preflight.json';assert not out.exists() and not (D/'test-fits.json').exists()
    init(Z,F['ancestral_R94_checkpoint_map'],{},F['unchanged_deterministic'])
    p.algebra(); q=p.q
    checks=Counter(); active=0
    c0=[r for r in X if r['noise']=='mild' and r['stimulus']=='step']
    assert len(c0)==8
    for c in c0:
        ref=roll((c,'zero'));assert ref[0]['complete']
        for k,m in MODELS.items():
            z=roll((c,f'ddpg_{k}_forcezero'));o=roll((c,f'ddpg_{k}_forceone'))
            old=p.e.sim(c,F0[c['id']]['fit'],f'ddpg_{k}',model=m)
            assert all(i[0]['complete'] for i in (z,o,old))
            for u,v in zip(z[1:5],ref[1:5],strict=True):q.bits(u,v)
            for u,v in zip(o[1:5],old[1:5],strict=True):q.bits(u,v)
            for u in (z,o):
                n,j=verified(c,u);checks['independent_RK4']+=j;checks['actor_gating_replay_holds']+=n
            checks['forcezero_exact_native_holds']+=z[0]['steps']
            checks['forceone_exact_original_actor_holds']+=o[0]['steps']
        g=roll((c,f"ddpg_{F['named_validation_seed']}_gated")); nn,j=verified(c,g)
        active+=int(np.sum(g[-1][:nn,1]>0.));checks['actor_gating_replay_holds']+=nn;checks['independent_RK4']+=j
    assert checks['forcezero_exact_native_holds']==checks['forceone_exact_original_actor_holds']==8000
    assert active>0
    groups={}
    for c in X:
        if c['noise']=='mild' and c['stimulus'] in ('pulse-short','pulse-long'):
            groups.setdefault((c['pair'],c['delay']),{})[c['stimulus']]=c
    assert len(groups)==8
    for duo in groups.values():
        u,v=(duo[k] for k in ('pulse-short','pulse-long'))
        g=roll((u,f"ddpg_{F['named_validation_seed']}_gated"));h=roll((v,f"ddpg_{F['named_validation_seed']}_gated"))
        n=min(u['event_step']+5,g[0]['steps'],h[0]['steps'])
        for x,y in zip(g[1:],h[1:],strict=True):
            # For controller telemetry, also compare state prepared at the next boundary.
            d=int(x.shape[0]==201);q.bits(x[:n+d],y[:n+d])
        checks['same_physical_prefix_through_equal_short_pulse_input']+=n
    save(out,dict(preflight_passed=True,fixed_formula_check=p.algebra(),counts=dict(checks),
        fixture_observed_active_gate_holds=active,exact_before_declared_test_fit=True,
        no_training=True,same_checkpoint_source=F['ancestral_R94_checkpoint_map'],immutable_source_sha=sha(D/'frozen.json')))
    z=pack(P/'R95-preflight.zip',[(D/k,'run/'+k) for k in (out.name,'fixture-fits.json','frozen.json','qualification-lock.json')])
    print('R95_PREFLIGHT',dict(checks),active,z,flush=True)
def dev_f(i):return DV/f'R95-dev-config-{i:02d}.zip'
def dev_r(i):return D/f'dev-{i:02d}-durable.json'
def dev_record(i,l,h):
    durable('dev-fit')
    path=dev_f(i);receipt=dev_r(i);assert not receipt.exists() and sha(path)==h and l.startswith('libfile_')
    with ZipFile(path) as z:
        assert z.testzip() is None
        M=json.loads(z.read('metadata.json'));assert M['index']==i and M['role']==p.DEV_ROLES[i] and len(M['rows'])==336
        assert M['frozen_sha']==sha(D/'frozen.json') and M['dev_fit_sha']==sha(D/'dev-fits.json')
    save(receipt,dict(name=path.name,library_id=l,sha256=h,bytes=path.stat().st_size,frozen_sha=sha(D/'frozen.json')))
def dev_durable(i):
    y=load(dev_r(i));assert y['library_id'].startswith('libfile_') and y['sha256']==sha(dev_f(i)) and y['frozen_sha']==sha(D/'frozen.json')
    return y
def dev_run(lo,hi,w):
    durable('dev-fit');assert not (D/'test-fits.json').exists() and not (D/'dose-selection.json').exists()
    assert 0<=lo<=hi<len(p.DEV_ROLES)
    for i in range(lo):dev_durable(i)
    for i in range(lo,hi+1):assert not dev_f(i).exists() and not (D/f'dev-{i:02d}.running').exists()
    F=frozen(); fits=load(D/'dev-fits.json');B=sorted(bank('dev'),key=lambda c:c['id'])
    assert len(B)==336
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork'),initializer=init,
             initargs=(fits,F['ancestral_R94_checkpoint_map'],{},F['unchanged_deterministic'])) as E:
        for i in range(lo,hi+1):
            k=p.DEV_ROLES[i];lock=D/f'dev-{i:02d}.running';lock.mkdir()
            try:
                print('R95_DEVELOPMENT_PHYSICAL_CONFIG_START',i,k,len(B),flush=True)
                V=[metric(c,res) for c,res in zip(B,E.map(roll,[(c,k) for c in B],chunksize=2),strict=True)]
                assert len(V)==336
                m=D/f'dev-{i:02d}-metadata.json'
                save(m,dict(index=i,role=k,rows=V,experiment_was_dose_only=True,
                     frozen_sha=sha(D/'frozen.json'),dev_fit_sha=sha(D/'dev-fits.json')))
                z=pack(dev_f(i),[(m,'metadata.json')]);assert z['bytes']<10_000_000
                print('R95_DEVELOPMENT_CONFIG_CLOSED',i,len(V),z,flush=True)
            finally: lock.rmdir()
def select():
    durable('dev-fit')
    assert not (D/'test-fits.json').exists()
    out=D/'dose-selection.json';assert not out.exists()
    rows={};receipt=[]
    for i,name in enumerate(p.DEV_ROLES):
        receipt.append(dev_durable(i))
        with ZipFile(dev_f(i)) as z:
            v=json.loads(z.read('metadata.json'));assert v['index']==i and v['role']==name
            rows[name]=v['rows']
    J=a.choose(rows)|dict(frozen_sha=sha(D/'frozen.json'),development_receipts=receipt,qualification_prelock_sha=sha(D/'qualification-lock.json'),
                          test_fit_not_yet_accessed=True)
    save(out,J)
    z=pack(P/'R95-dose-selection.zip',[(D/k,'run/'+k) for k in (out.name,'qualification-lock.json','frozen.json','dev-fits.json')])
    print('R95_DOSE_SELECTION',J['chosen_static_coefficients'],z,flush=True)
def test_block_cases(i):
    g=sorted(bank('test'),key=lambda c:(c['route']['family'],c['delay'],c['pair'],c['stimulus']))
    v=g[28*i:28*(i+1)]
    assert len(v)==28 and len({(c['route']['family'],c['delay']) for c in v})==1
    return v
def lump(idx,part,cases,v,h):
    assert len(v)==len(cases)*len(p.ROLES) and len({r['id'] for r in cases})==len(cases)
    X=list(zip(*v,strict=True));M=X[0]
    assert [(r['case_id'],r['arm']) for r in M]==[(c['id'],k) for c in cases for k in p.ROLES]
    Z=BytesIO()
    # Store channel-major without converting dtype or deleting any rows; invert on independent readback.
    np.savez_compressed(Z,**{k:np.ascontiguousarray(np.stack(a0).transpose(2,0,1)) for k,a0 in zip(KEYS,X[1:],strict=True)})
    n=R/f'R95-test-block-{idx:02d}-{part}.zip';t=n.with_suffix('.partial')
    assert not n.exists() and not t.exists()
    meta=dict(block=idx,part=part,rows=M,case_ids=[c['id'] for c in cases],source_roles=p.ROLES,
        archive_channel_major=True,versions=h,physical_columns=p.p.m.COL,controller_columns=p.p.s.A_COL,
        plant_columns=p.p.prior.COL,residual_columns=p.p.COL,gate_columns=p.EXTRA)
    with ZipFile(t,'w',ZIP_DEFLATED,compresslevel=5) as z:
        z.writestr('metadata.json',json.dumps(meta,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n')
        z.writestr('traces.npz',Z.getvalue())
    if t.stat().st_size>=10_000_000:
        # Packaging-only recursion; existing in-memory trace bytes/values preserved, no rerun.
        assert len(cases)>1;off=len(cases)//2;t.unlink()
        return lump(idx,part+'a',cases[:off],v[:off*len(p.ROLES)],h)+lump(idx,part+'b',cases[off:],v[off*len(p.ROLES):],h)
    with ZipFile(t) as z:assert z.testzip() is None
    os.replace(t,n)
    return [dict(name=n.name,sha256=sha(n),bytes=n.stat().st_size,number_of_cases=len(cases),rows=len(M))]
def tversions():
    return {k:sha(D/k) for k in ('frozen.json','qualification-lock.json','dose-selection.json','test-fits.json')}
def test_run(i,w):
    durable('test-fit');F=frozen(); assert 0<=i<36
    out=D/f'test-block-{i:02d}-index.json'
    assert not out.exists() and not list(R.glob(f'R95-test-block-{i:02d}-*'))
    lock=D/f'test-block-{i:02d}.running';lock.mkdir()
    try:
        H=tversions(); S=load(D/'dose-selection.json');v=test_block_cases(i);fits=load(D/'test-fits.json')
        print('R95_QUALIFICATION_PHYSICAL_START',i,len(v)*len(p.ROLES),flush=True)
        rs=[]
        with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork'),initializer=init,
            initargs=(fits,F['ancestral_R94_checkpoint_map'],S['chosen_static_coefficients'],F['unchanged_deterministic'])) as E:
            for j,(lo,hi) in enumerate(((0,10),(10,20),(20,28))):
                U=v[lo:hi]
                data=list(E.map(roll,[(c,k) for c in U for k in p.ROLES],chunksize=2))
                rs.extend(lump(i,str(j+1),U,data,H))
        assert sum(x['rows'] for x in rs)==532 and sum(x['number_of_cases'] for x in rs)==28
        save(out,dict(block=i,version=H,roles=p.ROLES,rows=532,parts=rs))
        print('R95_QUALIFICATION_ROUTE_CLOSED',i,[(j['name'],j['bytes']) for j in rs],flush=True)
    finally:lock.rmdir()
def test_index():
    durable('test-fit');nn=D/'R95-raw-route-index.json';assert not nn.exists()
    H=tversions();rs=[load(D/f'test-block-{i:02d}-index.json') for i in range(36)]
    assert [r['block'] for r in rs]==list(range(36)) and all(h['version']==H for h in rs)
    assert sum(x['rows'] for x in rs)==a.PHYS_TEST_ROWS
    ns=[j for s in rs for j in s['parts']]
    assert len(set(q['name'] for q in ns))==len(ns)
    assert {q['name'] for q in ns}=={f.name for f in R.glob('R95-test-block-*.zip')}
    for k in ns:
        z=R/k['name']; assert sha(z)==k['sha256'] and z.stat().st_size==k['bytes']<10_000_000
    save(nn,dict(route_delay_blocks=rs,number_of_transfer_parts=len(ns),physical_rows=a.PHYS_TEST_ROWS,hashes=H))
    print('R95_RAW_INDEX',len(ns),sha(nn),flush=True)
def audit_one(i):
    rows=test_block_cases(i); cases={c['id']:c for c in rows}
    idx=load(D/'R95-raw-route-index.json')['route_delay_blocks'][i];H=tversions()
    assert idx['block']==i and idx['version']==H and idx['roles']==list(p.ROLES)
    acc=Counter();O=[];seen=[]
    for part in idx['parts']:
        z=R/part['name'];assert sha(z)==part['sha256']
        with ZipFile(z) as ar:
            assert ar.testzip() is None
            m=json.loads(ar.read('metadata.json'))
            assert m['block']==i and m['versions']==H and m['archive_channel_major'] and m['source_roles']==list(p.ROLES)
            for k,v in zip(('physical_columns','controller_columns','plant_columns','residual_columns','gate_columns'),
                    (p.p.m.COL,p.p.s.A_COL,p.p.prior.COL,p.p.COL,p.EXTRA),strict=True):assert m[k]==list(v)
            with np.load(BytesIO(ar.read('traces.npz')),allow_pickle=False) as npf:
                mats=[np.ascontiguousarray(npf[k].transpose(1,2,0)) for k in KEYS]
            seen.extend(m['case_ids'])
            assert [(r['case_id'],r['arm']) for r in m['rows']]==[(c,k) for c in m['case_ids'] for k in p.ROLES]
            for M,T,V,E,U,X in zip(m['rows'],*mats,strict=True):
                c=cases[M['case_id']]
                n,t=verified(c,(M,T,V,E,U,X))
                O.append(metric(c,(M,T,V,E,U,X)))
                acc.update(dict(episodes=1,full_physics=int(M['complete']),exact_closed_policy_holds=n,
                    exact_gate_replays=n if M['has_actor_multiplier_trace'] else 0,
                    independently_reintegrated_substeps=t,recorded_RK4_substeps=M['n_substeps']))
    assert seen==[c['id'] for c in rows] and len(O)==532
    return O,dict(acc)
def audit(w):
    durable('test-fit');F=frozen();S=load(D/'dose-selection.json')
    out=D/'R95-summary.json';assert not out.exists()
    Y=[]; acc=Counter()
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork'),initializer=init,
        initargs=(load(D/'test-fits.json'),F['ancestral_R94_checkpoint_map'],S['chosen_static_coefficients'],F['unchanged_deterministic'])) as E:
        for i,(V,z) in enumerate(E.map(audit_one,range(36),chunksize=1)):
            Y.extend(V);acc.update(z);print('R95_AUDIT_SHARD',i,z,flush=True)
    assert len(Y)==acc['episodes']==a.PHYS_TEST_ROWS
    out_data=a.qualify(Y,S,F['named_validation_seed'])
    assert out_data['completed']==acc['full_physics'] and out_data['holds']==acc['exact_closed_policy_holds']
    assert out_data['physical_substeps']==acc['recorded_RK4_substeps']
    save(D/'R95-audit.json',dict(counts=dict(acc),frozen_sha=sha(D/'frozen.json'),
        raw_manifest_sha=sha(D/'R95-raw-route-index.json'),choice_sha=sha(D/'dose-selection.json'),no_raw_or_scoring_changes=True))
    save(out,out_data)
    with (D/'R95-episode-results.jsonl').open('w',encoding='utf-8') as q:
        for y in Y:q.write(json.dumps(y,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n')
    print('R95_AUDIT_DONE',out_data['completed'],out_data['full_diagnostic_gate_pass'],out_data['full_gate_seed_passes'],flush=True)
def main():
    q=argparse.ArgumentParser()
    q.add_argument('stage',choices=('freeze','lock','record','fit','preflight','dev','record-dev','select','test','test-index','audit'))
    q.add_argument('--kind');q.add_argument('--library-id');q.add_argument('--zip-sha')
    q.add_argument('--block',type=int);q.add_argument('--begin',type=int);q.add_argument('--end',type=int)
    q.add_argument('--workers',type=int,default=5)
    x=q.parse_args()
    if x.stage=='freeze':freeze();return
    frozen()
    if x.stage=='lock':lock()
    elif x.stage=='record':note(x.kind,x.library_id,x.zip_sha)
    elif x.stage=='fit':fit(x.kind,x.workers)
    elif x.stage=='preflight':preflight()
    elif x.stage=='dev':dev_run(x.begin,x.end,x.workers)
    elif x.stage=='record-dev':dev_record(x.block,x.library_id,x.zip_sha)
    elif x.stage=='select':select()
    elif x.stage=='test':test_run(x.block,x.workers)
    elif x.stage=='test-index':test_index()
    elif x.stage=='audit':audit(x.workers)
if __name__=='__main__':main()
