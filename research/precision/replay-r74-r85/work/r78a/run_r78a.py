"""R78a execution; a single simulator-only friction factor around a frozen policy."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[v]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime,timezone
from hashlib import sha256
import importlib.util
import inspect
import json
import multiprocessing as mp
from pathlib import Path
import sys
import textwrap

P=Path(__file__).resolve().parent
W=P.parent
D=P/'run'
sys.path.insert(0,str(W/'r77c'))
sp=importlib.util.spec_from_file_location('r77c_original',W/'r77c'/'experiment.py')
rc=importlib.util.module_from_spec(sp);sp.loader.exec_module(rc)
from bank import draw,preintegrate_shapes
import friction as fr

np=rc.np;b=rc.b;rb=rc.rb;a=rc.a
load=rc.load;save=rc.save;sha=rc.sha;bundle=rc.bundle
SEEDS=rc.SEEDS;LIMIT=rc.LIMIT;CAP=rc.CAP
LEVELS=tuple(fr.LEVELS)
BASE_DEPS={
    'R77C-protocol-frozen.zip':'790808439bfbe41323f95634f304fc19d581d68528b8dda2a24176c4be6c1547',
    'R77C-test-locked.zip':'6bca605a89feaf7e54e5e325625bd3aa8f21d6e35b2472d922663300be939a74',
    'R77C-trace-compatibility.zip':'5832ee5197a36fd7596c58b0537abbb2a699eb64200e5492c88a1b7edd9f4e1b'
}
MODE='R77b_margin_deg_zero'
N_B=8;N_CASE=8
COLUMNS=rc.COLUMNS+('sample_additional_joint1_friction_Nm','sample_additional_joint2_friction_Nm',
                    'sample_additional_dissipated_power_W')
OLD_ROUTE=rc.path_dispatch
ORIGINAL_EXTRA=rc.extra_sim

def use_route(z):
    if isinstance(z,dict) and z.get('family','').startswith('r78a-'):return rc.Path2R(z)
    return OLD_ROUTE(z)

def wire():
    fr.install()
    rc.path_dispatch=use_route
    rc.route_binding()
    # Reuse the exact already audited R77c trace-only adapter, not affected by R78a.
    f=load(W/'r77c'/'run'/'trace-compatibility.json')
    before=textwrap.dedent(inspect.getsource(ORIGINAL_EXTRA))
    assert sha256(before.encode()).hexdigest()==f['old_adapter_sha256']
    s=f['old_line_fragment'];t=f['new_line_fragment'];assert before.count(s)==1
    after=before.replace(s,t,1)
    assert sha256(after.encode()).hexdigest()==f['new_adapter_sha256']
    ns={}
    exec(compile(after,str(P/'run_r78a.py')+':inherited_R77C_compat','exec'),ORIGINAL_EXTRA.__globals__,ns)
    rc.extra_sim=ns['extra_sim']
    assert b.r65.model_terms is fr.dyn.model_terms and b.r68.rk4_step is fr.NATIVE

def assets():
    for name,dig in BASE_DEPS.items():assert sha(W/'r77c'/name)==dig,name
    fc=rc.frozen();lock=rc.open_lock()
    assert lock['R77b_margin_deg']==0. and lock['r77b_selected_hash']==rc.RB_LOCK
    assert fc['r77b_margin_deg']==0. and fc['weights']==rb.frozen()['weights']
    assert sha(W/'r77c'/'compat_trace_meta.py')=='3e5cfd66b7da5feabe2aa9f57ac889974cca43b067df81d9a47ce80da41fbdf3'
    assert sha(W/'r77c'/'run'/'frozen.json')=='8bd39f8b6a484da257cc5fcb46c6ed11e0cde2907705a370a0c78df574553eff'
    return fc['weights']

def freeze():
    D.mkdir(exist_ok=True)
    if (D/'frozen.json').exists():raise RuntimeError('Already frozen.')
    wi=assets()
    old=rc.historical()
    old['r77c']={s:load(W/'r77c'/'run'/f'{s}-cases.json') for s in ('dev','test')}
    prior=[rc.signature(data) for s in old.values() for data in s.values()]
    data={s:draw(s) for s in ('fixture','test')}
    T={s:rc.signature(c) for s,c in data.items()}
    for k,s in T.items():
        others=prior+[x for k1,x in T.items() if k1!=k]
        assert all(not(a1&b1) for t in others for a1,b1 in zip(s,t)),k
    shape=preintegrate_shapes()
    for k,v in data.items():save(D/f'{k}-cases.json',v)
    save(D/'split-audit.json',{'old_partitions':len(prior),'older_studies':sorted(old),'fixture_cases':len(data['fixture']),
         'paired_heldout_base_cases':len(data['test']),'heldout_timing_pairs':len({c['pair'] for c in data['test']}),
         'no_exact_numeric_overlap_routes_cases_tapes':True,'analytic_reference_preflight':shape})
    files=[P/x for x in ('PROTOCOL.md','REPLAY.md','requirements.txt','friction.py','bank.py','run_r78a.py','audit_r78a.py')]
    files += [D/x for x in ('fixture-cases.json','test-cases.json','split-audit.json')]
    save(D/'frozen.json',{'files':{str(f.relative_to(P)):sha(f) for f in files},'weights':wi,'base_bundles':BASE_DEPS,
         'controller_research':MODE,'R77a_margin_deg':rc.INC,'shared_motor_caps_Nm':LIMIT.tolist(),
         'shared_residual_budgets_Nm':CAP.tolist(),'fixed_F_levels':{k:asdict(l) for k,l in fr.LEVELS.items()},
         'no_candidate_tuning_or_training':True,'test_has_no_new_reward_or_controller_features':True,
         'created_utc':datetime.now(timezone.utc).isoformat()})
    bundle(P/'R78A-protocol-frozen.zip',[(f,'work/r78a/'+str(f.relative_to(P))) for f in [*files,D/'frozen.json']]
            +[(W/'r77c'/f,'base/'+f) for f in BASE_DEPS])

def frozen():
    L=load(D/'frozen.json')
    assert all(sha(P/k)==v for k,v in L['files'].items())
    assert L['weights']==assets()
    assert L['fixed_F_levels']==json.loads(json.dumps({k:asdict(l) for k,l in fr.LEVELS.items()}))
    return L

def prepare(phase):
    frozen()
    if phase=='test':open_lock()
    if (D/f'{phase}-fits.json').exists():return
    rows=load(D/f'{phase}-cases.json');pairs={};fits={}
    for c in rows:
        k=c['pair']
        if k not in pairs:
            # One familiar-plant calibration reused verbatim across all friction levels and methods.
            assert fr.ACTIVE.get().name=='familiar'
            pairs[k]=b.r55.calibrate([c])[c['id']]
        fits[c['id']]=pairs[k]
    assert len(fits)==len(rows) and all(v['complete'] for v in fits.values())
    assert len(pairs)==(8 if phase=='fixture' else 32)
    save(D/f'{phase}-fits.json',fits)
    print('SHARED NATIVE FITS',phase,len(fits),len(pairs),sha(D/f'{phase}-fits.json'),flush=True)

def schema():
    q=[('dob','dob',0,0.),('adaptive','adaptive',0,0.),('r68','r68',0,0.)]
    for s in SEEDS:
        q.extend([(f'on-{s}','on',s,1.),(f'inc-{s}','inc',s,rc.INC),(f'u-{s}','utility',s,0.)])
    assert len(q)==18
    return q

JOBS=[]
def context(weights,fits,jobs):
    global JOBS
    wire()
    rc.context(weights,fits,jobs)
    JOBS=jobs

def run(c,j,level):
    assert 'friction_level' not in c and 'physics' not in c
    with fr.using(level):
        S,T=rc.run(c,j)
    assert fr.ACTIVE.get().name=='familiar'
    n=S['steps']
    velocity=T[:n,5:7]
    loss_torque=fr.resist(velocity,fr.LEVELS[level])
    power=np.sum(velocity*loss_torque,axis=1)
    assert np.all(power>=0) and np.all(abs(loss_torque)<=np.asarray(fr.LEVELS[level].low_speed_cap_nm)+1e-14)
    B=np.full((200,3),np.nan);B[:n]=np.c_[loss_torque,power]
    return S|{'friction_level_offline_only':level},np.c_[T,B]

def run_case(c):
    return [run(c,j,level) for level in LEVELS for j in JOBS]

def preflight():
    L=frozen()
    C=load(D/'fixture-cases.json');F=load(D/'fixture-fits.json')
    physics=fr.check();wire()
    jobs=[j for j in schema() if j[0] in ('dob','adaptive','r68',f'u-{SEEDS[0]}')]
    context(L['weights'],F,jobs)
    n=0;z=0;q=0;observations=0
    for c in C:
        n0=b.r65.Task([c],F,capture=True);n0.mode='dob'
        n1=b.r65.Task([c],F,capture=True);n1.mode='dob'
        try:
            fr.plant_env.rk4_step=fr.NATIVE
            o1=b.r60.score(n1,c,b.r55.zero)
        finally:fr.install()
        with fr.using('familiar'):
            o0=b.r60.score(n0,c,b.r55.zero)
        assert o0==o1 and n0.trace==n1.trace and n0.ev==n1.ev and n0.k==200
        z+=n0.k
        tap=n0.n.copy();x=n0.x.copy()
        for level in LEVELS:
            with fr.using(level):
                ng=b.r65.Task([c],F,capture=True);ng.mode='dob'
                ex=b.r68.Task([c],F,rc.EXPERT,capture=True)
                sa=b.r60.score(ng,c,b.r55.zero)
                sb=b.r60.score(ex,c,b.r68.r67.const((0.,0.)))
                assert sa==sb and ng.ev==ex.ev and ng.k==ex.k==200
                assert np.array_equal(ng.n,tap) and np.array_equal(ex.n,tap)
                assert np.array_equal(ng.x,x) and np.array_equal(ex.x,x)
                assert all(all(v[k]==w[k] for k in rb.BASE_FIELDS) for v,w in zip(ng.trace,ex.trace))
            q+=ng.k;observations+=1
            for j in jobs:
                S,T=run(c,j,level)
                assert S['complete'] and S['steps']==200
                assert np.all(abs(T[:,7:9])<=LIMIT+1e-12)
                if level=='familiar':assert np.all(T[:,-3:]==0.)
                n+=1
    assert not (D/'test-lock.json').exists() and not (D/'test-fits.json').exists()
    save(D/'preflight.json',{'friction_fixtures':physics,'native_zero_profile_bit_exact_steps':z,
         'R68_zero_alpha_native_DOB_endpoint_matching_steps':q,'matched_tape_and_start_fixtures':observations,
         'scored_fixture_complete':n,'scored_fixture_steps':200*n,'controller_model_native':True,
         'qualifying':True,'test_physically_unopened':True})
    F=[D/f for f in ('preflight.json','fixture-fits.json','frozen.json')]
    bundle(P/'R78A-preflight.zip',[(f,'run/'+f.name) for f in F])
    print('QUALIFIED',n,'fixture rollouts;',z,'native zero-parity steps;',q,'hybrid DOB endpoint checks',flush=True)

def lock_test():
    assert not (D/'test-lock.json').exists() and not (D/'test-fits.json').exists()
    frozen()
    Q=load(D/'preflight.json')
    assert Q['qualifying'] and Q['test_physically_unopened'] and Q['scored_fixture_complete']==96
    pack=('frozen.json','preflight.json','fixture-cases.json','test-cases.json','split-audit.json')
    save(D/'test-lock.json',{'hashes':{f:sha(D/f) for f in pack},'allow_test':True,'physics_levels':LEVELS,
         'same_familiar_calibration_all_levels':True,'no_candidate_retuning':True,'R77b_fixed_margin_deg':0.,
         'actuator_delay_and_sensors_stayed_unchanged':True})
    bundle(P/'R78A-test-locked.zip',[(D/f,'run/'+f) for f in ('test-lock.json',*pack)])

def open_lock():
    z=D/'test-lock.json'
    if not z.exists():raise RuntimeError('Test locked; missing durable qualifying preflight.')
    l=load(z)
    assert l['allow_test'] and l['no_candidate_retuning'] and l['R77b_fixed_margin_deg']==0.
    assert l['same_familiar_calibration_all_levels'] and l['physics_levels']==list(LEVELS)
    assert all(sha(D/f)==h for f,h in l['hashes'].items())
    return l

def block(n,workers):
    L=frozen();open_lock()
    C=load(D/'test-cases.json');F=load(D/'test-fits.json')
    p=P/f'R78A-test-block-{n}.zip';assert not p.exists()
    S=sorted(C,key=lambda c:(c['plant'],c['noise'],c['tier'],c['route']['kind']))[n::N_B]
    J=schema()
    assert 0<=n<N_B and len(S)==N_CASE and len(J)==18 and len(F)==64
    rows=[];traces=[];decisions=0
    print('START',n,'cases',len(S),'levels',len(LEVELS),'arms',len(J),flush=True)
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('fork'),
                            initializer=context,initargs=(L['weights'],F,J)) as pool:
        for i,x in enumerate(pool.map(run_case,S,chunksize=1),1):
            for r,t in x:rows.append(r);traces.append(t);decisions+=r['steps']
            if i%2==0:print('DONE',n,i,'/',len(S),decisions,flush=True)
    assert len(rows)==len(S)*len(J)*len(LEVELS) and len(rows)==len(traces)
    assert len(rows)==len({(r['arm'],r['case_id'],r['friction_level_offline_only']) for r in rows})
    j=D/f'test-{n}.json'
    f=D/f'test-{n}-traces.npz'
    save(j,{'phase':'test','block':n,'trace_columns':COLUMNS,'rows':rows,'physical_decisions':decisions})
    np.savez_compressed(f,steps=np.stack(traces),case_ids=np.asarray([r['case_id'] for r in rows]),
                       arms=np.asarray([r['arm'] for r in rows]),levels=np.asarray([r['friction_level_offline_only'] for r in rows]))
    ff=[j,f,D/'frozen.json',D/'test-fits.json',D/'test-lock.json']
    bundle(p,[(x,'run/'+x.name) for x in ff])

def main():
    q=argparse.ArgumentParser()
    q.add_argument('stage',choices=('freeze','prepare-fixture','preflight','lock-test','prepare-test','test'))
    q.add_argument('--block',type=int)
    q.add_argument('--workers',type=int,default=5)
    z=q.parse_args()
    wire()
    if z.stage=='freeze':freeze()
    if z.stage.startswith('prepare-'):prepare(z.stage.removeprefix('prepare-'))
    if z.stage=='preflight':preflight()
    if z.stage=='lock-test':lock_test()
    if z.stage=='test':block(z.block,z.workers)

if __name__=='__main__':main()
