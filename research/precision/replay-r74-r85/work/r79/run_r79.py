"""R79 execution: sole downstream actuator integer-hold delay around a frozen policy."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[v]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor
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
sp=importlib.util.spec_from_file_location('r77c_original_b',W/'r77c'/'experiment.py')
rc=importlib.util.module_from_spec(sp);sp.loader.exec_module(rc)
from bank import draw,preintegrate_shapes
import delay as lag

np=rc.np;b=rc.b;rb=rc.rb;a=rc.a
load=rc.load;save=rc.save;sha=rc.sha;bundle=rc.bundle
SEEDS=rc.SEEDS;LIMIT=rc.LIMIT;CAP=rc.CAP
LEVELS=tuple(lag.LEVELS)
BASE_DEPS={
    'R78B-protocol-frozen.zip':'0ec0715d141849c022d3d4bc738beeada995d7f89f7033d9bd5d3673bdb35a11',
    'R78B-test-locked.zip':'4a514b2fa0c05223235451309383938813d81c11f585fca789789b498e03b15b'
}
R77C_COMPAT_SHA='3e5cfd66b7da5feabe2aa9f57ac889974cca43b067df81d9a47ce80da41fbdf3'
N_B=8;N_CASE=8
COLUMNS=rc.COLUMNS+('delivered_joint1_Nm','delivered_joint2_Nm','actual_integrator_substeps','FIFO_upstream_command_index')
OLD_ROUTE=rc.path_dispatch
ORIGINAL_EXTRA=rc.extra_sim
assert np.array_equal(lag.CAP,LIMIT)

def use_route(z):
    if isinstance(z,dict) and z.get('family','').startswith('r79-'):return rc.Path2R(z)
    return OLD_ROUTE(z)

def wire():
    lag.install()
    rc.path_dispatch=use_route
    rc.route_binding()
    # Reuse the exact already audited R77c trace-only adapter, not affected by R79.
    f=load(W/'r77c'/'run'/'trace-compatibility.json')
    before=textwrap.dedent(inspect.getsource(ORIGINAL_EXTRA))
    assert sha256(before.encode()).hexdigest()==f['old_adapter_sha256']
    s=f['old_line_fragment'];t=f['new_line_fragment'];assert before.count(s)==1
    after=before.replace(s,t,1)
    assert sha256(after.encode()).hexdigest()==f['new_adapter_sha256']
    ns={}
    exec(compile(after,str(P/'run_r79.py')+':inherited_R77C_compat','exec'),ORIGINAL_EXTRA.__globals__,ns)
    rc.extra_sim=ns['extra_sim']
    assert b.r65.model_terms is lag.dyn.model_terms and b.r68.rk4_step is lag.NATIVE

def assets():
    for name,dig in BASE_DEPS.items():assert sha(W/'r78b'/name)==dig,name
    assert sha(W/'r78b'/'run'/'test-lock.json')=='485bcdf49b83420e5edb2476967b4f5d046383336af01e7d5476c92e96245a92'
    a78=load(W/'r78a'/'run'/'frozen.json')
    assert sha(W/'r78a'/'run'/'frozen.json')=='46c7792ad8f3012820d0623e14e8b099fd8bc6150498d90410d202a3dd916eb5'
    assert a78['no_candidate_tuning_or_training'] and a78['test_has_no_new_reward_or_controller_features']
    b78=W/'r78b'/'run'/'frozen.json'
    assert sha(b78)=='642aa1c286ffe5a6a19dd0c2bffac2c265b9e70649abeabba40ed5f189fb5d8d'
    assert a78['weights']==load(b78)['weights']
    fc=rc.frozen();lock=rc.open_lock()
    assert lock['R77b_margin_deg']==0. and lock['r77b_selected_hash']==rc.RB_LOCK
    assert fc['r77b_margin_deg']==0. and fc['weights']==rb.frozen()['weights']==a78['weights']
    assert sha(W/'r77c'/'compat_trace_meta.py')==R77C_COMPAT_SHA
    assert sha(W/'r77c'/'run'/'frozen.json')=='8bd39f8b6a484da257cc5fcb46c6ed11e0cde2907705a370a0c78df574553eff'
    return fc['weights']

def freeze():
    D.mkdir(exist_ok=True)
    if (D/'frozen.json').exists():raise RuntimeError('Already frozen.')
    wi=assets()
    old=rc.historical()
    old['r77c']={s:load(W/'r77c'/'run'/f'{s}-cases.json') for s in ('dev','test')}
    for prior in ('r78a','r78b'):
        old[prior]={s:load(W/prior/'run'/f'{s}-cases.json') for s in ('fixture','test')}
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
    files=[P/x for x in ('PROTOCOL.md','REPLAY.md','requirements.txt','delay.py','bank.py','run_r79.py','audit_r79.py')]
    files += [D/x for x in ('fixture-cases.json','test-cases.json','split-audit.json')]
    save(D/'frozen.json',{'files':{str(f.relative_to(P)):sha(f) for f in files},'weights':wi,'base_bundles':BASE_DEPS,
         'R77b_margin_deg':0.,'R77a_margin_deg':rc.INC,'shared_motor_plant_caps_Nm':LIMIT.tolist(),
         'shared_residual_budgets_Nm':CAP.tolist(),'delay_whole_command_holds':lag.LEVELS,'clock_s':[lag.CONTROL_DT_S,lag.PHYSICS_DT_S],'FIFO_pre_t0_Nm':[0.,0.],
         'no_candidate_tuning_or_training':True,'controller_receives_only_motor_command_telemetry':True,
         'transmitted_torque_offline_only':True,'native_viscous_no_R78a_friction_or_R78b_deadzone':True,
         'created_utc':datetime.now(timezone.utc).isoformat()})
    bundle(P/'R79-protocol-frozen.zip',[(f,'work/r79/'+str(f.relative_to(P))) for f in [*files,D/'frozen.json']]
            +[(W/'r78b'/f,'base/'+f) for f in BASE_DEPS])

def frozen():
    L=load(D/'frozen.json')
    assert all(sha(P/k)==v for k,v in L['files'].items())
    assert L['weights']==assets()
    assert L['delay_whole_command_holds']==lag.LEVELS and L['FIFO_pre_t0_Nm']==[0.,0.]
    return L

def prepare(phase):
    frozen()
    if phase=='test':open_lock()
    if (D/f'{phase}-fits.json').exists():return
    rows=load(D/f'{phase}-cases.json');pairs={};fits={}
    for c in rows:
        k=c['pair']
        if k not in pairs:
            assert lag.ACTIVE.get() is None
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

def window(T,t0,t1,expected,velocity=False):
    m=(T[:,0]>=t0-1e-10)&(T[:,0]<=t1+1e-10)
    if int(m.sum())!=expected:return None
    q=T[m,5:7] if velocity else np.rad2deg(T[m,1:3])
    return np.sqrt(np.mean(q**2,axis=0)).tolist()

def run(c,j,level):
    assert 'actuator_level' not in c and 'physics' not in c
    with lag.observe(level) as meter:
        S,T=rc.run(c,j)
    assert lag.ACTIVE.get() is None
    n=S['steps']
    cmd=T[:n,7:9];dt=T[:n,16]
    out,sub,source=lag.receipted_decisions(meter,dt,cmd)
    assert np.all(np.abs(out)<=LIMIT+1e-12)
    B=np.full((200,4),np.nan);B[:n]=np.c_[out,sub,source]
    cmd_eff=np.sum(dt[:,None]*cmd**2,axis=0)
    out_eff=np.sum(dt[:,None]*out**2,axis=0)
    np.testing.assert_array_equal(cmd_eff,S['motor_effort'])
    v=source>=0
    mismatched=(abs(cmd-out)>.02)&v[:,None]
    return S|{'actuator_level_offline_only':level,'posture':c['route']['posture'],
              'command_effort_Nm2_s':cmd_eff.tolist(),'delivered_effort_Nm2_s':out_eff.tolist(),
              'delivered_near_limit':np.mean(abs(out)>=.99*LIMIT,axis=0).tolist(),
              'after_fill_receipt_gap_above_0p02_Nm':np.sum(mismatched,axis=0).tolist(),
              'startup_full_window_rmse_deg':window(T[:n],.02,.12,6),
              'terminal_full_window_rmse_deg':window(T[:n],3.80,4.,11),
              'terminal_full_window_speed_rad_s':window(T[:n],3.80,4.,11,velocity=True),
              'n_initial_zero_buffer_intervals':int(np.sum(~v)),
              'n_verified_RK4_substeps':int(np.sum(sub))},np.c_[T,B]

def run_case(c):
    return [run(c,j,level) for level in LEVELS for j in JOBS]

def receipt_history(e,m):
    C=np.asarray([r['u'] for r in e.trace],float)
    receipt=np.asarray([r['est_u'] for r in e.trace],float)
    ids=np.asarray([r['obs_i'] for r in e.trace],int)
    lag.bits(receipt,C)
    np.testing.assert_array_equal(ids,np.arange(len(C)))
    transmitted,_,src=lag.receipted_decisions(m,[r['dt'] for r in e.trace],C)
    hit=(abs(C-transmitted)>.02)&(src[:,None]>=0)
    return C,transmitted,src,np.sum(hit,axis=0)

def meter_replay():
    # Physical qualification with a prescribed input stream; not controller training or test data.
    commands=[np.array(x) for x in ([2.1,-.35],[-1.3,1.1],[2.5,-1.7],[-2.8,.4],[4.6,.8],[-1.7,-.9])]
    result={}
    for level,d in lag.LEVELS.items():
        e=lag.ENV(b.r49.CFG)
        z=np.array([-.65,.88,0.,0.]);plant=e.nominal
        e.reset(seed=16873,options=dict(physical_params=plant,state=z.copy()))
        states=[]
        with lag.observe(level) as M:
            for i,u in enumerate(commands):
                _,_,terminated,truncated,record=e.step(u/LIMIT)
                assert not terminated and not truncated
                actual=record['torque_nm']
                dtor=lag.INIT if i<d else commands[i-d]/LIMIT*LIMIT
                for _ in range(10):z=lag.NATIVE(z,dtor,plant,.002)
                lag.bits(z,e.state);lag.bits(actual,u/LIMIT*LIMIT)
                states.append(actual)
        lag.receipted_decisions(M,[.02]*len(commands),np.asarray(states))
        result[level]={'physical_substeps_independently_replayed_bit_exact':len(M.rows),
                       'current_torque_receipt_unmodified':True,'cold_start_zero_before_real_packets':bool(d)}
    return result

def preflight():
    L=frozen()
    C=load(D/'fixture-cases.json');F=load(D/'fixture-fits.json')
    algebra=lag.check();wire();physical=meter_replay()
    jobs=[j for j in schema() if j[0] in ('dob','adaptive','r68',f'u-{SEEDS[0]}')]
    context(L['weights'],F,jobs)
    n=0;q=0;observations=0
    z={'dob':0,'utility':0};completed={level:0 for level in LEVELS};early=[]
    hits={level:{'dob':np.zeros(2,dtype=int),'u_first_seed':np.zeros(2,dtype=int)} for level in LEVELS if level!='native'}
    examples={}
    for c in C:
        n0=b.r65.Task([c],F,capture=True);n0.mode='dob'
        n1=b.r65.Task([c],F,capture=True);n1.mode='dob'
        r0=b.Task([c],F,None,capture=True);r1=b.Task([c],F,None,capture=True)
        g=lambda:rb.Gate('utility',rc.ACTORS[SEEDS[0]],0.)
        try:
            lag.plant_env.rk4_step=lag.NATIVE;lag.ENV.step=lag.ENV_STEP
            o1=b.r60.score(n1,c,b.r55.zero);v1=b.r60.score(r1,c,g())
        finally:lag.install()
        with lag.observe('native') as m1:o0=b.r60.score(n0,c,b.r55.zero)
        with lag.observe('native') as m2:v0=b.r60.score(r0,c,g())
        for scoring,counterfactual,e,f,m,k in [(o0,o1,n0,n1,m1,'dob'),(v0,v1,r0,r1,m2,'utility')]:
            assert scoring==counterfactual and e.trace==f.trace and e.ev==f.ev and e.k==f.k==200
            lag.bits(e.e.state,f.e.state);lag.bits(e.n,f.n)
            lag.bits(np.asarray(e.ys),np.asarray(f.ys))
            c0,d0,_,_=receipt_history(e,m);lag.bits(c0,d0)
            z[k]+=e.k
        tap=n0.n.copy();x=n0.x.copy()
        for level in LEVELS:
            ng=b.r65.Task([c],F,capture=True);ng.mode='dob'
            ex=b.r68.Task([c],F,rc.EXPERT,capture=True)
            with lag.observe(level) as mx:sa=b.r60.score(ng,c,b.r55.zero)
            with lag.observe(level) as my:sb=b.r60.score(ex,c,b.r68.r67.const((0.,0.)))
            assert sa==sb and ng.ev==ex.ev and ng.k==ex.k
            lag.bits(ng.n,tap);lag.bits(ex.n,tap);lag.bits(ng.x,x);lag.bits(ex.x,x)
            assert all(all(v[k]==w[k] for k in rb.BASE_FIELDS) for v,w in zip(ng.trace,ex.trace))
            dcmd,dtor,dsrc,dh=receipt_history(ng,mx)
            rc_cmd,rc_tor,rc_src,_=receipt_history(ex,my)
            lag.bits(dcmd,rc_cmd);lag.bits(dtor,rc_tor);np.testing.assert_array_equal(dsrc,rc_src)
            if level!='native':
                e=b.Task([c],F,None,capture=True)
                with lag.observe(level) as sh:b.r60.score(e,c,g())
                xc,xt,xsrc,xh=receipt_history(e,sh)
                hits[level]['dob']+=dh;hits[level]['u_first_seed']+=xh
                ids=np.argwhere((abs(xc-xt)>.02)&(xsrc[:,None]>=0))
                if level not in examples and len(ids)>0:
                    i,j=map(int,ids[0]);examples[level]={'case_id':c['id'],'seed':SEEDS[0],'decision_index':i,
                         'joint':j+1,'observer_command_Nm':float(xc[i,j]),'delivered_torque_Nm':float(xt[i,j]),
                         'past_command_origin_index':int(xsrc[i])}
            q+=ng.k;observations+=1
            for j in jobs:
                S,T=run(c,j,level);sn=S['steps']
                assert sn>0 and (not S['complete'] or (sn==200 and abs(float(np.sum(T[:sn,16]))-4.)<1e-8))
                assert np.all(abs(T[:sn,7:9])<=LIMIT+1e-12) and np.all(abs(T[:sn,20:22])<=LIMIT+1e-12)
                if level=='native':lag.bits(T[:sn,7:9],T[:sn,20:22])
                completed[level]+=S['complete'];n+=1
                if not S['complete']:early.append([level,c['id'],j[0],sn])
    assert not (D/'test-lock.json').exists() and not (D/'test-fits.json').exists()
    qualified=(n==96 and completed['native']==32 and all(np.all(v>=20) for pair in hits.values() for v in pair.values())
               and set(examples)==set(LEVELS)-{'native'})
    save(D/'preflight.json',{'FIFO_fixtures':algebra,'independent_original_physics_replay':physical,
         'native_zero_profile_bit_exact_steps':z,'R68_zero_alpha_native_DOB_endpoint_matching_steps':q,
         'matched_tape_and_start_fixtures':observations,'scored_fixture_execution_count':n,
         'scored_fixture_complete_by_profile':completed,'physical_early_fixture_outcomes':early,
         'controller_model_native':True,'nonzero_lag_after_fill_receipt_difference_counts_above_0p02_Nm':
             {lv:{k:v.tolist() for k,v in m.items()} for lv,m in hits.items()},
         'example_receipt_without_downstream_leakage':examples,'qualifying':qualified,'test_physically_unopened':True})
    F=[D/f for f in ('preflight.json','fixture-fits.json','frozen.json')]
    bundle(P/'R79-preflight.zip',[(f,'run/'+f.name) for f in F])
    print('QUALIFIED',qualified,n,'well-formed rollout fixtures;',completed,'complete by profile;',
          z,'native zero-parity steps;',q,'hybrid DOB endpoint checks',
          {lv:{k:v.tolist() for k,v in t.items()} for lv,t in hits.items()},flush=True)
    if not qualified:raise RuntimeError('FIFO physical excitation or receipt criterion failed; do not unlock.')

def lock_test():
    assert not (D/'test-lock.json').exists() and not (D/'test-fits.json').exists()
    frozen()
    Q=load(D/'preflight.json')
    assert Q['qualifying'] and Q['test_physically_unopened'] and Q['scored_fixture_execution_count']==96
    pack=('frozen.json','preflight.json','fixture-cases.json','test-cases.json','split-audit.json')
    save(D/'test-lock.json',{'hashes':{f:sha(D/f) for f in pack},'allow_test':True,'actuator_levels':LEVELS,
         'same_native_calibration_all_levels':True,'no_candidate_retuning':True,'R77b_fixed_margin_deg':0.,
         'observer_motor_receipt_unchanged':True,'delivered_torque_offline_only':True,'FIFO_start_exact_zero_and_no_lookahead':True})
    bundle(P/'R79-test-locked.zip',[(D/f,'run/'+f) for f in ('test-lock.json',*pack)])

def open_lock():
    z=D/'test-lock.json'
    if not z.exists():raise RuntimeError('Test locked; missing durable qualifying preflight.')
    l=load(z)
    assert l['allow_test'] and l['no_candidate_retuning'] and l['R77b_fixed_margin_deg']==0.
    assert l['same_native_calibration_all_levels'] and l['actuator_levels']==list(LEVELS)
    assert l['observer_motor_receipt_unchanged'] and l['delivered_torque_offline_only'] and l['FIFO_start_exact_zero_and_no_lookahead']
    assert all(sha(D/f)==h for f,h in l['hashes'].items())
    return l

def block(n,workers):
    L=frozen();open_lock()
    C=load(D/'test-cases.json');F=load(D/'test-fits.json')
    p=P/f'R79-test-block-{n}.zip';assert not p.exists()
    S=sorted(C,key=lambda c:(c['plant'],c['noise'],c['tier'],c['route']['kind']))[n::N_B]
    J=schema()
    assert 0<=n<N_B and len(S)==N_CASE and len(J)==18 and len(F)==64
    rows=[];traces=[];decisions=0
    print('START',n,'cases',len(S),'profiles',len(LEVELS),'arms',len(J),flush=True)
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('fork'),
                            initializer=context,initargs=(L['weights'],F,J)) as pool:
        for i,x in enumerate(pool.map(run_case,S,chunksize=1),1):
            for r,t in x:rows.append(r);traces.append(t);decisions+=r['steps']
            if i%2==0:print('DONE',n,i,'/',len(S),decisions,flush=True)
    assert len(rows)==len(S)*len(J)*len(LEVELS) and len(rows)==len(traces)
    assert len(rows)==len({(r['arm'],r['case_id'],r['actuator_level_offline_only']) for r in rows})
    j=D/f'test-{n}.json'
    f=D/f'test-{n}-traces.npz'
    save(j,{'phase':'test','block':n,'trace_columns':COLUMNS,'rows':rows,'physical_decisions':decisions})
    np.savez_compressed(f,steps=np.stack(traces),case_ids=np.asarray([r['case_id'] for r in rows]),
                       arms=np.asarray([r['arm'] for r in rows]),levels=np.asarray([r['actuator_level_offline_only'] for r in rows]))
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
