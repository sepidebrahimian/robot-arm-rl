"""R82 locked runner, no RL training and no R83 side effects."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[v]='1'
import argparse,sys,json,importlib.util,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from zipfile import ZipFile
from collections import Counter

import ctrl82 as m, queue82 as q,plan82 as p,stats82 as stats
from bank82 import draw,expand,STAGES
from metrics82 import score
P=m.P;W=m.W;D=P/'run';np=m.np;b=m.b;rc=m.rc
sha=m.orig.sha;load=m.orig.load;save=m.orig.save;bundle=m.orig.bundle
N={'fixture':32,'fixed-dev':192,'selector-dev':128,'test':384}
B={'fixed-dev':12,'selector-dev':8,'test':12}
S={'R81-protocol-frozen.zip':'fb8ae37306f30bcea8921ba1927ed0fb1b77e05ad781b3df8da28d2967c0e4b4',
   'R81-test-locked.zip':'3e4999c3a1df4d0d9ad1a11e9fc940499f6b8289109a5ada224893ddc1edd385'}
VERSION='R82-packet-headroom-v1'
MATERIAL=('PROTOCOL.md','REPLAY.md','requirements.txt','queue82.py','bank82.py','ctrl82.py','metrics82.py','plan82.py',
          'stats82.py','run_r82.py','audit_r82.py')

def assets():
    for k,d in S.items():assert sha(W/'r81'/k)==d,k
    f=load(W/'r81'/'run'/'frozen.json')
    assert all(sha(W/'r81'/k)==h for k,h in f['files'].items())
    assert sha(W/'r81'/'run'/'test-lock.json')=='891c654ed4e981860ab71c655386e2c2767f7f398de8108674c64c7b1f2f7c8c'
    assert sha(W/'r79'/'delay.py')==load(W/'r79'/'run'/'frozen.json')['files']['delay.py']
    return {'native_source':sha(Path(q.plant_env.__file__)),'legacy_constant_actuator':sha(W/'r79'/'delay.py'),
            'R81_lock_file':sha(W/'r81'/'run'/'test-lock.json')}

def freeze():
    D.mkdir(exist_ok=True);assert not (D/'frozen.json').exists()
    D1={s:draw(s) for s in STAGES}
    old=rc.historical()
    old['r77c']={s:load(W/'r77c'/'run'/f'{s}-cases.json') for s in ('dev','test')}
    for k in ('r78a','r78b','r79','r80','r81'):
        old[k]={s:load(W/k/'run'/f'{s}-cases.json') for s in (('fixture','dev','test') if k=='r81' else ('fixture','test'))}
    sig=[rc.signature(v) for x in old.values() for v in x.values()]
    ours={k:rc.signature(v[0]) for k,v in D1.items()}
    for k,x in ours.items():
        others=sig+[v for key,v in ours.items() if key!=k]
        assert all(not(l&h) for t in others for l,h in zip(x,t)),k
    detail={}
    for k,(rows,qa) in D1.items():
        assert len(rows)==N[k]
        save(D/f'{k}-cases.json',rows)
        assert all(len(expand(r))==200 for r in rows)
        detail[k]={'cases':len(rows),'base_plant_tapes':len({r['pair'] for r in rows}),'routes':qa,
                   'routes_count':len(qa),'condition_counts':dict(Counter(r['group'] for r in rows))}
    save(D/'split-audit.json',{'prior_partitions':len(sig),'prior_studies':sorted(old),'disjoint_numeric_plants_tapes_paths':True,
               'matched_across_network_streams_within_base':True,'no_test_simulation':True,'details':detail})
    inputs=[P/f for f in MATERIAL]+[D/f'{k}-cases.json' for k in STAGES]+[D/'split-audit.json']
    L={'version':VERSION,'files':{str(f.relative_to(P)):sha(f) for f in inputs},
      'required_runtime':assets(),'base_archives':S,
      'model_training':False,'true_receipt_only_explicitly_privileged_oracle':True,
      'shared_caps_Nm':q.CAP.tolist(),'cadence':[q.DT,q.H],'created_utc':datetime.now(timezone.utc).isoformat()}
    save(D/'frozen.json',L)
    entries=[(f,'work/r82/'+str(f.relative_to(P))) for f in inputs+[D/'frozen.json']]
    entries+=[(W/'r81'/k,'base/'+k) for k in S]
    bundle(P/'R82-protocol-frozen.zip',entries)

def frozen():
    L=load(D/'frozen.json');assert L['version']==VERSION and L['required_runtime']==assets()
    assert all(sha(P/f)==h for f,h in L['files'].items())
    assert L['true_receipt_only_explicitly_privileged_oracle'] and not L['model_training']
    return L

OLD_REF=m.known.route
def route(spec):
    return m.Path81(spec) if isinstance(spec,dict) and spec.get('family','').startswith('r82-') else OLD_REF(spec)
def bind():
    q.install();b.r60.ref_of=route;b.r58.ref_of=route

def control(k,name=None,mode='fixed'):
    return {'name':name or k,'mode':mode,'values':list(p.GRID[k])}

def cases(stage):return load(D/f'{stage}-cases.json')

def fit_single(c):
    F=b.r55.calibrate([c])[c['id']]
    assert F['complete']
    return c['pair'],F

def fit(stage,w):
    frozen()
    if stage!='fixture':fixture_lock()
    if stage=='selector-dev':fixed_lock()
    if stage=='test':test_lock()
    f=D/f'{stage}-fits.json'
    if f.exists():
        assert len(load(f))==N[stage]
        return
    by={r['pair']:r for r in cases(stage) if r['stream']=='fixed0'}
    assert len(by)*8==N[stage]
    bind()
    with ProcessPoolExecutor(max_workers=w,mp_context=mp.get_context('fork')) as E:
        F=dict(E.map(fit_single,[v for _,v in sorted(by.items())],chunksize=1))
    save(f,{r['id']:F[r['pair']] for r in cases(stage)})
    out=P/f'R82-{stage}-shared-fit.zip'
    entries=[(f,'run/'+f.name),(D/'frozen.json','run/frozen.json')]
    if stage=='test':entries.append((D/'test-lock.json','run/test-lock.json'))
    bundle(out,entries)
    print('R82_NATIVE_FITS',stage,len(by),N[stage],sha(f),flush=True)

def old_module():
    path=W/'r79'/'delay.py'
    q.plain()
    try:
        spe=importlib.util.spec_from_file_location('r82_r79_frozen_link',path)
        out=importlib.util.module_from_spec(spe);sys.modules[spe.name]=out;spe.loader.exec_module(out)
    finally:q.install()
    return out

def preflight():
    frozen()
    assert not any((D/f'{j}-fits.json').exists() for j in ('fixed-dev','selector-dev','test'))
    alg=q.algebra_fixture();C=cases('fixture');F=load(D/'fixture-fits.json')
    a=[c for c in C if c['stream']=='fixed0'];assert len(a)==4
    old=old_module();registry=Counter()
    for c in a:
        for d in range(3):
            use=c|{'schedule':[[0,d]]}
            # Paired original full physical replay, exact commands, state, telemetry, applied torque.
            x=control(p.WEAK)
            S,T=m.drive(use,F[c['id']]['fit'],x)
            z=b.r65.Task([use],F,capture=True);z.mode='dob'
            try:
                q.plain();old.install()
                with old.observe(('native','lag20','lag40')[d]) as meter:
                    R=b.r60.score(z,use,b.r55.zero)
                tr=z.trace
                U=np.asarray([u['u'] for u in tr]);DT=np.asarray([u['dt'] for u in tr])
                Y,W,k=old.receipted_decisions(meter,DT,U)
            finally:bind()
            n=S['steps']
            assert n==R['steps'] and S['complete']==R['complete'] and n==200
            q.bits(np.asarray([u['q']+u['z'] for u in tr]),T[:n,1:7]);q.bits(U,T[:n,7:9]);q.bits(Y,T[:n,17:19])
            np.testing.assert_array_equal(k,T[:n,19]);np.testing.assert_array_equal(W,T[:n,23])
            registry[f'legacy_R79_d{d}_exact_original_R65_states_and_torque']+=n
    exps={'empty_on_rising':0,'old_packet_rejected_on_falling':0,'genuine_effect_J1':0,'genuine_effect_J2':0}
    choices=[c for c in C if c['stream'] in ('rise02','fall20')]
    for c in choices:
        S,T=m.drive(c,F[c['id']]['fit'],control(p.WEAK))
        t=T[:S['steps']]
        exps['empty_on_rising']+=int(np.sum((t[:,-1]>=0)&(t[:,20]==0.))) if c['stream']=='rise02' else 0
        exps['old_packet_rejected_on_falling']+=int(np.sum(t[:,21])) if c['stream']=='fall20' else 0
        for j in range(2):
            exps[f'genuine_effect_J{j+1}']+=int(np.sum(abs(t[:,7+j]-t[:,17+j])>.02))
    assert min(exps.values())>=2,exps
    for v in a:
        case=next(c for c in C if c['pair']==v['pair'] and c['stream']=='rise02')
        d=expand(case);cut=12
        twin=case|{'after':.51,'fr_after':[.095,.098],'event_step':165}
        d2=tuple(list(d[:cut])+[2]*(200-cut))
        a0=control(p.WEAK,name='causal',mode='causal')|{'selector':[4,.08,5]}
        for z in (control(p.WEAK),a0):
            x=m.drive(case,F[case['id']]['fit'],z,override_schedule=d,want_prefix=cut,alter_future=False)
            y=m.drive(twin,F[case['id']]['fit'],z,override_schedule=d2,want_prefix=cut,alter_future=True)
            np.testing.assert_array_equal(x,y)
            registry['causal_prefix_future_latency_noise_and_plant_change_diff_no_effect']+=cut
        # Both benchmark oracles execute distinct interfaces and never give privilege to the primary role.
        for mode in ('label','receipt'):
            X,T=m.drive(case,F[case['id']]['fit'],control(p.WEAK,name=mode,mode=mode))
            assert X['steps']==200 and not X['only_upstream_torque_and_measurement_inference']
            assert X['privileged_applied_receipt']==(mode=='receipt')
            registry[f'{mode}_oracle_separate_channel']+=X['steps']
    L={'qualified':True,'no_fixed_dev_selector_dev_or_test_scores':True,'actual_model_and_actuator_checks':dict(registry),
        'packet_scope':alg,'physically_exercised_delay':exps,'constant_path_matches_R79_numerically':True,
        'public_environment_receipts_are_original_motor_commands':True}
    f=D/'preflight.json';save(f,L)
    bundle(P/'R82-preflight.zip',[(f,'run/'+f.name),(D/'fixture-fits.json','run/fixture-fits.json'),(D/'frozen.json','run/frozen.json')])
    print('R82 PREFLIGHT PASS',registry,exps,flush=True)

def fixture_lock():
    a=load(D/'preflight.json');assert a['qualified'] and a['no_fixed_dev_selector_dev_or_test_scores']
    return a

def read_lock(name):
    t=D/f'{name}-lock.json'
    if not t.exists():raise RuntimeError('No '+name+' lock')
    L=load(t);assert L['version']==VERSION
    assert all(sha(D/k)==v for k,v in L['hashes'].items())
    return L

def fixed_lock():
    return read_lock('fixed')

def selector_jobs(L):
    base=L['selection']['primary_fixed']
    return [control(p.WEAK),control(base,name='matched-fixed')]+[control(base,name=j,mode='causal')|
       {'selector':list(v)} for j,v in sorted(p.SEL.items())]

def testcase_jobs(F,G):
    D1=F['selection'];base=D1['primary_fixed'];s=G['selection']['selected_selector']
    a=D1['common_gain_and_fallback'];kp,kd,g,d=a
    same=[k for k,v in p.GRID.items() if tuple(v[:3])==(kp,kd,g)]
    names=sorted(set([p.WEAK,p.RESOURCE,p.R81_STRONG,D1['best_error'],D1['fallback_risk_first'],base,*same])-{None})
    J=[control(i) for i in names]
    J.append(control(base,name='causal',mode='causal')|{'selector':list(p.SEL[s])})
    J+=[control(base,name='label-oracle',mode='label'),control(base,name='receipt-oracle',mode='receipt')]
    return J

def test_lock():
    z=read_lock('test')
    assert z['never_train'] and z['jobs']==testcase_jobs(fixed_lock(),read_lock('selector'))
    return z

J=[];F={}
def context(j,f):
    global J,F
    J=j;F=f;bind()

def run_one(c):
    out=[]
    for arm in J:
        md,A=m.drive(c,F[c['id']]['fit'],arm)
        out.append((score(md,A,c),A))
    return out

def shards(stage):
    return [P/f'R82-{stage}-block-{i:02d}.zip' for i in range(B[stage])]

def block(stage,n,w):
    frozen();fixture_lock()
    if stage=='test':J=test_lock()['jobs']
    elif stage=='selector-dev':J=selector_jobs(fixed_lock())
    else:J=[control(k) for k in sorted(p.GRID)]
    A=sorted(cases(stage),key=lambda c:(c['route']['family'],c['pair'],c['stream']))
    Fr=load(D/f'{stage}-fits.json');size=N[stage]//B[stage]
    C=A[n*size:(n+1)*size]
    assert len(C)==size and len({d['route']['family'] for d in C})==1
    target=shards(stage)[n];assert not target.exists()
    print('R82_PHYSICAL_START',stage,n,len(C),len(J),flush=True)
    rr=[];trace=[];decisions=0
    with ProcessPoolExecutor(max_workers=w,mp_context=mp.get_context('fork'),initializer=context,initargs=(J,Fr)) as ex:
        for j,X in enumerate(ex.map(run_one,C,chunksize=1),1):
            for r,t in X:
                rr.append(r);decisions+=r['steps']
                if stage=='test':trace.append(t)
            if j%4==0:print('R82_PROGRESS',stage,n,j,'/',len(C),decisions,flush=True)
    assert len(rr)==size*len(J)==len({(r['arm'],r['case_id']) for r in rr})
    y=D/f'{stage}-{n:02d}.json'
    save(y,{'stage':stage,'shard_index':n,'arms':J,'rows':rr,'physical_outer_decisions':decisions,'columns':list(m.COL)})
    entries=[(y,'run/'+y.name),(D/'frozen.json','run/frozen.json'),(D/f'{stage}-fits.json',f'run/{stage}-fits.json')]
    if stage=='selector-dev':entries+=[(D/'fixed-lock.json','run/fixed-lock.json')]
    if stage=='test':
        z=D/f'{stage}-{n:02d}-traces.npz'
        np.savez_compressed(z,steps=np.stack(trace),keys=np.array([(r['case_id'],r['arm']) for r in rr]))
        entries+=[(z,'run/'+z.name),(D/'test-lock.json','run/test-lock.json')]
    bundle(target,entries)

def index(stage):
    rows=[];receipts={}
    for i,f in enumerate(shards(stage)):
        with ZipFile(f) as z:
            assert z.testzip() is None
            for q1 in ('frozen.json',f'{stage}-fits.json')+(('fixed-lock.json',) if stage=='selector-dev' else ()):
                assert z.read('run/'+q1)==(D/q1).read_bytes()
            r=json.loads(z.read(f'run/{stage}-{i:02d}.json'));assert r['stage']==stage and r['shard_index']==i
            rows.extend(r['rows'])
        receipts[f.name]=sha(f)
    return rows,receipts

def stage_lock(stage):
    frozen();fixture_lock()
    assert not (D/'test-fits.json').exists() and not (D/'test-lock.json').exists()
    if stage=='fixed-dev':assert not (D/'selector-dev-fits.json').exists()
    else:fixed_lock()
    data,arch=index(stage)
    A=stats.choose_fixed(data) if stage=='fixed-dev' else stats.choose_selector(data)
    # Lock exact selected values and full, inspectable grid/failures before the next partition.
    name='fixed' if stage=='fixed-dev' else 'selector'
    lock=D/f'{name}-lock.json';assert not lock.exists()
    files=('frozen.json','preflight.json',f'{stage}-cases.json',f'{stage}-fits.json')+(('fixed-lock.json',) if name=='selector' else ())
    save(lock,dict(version=VERSION,selection=A,hashes={f:sha(D/f) for f in files},physical_rows=len(data),
         completed=sum(r['complete'] for r in data),physical_outer=sum(r['steps'] for r in data),archived_shards=arch))
    out=P/f'R82-{name}-selected.zip'
    bundle(out,[(D/k,'run/'+k) for k in (lock.name,*files)]+[(P/k,'raw/'+k) for k in arch])
    if name=='fixed':
        print('R82_FIXED_CHOICES',len(data),A['best_error'],A['guard_eligible_selected'],A['fallback_risk_first'],flush=True)
    else:
        print('R82_SELECTOR_CHOICE',len(data),A['selected_selector'],A['selection_used_eligible'],flush=True)

def seal_test():
    frozen();fixture_lock();a=fixed_lock();b1=read_lock('selector')
    assert not (D/'test-fits.json').exists() and not (D/'test-lock.json').exists()
    assert all(sha(P/k)==v for z in (a,b1) for k,v in z['archived_shards'].items())
    l={'version':VERSION,'fixed':a['selection'],'selection':b1['selection'],'jobs':testcase_jobs(a,b1),
      'matched_fixed_arm':a['selection']['primary_fixed'],'never_train':True,
      'hashes':{f:sha(D/f) for f in ('frozen.json','preflight.json','fixed-lock.json','selector-lock.json','test-cases.json','split-audit.json')}}
    out=D/'test-lock.json';save(out,l)
    bundle(P/'R82-test-locked.zip',[(D/f,'run/'+f) for f in ('test-lock.json',*l['hashes'])])
    print('R82_TEST_LOCK',len(l['jobs']),[j['name'] for j in l['jobs']],flush=True)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('stage',choices=('freeze','preflight','fit-fixture','fit-fixed-dev','fit-selector-dev','fit-test',
      'fixed-dev','selector-dev','test','select-fixed','select-selector','lock-test'))
    a.add_argument('--block',type=int);a.add_argument('--workers',type=int,default=8)
    o=a.parse_args();bind()
    if o.stage=='freeze':freeze()
    if o.stage=='preflight':preflight()
    if o.stage.startswith('fit-'):fit(o.stage[4:],o.workers)
    if o.stage in B:
        assert o.block is not None and 0<=o.block<B[o.stage]
        block(o.stage,o.block,o.workers)
    if o.stage=='select-fixed':stage_lock('fixed-dev')
    if o.stage=='select-selector':stage_lock('selector-dev')
    if o.stage=='lock-test':seal_test()

if __name__=='__main__':main()
