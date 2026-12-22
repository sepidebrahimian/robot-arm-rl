"""Frozen R85 actual A/B simulation with verified load matches and checksum recovery."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import argparse,json,sys
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from io import BytesIO
from multiprocessing import get_context
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import predict85 as s
import measure85 as ev
from bank85 import bank,N,GROUPS
import run_r83 as r83
import run_r82 as r82base
import run_r84 as r84base

p=s.P; W=s.W; D=p/'run'
sha=s.orig.sha;load=s.orig.load;save=s.orig.save;bundle=s.orig.bundle
VERSION='R85-final-fixed-40ms-ewm-v1'
MATERIAL=('PROTOCOL.md','REPLAY.md','bank85.py','predict85.py','measure85.py','run_r85.py','finalize85.py')
ANCHORS={'r84/R84-protocol-frozen.zip':'e8248a5b189c0e275c1278023f8b6f91ea53a28026e138861b95f8a8dde78210',
 'r84/R84-complete-audited.zip':'f4d6171212bd31005eb2e1487688a3fbc2e5271d8d3800495177603938dc3d50',
 'r84/R84-results-replay-index.zip':'ac95e26254b3012a6b70af7642087e437eafe1e3b0d5eb8dfc1ab416e6fcceb7',
 'r84/R84-unopened-independent-manifest.json':'b0411410b9c17b8d763e52523cea0f14336c29edb854446d60fbc63c082b3061',
 'r84/R84-dev-locked.zip':'471a792bf56b5641a36a2a7f0b854a4201cbbe1fefd2d4ed295afbf092e0494e',
 'r83/R83-complete-audited.zip':'91121a85e70c63be23f3fc7ab9fa0ec359305542d5538500d7559cdcc86899ef'}
def assets():
    assert all(sha(W/f)==d for f,d in ANCHORS.items())
    assert r84base.frozen() and r84base.fixture_lock() and r84base.dev_lock()
    H=load(W/'r84/run/R84-summary.json')
    assert H['no_training'] and not H['test_opened'] and H['result']['phase']=='dev'
    assert not H['result']['development_eligible_for_fresh_test'] and len(H['result']['all_guard_failures'])==191
    assert not (W/'r84/run/test-fits.json').exists()
    with ZipFile(W/'r84/R84-results-replay-index.zip') as z:
        assert z.read('run/R84-summary.json')==(W/'r84/run/R84-summary.json').read_bytes()
    return ANCHORS
def freeze():
    A=assets();assert not (D/'frozen.json').exists()
    X={k:bank(k) for k in N}
    old=s.R83.rc.historical()
    for k in ('r77c','r78a','r78b','r79','r80','r81','r82','r83','r84'):
        old[k]={f.stem:load(f) for f in (W/k/'run').glob('*-cases.json')}
        assert old[k]
    sig=[s.R83.rc.signature(v) for x in old.values() for v in x.values()]
    ours={k:s.R83.rc.signature(x[0]) for k,x in X.items()}
    for k,a in ours.items():
        others=sig+[v for g,v in ours.items() if g!=k]
        assert all(not(l&h) for t in others for l,h in zip(a,t)),k
    banks={}
    for k,(rows,qa) in X.items():
        assert len(rows)==72*N[k] and len(qa)==N[k]
        banks[k]=dict(cases=len(rows),routes=qa,base_tapes_per_route=8,case_distributions=dict(Counter(
            a['group']+':'+str(a['delay']) for a in rows)))
        save(D/f'{k}-cases.json',rows)
    save(D/'split-audit.json',{'banks':banks,'prior_partitions':len(sig),'prior_studies':sorted(old),
        'numeric_signatures_disjoint':True,'exact_heldout_and_dev_split':True,'no_new_physical_score':True})
    inputs=[p/k for k in MATERIAL]+[D/f'{k}-cases.json' for k in N]+[D/'split-audit.json']
    L={'version':VERSION,'anchors':A,'learning':False,'unknown_delay_solution_tested':False,
       'exactly_one_ab_factor_virtual_disturbance_in_prediction':True,'same_gains':s.GAINS,'ewm_virtual_tau_s':s.TAU_S,'ewm_virtual_alpha':s.ALPHA,'unfiltered_physical_compensation':True,'torque_caps_Nm':s.CAP.tolist(),
       'speed_limit_rad_s':ev.SPEED_LIMIT,'angle_limit_rad':ev.ANGLE_LIMIT,'cadence':[s.q.DT,s.q.H],
       'time_utc':datetime.now(timezone.utc).isoformat(),'files':{str(x.relative_to(p)):sha(x) for x in inputs}}
    save(D/'frozen.json',L)
    bundle(p/'R85-protocol-frozen.zip',[(f,'work/r85/'+str(f.relative_to(p))) for f in inputs+[D/'frozen.json']])
    print('R85_FREEZE',sha(D/'frozen.json'),{k:len(v[0]) for k,v in X.items()},flush=True)
def frozen():
    L=load(D/'frozen.json');assert L['version']==VERSION and L['anchors']==assets()
    assert all(sha(p/f)==h for f,h in L['files'].items())
    assert L['exactly_one_ab_factor_virtual_disturbance_in_prediction'] and not L['learning'] and not L['unknown_delay_solution_tested']
    assert L['ewm_virtual_tau_s']==s.TAU_S==.04 and L['ewm_virtual_alpha']==s.ALPHA and L['unfiltered_physical_compensation']
    return L

def cases(k):return load(D/f'{k}-cases.json')
def fit_single(c):
    F=s.b.r55.calibrate([c])[c['id']]
    assert F['complete']
    return c['pair'],F

def fit(k,w):
    frozen()
    if k!='fixture':fixture_lock()
    if k=='test':test_lock()
    out=D/f'{k}-fits.json';assert not out.exists()
    rows=cases(k)
    bas={c['pair']:c for c in rows if c['group'] in ('sham0','shamL') and c['delay']==0}
    assert len(bas)==N[k]*8 and len(rows)==9*len(bas)
    s.bind()
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork')) as E:
        F=dict(E.map(fit_single,[v for _,v in sorted(bas.items())],chunksize=1))
    save(out,{c['id']:F[c['pair']] for c in rows})
    files=[D/'frozen.json',out]
    if k=='test':files.append(D/'test-lock.json')
    bundle(p/f'R85-{k}-shared-fit.zip',[(f,'run/'+f.name) for f in files])
    print('R85_NATIVE_FITS',k,len(F),len(rows),sha(out),flush=True)

FP={}
def prep(F):
    global FP
    FP=F
def path(c):
    items=[]
    for arm in s.roles(c):
        m,x=s.raw(c,FP[c['id']]['fit'],arm)
        ev.validate(c,m,x)
        items.append((m|{'quality':ev.metrics(c,m,x)},x))
    return items
def shard(k,i):return p/f'R85-{k}-block-{i:02d}.zip'
def paths_for(k):return [shard(k,i) for i in range(N[k])]
def block(stage,i,w):
    frozen()
    if stage!='fixture':fixture_lock()
    if stage=='test':test_lock()
    target=shard(stage,i);assert not target.exists()
    C=sorted(cases(stage),key=lambda c:(c['route']['family'],c['pair'],c['delay'],c['group']))
    cs=C[72*i:72*(i+1)]
    assert len(cs)==72 and len({d['route']['family'] for d in cs})==1
    F=load(D/f'{stage}-fits.json')
    s.bind()
    print('R85_PHYSICAL_START',stage,i,72,216,cs[0]['route']['family'],flush=True)
    rr=[];X=[]
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork'),initializer=prep,initargs=(F,)) as E:
        for index,(c,Z) in enumerate(zip(cs,E.map(path,cs,chunksize=1),strict=True),1):
            assert [r['arm'] for r,x in Z]==list(s.roles(c))
            for r,x in Z:
                assert r['case_id']==c['id'];rr.append(r);X.append(x)
            if index%18==0:print('R85_PROGRESS',stage,i,index,len(rr),sum(z['steps'] for z in rr),flush=True)
    assert len(rr)==len({(r['case_id'],r['arm']) for r in rr})==216
    f=D/f'{stage}-{i:02d}.json';z=D/f'{stage}-{i:02d}-traces.npz'
    save(f,{'stage':stage,'shard_index':i,'rows':rr,'physical_columns':list(s.m.COL),
       'physical_holds':sum(r['steps'] for r in rr),'physical_substeps':sum(r['n_substeps'] for r in rr)})
    np.savez_compressed(z,physical=np.stack(X),keys=np.asarray([(r['case_id'],r['arm']) for r in rr]))
    fs=[f,z,D/'frozen.json',D/f'{stage}-fits.json']
    if stage=='test':fs.append(D/'test-lock.json')
    bundle(target,[(u,'run/'+u.name) for u in fs])
    print('R85_PHYSICAL_CLOSED',stage,i,len(rr),sum(r['complete'] for r in rr),sum(r['steps'] for r in rr),flush=True)

def read_all(stage,replay=True,probe=False):
    C={c['id']:c for c in cases(stage)}
    F=load(D/f'{stage}-fits.json')
    R=[];H={};A=Counter();speed=[];dose=[];exposure=defaultdict(Counter)
    key_probe=next((c for c in C.values() if c['group']=='sham0' and c['delay']==2),None) if probe else None
    ids_probe={key_probe['id'],next(c['id'] for c in C.values() if c['pair']==key_probe['pair'] and c['delay']==2 and c['group']=='tip-up')} if probe else set()
    traces={}
    for i,z in enumerate(paths_for(stage)):
        with ZipFile(z) as Z:
            assert Z.testzip() is None
            for f in ('frozen.json',f'{stage}-fits.json')+(('test-lock.json',) if stage=='test' else ()):
                assert Z.read('run/'+f)==(D/f).read_bytes()
            r=json.loads(Z.read(f'run/{stage}-{i:02d}.json'));assert (r['stage'],r['shard_index'])==(stage,i)
            assert r['physical_columns']==list(s.m.COL)
            with np.load(BytesIO(Z.read(f'run/{stage}-{i:02d}-traces.npz')),allow_pickle=False) as t:
                arr,K=t['physical'],t['keys']
            before=defaultdict(list);paired=defaultdict(dict)
            for meta,key,T in zip(r['rows'],K,arr,strict=True):
                cid,arm=key;assert (cid,arm)==(meta['case_id'],meta['arm'])
                c=C[cid];n=ev.validate(c,meta,T,recompute_reference=True)
                assert ev.metrics(c,meta,T)==meta['quality']
                if replay:
                    U=s.replay_commands(c,F[cid]['fit'],arm,T,n)
                    A['independent_exact_command_holds']+=U['holds']
                    if arm==s.ARM_B and c['delay']:
                        A['nonzero_carried_deficit_holds']+=U['nonzero_carry_deficit_holds']
                        dose.append(U['maximum_same_prefix_forecast_state_delta'])
                A['physical_runs']+=1;A['physical_holds']+=n;A['measured_2ms_substeps']+=meta['n_substeps']
                m=c['event_step'];Z0=min(n,m)
                before[(c['pair'],c['delay'],arm)].append(T[:Z0])
                paired[cid][arm]=(meta,T)
                R.append(meta)
                if cid in ids_probe and arm==s.ARM_B:traces[cid]=(c,meta,T.copy())
            assert len(r['rows'])==len(K)==216 and len(paired)==72
            assert r['physical_holds']==sum(x['steps'] for x in r['rows'])
            assert r['physical_substeps']==sum(x['n_substeps'] for x in r['rows'])
            for group in before.values():
                assert len(group)==3
                for other in group[1:]:
                    s.q.bits(other,group[0]);A['identical_same_arm_pre_event_prefix_holds']+=len(other)
            for cid,B in paired.items():
                c=C[cid];a,x=B[s.ARM_A];b,y=B[s.ARM_B];u,zold=B[s.REFERENCE];k=min(a['steps'],b['steps'])
                if c['delay']==0:
                    assert a['steps']==b['steps'] and a['complete']==b['complete']
                    assert u['steps']==a['steps'] and u['complete']==a['complete']
                    s.q.bits(x,y);s.q.bits(x,zold);A['d0_identical_ab_cases']+=1;A['d0_identical_ab_holds']+=k
                else:
                    s.q.bits(x[:min(5,k)],y[:min(5,k)]);s.q.bits(x[:min(5,k)],zold[:min(5,k)]);A['warmup_identical_ab_holds']+=min(5,k)
                    changed=np.any(x[:k,7:9]!=y[:k,7:9],axis=1)
                    assert not np.any(changed[:5]);A['changed_commands_after_causal_support']+=int(sum(changed))
                    exposure[(c['route']['posture'],c['group'],c['delay'])].update(cases=1,matched_holds=k,changed_command_holds=int(sum(changed)))
        H[z.name]={'bytes':z.stat().st_size,'sha256':sha(z)}
    assert len(R)==len({(r['case_id'],r['arm']) for r in R})==216*N[stage]
    assert A['d0_identical_ab_cases']==24*N[stage]
    if replay:assert A['independent_exact_command_holds']==A['physical_holds']
    assert dose or not replay
    exposed=all(t['changed_command_holds']>0 for t in exposure.values())
    A['qualified']=bool(dose and exposed and A['nonzero_carried_deficit_holds']>0)
    return R,dict(A)|{'archives':H,'maximum_same_prefix_forecast_delta':np.max(dose,axis=0).tolist() if dose else None,
                      'matched_case_exposure':[dict(posture=k[0],group=k[1],physical_delay_ms=k[2]*20,**v) for k,v in sorted(exposure.items())]},traces

def qualify():
    frozen()
    assert not (D/'fixture-lock.json').exists() and not (D/'dev-fits.json').exists()
    signs=s.R83.sign_fixtures();filter_exact=s.filter_fixture()
    R,A,T=read_all('fixture',probe=True)
    assert A['qualified'] and all(r['complete'] for r in R if r['arm'] in (s.ARM_A,s.ARM_B))
    assert len(T)==2
    sham=next(z for z in T.values() if z[0]['group']=='sham0')
    step=next(z for z in T.values() if z[0]['group']=='tip-up')
    g,ma,x=sham;t,mb,y=step;k=38
    assert k<g['event_step']==t['event_step'] and g['pair']==t['pair'] and g['after']==0. and t['after']>0.
    s.q.bits(x[:g['event_step']],y[:t['event_step']])
    assert np.max(abs(x[t['event_step']+1:t['event_step']+6,3:7]-y[t['event_step']+1:t['event_step']+6,3:7]))>1e-4
    noise=y.copy();noise[k:,37:41]+=.23
    F=load(D/'fixture-fits.json');f=F[g['id']]['fit']
    assert f==F[t['id']]['fit']
    ar=s.replay_commands(g,f,s.ARM_B,x,ma['steps'],stop=k)
    br=s.replay_commands(t,f,s.ARM_B,noise,mb['steps'],stop=k)
    assert ar==br and ar['holds']==k
    L=dict(version=VERSION,qualified=True,freeze_sha=sha(D/'frozen.json'),fixtures=A,signs=signs,ewm_analytic_and_cold_fixture=filter_exact,
           real_future_physical_event_check_equality_prefix_holds=g['event_step'],
           future_noise_and_future_load_independent_replayed_prefix=k,no_dev_or_test_fit=True,
           recorded_sham_and_load_rows=[g['id'],t['id']])
    out=D/'fixture-lock.json';save(out,L)
    bundle(p/'R85-preflight.zip',[(f,'run/'+f.name) for f in (D/'frozen.json',D/'fixture-fits.json',out)]+
           [(f,'raw/'+f.name) for f in paths_for('fixture')])
    print('R85_FIXTURE_PASS',len(R),A['d0_identical_ab_cases'],A['d0_identical_ab_holds'],A['warmup_identical_ab_holds'],A['independent_exact_command_holds'],flush=True)

def fixture_lock():
    H=load(D/'fixture-lock.json')
    assert H['qualified'] and H['freeze_sha']==sha(D/'frozen.json') and len(H['signs'])==6
    assert H['future_noise_and_future_load_independent_replayed_prefix']==38 and H['no_dev_or_test_fit']
    assert H['ewm_analytic_and_cold_fixture']['alpha']==s.ALPHA
    return H
def dev_lock():
    L=load(D/'dev-lock.json');assert L['version']==VERSION
    assert all(sha(D/f)==h for f,h in L['hashes'].items())
    return L
def test_lock():
    L=load(D/'test-lock.json');d=dev_lock()
    assert L['exactly_one_ab_factor'] and L['version']==VERSION and d['summary']['development_eligible_for_fresh_test']
    assert all(sha(D/f)==h for f,h in L['hashes'].items())
    return L
def select_dev():
    frozen();fixture_lock()
    assert not (D/'test-lock.json').exists() and not (D/'dev-lock.json').exists()
    Y,A,_=read_all('dev');U=ev.summarize(Y,'dev',A)
    fx=('frozen.json','fixture-lock.json','dev-cases.json','dev-fits.json')
    S=dict(version=VERSION,summary=U,replay=A,hashes={f:sha(D/f) for f in fx})
    out=D/'dev-lock.json';save(out,S)
    bundle(p/'R85-dev-locked.zip',[(D/f,'run/'+f) for f in (out.name,*fx)]+[(r,'raw/'+r.name) for r in paths_for('dev')])
    print('R85_DEVELOPMENT_GATE',U['development_eligible_for_fresh_test'],U['primary'],len(U['all_guard_failures']),len(U['unloading_non_reversal_guard_failures']),flush=True)
def seal():
    frozen();fixture_lock();d=dev_lock()
    assert not (D/'test-lock.json').exists() and not (D/'test-fits.json').exists()
    assert d['summary']['development_eligible_for_fresh_test'], 'no held-out qualification'
    assert all(sha(p/k)==v['sha256'] for k,v in d['replay']['archives'].items())
    H=('frozen.json','fixture-lock.json','dev-lock.json','test-cases.json','split-audit.json')
    f=D/'test-lock.json';save(f,{'version':VERSION,'exactly_one_ab_factor':True,'test_only_known_constant_delay':True,
        'hashes':{a:sha(D/a) for a in H}})
    bundle(p/'R85-test-locked.zip',[(D/a,'run/'+a) for a in (f.name,*H)])
    print('R85_TEST_LOCK',sha(f),flush=True)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('stage',choices=('freeze','fit-fixture','fit-dev','fit-test','fixture','dev','test','qualify','select-dev','lock-test'))
    a.add_argument('--block',type=int);a.add_argument('--workers',type=int,default=8)
    x=a.parse_args()
    if x.stage=='freeze':freeze()
    if x.stage.startswith('fit-'):fit(x.stage[4:],x.workers)
    if x.stage in N:
        assert x.block is not None and 0<=x.block<N[x.stage]
        block(x.stage,x.block,x.workers)
    if x.stage=='qualify':qualify()
    if x.stage=='select-dev':select_dev()
    if x.stage=='lock-test':seal()
if __name__=='__main__':main()
