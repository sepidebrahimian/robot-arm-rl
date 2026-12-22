"""Preregistered R83 shadow study entry; known fixed policy remains the sole physical driver."""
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
import shadow83 as s
import evaluate83 as ev
from bank83 import bank,N,MODES
import run_r82 as base

p=s.P; W=s.W; D=p/'run';r82=W/'r82';sha=s.orig.sha;load=s.orig.load;save=s.orig.save;bundle=s.orig.bundle
VERSION='R83-shadow-deficit-v1'
MATERIAL=('PROTOCOL.md','REPLAY.md','bank83.py','shadow83.py','evaluate83.py','run_r83.py')
ANCHORS={'R82-protocol-frozen.zip':'9f9be8d400979fa375658cc7f0856e64e38c4a82619fa9ed53a8b12e075f833a',
   'R82-results-and-replay.zip':'2499a71856d878eca7d58cb7165dc604cdd69093eb78bf73158814255594ade4',
   'R82-complete-audited.zip':'3983763901625ef2131d8964a1b4d9cdd10f9977e44a32d519d54b10199263ec',
   'R82-execution-edge-v3.zip':'45102abc4e37ec579f535fd1565b05c0689b18d4d917d29bd3c8a8e1185a5ceb',
   'R82-cold-origin-parity.zip':'a1294dec0e00644d9a001b1d418755c49f4e683c606e3c56c9f2343a393a2079'}
def assets():
    assert all(sha(r82/f)==h for f,h in ANCHORS.items())
    L=base.frozen();C=base.fixture_lock()
    assert load(r82/'run'/'R82-summary.json')['R83_gate']=='no_R83_feasible_fixed_and_privileged_reference_not_both_validated'
    return ANCHORS
def frozen():
    L=load(D/'frozen.json')
    assert L['version']==VERSION and L['anchors']==assets()
    assert all(sha(p/f)==h for f,h in L['files'].items())
    assert L['only_pristine_policy_physically_driven'] and not L['learning']
    return L

def freeze():
    A=assets()
    assert not (D/'frozen.json').exists()
    X={k:bank(k) for k in N}
    old=s.rc.historical()
    for k in ('r77c','r78a','r78b','r79','r80','r81','r82'):
        old[k]={f.stem:load(f) for f in (W/k/'run').glob('*-cases.json')}
        assert old[k]
    sig=[s.rc.signature(v) for x in old.values() for v in x.values()]
    ours={k:s.rc.signature(x[0]) for k,x in X.items()}
    for k,a in ours.items():
        others=sig+[v for g,v in ours.items() if g!=k]
        assert all(not(l&h) for t in others for l,h in zip(a,t)),k
    banks={}
    for k,(rows,qa) in X.items():
        assert len(rows)==36*N[k] and len(qa)==N[k]
        banks[k]=dict(cases=len(rows),routes=qa,base_tapes_per_route=4,case_distribution=dict(Counter((a['group']+':'+str(a['delay'])) for a in rows)))
        save(D/f'{k}-cases.json',rows)
    save(D/'split-audit.json',{'banks':banks,'prior_partitions':len(sig),'prior_studies':sorted(old),
        'numeric_signatures_disjoint':True,'exact within-delay matched prior initial parameters':True,'no_new_physical_score':True})
    inputs=[p/k for k in MATERIAL]+[D/f'{k}-cases.json' for k in N]+[D/'split-audit.json']
    L={'version':VERSION,'anchors':A,'learning':False,'only_pristine_policy_physically_driven':True,
       'shared_gains_kp_kd_g':s.GAINS,'caps_Nm':s.q.CAP.tolist(),'cadence':[s.q.DT,s.q.H],
       'sample_horizon_delays_ms':[0,20,40],'created_utc':datetime.now(timezone.utc).isoformat(),
       'files':{str(x.relative_to(p)):sha(x) for x in inputs}}
    save(D/'frozen.json',L)
    bundle(p/'R83-protocol-frozen.zip',[(f,'work/r83/'+str(f.relative_to(p))) for f in inputs+[D/'frozen.json']])
    print('R83_FREEZE',sha(D/'frozen.json'),{k:len(v[0]) for k,v in X.items()},flush=True)
def cases(k):
    return load(D/f'{k}-cases.json')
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
    base={c['pair']:c for c in rows if c['group']=='no-change' and c['delay']==0}
    assert len(base)==N[k]*4 and len(rows)==9*len(base)
    s.bind()
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork')) as E:
        F=dict(E.map(fit_single,[v for _,v in sorted(base.items())],chunksize=1))
    save(out,{c['id']:F[c['pair']] for c in rows})
    inputs=[D/'frozen.json',out]
    if k=='test':inputs.append(D/'test-lock.json')
    bundle(p/f'R83-{k}-shared-fit.zip',[(f,'run/'+f.name) for f in inputs])
    print('R83_NATIVE_FITS',k,len(F),len(rows),sha(out),flush=True)

FP={}
def prep(F):
    global FP
    FP=F
def path(c):
    return s.subject(c,FP[c['id']]['fit'])
def shard(stage,i):return p/f'R83-{stage}-block-{i:02d}.zip'
def paths_for(stage):
    return [shard(stage,i) for i in range(N[stage])]
def block(stage,i,w):
    frozen()
    if stage!='fixture':fixture_lock()
    if stage=='test':test_lock()
    target=shard(stage,i)
    assert not target.exists()
    C=sorted(cases(stage),key=lambda c:(c['route']['family'],c['pair'],c['delay'],c['group']))
    cs=C[36*i:36*(i+1)]
    assert len(cs)==36 and len({d['route']['family'] for d in cs})==1
    F=load(D/f'{stage}-fits.json')
    s.bind()
    print('R83_PHYSICAL_START',stage,i,36,cs[0]['route']['family'],flush=True)
    rr=[];phys=[];shadow=[]
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork'),initializer=prep,initargs=(F,)) as E:
        for c,(m,x,y) in zip(cs,E.map(path,cs,chunksize=1),strict=True):
            assert c['id']==m['id'];ev.verify_path(c,m,x,y)
            rr.append(m|{'data':ev.windows(c,m,x,y)})
            phys.append(x);shadow.append(y)
            if len(rr)%12==0:print('R83_PROGRESS',stage,i,len(rr),sum(z['n'] for z in rr),flush=True)
    assert len(rr)==len({r['id'] for r in rr})==36
    f=D/f'{stage}-{i:02d}.json';z=D/f'{stage}-{i:02d}-traces.npz'
    save(f,{'stage':stage,'shard_index':i,'rows':rr,'physical_columns':list(s.m.COL),'shadow_columns':list(s.FCOL),
         'physical_outer_decisions':sum(r['n'] for r in rr),'verified_physical_substeps':sum(r['n_substeps'] for r in rr)})
    np.savez_compressed(z,physical=np.stack(phys),shadow=np.stack(shadow),keys=np.asarray([r['id'] for r in rr]))
    files=[f,z,D/'frozen.json',D/f'{stage}-fits.json']
    if stage=='test':files.append(D/'test-lock.json')
    bundle(target,[(u,'run/'+u.name) for u in files])
    print('R83_PHYSICAL_CLOSED',stage,i,len(rr),sum(z['n'] for z in rr),flush=True)

def independent_forecast(c,T,F,n):
    d=c['delay'];A=F[:n]
    if not d:return n
    for i,row in enumerate(A):
        y=row[1:5]; par=s.b.r49.phys({'nuisance':row[5:9].tolist(),'before':row[9]})
        nominal=y.copy(); carried=y.copy();w=row[10:12]
        controls=row[16:16+2*d].reshape(d,2)
        for u in controls:
            nominal=s.q.RK(nominal,u,par,s.DT)
            carried=s.q.RK(carried,u-w if np.any(w!=0.) else u,par,s.DT)
        s.q.bits(nominal,row[20:24]);s.q.bits(carried,row[24:28])
    return n

def read_all(stage,fit_window_audit=True):
    C={c['id']:c for c in cases(stage)}
    R=[];H={};pfx=0;paired=0;ind=0
    for i,z in enumerate(paths_for(stage)):
        with ZipFile(z) as Z:
            assert Z.testzip() is None
            for f in ('frozen.json',f'{stage}-fits.json')+(('test-lock.json',) if stage=='test' else ()):
                assert Z.read('run/'+f)==(D/f).read_bytes()
            r=json.loads(Z.read(f'run/{stage}-{i:02d}.json'));assert (r['stage'],r['shard_index'])==(stage,i)
            assert r['physical_columns']==list(s.m.COL) and r['shadow_columns']==list(s.FCOL)
            with np.load(BytesIO(Z.read(f'run/{stage}-{i:02d}-traces.npz')),allow_pickle=False) as t:
                rp=t['physical'];rs=t['shadow'];keys=t['keys']
            before=defaultdict(list)
            for meta,key,T,F in zip(r['rows'],keys,rp,rs,strict=True):
                assert meta['id']==key; C0=C[key];n=meta['n']
                ev.verify_path(C0,meta,T,F)
                if fit_window_audit:
                    ind+=independent_forecast(C0,T,F,n)
                assert ev.windows(C0,meta,T,F)==meta['data']
                lim=C0['event_step'];assert n>=lim
                before[(meta['pair'],meta['delay'])].append((T[:lim],F[:lim]))
                R.append(meta)
            assert len(r['rows'])==len(keys)==36 and len(before)==12 and all(len(g)==3 for g in before.values())
            for g in before.values():
                for a,b in g[1:]:
                    s.q.bits(a,g[0][0]);s.q.bits(b,g[0][1]);pfx+=len(a);paired+=1
        H[z.name]={'bytes':z.stat().st_size,'sha256':sha(z)}
    assert len(R)==len({r['id'] for r in R})==len(C)
    return R,dict(archives=H,independent_measured_forecast_replays=ind,no_change_and_both_physics_pre_event_pairs=paired,
                  identical_undisturbed_pre_event_full_prefix_holds_compared=pfx)

def qualify():
    frozen()
    assert not (D/'fixture-lock.json').exists() and not (D/'dev-fits.json').exists()
    signs=s.sign_fixtures()
    R,A=read_all('fixture')
    assert all(r['complete'] for r in R)
    c=cases('fixture')[21];f=load(D/'fixture-fits.json')[c['id']]['fit']
    m,T,F=s.subject(c,f)
    P0=T.copy();P0[38:,37:41]+=.23
    S,n=s.extract(c,f,P0,m['n'],stop=38)
    assert n==38
    s.q.bits(S,F[:38])
    # No independently reordered forecast target or missing group may qualify.
    assert A['independent_measured_forecast_replays']==sum(r['n'] for r in R)
    K={'version':VERSION,'qualified':True,'freeze_sha256':sha(D/'frozen.json'),'sign_fixture_rows':signs,
       'fixed_command_replay_exact':sum(r['n'] for r in R),'forecast_replay':A,'future_measurement_perturbation_identical_prefix_holds':38,
       'physical_fixture_runs':len(R),'phys_substeps':sum(r['n_substeps'] for r in R),
       'sign_selected_before_physical_inference':True,'dev_test_unopened':True}
    out=D/'fixture-lock.json';save(out,K)
    bundle(p/'R83-preflight.zip',[(x,'run/'+x.name) for x in (D/'frozen.json',D/'fixture-fits.json',out)]+
           [(x,'raw/'+x.name) for x in paths_for('fixture')])
    print('R83_FIXTURE_PASS',len(R),K['fixed_command_replay_exact'],K['phys_substeps'],flush=True)

def fixture_lock():
    F=load(D/'fixture-lock.json')
    assert F['qualified'] and F['freeze_sha256']==sha(D/'frozen.json')
    assert len(F['sign_fixture_rows'])==6 and F['dev_test_unopened']
    return F
def dev_lock():
    L=load(D/'dev-lock.json')
    assert L['version']==VERSION
    assert all(sha(D/f)==h for f,h in L['hashes'].items())
    return L
def test_lock():
    L=load(D/'test-lock.json');d=dev_lock()
    assert L['no_actual_alternative_command'] and L['version']==VERSION and d['summary']['development_qualifies_for_fresh_shadow_only']
    assert all(sha(D/f)==h for f,h in L['hashes'].items())
    return L
def select_dev():
    frozen();fixture_lock()
    assert not (D/'test-lock.json').exists() and not (D/'dev-lock.json').exists()
    R,A=read_all('dev');U=ev.summarize(R,'dev')
    fx=('frozen.json','fixture-lock.json','dev-cases.json','dev-fits.json')
    L=dict(version=VERSION,summary=U,replay=A,measured_physics_holds=sum(r['n'] for r in R),
           actual_physics_substeps=sum(r['n_substeps'] for r in R),hashes={f:sha(D/f) for f in fx})
    out=D/'dev-lock.json';save(out,L)
    bundle(p/'R83-dev-locked.zip',[(D/f,'run/'+f) for f in (out.name,*fx)]+[(x,'raw/'+x.name) for x in paths_for('dev')])
    print('R83_DEVELOPMENT_GATE',U['development_qualifies_for_fresh_shadow_only'],U['primary'],len(U['guard_failures']),flush=True)
def seal():
    frozen();fixture_lock();d=dev_lock();assert not (D/'test-lock.json').exists() and not (D/'test-fits.json').exists()
    assert d['summary']['development_qualifies_for_fresh_shadow_only'], 'sealed shadow remains unopened: development gate did not qualify'
    assert all(sha(p/k)==v['sha256'] for k,v in d['replay']['archives'].items())
    H=('frozen.json','fixture-lock.json','dev-lock.json','test-cases.json','split-audit.json')
    f=D/'test-lock.json';save(f,{'version':VERSION,'no_actual_alternative_command':True,
        'hashes':{a:sha(D/a) for a in H}})
    bundle(p/'R83-test-locked.zip',[(D/a,'run/'+a) for a in (f.name,*H)])
    print('R83_TEST_LOCK',sha(f),flush=True)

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
