"""Entry point for R81 attribution. Fresh test is inaccessible until durable dev selection."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[v]='1'
import argparse,json,sys,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
from collections import Counter

import controllers81 as m
from bank81 import draw
import plan,stats81 as stats
P=m.P; W=m.W; D=P/'run';up=m.orig;rc=m.rc;act=m.act;b=m.b;rb=m.rb;np=m.np
load=up.load;save=up.save;sha=up.sha;bundle=up.bundle
N={'fixture':16,'dev':128,'test':192}; BLOCK={'dev':16,'test':12}
SPLITS=('fixture','dev','test')
BASE={'R80-protocol-frozen.zip':'8df57b630332a5efd1e68483a3c50a59f6c2bbfdd378799e98a8709709191857',
      'R80-test-locked.zip':'f44d4a0be9ce9e2d4449b4dde526631c3a43fa949f21132aa8363b601fcb760e'}
REPLAY='dac556a43d905cf22840483bded954232becff335afaf2121a3cb607a5c57d7d'
VERSION='R81-attribution-v1'
MATERIAL=('PROTOCOL.md','REPLAY.md','requirements.txt','bank81.py','plan.py','controllers81.py','stats81.py','run_r81.py','audit_r81.py','restore_r80.py')

def assets():
    for k,h in BASE.items():assert sha(W/'r80'/k)==h,k
    q=up.frozen();up.open_lock()
    assert q['weights']==rb.frozen()['weights'] and q['R77b_margin_deg']==0.
    assert sha(P/'R81-R80-replay-audit.zip')==REPLAY
    g=load(D/'r80-replay-audit.json')
    assert g['passed'] and g['runs']==96 and g['trace_and_scored_row_exact_matches']==96
    return q['weights']

def freeze():
    D.mkdir(exist_ok=True)
    assert not (D/'frozen.json').exists()
    freeze_jurisdiction={s:draw(s) for s in SPLITS}
    old=rc.historical()
    old['r77c']={s:load(W/'r77c'/'run'/f'{s}-cases.json') for s in ('dev','test')}
    for k in ('r78a','r78b','r79','r80'):
        old[k]={s:load(W/k/'run'/f'{s}-cases.json') for s in ('fixture','test')}
    sig=[rc.signature(v) for x in old.values() for v in x.values()]
    ours={k:rc.signature(v[0]) for k,v in freeze_jurisdiction.items()}
    for k,x in ours.items():
        others=sig+[v for key,v in ours.items() if key!=k]
        assert all(not(l&h) for t in others for l,h in zip(x,t)),k
    for k,(rows,design) in freeze_jurisdiction.items():
        save(D/f'{k}-cases.json',rows)
        assert len(rows)==N[k]
        g=Counter(r['tier'] for r in rows)
        if k!='fixture':assert g=={'rest':N[k]//2,'moving':N[k]//2}
    save(D/'split-audit.json',{'prior_partitions':len(sig),'prior_studies':sorted(old),'disjoint_numeric_plants_tapes_paths':True,
        'within_case_controller_and_actuator_match':True,
        'partitions':{k:{'cases':len(v[0]),'routes':v[1],'independent_route_count':len(v[1]),
                         'independent_case_tapes':len(v[0])} for k,v in freeze_jurisdiction.items()}})
    inputs=[P/x for x in MATERIAL]+[D/f'{k}-cases.json' for k in SPLITS]+[D/'split-audit.json',D/'r80-replay-audit.json']
    L={'version':VERSION,'files':{str(f.relative_to(P)):sha(f) for f in inputs},'base_r80':BASE,'r80_replay_sha256':REPLAY,
       'weights':assets(),'no_training_or_post_holdout_selection':True,'motor_caps_Nm':m.LIM.tolist(),
       'actuator_profiles_offline_only':list(m.PROFILES),'dev_grid':plan.DOB,'proposal_grid':plan.PROPOSALS,
       'created_utc':datetime.now(timezone.utc).isoformat()}
    save(D/'frozen.json',L)
    entries=[(f,'work/r81/'+str(f.relative_to(P))) for f in inputs+[D/'frozen.json',P/'R81-R80-replay-audit.zip']]
    entries += [(W/'r80'/n,'base/'+n) for n in BASE]
    bundle(P/'R81-protocol-frozen.zip',entries)

def frozen():
    L=load(D/'frozen.json')
    assert L['version']==VERSION and L['weights']==assets()
    assert all(sha(P/f)==h for f,h in L['files'].items())
    assert L['no_training_or_post_holdout_selection'] and L['actuator_profiles_offline_only']==list(m.PROFILES)
    return L

def fit_case(c):
    assert act.ACTIVE.get() is None
    F=b.r55.calibrate([c])[c['id']]
    assert F['complete']
    return c['id'],F

def fit(stage,w):
    frozen()
    if stage=='dev':require_preflight()
    if stage=='test':open_lock()
    out=D/f'{stage}-fits.json'
    if out.exists():
        assert len(load(out))==N[stage]
        return
    cases=load(D/f'{stage}-cases.json');m.bind()
    with ProcessPoolExecutor(max_workers=w,mp_context=mp.get_context('fork')) as ex:
        data=dict(ex.map(fit_case,cases,chunksize=1))
    assert len(data)==N[stage]
    save(out,data)
    print('SHARED NATIVE-ONLY FITS',stage,len(data),sha(out),flush=True)

def preflight():
    F0=frozen(); F=load(D/'fixture-fits.json'); C=load(D/'fixture-cases.json')
    assert not (D/'test-lock.json').exists() and not (D/'dev-fits.json').exists()
    m.context(F0['weights'],F,m.original_jobs())
    chosen=[c for c in C if c['plant'] in ('sham0','bothDown')]
    assert len(chosen)==4 and len({c['route']['posture'] for c in chosen})==2
    checks=Counter(); dose=[]; taps=[]
    def weak(c):return m.ClassicalDOB([c],F,*plan.DOB[plan.WEAK])
    for c in chosen:
        for p in m.PROFILES:
            e=b.r65.Task([c],F,capture=True);e.mode='dob';z=weak(c)
            with act.observe(p) as x:A=b.r60.score(e,c,b.r55.zero)
            with act.observe(p) as y:B=b.r60.score(z,c,b.r55.zero)
            assert A==B and e.trace==z.trace and e.ev==z.ev
            assert np.array_equal(np.asarray(x.rows),np.asarray(y.rows))
            checks['exact_R65_vs_tunable_nominal']+=A['steps']
            j=dict(name='zero',mode='proposal',setting=['zero',0.,0.])
            R,T=m.run(c,j,p)
            rr,rt=m.run(c,dict(name='R65',mode='dob',seed=0,setting=0.),p)
            for k in ('complete','steps','rmse','late','sustained','finish_band'):assert R[k]==rr[k]
            np.testing.assert_array_equal(T[:R['steps'],[*range(11),16,*range(20,28)]],rt[:rr['steps'],[*range(11),16,*range(20,28)]])
            assert R['delivered_dose_Nm2_s']==R['command_dose_Nm2_s']==[0.,0.]
            checks['exact_fixed_predictor_zero_proposal_vs_DOB']+=R['steps']
            sign=dict(name='sign',mode='proposal',setting=list(plan.PROPOSALS[plan.SIGN_BASE]))
            N,Tn=m.run(c,sign,p)
            K,Tk=m.run(c,m.original_jobs()[1],p)
            assert N['nominal_forecast_calls']==max(N['steps']-rb.READY,0)
            assert K['nominal_forecast_calls']==max(K['steps']-rb.READY,0)
            dose.append([c['id'],p,N['command_dose_Nm2_s'],N['delivered_dose_Nm2_s']])
            checks['validated_one_candidate_rollouts']+=2
            # Keep current declared reference, initial sample and observed prefix. Alter only unarrived future.
            n0=9
            cf=deepcopy(c);cf.update(after=.51,event_step=170,fr_after=[.090,.090])
            for new in (False,True):
                Tsk=m.ProposalTask if new else b.Task
                a=Tsk([c],F,None,capture=True);d=Tsk([cf],F,None,capture=True)
                def pol():
                    return rb.Gate('utility',m.Rule(*plan.PROPOSALS[plan.SIGN_BASE]) if new else rc.ACTORS[plan.SEEDS[0]],0.)
                a0=pol();d0=pol()
                def prefix(e,z,gate,alter):
                    obs,_=e.reset(options={'case':z})
                    if alter:e.n=e.n.copy();e.n[n0+1:]+=.03
                    with act.observe(p):
                        for _ in range(n0):
                            a=gate(obs,e)
                            obs,_,term,trunc,_=e.step(a)
                            assert not term and not trunc
                    return gate
                l=prefix(a,c,a0,False);r=prefix(d,cf,d0,True)
                assert a.trace==d.trace and l.gains==r.gains
                np.testing.assert_array_equal(l.utilities,r.utilities)
                checks['causal_prefix_future_changes_have_no_effect']+=n0
            taps.append(p)
    assert set(taps)==set(m.PROFILES) and len(dose)==16
    assert min(checks.values())>0 and any(sum(q[3])>0. for q in dose)
    out=D/'preflight.json'
    save(out,dict(qualified=True,fresh_fixture_used=True,counts=dict(checks),development_unopened=True,holdout_unopened=True,
                  forecast_options_each=1,actuator_dose_audit_inference_excluded=True,dose_activity_fixtures=dose))
    bundle(P/'R81-preflight.zip',[(out,'run/'+out.name),(D/'fixture-fits.json','run/fixture-fits.json'),
           (D/'frozen.json','run/frozen.json')])
    print('PREFLIGHT PASS',dict(checks),flush=True)

def require_preflight():
    q=load(D/'preflight.json')
    assert q['qualified'] and q['development_unopened'] and q['holdout_unopened']
    return q

def shards(stage):
    return [P/f'R81-{stage}-block-{i:02d}.zip' for i in range(BLOCK[stage])]

def block(stage,n,w):
    L=frozen(); require_preflight()
    lock=open_lock() if stage=='test' else None
    c=load(D/f'{stage}-cases.json');f=load(D/f'{stage}-fits.json')
    pp=shards(stage)[n];assert not pp.exists() and len(f)==N[stage]
    J=m.test_jobs(lock) if lock else m.dev_jobs()
    c=sorted(c,key=lambda q:(q['route']['family'],q['plant'],q['noise']))
    size=N[stage]//BLOCK[stage];C=c[n*size:(n+1)*size]
    assert len(C)==size and len({q['route']['family'] for q in C})==1
    print('R81_PHYSICAL_START',stage,n,len(C),len(J),len(m.PROFILES),flush=True)
    rows=[];traces=[];decisions=0
    with ProcessPoolExecutor(max_workers=w,mp_context=mp.get_context('fork'),initializer=m.context,
                            initargs=(L['weights'],f,J)) as ex:
        for i,v in enumerate(ex.map(m.run_case,C,chunksize=1),1):
            for r,t in v:
                rows.append(r);decisions+=r['steps']
                if stage=='test':traces.append(t)
            if i%2==0:print('R81_PROGRESS',stage,n,i,'/',len(C),decisions,flush=True)
    rid={(r['case_id'],r['arm'],r['actuator_level_offline_only']) for r in rows}
    assert len(rows)==len(rid)==size*len(J)*len(m.PROFILES)
    stem=f'{stage}-{n:02d}';o=D/f'{stem}.json'
    save(o,dict(rows=rows,stage=stage,index=n,n_cases=size,physical_outer_decisions=decisions,trace_columns=list(m.COLUMNS),
           hardware=False,learner_retrained=False,canonical_jobs=J))
    entries=[(o,'run/'+o.name),(D/'frozen.json','run/frozen.json'),
             (D/f'{stage}-fits.json',f'run/{stage}-fits.json')]
    if lock:
        raw=D/f'{stem}-traces.npz'
        np.savez_compressed(raw,steps=np.stack(traces),keys=np.array([(r['case_id'],r['arm'],r['actuator_level_offline_only']) for r in rows]))
        entries+=[(raw,'run/'+raw.name),(D/'test-lock.json','run/test-lock.json')]
    bundle(pp,entries)

def selection():
    frozen();require_preflight()
    assert not (D/'test-fits.json').exists() and not (D/'test-lock.json').exists()
    R=[];hashes={}
    for i,z in enumerate(shards('dev')):
        with ZipFile(z) as Z:
            assert Z.testzip() is None and Z.read('run/frozen.json')==(D/'frozen.json').read_bytes()
            assert Z.read('run/dev-fits.json')==(D/'dev-fits.json').read_bytes()
            p=json.loads(Z.read(f'run/dev-{i:02d}.json'));assert p['stage']=='dev'
            R.extend(p['rows'])
        hashes[z.name]=sha(z)
    assert len(R)==N['dev']*len(m.PROFILES)*len(m.dev_jobs())
    P0=stats.selection(R)|{'development_shards':hashes,'post_dev_before_fresh_holdout':True}
    f=D/'dev-selection.json';save(f,P0)
    bundle(P/'R81-development-selected.zip',[(f,'run/'+f.name),(D/'frozen.json','run/frozen.json'),
        (D/'dev-fits.json','run/dev-fits.json'),(D/'preflight.json','run/preflight.json')])
    print('R81 DEV LOCK PROPOSAL',P0['roles'],'dose eligible',P0['dose_matched_in_all_dev_profiles_postures'],flush=True)

def lock():
    frozen();require_preflight()
    assert not (D/'test-fits.json').exists() and not (D/'test-lock.json').exists()
    assert not any(z.exists() for z in shards('test'))
    S=load(D/'dev-selection.json')
    assert S['post_dev_before_fresh_holdout']
    assert all(sha(P/k)==v for k,v in S['development_shards'].items())
    L={'version':VERSION,'allow_fresh_test':True,'roles':S['roles'],'dose_matched_in_dev':S['dose_matched_in_all_dev_profiles_postures'],
       'hashes':{f:sha(D/f) for f in ('frozen.json','preflight.json','dev-selection.json','test-cases.json','split-audit.json')},
       'canonical_test_jobs':m.test_jobs(S),'no_retuning_or_training':True}
    p=D/'test-lock.json';save(p,L)
    bundle(P/'R81-test-locked.zip',[(D/f,'run/'+f) for f in [p.name,*L['hashes']]])

def open_lock():
    z=D/'test-lock.json'
    if not z.exists():raise RuntimeError('Fresh R81 test locked; dev and durable lock required.')
    L=load(z)
    assert L['version']==VERSION and L['allow_fresh_test'] and L['no_retuning_or_training']
    assert all(sha(D/f)==v for f,v in L['hashes'].items())
    assert L['canonical_test_jobs']==m.test_jobs(L)
    return L

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('freeze','preflight','fit-fixture','fit-dev','fit-test','dev','test','select-dev','lock-test'))
    parser.add_argument('--block',type=int)
    parser.add_argument('--workers',type=int,default=8)
    z=parser.parse_args(); m.bind()
    if z.stage=='freeze':freeze()
    if z.stage=='preflight':preflight()
    if z.stage.startswith('fit-'):fit(z.stage[4:],z.workers)
    if z.stage in ('dev','test'):
        assert z.block is not None and 0<=z.block<BLOCK[z.stage]
        block(z.stage,z.block,z.workers)
    if z.stage=='select-dev':selection()
    if z.stage=='lock-test':lock()

if __name__=='__main__':main()
