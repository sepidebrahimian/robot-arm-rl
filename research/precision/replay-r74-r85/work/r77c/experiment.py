"""R77c: exact frozen R77b with a new study bank and unchanged benchmark implementations."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[v]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime,timezone
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path
import sys
import zipfile

P=Path(__file__).resolve().parent
W=P.parent
D=P/'run'
sys.path.insert(0,str(W/'r77b'))
sp=importlib.util.spec_from_file_location('r77b_original',W/'r77b'/'experiment.py')
rb=importlib.util.module_from_spec(sp);sp.loader.exec_module(rb)
from ref_and_cases import CLASSES,REGIMES,NOISE,TIMING,KIND,Path2R,path_audit,draw
b=rb.b;a=rb.a;np=rb.np;load=rb.load;save=rb.save;sha=rb.sha;bundle=rb.bundle
SEEDS=rb.SEEDS
RB_PROTO='2b70c7ded8d7df96ce633636303a6ada38baf9b812a9b83baf6230e97ac90112'
RB_LOCKZIP='78a4fd79f97c90eab2cc91b7c9f45636e0d8ea3de76d9a083a2f016d36949052'
RB_LOCK='00f899976c43787df8655e9362e7a49252cb6a22edbe89b9d602d3e265c50a4b'
REMOTE_R68_LOCK='be2caee2ee1eb1f4bebe750f2de885d5075d7b461f5cda0dd31ec602d1a1aca5'
OLDER_NONRUNTIME_PROVENANCE={'r67/run/selection.json',*(f'r66/run/{s}/selected.json' for s in (66101,66202,66303,66404,66505))}
MARGIN=.0
INC=.20
ENERGY_TOL=.10
PHASE_BLOCKS={'dev':4,'test':8}
BASE_FILES={W/'r77b'/'R77B-protocol-frozen.zip':RB_PROTO,W/'r77b'/'R77B-test-locked.zip':RB_LOCKZIP}
OLD_REF=b.r60.ref_of
COLUMNS=tuple(rb.COLUMNS)+('physical_correction1_Nm','physical_correction2_Nm','obs_idx')
LIMIT=b.LIM
CAP=b.CAP

def path_dispatch(spec):
    return Path2R(spec) if isinstance(spec,dict) and str(spec.get('family','')).startswith('r77c-') else OLD_REF(spec)

def route_binding():
    # Bind only reference data in the common simulator, never patch the candidate/gate.
    b.r60.ref_of=path_dispatch
    b.r58.ref_of=path_dispatch

def signature(cases):
    q,bias,route=set(),set(),set()
    for c in cases:
        for k in ('cal_seed','test_seed'):
            if k in c:q.add(c[k])
        par=c.get('nuisance')
        if par and all(k in c for k in ('before','after','start_offset')):
            bias.add(json.dumps([par,c['before'],c['after'],c.get('fr_after',par[2:]),c['start_offset']],sort_keys=True))
        z=c.get('route')
        if isinstance(z,dict):route.add(json.dumps({k:v for k,v in z.items() if k!='family'},sort_keys=True))
        elif z is not None:route.add(json.dumps(z))
    return q,bias,route

def historical():
    O={}
    O['r55']={s:b.r55.cases(s) for s in ('train','val','test')}
    for k in ('r66','r67','r70','r71'):
        asc=load(W/k/'run'/'lock.json')
        O[k]=asc['splits']
    for k in ('r60','r65','r68'):
        O[k]={'cases':load(W/k/'run'/'lock.json')['cases']}
    for k in ('r76a','r76b','r77a','r77b'):
        n={'r76a':('train','val','test'),'r76b':('train','val','test'),'r77a':('cal','test'),
           'r77b':('probe','cal','test')}[k]
        O[k]={s:load(W/k/'run'/f'{s}-cases.json') for s in n}
    return O

def assets():
    for k,v in BASE_FILES.items():assert sha(k)==v,k.name
    assert sha(W/'r77b'/'run'/'test-lock.json')==RB_LOCK
    lock=load(W/'r77b'/'run'/'test-lock.json')
    assert lock['margin_deg']==MARGIN and lock['eligible']
    weights=rb.frozen()['weights']
    leg=W/'r68'/'run'/'lock.json'
    assert sha(leg)==REMOTE_R68_LOCK==b.freeze()['sha']['r68/run/lock.json']
    ex=load(leg)
    for f,h in ex['sha'].items():
        p=W/f
        if p.exists():assert sha(p)==h,f
        else:assert f in OLDER_NONRUNTIME_PROVENANCE,f
    expert=ex['checkpoints']['55101'];assert sha(W/expert['file'])==expert['sha']
    assert ex['cap']==CAP.tolist() and ex['limits']==LIMIT.tolist()
    assert ex['cases']==json.loads(json.dumps(b.r68.cases('test')))
    assert (ex['choices'],ex['horizon'],ex['dt'],ex['initial_alpha'])==(b.r68.A.tolist(),b.r68.H,b.r68.DT,b.r68.INIT)
    return weights,expert

def freeze():
    D.mkdir(exist_ok=True)
    if (D/'frozen.json').exists():raise RuntimeError('Already frozen.')
    wi,ex=assets()
    old=historical();q=[signature(x) for h in old.values() for x in h.values()]
    data={s:draw(s) for s in ('dev','test')}
    T={k:signature(x) for k,x in data.items()}
    for k,x in T.items():
        others=q+[z for j,z in T.items() if k!=j]
        assert all(not(lo&hi) for y in others for lo,hi in zip(x,y)),k
    V=path_audit()
    for k,x in data.items():save(D/f'{k}-cases.json',x)
    save(D/'split-audit.json',{'dev_rollout_cases':64,'dev_tape_groups':32,'test_rollout_cases':128,'test_tape_groups':64,
         'historical_studies':sorted(old),'historical_splits':len(q),'no_overlap_numeric_routes_draws_tapes':True,
         'kinematic_fixtures':V,
         'R68_older_nonruntime_selection_manifests_not_materialized':
             sorted(f for f in OLDER_NONRUNTIME_PROVENANCE if not (W/f).exists()),
         'R68_pinned_runtime_implementation_and_actual_expert_verified':True})
    N=[P/f for f in ('PROTOCOL.md','REPLAY.md','requirements.txt','ref_and_cases.py','experiment.py','audit_report.py')]
    N += [D/f for f in ('dev-cases.json','test-cases.json','split-audit.json')]
    save(D/'frozen.json',{'files':{str(f.relative_to(P)):sha(f) for f in N},'weights':wi,'native_R68_frozen_R57_expert':ex,
         'native_R68_checkpoint_manifest':REMOTE_R68_LOCK,'r77b_protocol_zip':RB_PROTO,'r77b_selection_zip':RB_LOCKZIP,
         'r77b_immutable_selection_lock':RB_LOCK,'r77b_margin_deg':MARGIN,'incumbent_r77a_margin_deg':INC,
         'torque_limits':LIMIT.tolist(),'residual_caps':CAP.tolist(),'no_candidate_retuning':True,
         'created_utc':datetime.now(timezone.utc).isoformat()})
    bundle(P/'R77C-protocol-frozen.zip',[(f,'work/r77c/'+str(f.relative_to(P))) for f in [*N,D/'frozen.json']]
            +[(f,'base/'+f.name) for f in BASE_FILES])

def frozen():
    L=load(D/'frozen.json')
    assert all(sha(P/k)==v for k,v in L['files'].items())
    w,e=assets()
    assert L['weights']==w and L['native_R68_frozen_R57_expert']==e
    assert sha(W/'r68'/'run'/'lock.json')==L['native_R68_checkpoint_manifest']
    return L

def prepare(phase):
    frozen()
    if phase=='test':open_lock()
    if (D/f'{phase}-fits.json').exists():return
    rows=load(D/f'{phase}-cases.json');pairs={};fits={}
    for c in rows:
        k=c['pair']
        if k not in pairs:pairs[k]=b.r55.calibrate([c])[c['id']]
        fits[c['id']]=pairs[k]
    assert len(fits)==len(rows) and len(pairs)==len(rows)//2 and all(v['complete'] for v in fits.values())
    save(D/f'{phase}-fits.json',fits)
    print('FITS',phase,len(fits),sha(D/f'{phase}-fits.json'),flush=True)

class Adaptive(b.Task):
    def obs(self):
        o=super().obs()
        self.same_DOB=self.dob.copy()
        self.dob=np.zeros(2)
        return o
    def step(self,action):
        same=self.same_DOB.copy()
        v=super().step(action)
        self.trace[-1]['dob_for_audit']=same.tolist()
        return v

def setup_R68(e,c):
    ref=path_dispatch(c['route'])
    vals=[ref.at(j*b.r68.DT) for j in range(200+b.r68.H+1)]
    e.preview=[vals[j:j+b.r68.H+1] for j in range(201)]

def preflight():
    manifest=frozen()
    C=load(D/'dev-cases.json');F=load(D/'dev-fits.json')
    samples=[next(q for q in C if (q['plant'],q['tier'],q['regime'],q['route']['kind'])==k)
             for k in [('sham0','rest','familiar','waypoints'),('shamL','moving','combined','enveloped'),
                       ('tipUp','moving','familiar','enveloped'),('bothDown','rest','combined','waypoints')]]
    ex=b.r56.policy(55101,load(W/'r68'/'run'/'lock.json'))
    pin=a.create_actors(manifest['weights'])[SEEDS[0]]
    eq_r68=eq_rl=exact_adapt=0
    exact_u=0
    for c in samples:
        native=b.r65.Task([c],F,capture=True);native.mode='dob'
        exenv=b.r68.Task([c],F,ex,capture=True)
        base=Adaptive([c],F,None,capture=True)
        r77=b.Task([c],F,None,capture=True)
        true=b.r60.score(native,c,b.r55.zero)
        assert b.r60.score(exenv,c,b.r68.r67.const((0.,0.)))==true
        assert b.r60.score(r77,c,rb.Gate('dob',None,0.))==true
        assert len(native.trace)==len(exenv.trace)==len(r77.trace)==200
        assert native.ev==exenv.ev==r77.ev
        for seq in (exenv.trace,r77.trace):
            assert all(all(x[k]==v[k] for k in rb.BASE_FIELDS) for x,v in zip(seq,native.trace))
        eq_r68+=len(exenv.trace);eq_rl+=len(r77.trace)
        b.r60.score(base,c,b.r55.zero)
        for t in base.trace:
            q=np.clip(np.asarray(t['base']),-LIMIT,LIMIT)
            np.testing.assert_array_equal(np.clip(q/LIMIT,-1.,1.)*LIMIT,t['u'])
            assert t['increment']==[0.,0.]
        exact_adapt+=len(base.trace)
        b.r60.score(r77,c,rb.Gate('utility',pin,MARGIN))
        body=rb.Gate('utility',pin,MARGIN)
        o,_=r77.reset(options={'case':c})
        for i in range(200):
            action=body(o,r77)
            o,_,term,trunc,_=r77.step(action)
            assert not term and trunc==(i==199)
            assert r77.trace[-1]['obs_i']==i
        exact_u+=len(body.gains)
        setup_R68(exenv,c)
        o,_=exenv.reset(options={'case':c})
        for i in range(25):
            k,err=b.r68.predict(exenv.ys[exenv.k],exenv.s.physical(),exenv.preview[i],
                                exenv.anchor,exenv.dob,exenv.rl,exenv.prev)
            sel=exenv.select()
            assert np.array_equal(sel,b.r68.r67.const((b.r68.A[k],)*2)(None,None)) and np.isfinite(err).all()
            o,_,_,_,_=exenv.step(sel)
            assert exenv.trace[-1]['obs_i']==i
    assert not (D/'test-fits.json').exists() and not (D/'test-lock.json').exists()
    save(D/'preflight.json',{'native_R68_DOB_endpoint_exact_steps':eq_r68,'inherited_R77_base_endpoint_exact_steps':eq_rl,
         'Adaptive_CT_exact_torque_steps':exact_adapt,'no_age_R77b_utility_steps':exact_u,
         'R68_native_arbitration_check_steps':100,'R68_command_preview_is_known_not_future_sensing':True,
         'inputs_test_fits_before_lock':False,'candidate_gate_unmodified':True})
    bundle(P/'R77C-preflight.zip',[(D/f,'run/'+f) for f in ('preflight.json','frozen.json','dev-fits.json')])
    print('PREFLIGHT',load(D/'preflight.json'),flush=True)

FITS={};ACTORS={};JOBS=[];EXPERT=None
def context(weights,fits,jobs):
    global FITS,ACTORS,JOBS,EXPERT
    route_binding()
    FITS=fits;JOBS=jobs
    rb.context(weights,fits,[])
    ACTORS=rb.ACTORS
    EXPERT=b.r56.policy(55101,load(W/'r68'/'run'/'lock.json')) if any(j[1]=='r68' for j in jobs) else None

def common(c):
    return dict(regime=c['regime'],route_kind=c['route']['kind'])

def extra_sim(c,job):
    name,mode,seed,level=job
    if mode=='r68':
        e=b.r68.Task([c],FITS,EXPERT,capture=True)
        setup_R68(e,c)
        pi=lambda o,t:t.select()
    elif mode=='adaptive':
        e=Adaptive([c],FITS,None,capture=True)
        pi=b.r55.zero
    else:raise ValueError(mode)
    row=b.r60.score(e,c,pi);T=e.trace;n=len(T)
    dt=np.asarray([x['dt'] for x in T])
    u=np.asarray([x['u'] for x in T])
    base=np.clip(np.asarray([x['base'] for x in T]),-LIMIT,LIMIT)
    d=np.asarray([x['dob' if mode=='r68' else 'dob_for_audit'] for x in T])
    dob=np.clip((base+d)/LIMIT,-1.,1.)*LIMIT
    alpha=np.asarray([x['alpha'][1] if mode=='r68' else 0. for x in T])
    corr=u-(base/LIMIT*LIMIT)
    assert np.all(np.abs(corr)<=CAP+1e-12) and np.all(np.abs(u)<=LIMIT+1e-12)
    nan=np.full(n,np.nan);index=np.asarray([x['obs_i'] for x in T],int)
    assert np.array_equal(index,np.arange(n))
    if mode=='r68':assert np.isin(alpha,b.r68.A).all()
    else:assert np.all(corr==0.)
    A=np.c_[[x['t'] for x in T],np.asarray([x['q'] for x in T]),np.asarray([x['z'] for x in T]),
        u,dob,alpha,np.abs([x['measured_error2'] for x in T])*180/np.pi,nan,nan,nan,dt,corr,index]
    arr=np.full((200,len(COLUMNS)),np.nan);arr[:n]=A
    eff=np.sum(dt[:,None]*u**2,axis=0);energy=np.sum(dt[:,None]*(u-dob)**2,axis=0)
    row.update(rb.meta(c),common(c),arm=name,mode=mode,seed=seed,setting=level,motor_effort=eff.tolist(),
        residual_energy=energy.tolist(),residual_energy_total=float(sum(energy)),
        near_motor=np.mean(abs(u)>=.99*LIMIT,axis=0).tolist(),nonzero_duty=float(np.mean(alpha>0.)),
        gate_mean=float(np.mean(alpha)),gate_full_duty=float(np.mean(alpha==1.)))
    return row,arr

def run(c,job,trace=True):
    if job[1] in ('r68','adaptive'):
        assert trace
        return extra_sim(c,job)
    if not trace:return rb.simulate(c,job,trace=False)|common(c)
    v,tr=rb.simulate(c,job,trace=True);n=v['steps']
    # Preserve original all 17 columns byte-for-byte; extra applicability channels have NaNs.
    more=np.full((200,3),np.nan);more[:n,2]=np.arange(n)
    return v|common(c),np.c_[tr,more]

def run_case(c):
    return [run(c,j) for j in JOBS]

def schema(phase):
    J=[('dob','dob',0,0.)]
    for s in SEEDS:
        J.extend([(f'on-{s}','on',s,1.),(f'u-{s}','utility',s,MARGIN)])
    if phase=='test':
        LK=open_lock()
        J+=[('adaptive','adaptive',0,0.),('r68','r68',0,0.)]
        for s in SEEDS:
            J.extend([(f'inc-{s}','inc',s,INC),(f'static-{s}','static',s,LK['gain'][str(s)])])
    return J

def block(phase,n,count):
    L=frozen()
    J=schema(phase)
    rows=load(D/f'{phase}-cases.json');F=load(D/f'{phase}-fits.json')
    p=P/f'R77C-{phase}-block-{n}.zip';assert not p.exists()
    shards=PHASE_BLOCKS[phase]
    S=sorted(rows,key=lambda c:(c['plant'],c['regime'],c['noise'],c['tier'],c['route']['kind']))[n::shards]
    assert 0<=n<shards and len(S)==16 and len(J)==(11 if phase=='dev' else 23) and len(F)==len(rows)
    out=[];traces=[];decisions=0
    print('START',phase,n,len(S),len(J),flush=True)
    with ProcessPoolExecutor(max_workers=count,mp_context=mp.get_context('fork'),
                            initializer=context,initargs=(L['weights'],F,J)) as pool:
        for i,x in enumerate(pool.map(run_case,S,chunksize=1),1):
            for r,t in x:out.append(r);traces.append(t);decisions+=r['steps']
            if i%4==0:print('DONE',phase,n,i,'/',len(S),decisions,flush=True)
    assert len(out)==len(S)*len(J) and len(out)==len(traces)==len({(r['arm'],r['case_id']) for r in out})
    jj=D/f'{phase}-{n}.json'
    zz=D/f'{phase}-{n}-traces.npz'
    save(jj,{'phase':phase,'block':n,'trace_columns':COLUMNS,'rows':out,'physical_decisions':decisions})
    np.savez_compressed(zz,steps=np.stack(traces),case_ids=np.asarray([r['case_id'] for r in out]),
                       arms=np.asarray([r['arm'] for r in out]))
    f=[jj,zz,D/'frozen.json',D/f'{phase}-fits.json']
    if phase=='test':f.append(D/'test-lock.json')
    bundle(p,[(x,'run/'+x.name) for x in f])

def collected(phase):
    B=[load(D/f'{phase}-{n}.json') for n in range(PHASE_BLOCKS[phase])]
    R=[x for q in B for x in q['rows']]
    assert len({(x['case_id'],x['arm']) for x in R})==len(R)==PHASE_BLOCKS[phase]*16*len(schema(phase))
    return R,sum(q['physical_decisions'] for q in B)

def fit_dose(item):
    seed,target,upper,allcases=item
    grid={0.:(0.,None),1.:(upper,None)}
    err=lambda v:abs(v-target)/max(target,1e-8)
    def compute(x):
        if x not in grid:
            v=[run(c,(f'static-{seed}','static',seed,x),trace=False) for c in allcases]
            grid[x]=(float(np.mean([r['residual_energy_total'] for r in v])),v)
    if 1e-8<target<upper:
        compute(float(np.clip(np.sqrt(target/upper),.005,.995)))
        for _ in range(4):
            if min(err(v[0]) for v in grid.values())<=ENERGY_TOL:break
            opts=sorted(grid)
            br=[(l,h) for l,h in zip(opts,opts[1:]) if (grid[l][0]-target)*(grid[h][0]-target)<0]
            if not br:break
            l,h=min(br,key=lambda p:p[1]-p[0])
            x=l+(h-l)*(target-grid[l][0])/(grid[h][0]-grid[l][0])
            compute(float(np.clip(x,l+.15*(h-l),h-.15*(h-l))))
    gain=min(grid,key=lambda x:(err(grid[x][0]),x))
    en,_=grid[gain]
    path=D/f'dose-{seed}.json'
    save(path,{'seed':seed,'gain':gain,'target':target,'actual':en,'relative_gap':err(en),
        'match':target>1e-8 and err(en)<=ENERGY_TOL,'fit_trials':64*sum(0.<x<1. for x in grid),
        'evaluations':[{'gain':x,'energy':grid[x][0],'scores_not_used_in_fit':grid[x][1]} for x in sorted(grid)]})
    bundle(P/f'R77C-dose-{seed}.zip',[(path,'run/'+path.name),(D/'frozen.json','run/frozen.json')])
    print('DOSE',seed,gain,err(en),flush=True)

def dose():
    L=frozen();rows,_=collected('dev');Q=a.summarize_arms(rows);cases=load(D/'dev-cases.json')
    J=[(s,Q[f'u-{s}']['all']['residual_energy'],Q[f'on-{s}']['all']['residual_energy'],cases)
       for s in SEEDS if not (P/f'R77C-dose-{s}.zip').exists()]
    if J:
        with ProcessPoolExecutor(max_workers=min(len(J),5),mp_context=mp.get_context('fork'),
            initializer=context,initargs=(L['weights'],load(D/'dev-fits.json'),[])) as pool:
            list(pool.map(fit_dose,J,chunksize=1))
    R=[]
    for s in SEEDS:
        d=load(D/f'dose-{s}.json')
        t=next(v['scores_not_used_in_fit'] for v in d['evaluations'] if v['gain']==d['gain'])
        if t is None:
            t=[r for r in rows if r['arm']==('dob' if d['gain']==0. else f'on-{s}')]
        assert len(t)==64 and all(r['complete'] for r in t)
        del d['evaluations'];r=[]
        for k in REGIMES:
            val=lambda vs:np.mean([w['residual_energy_total'] for w in vs if w['regime']==k])
            G=float(val([w for w in rows if w['arm']==f'u-{s}']));S=float(val(t))
            r.append({'regime':k,'target':G,'actual':S,'relative_gap':abs(S-G)/max(G,1e-8)})
        d['regimes_development_diagnostic_only']=r;R.append(d)
    save(D/'dose-summary.json',{'rows':R,'matches':sum(q['match'] for q in R),'fit_trials':sum(q['fit_trials'] for q in R),
         'candidate_was_not_tuned':True,'development_phase_only':True})
    bundle(P/'R77C-doses-locked-dev.zip',[(D/f,'run/'+f) for f in ('dose-summary.json','preflight.json','frozen.json')])
    print('DOSES READY',[(r['seed'],r['gain'],r['match']) for r in R],flush=True)

def lock_test():
    assert not (D/'test-lock.json').exists() and not (D/'test-fits.json').exists()
    L=frozen();Q=load(D/'dose-summary.json');K=load(D/'preflight.json')
    assert Q['candidate_was_not_tuned'] and Q['development_phase_only'] and K['candidate_gate_unmodified']
    files=('test-cases.json','frozen.json','dose-summary.json','preflight.json','split-audit.json')
    dig={f:sha(D/f) for f in files}
    save(D/'test-lock.json',{'hashes':dig,'gain':{str(q['seed']):q['gain'] for q in Q['rows']},'allow_test':True,
         'R77b_margin_deg':MARGIN,'r77b_selected_hash':L['r77b_immutable_selection_lock'],
         'all_dev_dose_match':Q['matches']==5,'test_is_pure_confirmation':True})
    bundle(P/'R77C-test-locked.zip',[(D/f,'run/'+f) for f in ('test-lock.json',*files)])

def open_lock():
    z=D/'test-lock.json'
    if not z.exists():raise RuntimeError('Test locked; no development-comparator decision.')
    l=load(z)
    assert l['allow_test'] and l['r77b_selected_hash']==RB_LOCK and l['R77b_margin_deg']==MARGIN
    assert all(sha(D/f)==h for f,h in l['hashes'].items())
    return l

def main():
    q=argparse.ArgumentParser()
    q.add_argument('stage',choices=('freeze','prepare-dev','preflight','dev','dose','lock-test','prepare-test','test'))
    q.add_argument('--block',type=int)
    q.add_argument('--workers',type=int,default=6)
    u=q.parse_args()
    route_binding()
    if u.stage=='freeze':freeze()
    if u.stage.startswith('prepare-'):prepare(u.stage.removeprefix('prepare-'))
    if u.stage=='preflight':preflight()
    if u.stage in ('dev','test'):block(u.stage,u.block,u.workers)
    if u.stage=='dose':dose()
    if u.stage=='lock-test':lock_test()

if __name__=='__main__':main()
