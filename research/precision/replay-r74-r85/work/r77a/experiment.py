"""R77a: causal abstention around the unchanged frozen R71-projected R70 policies."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[v] = '1'
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import sys
import zipfile

P=Path(__file__).resolve().parent
W=P.parent
D=P/'run'
sys.path.insert(0,str(W/'r76a'))
import r76a as prior
from r76a import np
import torch

b=prior.b
SEEDS=tuple(b.SEEDS)
THRESHOLDS=(.20,.40,.60,.80)
WIDTH=.20
N=5
MAX_BUDGET_GAP=.10
ARMS=1+len(SEEDS)*(1+len(THRESHOLDS))
COLUMNS=('time_s','q_error1_rad','q_error2_rad','q1_rad','q2_rad','dq1_rad_s','dq2_rad_s',
         'motor1_Nm','motor2_Nm','dob1_same_state_Nm','dob2_same_state_Nm',
         'gate','causal_signal_deg','dt_s')

def atom_json(path,obj):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,sort_keys=True)+'\n')
    os.replace(tmp,path)

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def gz_bundle(path, files):
    tmp=path.with_name(path.name+'.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for f,arc in files:z.write(f,arc)
    with zipfile.ZipFile(tmp) as z: assert z.testzip() is None
    os.replace(tmp,path)
    print(path.name,path.stat().st_size,digest(path),flush=True)

def lock_manifest():
    p=D/'frozen.json'
    l=prior.load(p)
    for k,h in l['files'].items(): assert digest(P/k)==h,k
    study=b.freeze()
    assert study['prior']==l['weights']
    return l

def new_split(which):
    # Same uncertainty ranges as R71; fresh parameter RNG, noise tapes, and numeric routes.
    rng_seed={'cal':7707491,'test':7793211}[which]
    tape_rng=np.random.default_rng({'cal':771467,'test':779877}[which])
    # Choose the R71 test generator only for its full crossed strata, never reuse values.
    import inspect,textwrap
    src=textwrap.dedent(inspect.getsource(b.cases))
    assert src.count('713621')==1
    ctx=dict(vars(b))
    exec(src.replace('713621',str(rng_seed)),ctx)
    records=ctx['cases']('test')
    versions={
        'cal':((.73,-.42,1.022,.981,.010),(-.64,.52,.983,1.027,-.008)),
        'test':((-.61,.73,.975,1.026,-.012),(.67,-.63,1.025,.976,.013))
    }[which]
    tapes={}
    routes={}
    for c in records:
        i=int(c['route']['family'][-1])
        if i not in routes:
            qa,qb,g1,g2,dh=versions[i]
            rt=deepcopy(c['route'])
            rt['family']=f'r77a-{which}-{i}'
            rt['anchor']=[rt['anchor'][0]+qa,rt['anchor'][1]+qb]
            for amp in (rt['amp'],rt['blend']['amp']):
                amp[:]=[[a*g1,bb*g2] for a,bb in amp]
            for r in (rt,rt['blend']):
                r['hold']+=dh;r['duration']=4-r['hold']
            routes[i]=rt
        c['route']=routes[i]
        p=c['pair'].replace('test-',which+'-',1)
        if p not in tapes:
            tapes[p]=tuple(map(int,tape_rng.integers(10**8,2*10**9,2)))
        c['cal_seed'],c['test_seed']=tapes[p]
        c['pair']='r77a-'+p;c['id']='r77a-'+c['tier']+'-'+p
        ref=b.r58.ref_of(c['route'])
        if c['tier']=='moving':
            v={k:float(np.linalg.norm(ref.at(.02*k)[1])) for k in range(52,80)}
            c['event_step']=min((k for k in v if v[k]>=.2),key=lambda k:abs(v[k]-.32))
        speed=np.linalg.norm(ref.at(.02*c['event_step'])[1])
        assert (speed==0. if c['tier']=='rest' else speed>=.2)
        assert 0<=c['before']<=.55 and 0<=c['after']<=.55
    assert len(records)==64 and len({c['id'] for c in records})==64 and len(tapes)==32
    assert len({x for p in tapes.values() for x in p})==64
    assert len(Counter((c['plant'],c['route']['family'],c['noise'],c['tier']) for c in records))==64
    return records

def signature(rows):
    tapes={c[k] for c in rows for k in ('cal_seed','test_seed')}
    routes={json.dumps({k:v for k,v in c['route'].items() if k!='family'},sort_keys=True) for c in rows}
    return tapes,routes

def freeze():
    if (D/'frozen.json').exists():raise RuntimeError('Already frozen; do not overwrite.')
    D.mkdir(exist_ok=True)
    old={k:prior.load(W/k/'run'/'lock.json')['splits'] for k in ('r70','r71')}
    for k in ('r76a','r76b'):
        old[k]={n:prior.load(W/k/'run'/f'{n}-cases.json') for n in ('train','val','test')}
    cal,test=new_split('cal'),new_split('test')
    allrows=[fr for splits in old.values() for fr in splits.values()]
    cal_s,test_s=signature(cal),signature(test)
    def disjoint(s,t):return not(s[0]&t[0]) and not(s[1]&t[1])
    assert disjoint(cal_s,test_s) and all(disjoint(s,signature(x)) for s in (cal_s,test_s) for x in allrows)
    for n,rows in [('cal',cal),('test',test)]:atom_json(D/f'{n}-cases.json',rows)
    atom_json(D/'split-audit.json',{'cal':64,'test':64,'pairs_each':32,'crossed_strata_each':64,
        'cal_test_independent_numeric_routes_and_tapes':True,'old_study_splits_audited':len(allrows),'old_studies':sorted(old)})
    weights=b.freeze()['prior']
    assert len(weights)==5 and tuple(map(int,weights))==SEEDS
    files=(P/'experiment.py',P/'PROTOCOL.md',P/'requirements.txt',P/'REPLAY.md',D/'cal-cases.json',D/'test-cases.json',D/'split-audit.json')
    atom_json(D/'frozen.json',{'files':{str(f.relative_to(P)):digest(f) for f in files},
        'weights':weights,'thresholds_deg':THRESHOLDS,'ramp_width_deg':WIDTH,'trailing_samples':N,
        'budget_relative_tolerance':MAX_BUDGET_GAP,'new_model_training':False,'test_initially_closed':True})
    gz_bundle(P/'R77A-protocol-frozen.zip',
              [(f,'work/r77a/'+str(f.relative_to(P))) for f in (*files,D/'frozen.json')]+[(W.parent/f,f) for f in ('R76A-frozen.zip','R76B-protocol-frozen.zip')])

class Gate:
    def __init__(self,mode,model=None,level=0.):
        if mode not in ('off','on','gate','static'):raise ValueError(mode)
        self.mode,self.model,self.level=mode,model,level
        self.window=deque(maxlen=N)
        self.signals=[]
        self.gains=[]
    def signal(self,measured_error2_rad):
        self.window.append(abs(float(measured_error2_rad))*180./np.pi)
        signal=sum(self.window)/len(self.window)
        if self.mode=='off':g=0.
        elif self.mode=='on':g=1.
        elif self.mode=='static':g=float(self.level)
        else:
            x=(signal-self.level)/WIDTH
            g=0. if x<=0. else 1. if x>=1. else x*x*(3.-2.*x)
        assert 0.<=g<=1.
        self.signals.append(signal);self.gains.append(g)
        return g
    def __call__(self,o,e):
        g=self.signal(e.ep) # r60.obs: target at this sample minus current measured elbow.
        if g==0.:return (0.,) # Exact original zero branch; never query actor.
        a=e.projected(o,self.model)
        if g!=1.:
            v,b0=e.project
            # Apply at the feasible beta, after the original ray clipping and before the plant.
            e.project=(v,float(np.clip(b0,e.bl,e.bh))*g)
        return a

def prepare(which):
    lock_manifest()
    if which=='test':
        assert_open_lock()
    if (D/f'{which}-fits.json').exists():return
    rows=prior.load(D/f'{which}-cases.json')
    fits={}; by={}
    for c in rows:
        k=c['pair']
        if k not in by:by[k]=b.r55.calibrate([c])[c['id']]
        fits[c['id']]=by[k]
    assert len(fits)==64 and len(by)==32 and all(f['complete'] for f in fits.values())
    atom_json(D/f'{which}-fits.json',fits)
    print('FITS',which,len(fits),digest(D/f'{which}-fits.json'),flush=True)

def preflight():
    l=lock_manifest()
    cal=prior.load(D/'cal-cases.json')
    fits=prior.load(D/'cal-fits.json')
    seed=SEEDS[0]
    pin=b.load_model(W/l['weights'][str(seed)]['file'])
    fixture=[next(c for c in cal if (c['plant'],c['tier'],c['noise'])==k)
             for k in [('sham0','rest','mild'),('shamL','moving','stress'),('tipUp','moving','mild'),('bothDown','rest','stress')]]
    count=on=static=0
    common=('k','t','u','raw','z','q','post','integral_before','integral_after','base','actual','q_meas','z_pre','obs_i','est_i','est_u','observed_missing')
    for c in fixture:
        orig=b.r65.Task([c],fits,capture=True);orig.mode='dob'
        e=b.Task([c],fits,None,capture=True)
        a=b.Task([c],fits,None,capture=True)
        def must_not_query_actor(*args):raise AssertionError('zero path queried model')
        p=Gate('gate',must_not_query_actor,float('inf'))
        fa=b.r60.score(orig,c,b.r55.zero);f=b.r60.score(e,c,p)
        assert fa==f and e.ev==orig.ev and np.array_equal(e.x,orig.x)
        assert all(g==0. for g in p.gains) and len(orig.trace)==len(e.trace)==200
        assert all(all(x[k]==y[k] for k in common) for x,y in zip(orig.trace,e.trace))
        assert all(z['increment']==[0.,0.] for z in e.trace)
        assert b.r60.score(e,c,Gate('on',pin))==b.r60.score(a,c,lambda o,e:e.projected(o,pin))
        assert len(a.trace)==len(e.trace)==200 and e.trace==a.trace
        assert b.r60.score(e,c,Gate('static',pin,1.))==b.r60.score(a,c,Gate('on',pin))
        assert a.trace==e.trace and len(a.trace)==len(e.trace)==200
        # Identical tracking histories produce identical prefix gate output, regardless of suffix.
        seq=[float(x['measured_error2']) for x in e.trace]
        tap1,tap2=Gate('gate',None,.40),Gate('gate',None,.40)
        split=89
        z1=[tap1.signal(x) for x in seq]
        z2=[tap2.signal(x) for x in seq[:split]+[-100. if i%2 else 100. for i in seq[split:]]]
        assert z1[:split]==z2[:split]
        chk=Gate('static',pin,.5)
        obs,_=e.reset(options=dict(case=c))
        for _ in range(200):
            # Build the independent reference before wrapping, on the same closed-loop
            # state. The trace's projected_input stores the already scaled beta.
            assert e.project is None
            e.projected(obs,pin)
            ungated_projection=e.project
            L,H=e.bl,e.bh
            w,d=e.w.copy(),e.dob.copy()
            e.project=None
            beta=.5*float(np.clip(ungated_projection[1],L,H))
            gate_action=chk(obs,e)
            assert e.project==(ungated_projection[0],beta)
            obs,_,term,trunc,_=e.step(gate_action)
            tr=e.trace[-1]
            np.testing.assert_array_equal(np.asarray(tr['chosen']),d+w*beta)
            assert np.all(abs(np.asarray(tr['u']))<=b.LIM+1e-12)
            if term or trunc:break
        assert len(e.trace)==200
        count+=len(p.gains);on+=len(a.trace);static+=len(e.trace)
    v={'exact_forced_off_vs_NATIVE_R65_DOB_steps':count,'exact_forced_on_vs_R71_projected_steps':on,
       'static_half_same_feasible_point_steps':static,'prefix_tests':len(fixture),
       'no_actor_when_off':True,'test_fits_absent':not (D/'test-fits.json').exists()}
    assert v['test_fits_absent']
    atom_json(D/'preflight.json',v)
    gz_bundle(P/'R77A-preflight.zip',[(D/f,f'run/{f}') for f in ('frozen.json','split-audit.json','cal-fits.json','preflight.json')])
    print('PREFLIGHT',v,flush=True)

def create_actors(weights):
    torch.set_num_threads(1)
    return {int(s):b.load_model(W/q['file']) for s,q in weights.items()}

FITS={};ACTORS={};JOBS=[]
def set_context(weights,fits,jobs):
    global FITS,ACTORS,JOBS
    FITS=fits;ACTORS=create_actors(weights);JOBS=jobs

def run(c,job):
    name,mode,seed,level=job
    e=b.Task([c],FITS,None,capture=True)
    gate=Gate(mode,ACTORS.get(seed),level)
    score=b.r60.score(e,c,gate)
    tr=e.trace
    assert len(tr)==len(gate.gains) and len(tr)>0
    dt=np.asarray([x['dt'] for x in tr],float)
    u=np.asarray([x['u'] for x in tr],float)
    d=np.asarray([x['dob'] for x in tr],float)
    base=np.clip(np.asarray([x['base'] for x in tr],float),-b.LIM,b.LIM)
    dob=np.clip((base+d)/b.LIM,-1.,1.)*b.LIM
    assert np.all(abs(u)<=b.LIM+1e-12)
    residual=u-dob
    np.testing.assert_allclose(residual,np.asarray([x['increment'] for x in tr]),atol=5e-14,rtol=0.)
    g=np.asarray(gate.gains)
    assert np.all(residual[g==0.]==0.)
    signal=np.asarray(gate.signals)
    torque_effort=(dt[:,None]*u**2).sum(axis=0)
    near=np.mean(abs(u)>=.99*b.LIM,axis=0)
    residual_energy=(dt[:,None]*residual**2).sum(axis=0)
    score.update(arm=name,mode=mode,seed=seed,setting_deg_or_gain=level,case_id=c['id'],plant=c['plant'],
        pair=c['pair'],noise=c['noise'],tier=c['tier'],route=c['route']['family'],residual_energy=residual_energy.tolist(),
        residual_energy_total=float(sum(residual_energy)),motor_effort=torque_effort.tolist(),
        near_motor=near.tolist(),gate_mean=float(g.mean()),nonzero_duty=float((g>0.).mean()),full_duty=float((g==1.).mean()),
        signal_mean_deg=float(signal.mean()),signal_peak_deg=float(signal.max()))
    trace=np.c_[[x['t'] for x in tr],np.asarray([x['q'] for x in tr]),np.asarray([x['z'] for x in tr]),
        u,dob,g,signal,dt]
    assert trace.shape==(len(tr),len(COLUMNS))
    # NaN padding only after termination; scores preserve measured lengths.
    arr=np.full((200,len(COLUMNS)),np.nan,np.float64);arr[:len(tr)]=trace
    return score,arr

def run_case(c):
    return [run(c,j) for j in JOBS]

def schema(phase):
    if phase=='cal':
        return [('dob','off',0,0.)]+[(f'on-{s}','on',s,1.) for s in SEEDS]+[
               (f'gate-{t:.2f}-{s}','gate',s,t) for t in THRESHOLDS for s in SEEDS]
    lock=assert_open_lock()
    a=lock['threshold_deg']
    return [('dob','off',0,0.)]+[(f'on-{s}','on',s,1.) for s in SEEDS]+[
        (f'gate-{a:.2f}-{s}','gate',s,a) for s in SEEDS]+[
        (f'static-{s}','static',s,lock['static_gain'][str(s)]) for s in SEEDS]

def block(phase,n,jobs_count):
    l=lock_manifest()
    rows=prior.load(D/f'{phase}-cases.json')
    fits=prior.load(D/f'{phase}-fits.json')
    # Fixed interleaving: by cross product stratum to spread timing and uncertainty over shards.
    rows=sorted(rows,key=lambda c:(c['plant'],c['noise'],c['tier'],c['route']['family']))
    assert 0<=n<4 and len(rows)==len(fits)==64
    sub=rows[n::4]
    assert len(sub)==16
    jobs=schema(phase)
    assert len(jobs)==(ARMS if phase=='cal' else 16)
    p=P/f'R77A-{phase}-block-{n}.zip'
    if p.exists():raise RuntimeError('Block already archived; restore instead of repeating.')
    out=[];traces=[]
    print('START',phase,n,len(sub),len(jobs),flush=True)
    ctx=mp.get_context('fork')
    with ProcessPoolExecutor(max_workers=jobs_count,mp_context=ctx,initializer=set_context,initargs=(l['weights'],fits,jobs)) as pool:
        for i,x in enumerate(pool.map(run_case,sub,chunksize=1),1):
            for r,t in x:out.append(r);traces.append(t)
            if i%4==0:print('DONE',phase,n,i,'/',len(sub),flush=True)
    assert len(out)==len(traces)==16*len(jobs)
    assert len({(r['arm'],r['case_id']) for r in out})==len(out)
    j=D/f'{phase}-{n}.json'
    f=D/f'{phase}-{n}-traces.npz'
    atom_json(j,{'phase':phase,'block':n,'trace_columns':COLUMNS,'score_rows':out})
    np.savez_compressed(f,steps=np.stack(traces),case_ids=np.asarray([r['case_id'] for r in out]),
                        arms=np.asarray([r['arm'] for r in out]))
    gz_bundle(p,[(j,'run/'+j.name),(f,'run/'+f.name),(D/'frozen.json','run/frozen.json')])

def collect(phase):
    rows=[]
    for i in range(4):rows+=prior.load(D/f'{phase}-{i}.json')['score_rows']
    expected=ARMS if phase=='cal' else 16
    assert len(rows)==64*expected and len({(r['arm'],r['case_id']) for r in rows})==len(rows)
    return rows

def select_rows(rows,plant=None,tier=None):
    if tier=='changed':return [r for r in rows if not r['plant'].startswith('sham')]
    if plant:return [r for r in rows if r['plant']==plant]
    if tier:return [r for r in rows if r['tier']==tier and not r['plant'].startswith('sham')]
    return rows

def summarize(rows):
    return {'n':len(rows),'complete':sum(r['complete'] for r in rows),
        'late':np.mean([r['late'] or [20.,20.] for r in rows],axis=0).tolist(),
        'full':np.mean([r['rmse'] or [20.,20.] for r in rows],axis=0).tolist(),
        'motor_effort':np.mean([r['motor_effort'] for r in rows],axis=0).tolist(),
        'residual_energy':float(np.mean([r['residual_energy_total'] for r in rows])),
        'sustained':float(np.mean([r['sustained'] for r in rows])),
        'finish':float(np.mean([r['finish_band'] for r in rows])),
        'nonzero_duty':float(np.mean([r['nonzero_duty'] for r in rows])),
        'near_motor':np.mean([r['near_motor'] for r in rows],axis=0).tolist()}

def group_stats(rows):
    return {k:summarize(select_rows(rows,plant=k) if k.startswith('sham') else select_rows(rows,tier=k))
            for k in ('sham0','shamL','rest','moving','changed','all') if k!='all'}|{'all':summarize(rows)}

def evaluate(arms,a,s):
    A=arms[a];B=arms['dob'];C=arms[f'on-{s}']
    safety={}
    for k in ('sham0','shamL'):
        for j in (0,1):
            for w in ('late','full'):
                safety[f'{k}-{w}-J{j+1}']=A[k][w][j]-B[k][w][j]<=.10
    for k in ('rest','moving'):
        safety[k+'-late-J1']=A[k]['late'][0]-B[k]['late'][0]<=.10
        safety[k+'-sustained']=A[k]['sustained']>=.75
        safety[k+'-finish']=A[k]['finish']>=.75
    for k in ('rest','moving','sham0','shamL'):
        safety[k+'-motor-effort']=sum(A[k]['motor_effort'])<=1.05*sum(B[k]['motor_effort'])
    safety['complete']=A['all']['complete']==A['all']['n']
    base=B['changed']['late'][1]
    elbow_delta=base-A['changed']['late'][1]
    always_delta=base-C['changed']['late'][1]
    need=max(.025,.05*base,.50*max(0.,always_delta))
    return {'seed':s,'changed_elbow_dob_deg':base,'changed_elbow_gate_deg':A['changed']['late'][1],
      'changed_elbow_always_deg':C['changed']['late'][1],'elbow_gain_deg':elbow_delta,
      'always_on_elbow_gain_deg':always_delta,'required_gain_deg':need,'elbow_pass':elbow_delta>=need,
      'safety_pass':all(safety.values()),'failed_safety':[k for k,v in safety.items() if not v],
      'pass':all(safety.values()) and elbow_delta>=need}

def summarize_arms(rows):
    return {a:group_stats([r for r in rows if r['arm']==a]) for a in sorted({r['arm'] for r in rows})}

def choose():
    lock_manifest()
    assert not (D/'test-fits.json').exists()
    p=D/'selection.json'
    if p.exists():raise RuntimeError('Selection is immutable; restore it.')
    arms=summarize_arms(collect('cal'))
    candidates=[]
    for t in THRESHOLDS:
        a=[evaluate(arms,f'gate-{t:.2f}-{s}',s) for s in SEEDS]
        candidates.append({'threshold_deg':t,'per_seed':a,'pass_seeds':sum(x['pass'] for x in a),
            'safety_seeds':sum(x['safety_pass'] for x in a),'elbow_seeds':sum(x['elbow_pass'] for x in a),
            'median_elbow_gain_deg':float(np.median([x['elbow_gain_deg'] for x in a])),'eligible':all(x['pass'] for x in a)})
    ok=[q for q in candidates if q['eligible']]
    best=max(ok,key=lambda t:(t['median_elbow_gain_deg'],t['threshold_deg'])) if ok else None
    atom_json(p,{'selected':best,'candidates':candidates,
        'diagnostic_threshold_deg':.40 if best is None else best['threshold_deg'],
        'run_holdout':bool(ok),'calibration_only':True})
    atom_json(D/'cal-groups.json',arms)
    print('SELECT',[(c['threshold_deg'],c['pass_seeds'],c['safety_seeds'],c['elbow_seeds'],c['median_elbow_gain_deg']) for c in candidates],flush=True)

def static_run(task):
    s,target,upper,allcases=task
    assert target>=0 and upper>=0
    curve={0.:(0.,None),1.:(upper,None)}
    def go(a):
        if a in curve:return
        rr=[run(c,(f'static-{s}','static',s,a))[0] for c in allcases]
        curve[a]=(float(np.mean([v['residual_energy_total'] for v in rr])),rr)
    def rel(en):return abs(en-target)/max(target,1e-8)
    if 1e-8<target<upper:
        first=float(np.clip(np.sqrt(target/upper),.005,.995))
        go(first)
        # Interpolation only for dose match, never tune to error. Closed-loop energy can be nonmonotone.
        for _ in range(4):
            if min(rel(v[0]) for v in curve.values())<=MAX_BUDGET_GAP:break
            opts=sorted(curve)
            crossing=[(l,h) for l,h in zip(opts,opts[1:]) if (curve[l][0]-target)*(curve[h][0]-target)<0]
            if not crossing:break
            l,h=min(crossing,key=lambda p:p[1]-p[0])
            a=float(np.clip(l+(h-l)*(target-curve[l][0])/(curve[h][0]-curve[l][0]),l+.15*(h-l),h-.15*(h-l)))
            go(a)
    alpha=min(curve,key=lambda a:(rel(curve[a][0]),a))
    en,chosen=curve[alpha]
    return {'seed':s,'gain':alpha,'target_energy':target,'matched_energy':en,'relative_gap':rel(en),
       'budget_match':rel(en)<=MAX_BUDGET_GAP and target>1e-8,
       'grid_including_known_endpoints':[{ 'gain':a,'energy':curve[a][0]} for a in sorted(curve)],'raw_scores':chosen}

def static_fit(jobs_count):
    l=lock_manifest()
    sel=prior.load(D/'selection.json')
    arms=prior.load(D/'cal-groups.json')
    allcases=prior.load(D/'cal-cases.json')
    fits=prior.load(D/'cal-fits.json')
    t=sel['diagnostic_threshold_deg']
    tasks=[(s,arms[f'gate-{t:.2f}-{s}']['all']['residual_energy'],arms[f'on-{s}']['all']['residual_energy'],allcases) for s in SEEDS]
    todo=[j for j in tasks if not (D/f'static-{j[0]}.json').exists()]
    if todo:
        with ProcessPoolExecutor(max_workers=jobs_count,mp_context=mp.get_context('fork'),initializer=set_context,initargs=(l['weights'],fits,[])) as pool:
            for x in pool.map(static_run,todo,chunksize=1):
                atom_json(D/f"static-{x['seed']}.json",x)
                print('STATIC',x['seed'],x['gain'],x['relative_gap'],x['budget_match'],flush=True)
    rows=[prior.load(D/f'static-{s}.json') for s in SEEDS]
    for x in rows:
        a=x['raw_scores']
        if a is None:
            v='dob' if x['gain']==0. else f"on-{x['seed']}"
            x['groups']=arms[v]
        else:
            assert len(a)==64
            x['groups']=group_stats(a)
        del x['raw_scores']
    atom_json(D/'static-summary.json',{'threshold_deg':t,'calibration_only':True,'per_seed':rows})
    gz_bundle(P/'R77A-selection-audit.zip',[(f,'run/'+f.name) for f in (D/'selection.json',D/'cal-groups.json',D/'static-summary.json',*sorted(D.glob('static-7*.json')))])

def lock_test():
    sel=prior.load(D/'selection.json')
    if not sel['run_holdout']:raise RuntimeError('Pre-gates failed: test remains unopened.')
    lock_manifest()
    assert not (D/'test-fits.json').exists()
    p=D/'test-locked.json'; assert not p.exists()
    d=prior.load(D/'static-summary.json')
    atom_json(p,{'threshold_deg':sel['selected']['threshold_deg'],'static_gain':{str(x['seed']):x['gain'] for x in d['per_seed']},
       'frozen_sha':digest(D/'frozen.json'),'selection_sha':digest(D/'selection.json'),'static_sha':digest(D/'static-summary.json'),
       'test_cases_sha':digest(D/'test-cases.json'),'calibration_gate_eligible':True})
    gz_bundle(P/'R77A-test-locked.zip',[(f,'run/'+f.name) for f in (p,D/'selection.json',D/'frozen.json',D/'test-cases.json',D/'static-summary.json')])

def assert_open_lock():
    p=D/'test-locked.json'
    if not p.exists():raise RuntimeError('Test cannot run until the calibration-only lock is verified and durably archived.')
    l=prior.load(p)
    assert l['calibration_gate_eligible'] and l['frozen_sha']==digest(D/'frozen.json')
    assert l['selection_sha']==digest(D/'selection.json') and l['static_sha']==digest(D/'static-summary.json')
    assert l['test_cases_sha']==digest(D/'test-cases.json')
    return l

def main():
    t=argparse.ArgumentParser()
    t.add_argument('stage',choices=('freeze','prepare-cal','preflight','cal','choose','static','lock-test','prepare-test','test'))
    t.add_argument('--block',type=int)
    t.add_argument('--workers',type=int,default=5)
    a=t.parse_args()
    if a.stage=='freeze':freeze()
    if a.stage=='prepare-cal':prepare('cal')
    if a.stage=='preflight':preflight()
    if a.stage in ('cal','test'):block(a.stage,a.block,a.workers)
    if a.stage=='choose':choose()
    if a.stage=='static':static_fit(a.workers)
    if a.stage=='lock-test':lock_test()
    if a.stage=='prepare-test':prepare('test')

if __name__=='__main__':main()
