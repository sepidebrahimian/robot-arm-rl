"""R77b runner, frozen before any probe labels and scoring."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[v]='1'
import argparse
from collections import Counter,deque
from concurrent.futures import ProcessPoolExecutor
from copy import copy,deepcopy
from dataclasses import fields
import importlib.util
import inspect
import json
import multiprocessing as mp
from pathlib import Path
import textwrap

P=Path(__file__).resolve().parent
W=P.parent
D=P/'run'
Apath=W/'r77a'/'experiment.py'
spec=importlib.util.spec_from_file_location('r77a_experiment',Apath)
a=importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
b=a.b
np=a.np
SEEDS=a.SEEDS
load=a.prior.load
save=a.atom_json
sha=a.digest
bundle=a.gz_bundle
UPSTREAM_SHA='a99b0fecc1eaa36fe8c712b7d80deb119333d1c4a939c6619d8f93823079dcb9'
BASE_ARCH=W/'r77a'/'R77A-protocol-frozen.zip'
INCUMBENT=.20
DIAG=.005
CRIT=.005
SC_SAMPLE=tuple(range(7,188,10))
NWORK=6

from model_utility import Frame,HORIZON,MARGINS,PROBE_GAIN,READY,WIDTH,predict,sign_fixture,strength

COLUMNS=('time_s','q_error1_rad','q_error2_rad','q1_rad','q2_rad','dq1_rad_s','dq2_rad_s',
         'motor1_Nm','motor2_Nm','dob1_same_state_Nm','dob2_same_state_Nm','gate',
         'incumbent_measured_signal_deg','utility_deg','candidate_beta_rad_s2','applied_beta_rad_s2','dt_s')
BASE_FIELDS=('k','t','u','raw','z','q','post','integral_before','integral_after','base','actual',
             'q_meas','z_pre','obs_i','est_i','est_u','observed_missing')
assert len(SC_SAMPLE)==19 and SC_SAMPLE[-1]+HORIZON<200
assert np.array_equal(b.LIM,[20.,8.]) and np.array_equal(b.CAP,[1.2,.60])

def fresh(phase):
    newseeds={'probe':(77118619,77116817,77114611),'cal':(77228619,77226817,77224611),
              'test':(77338619,77336817,77334611)}
    cseed,tseed,rseed=newseeds[phase]
    src=textwrap.dedent(inspect.getsource(b.cases))
    assert src.count('713621')==1
    ctx=dict(vars(b))
    exec(src.replace('713621',str(cseed)),ctx)
    records=ctx['cases']('test')
    tape_rng=np.random.default_rng(tseed)
    route_rng=np.random.default_rng(rseed)
    routes={};tapes={}
    for c in records:
        i=int(c['route']['family'][-1])
        if i not in routes:
            rt=deepcopy(c['route'])
            rt['family']=f'r77b-{phase}-{i}'
            rt['anchor']=(np.asarray(rt['anchor'])+route_rng.uniform(-1.35,1.35,2)).tolist()
            dh=float(route_rng.uniform(-.027,.027))
            for stage in (rt,rt['blend']):
                stage['amp']=(np.asarray(stage['amp'])*route_rng.uniform(.93,1.07,(3,2))).tolist()
                stage['hold']+=dh;stage['duration']=4-stage['hold']
            routes[i]=rt
        c['route']=routes[i]
        p=c['pair'].replace('test-',phase+'-',1)
        if p not in tapes:
            tapes[p]=tuple(map(int,tape_rng.integers(10**8,2*10**9,2)))
        c['cal_seed'],c['test_seed']=tapes[p]
        c['pair']='r77b-'+p;c['id']='r77b-'+c['tier']+'-'+p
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
    t,r=a.signature(rows)
    # Verify the full physical draw, not just filenames or seed values.
    def key(c):return json.dumps([c[k] for k in ('nuisance','before','after','fr_after','start_offset')],sort_keys=True)
    return t,r,{key(c) for c in rows}

def freeze():
    D.mkdir(exist_ok=True)
    if (D/'frozen.json').exists():raise RuntimeError('Already frozen.')
    assert sha(BASE_ARCH)==UPSTREAM_SHA
    historical={k:load(W/k/'run'/'lock.json')['splits'] for k in ('r70','r71')}
    for k in ('r76a','r76b','r77a'):
        historical[k]={n:load(W/k/'run'/f'{n}-cases.json') for n in (('cal','test') if k=='r77a' else ('train','val','test'))}
    old=[signature(r) for s in historical.values() for r in s.values()]
    phases={x:fresh(x) for x in ('probe','cal','test')}
    checks={x:signature(v) for x,v in phases.items()}
    for x,s in checks.items():
        others=old+[v for y,v in checks.items() if y!=x]
        assert all(not(l&h) for t in others for l,h in zip(s,t)),x
    for x,v in phases.items():save(D/f'{x}-cases.json',v)
    save(D/'split-audit.json',{'cases_each':64,'timing_paired_groups_each':32,'seed_tapes_each':64,
        'numeric_routes_each':2,'historical_studies':sorted(historical),'historical_splits':len(old),
        'no_overlap_numeric_routes_draws_tapes':True,'holdout_open':False})
    weights=a.lock_manifest()['weights']
    files=[P/x for x in ('PROTOCOL.md','REPLAY.md','model_utility.py','experiment.py','audit_report.py','requirements.txt')]
    files += [D/x for x in ('probe-cases.json','cal-cases.json','test-cases.json','split-audit.json')]
    save(D/'frozen.json',{'files':{str(f.relative_to(P)):sha(f) for f in files},'weights':weights,
         'upstream_archive_sha':UPSTREAM_SHA,'upstream_manifest_sha':sha(W/'r77a'/'run'/'frozen.json'),
         'horizon_steps':HORIZON,'probe_gain':PROBE_GAIN,'margins_deg':MARGINS,'ramp_width_deg':WIDTH,
         'clear_label_threshold_deg':CRIT,'sample_steps':SC_SAMPLE,'fixed_incumbent_deg':INCUMBENT,
         'training':False,'created_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()})
    bundle(P/'R77B-protocol-frozen.zip',[(f,'work/r77b/'+str(f.relative_to(P))) for f in [*files,D/'frozen.json']]
           +[(BASE_ARCH,'base/R77A-protocol-frozen.zip')])

def frozen():
    L=load(D/'frozen.json')
    for f,h in L['files'].items():assert sha(P/f)==h,f
    assert L['weights']==a.lock_manifest()['weights'] and L['upstream_archive_sha']==sha(BASE_ARCH)
    assert L['upstream_manifest_sha']==sha(W/'r77a'/'run'/'frozen.json')
    return L

def prepare(phase):
    frozen()
    if phase=='test':open_lock()
    if (D/f'{phase}-fits.json').exists():return
    rows=load(D/f'{phase}-cases.json');by={};fits={}
    for c in rows:
        k=c['pair']
        if k not in by:by[k]=b.r55.calibrate([c])[c['id']]
        fits[c['id']]=by[k]
    assert len(fits)==64 and len(by)==32 and all(v['complete'] for v in fits.values())
    save(D/f'{phase}-fits.json',fits)
    print('FITS',phase,len(fits),sha(D/f'{phase}-fits.json'),flush=True)

def frame(e):
    # This is the entire feature boundary. Estimator inputs are identical to the existing DOB.
    q,dq,ddq=e.ref.at(e.e.time_s)
    y=e.ys[e.k]
    M,C,G,B=b.r65.model_terms(y[:2],y[2:],e.s.physical())
    t=np.clip((e.anchor+e.dob)/b.LIM,-1.,1.)*b.LIM
    return Frame(tuple(q-y[:2]),tuple(dq-y[2:]),tuple(ddq),(M[0,0],M[0,1],M[1,1]),
                 tuple(C+G+B),tuple(e.innovation),tuple(e.dob_req),tuple(t),float(e.ctl.kp),float(e.ctl.kd))

class Gate:
    def __init__(self,mode,model,level):
        self.mode,self.model,self.level=mode,model,level
        self.win=deque(maxlen=5)
        self.old=None if mode=='utility' else a.Gate({
            'dob':'off','on':'on','inc':'gate','half':'static','static':'static'}[mode],model,level)
        self.gains=[];self.signals=[];self.utilities=[];self.candidates=[]
    def __call__(self,o,e):
        if self.old is not None:
            action=self.old(o,e)
            g=self.old.gains[-1];s=self.old.signals[-1];u=β=np.nan
        else:
            assert e.project is None
            self.win.append(abs(e.ep)*180/np.pi)
            s=sum(self.win)/len(self.win)
            u=β=np.nan;g=0.;action=(0.,)
            if len(e.us)>=READY:
                F=frame(e)
                action=e.projected(o,self.model)
                v,beta=e.project
                β=float(np.clip(beta,e.bl,e.bh))
                u=predict(F,β);assert np.isfinite(u)
                g=strength(u,self.level)
                e.project=(v,β*g) if g>0. else None
        self.gains.append(g);self.signals.append(s);self.utilities.append(u);self.candidates.append(β)
        return action

def fork_oracle(e):
    # OFFLINE ONLY. Simulator truth deliberately restricted to counterfactual labels.
    x=copy(e);x.e=copy(e.e);x.e._z=e.e.state
    x.ys=list(e.ys);x.us=list(e.us)
    # Predictor uses only frame() above, never any of these copies.
    x.s=deepcopy(e.s);x.ctl=copy(e.ctl);x.trace=[]
    return x

def pulse_label(e,p=None):
    child=fork_oracle(e)
    child.project=p
    errs=[]
    for i in range(HORIZON):
        _,_,done,stop,_=child.step((0.,))
        errs.append(float(child.trace[-1]['q'][1])*180./np.pi)
        if done or stop:break
    return errs

def preflight():
    manifest=frozen()
    C=load(D/'probe-cases.json');F=load(D/'probe-fits.json')
    ss=[('sham0','rest','mild'),('shamL','moving','stress'),('tipUp','moving','mild'),('bothDown','rest','stress')]
    fixture=[next(c for c in C if (c['plant'],c['tier'],c['noise'])==k) for k in ss]
    mdl=a.create_actors(manifest['weights'])[SEEDS[0]]
    nzero=non=nb=oracle=0
    for c in fixture:
        orig=b.r65.Task([c],F,capture=True);orig.mode='dob'
        e=b.Task([c],F,None,capture=True);f=b.Task([c],F,None,capture=True)
        gate=Gate('utility',mdl,1000.)
        r=b.r60.score(e,c,gate);q=b.r60.score(orig,c,b.r55.zero)
        assert r==q and e.ev==orig.ev and e.k==200 and orig.k==200
        assert all(all(x[k]==y[k] for k in BASE_FIELDS) for x,y in zip(e.trace,orig.trace))
        assert all(z['increment']==[0.,0.] for z in e.trace)
        assert b.r60.score(e,c,Gate('on',mdl,1.))==b.r60.score(f,c,lambda o,e:e.projected(o,mdl))
        assert e.trace==f.trace and e.k==200
        assert b.r60.score(e,c,Gate('inc',mdl,.20))==b.r60.score(f,c,a.Gate('gate',mdl,.20))
        assert e.trace==f.trace and e.k==200
        nzero+=200;non+=200
        cut=8 # Before earliest event, after the predictor can turn on.
        # Alter unarrived sensor noise and all future event metadata; no effect on a common observed prefix.
        c2=deepcopy(c);c2.update(after=.51,event_step=194,fr_after=[.090,.090])
        h=b.Task([c],F,None,capture=True);hh=b.Task([c2],F,None,capture=True)
        y,_=h.reset(options={'case':c});yy,_=hh.reset(options={'case':c2})
        hh.n=hh.n.copy();hh.n[cut+1:]+=.03
        pol=Gate('utility',mdl,.005);sy=Gate('utility',mdl,.005)
        for k in range(cut+1):
            yy0=pol(y,h);yy1=sy(yy,hh)
            assert yy0==yy1 and h.project==hh.project
            x0,x1=pol.utilities[-1],sy.utilities[-1]
            assert x0==x1 or np.isnan(x0) and np.isnan(x1)
            assert pol.gains[-1]==sy.gains[-1]
            y,_,_,_,_=h.step(yy0);yy,_,_,_,_=hh.step(yy1)
        nb+=cut+1
        z=h.e.state.copy();mem=len(h.ys);horizon=pulse_label(h)
        assert np.array_equal(h.e.state,z) and len(h.ys)==mem and h.project is None
        actual=[]
        for k in range(HORIZON):
            _,_,_,_,_=h.step((0.,));actual.append(float(h.trace[-1]['q'][1])*180./np.pi)
        assert actual==horizon
        oracle+=HORIZON
    assert not (D/'test-fits.json').exists()
    save(D/'preflight.json',{'forced_abstain_exact_DOB_steps':nzero,'always_on_exact_R71_steps':non,
         'incumbent_exact_R77a_steps':non,'suffix_perturbation_case_count':len(fixture),'prefix_steps_equal':nb,
         'offline_zero_branch_exact_simulator_steps':oracle,'synthetic_sign_reversal':sign_fixture(),
         'holdout_unopened':True,'feature_frame':[f.name for f in fields(Frame)]})
    bundle(P/'R77B-preflight.zip',[(D/x,'run/'+x) for x in ('preflight.json','frozen.json','probe-fits.json')])
    print('PREFLIGHT',load(D/'preflight.json'),flush=True)

FITS={};ACTORS={};JOBS=[]
def context(weights,fits,jobs):
    global FITS,ACTORS,JOBS
    FITS=fits;ACTORS=a.create_actors(weights);JOBS=jobs

def meta(c):
    return {'case_id':c['id'],'plant':c['plant'],'pair':c['pair'],'noise':c['noise'],'tier':c['tier'],
            'route':c['route']['family'],'event_step_offline_only':c['event_step']}

def oracle(c):
    src=b.Task([c],FITS,None,capture=True)
    o,_=src.reset(options={'case':c})
    hist=deque(maxlen=5);out=[]
    for k in range(200):
        hist.append(abs(src.ep)*180/np.pi)
        if k in SC_SAMPLE:
            assert src.project is None and src.k==k and len(src.us)>=READY
            f=frame(src);e0=pulse_label(src)
            base=float(np.sqrt(np.mean(np.square(e0))))
            for s in SEEDS:
                src.projected(o,ACTORS[s])
                v,betaraw=src.project
                src.project=None
                beta=float(np.clip(betaraw,src.bl,src.bh))
                e1=pulse_label(src,(v,PROBE_GAIN*beta))
                valid=len(e0)==len(e1)==HORIZON
                if beta==0.:assert e0==e1
                pu=predict(f,beta)
                assert np.isfinite(pu)
                out.append(meta(c)|{'seed':s,'source_k':k,'candidate_beta':beta,
                    'causal_utility_deg':float(pu),'measured_abs_trailing_deg':float(sum(hist)/len(hist)),
                    'true_utility_deg':base-float(np.sqrt(np.mean(np.square(e1)))) if valid else None,
                    'valid':valid,'true_zero_path_deg':e0,'true_pulse_path_deg':e1})
        o,_,term,trunc,_=src.step((0.,))
        if term or trunc:break
    assert src.k==200 and len(out)==len(SC_SAMPLE)*len(SEEDS)
    return out,src.k

def simulate(c,job,trace=True):
    name,mode,seed,level=job
    e=b.Task([c],FITS,None,capture=True)
    g=Gate(mode,ACTORS.get(seed),level)
    row=b.r60.score(e,c,g);T=e.trace
    assert len(T)==len(g.gains)>0
    dt=np.asarray([x['dt'] for x in T])
    u=np.asarray([x['u'] for x in T])
    d=np.asarray([x['dob'] for x in T])
    base=np.clip(np.asarray([x['base'] for x in T]),-b.LIM,b.LIM)
    dob=np.clip((base+d)/b.LIM,-1.,1.)*b.LIM
    gain=np.asarray(g.gains)
    inc=u-dob
    beta=np.asarray([x['beta'] for x in T]);candidate=np.asarray(g.candidates)
    assert np.all(abs(u)<=b.LIM+1e-12)
    np.testing.assert_allclose(inc,np.asarray([x['increment'] for x in T]),atol=5e-14,rtol=0.)
    assert np.all(inc[gain==0.]==0.) and np.all(beta[gain==0.]==0.)
    if mode=='utility':
        val=np.asarray(g.utilities)
        assert np.all((0.<=gain)&(gain<=PROBE_GAIN)) and np.all(gain[:READY]==0.)
        assert np.all(np.isnan(val[:READY])) and np.all(np.isfinite(val[READY:]))
        assert np.all((val[READY:]>level)==(gain[READY:]>0.))
        np.testing.assert_array_equal(beta[READY:],candidate[READY:]*gain[READY:])
    eff=np.sum(dt[:,None]*u**2,axis=0);energy=np.sum(dt[:,None]*inc**2,axis=0)
    row.update(meta(c),arm=name,mode=mode,seed=seed,setting=level,motor_effort=eff.tolist(),
        residual_energy=energy.tolist(),residual_energy_total=float(sum(energy)),
        near_motor=np.mean(abs(u)>=.99*b.LIM,axis=0).tolist(),nonzero_duty=float(np.mean(gain>0.)),
        gate_mean=float(np.mean(gain)),gate_full_duty=float(np.mean(gain==(PROBE_GAIN if mode=='utility' else 1.))))
    if not trace:return row
    arr=np.c_[[x['t'] for x in T],np.asarray([x['q'] for x in T]),np.asarray([x['z'] for x in T]),
          u,dob,gain,g.signals,g.utilities,candidate,beta,dt]
    assert arr.shape==(len(T),len(COLUMNS))
    full=np.full((200,len(COLUMNS)),np.nan);full[:len(T)]=arr
    return row,full

def run_case(c):
    return [simulate(c,j) for j in JOBS]

def schema(phase):
    s=[('dob','dob',0,0.)]
    for k in SEEDS:
        s.extend([(f'on-{k}','on',k,1.),(f'half-{k}','half',k,PROBE_GAIN),(f'inc-{k}','inc',k,INCUMBENT)])
    if phase=='cal':
        s.extend((f'u-{m:.3f}-{k}','utility',k,m) for m in MARGINS for k in SEEDS)
    else:
        L=open_lock()
        s.extend((f"u-{L['margin_deg']:.3f}-{k}",'utility',k,L['margin_deg']) for k in SEEDS)
        s.extend((f'static-{k}','static',k,L['gain'][str(k)]) for k in SEEDS)
    return s

def block(phase,n,jobs_count):
    l=frozen()
    if phase=='test':open_lock()
    rows=load(D/f'{phase}-cases.json')
    fits=load(D/f'{phase}-fits.json')
    C=sorted(rows,key=lambda c:(c['plant'],c['noise'],c['tier'],c['route']['family']))[n::4]
    assert 0<=n<4 and len(C)==16 and len(fits)==64
    p=P/f'R77B-{phase}-block-{n}.zip'
    if p.exists():raise RuntimeError('Block already archived.')
    jobs=[] if phase=='probe' else schema(phase);label=phase=='probe'
    count=len(SEEDS)*len(SC_SAMPLE) if label else len(jobs)
    out=[];traces=[];decisions=0
    print('START',phase,n,len(C),count,flush=True)
    with ProcessPoolExecutor(max_workers=jobs_count,mp_context=mp.get_context('fork'),
                            initializer=context,initargs=(l['weights'],fits,jobs)) as pool:
        for i,x in enumerate(pool.map(oracle if label else run_case,C,chunksize=1),1):
            if label:
                batch,src=x;out.extend(batch)
                decisions+=src+sum(len(v['true_pulse_path_deg']) for v in batch)+sum(
                      len(v['true_zero_path_deg']) for v in batch if v['seed']==SEEDS[0])
            else:
                for r,z in x:out.append(r);traces.append(z);decisions+=r['steps']
            if i%4==0:print('DONE',phase,n,i,'/',len(C),'physical steps',decisions,flush=True)
    assert len(out)==len(C)*count
    if label:
        assert len({(r['seed'],r['case_id'],r['source_k']) for r in out})==len(out)
        tail=[(D/f'{phase}-fits.json',f'run/{phase}-fits.json')]
    else:
        assert len({(r['arm'],r['case_id']) for r in out})==len(out)
        f=D/f'{phase}-{n}-traces.npz'
        np.savez_compressed(f,steps=np.stack(traces),case_ids=np.asarray([r['case_id'] for r in out]),
                            arms=np.asarray([r['arm'] for r in out]))
        tail=[(f,'run/'+f.name),(D/f'{phase}-fits.json',f'run/{phase}-fits.json')]
        if phase=='test':tail.append((D/'test-lock.json','run/test-lock.json'))
    j=D/f'{phase}-{n}.json'
    save(j,{'phase':phase,'block':n,'trace_columns':COLUMNS if not label else None,'rows':out,
            'physical_decisions_including_probe_source_and_paired_branches':decisions})
    bundle(p,[(j,'run/'+j.name),(D/'frozen.json','run/frozen.json'),*tail])

def collected(phase):
    blocks=[load(D/f'{phase}-{i}.json') for i in range(4)]
    rs=[r for B in blocks for r in B['rows']]
    assert len({r['case_id'] for r in rs})==64
    if phase=='probe':
        assert len(rs)==64*len(SEEDS)*len(SC_SAMPLE)
    else:assert len(rs)==64*len(schema(phase))
    return rs,sum(B['physical_decisions_including_probe_source_and_paired_branches'] for B in blocks)

def falsify():
    frozen()
    assert not (D/'test-fits.json').exists() and not (D/'test-lock.json').exists()
    rs,N=collected('probe')
    rows=[]
    for s in SEEDS:
        v=[r for r in rs if r['seed']==s and r['valid']]
        pos=[r for r in v if r['true_utility_deg']>CRIT]
        neg=[r for r in v if r['true_utility_deg']<-CRIT]
        accepted=[r for r in v if r['causal_utility_deg']>0.]
        k=len(accepted)
        magnitude=sorted(v,key=lambda r:(-r['measured_abs_trailing_deg'],r['case_id'],r['source_k']))[:k]
        avg=lambda arr:float(np.mean(arr)) if len(arr) else None
        p=avg([r['true_utility_deg']>CRIT for r in accepted])
        q=avg([r['true_utility_deg']>CRIT for r in magnitude])
        accuracy=(avg([r['causal_utility_deg']>0. for r in pos])+avg([r['causal_utility_deg']<=0. for r in neg]))/2. if pos and neg else None
        mu=avg([r['true_utility_deg'] for r in accepted])
        row=dict(seed=s,labels=len(v),help_class=len(pos),harm_class=len(neg),admitted=k,
                 sign_balanced_accuracy=accuracy,positive_precision=p,abs_error_precision_at_matched_coverage=q,
                 precision_lift=p-q if p is not None else None,positive_mean_true_deg=mu,by_plant={})
        for plant in b.TYPES:
            sub=[r for r in v if r['plant']==plant]
            sr=[r for r in sub if r['causal_utility_deg']>0.]
            row['by_plant'][plant]=dict(n=len(sub),admitted=len(sr),true_gain_when_admitted_deg=
                  avg([r['true_utility_deg'] for r in sr]),positive_beta_fraction=avg([r['candidate_beta']>0. for r in sub]))
        row['pass']=bool(len(pos)>=25 and len(neg)>=25 and accuracy>=.55 and mu is not None and mu>0. and p-q>=.03)
        rows.append(row)
    result={'stage':'offline_probe_only','rows':rows,'all_five_pass':all(x['pass'] for x in rows),
            'clear_label_deg':CRIT,'source_and_branch_physical_decisions':N,'candidate_pairs':len(rs),
            'recorded_terminated_short_branches':sum(not r['valid'] for r in rs),'test_unopened':True}
    save(D/'probe-summary.json',result)
    bundle(P/'R77B-probe-falsifier.zip',[(D/x,'run/'+x) for x in ('probe-summary.json','frozen.json')])
    print('PROBE',[(r['seed'],r['sign_balanced_accuracy'],r['precision_lift'],r['positive_mean_true_deg'],r['pass']) for r in rows],flush=True)

def policy_score(arms,name,seed):
    r=a.evaluate(arms,name,seed)
    G=arms[name];inc=arms[f'inc-{seed}'];B=arms['dob']
    gap=G['changed']['late'][1]-inc['changed']['late'][1]
    r['incumbent_changed_difference_deg']=gap
    r['incumbent_utility_noninferiority']=gap<=.025
    r['eligibility_pass']=bool(r['pass'] and r['incumbent_utility_noninferiority'])
    for p in ('sham0','shamL'):
        r[f'{p}_elbow_add_deg']=G[p]['late'][1]-B[p]['late'][1]
        r[f'{p}_elbow_add_vs_inc_deg']=G[p]['late'][1]-inc[p]['late'][1]
    return r

def choose():
    frozen()
    assert not (D/'test-fits.json').exists() and not (D/'test-lock.json').exists()
    if (D/'selection.json').exists():raise RuntimeError('Do not overwrite selection.')
    v,N=collected('cal')
    arms=a.summarize_arms(v);cand=[]
    for m in MARGINS:
        per=[policy_score(arms,f'u-{m:.3f}-{s}',s) for s in SEEDS]
        cand.append({'margin_deg':m,'per_seed':per,'guards':sum(q['safety_pass'] for q in per),
            'benefit':sum(q['elbow_pass'] for q in per),'incumbent':sum(q['incumbent_utility_noninferiority'] for q in per),
            'passing':sum(q['eligibility_pass'] for q in per),'median_gain_deg':float(np.median([q['elbow_gain_deg'] for q in per])),
            'all_five':all(q['eligibility_pass'] for q in per)})
    ok=[q for q in cand if q['all_five']]
    sel=max(ok,key=lambda q:(q['median_gain_deg'],q['margin_deg'])) if ok else None
    data={'candidates':cand,'chosen':sel,'diagnostic_margin_deg':sel['margin_deg'] if sel else DIAG,
          'probe_all_five_pass':load(D/'probe-summary.json')['all_five_pass'],'cal_physical_decisions':N,
          'cal_completed':sum(r['complete'] for r in v),'cal_rows':len(v)}
    save(D/'cal-arms.json',arms);save(D/'selection.json',data)
    bundle(P/'R77B-cal-decision.zip',[(D/x,'run/'+x) for x in ('selection.json','cal-arms.json','probe-summary.json','frozen.json')])
    print('SELECT',[(q['margin_deg'],q['guards'],q['benefit'],q['incumbent'],q['passing'],q['median_gain_deg']) for q in cand],flush=True)

def dose_fit(desc):
    seed,target,upper,allcases=desc
    grid={0.:(0.,None),1.:(upper,None)}
    err=lambda en:abs(en-target)/max(target,1e-8)
    def compute(x):
        if x not in grid:
            v=[simulate(c,(f'static-{seed}','static',seed,x),trace=False) for c in allcases]
            grid[x]=(float(np.mean([r['residual_energy_total'] for r in v])),v)
    if 1e-8<target<upper:
        compute(float(np.clip(np.sqrt(target/upper),.005,.995)))
        for _ in range(4):
            if min(err(v[0]) for v in grid.values())<=a.MAX_BUDGET_GAP:break
            opts=sorted(grid)
            br=[(l,h) for l,h in zip(opts,opts[1:]) if (grid[l][0]-target)*(grid[h][0]-target)<0]
            if not br:break
            l,h=min(br,key=lambda p:p[1]-p[0])
            x=l+(h-l)*(target-grid[l][0])/(grid[h][0]-grid[l][0])
            compute(float(np.clip(x,l+.15*(h-l),h-.15*(h-l))))
    gain=min(grid,key=lambda x:(err(grid[x][0]),x))
    matched,rows=grid[gain]
    save(D/f'dose-{seed}.json',{'seed':seed,'gain':gain,'target':target,'actual':matched,
         'relative_gap':err(matched),'match':target>1e-8 and err(matched)<=a.MAX_BUDGET_GAP,
         'fit_trials':64*sum(0.<x<1. for x in grid),
         'evaluations':[{'gain':x,'energy':grid[x][0],'scores_not_used_in_fit':grid[x][1]} for x in sorted(grid)]})
    bundle(P/f'R77B-dose-{seed}.zip',[(D/f'dose-{seed}.json',f'run/dose-{seed}.json'),(D/'frozen.json','run/frozen.json')])
    print('DOSE',seed,gain,err(matched),flush=True)

def dose(seed):
    L=frozen()
    arms=load(D/'cal-arms.json')
    m=load(D/'selection.json')['diagnostic_margin_deg']
    tasks=[(s,arms[f'u-{m:.3f}-{s}']['all']['residual_energy'],arms[f'on-{s}']['all']['residual_energy'],load(D/'cal-cases.json'))
           for s in SEEDS if (seed is None or s==seed) and not (P/f'R77B-dose-{s}.zip').exists()]
    if tasks:
        with ProcessPoolExecutor(max_workers=min(len(tasks),5),mp_context=mp.get_context('fork'),
                                initializer=context,initargs=(L['weights'],load(D/'cal-fits.json'),[])) as pool:
            list(pool.map(dose_fit,tasks,chunksize=1))
    if not all((D/f'dose-{s}.json').exists() for s in SEEDS):return
    v=[]
    for s in SEEDS:
        q=load(D/f'dose-{s}.json')
        ch=next(t['scores_not_used_in_fit'] for t in q['evaluations'] if t['gain']==q['gain'])
        q['groups']=a.group_stats(ch) if ch is not None else arms['dob' if q['gain']==0. else f'on-{s}']
        del q['evaluations'];v.append(q)
    S=load(D/'selection.json');M=v
    out={'rows':M,'matches':sum(q['match'] for q in M),'holdout_eligible':bool(S['chosen'] and S['probe_all_five_pass']
        and all(q['match'] for q in M)),'fit_trials':sum(q['fit_trials'] for q in M),'margin_is_diagnostic':not bool(S['chosen'])}
    save(D/'dose-summary.json',out)
    bundle(P/'R77B-eligibility.zip',[(D/x,'run/'+x) for x in ('dose-summary.json','selection.json','probe-summary.json','frozen.json')])
    print('ELIGIBILITY',out['matches'],out['holdout_eligible'],flush=True)

def lock_test():
    frozen()
    S=load(D/'selection.json');Q=load(D/'dose-summary.json')
    if not Q['holdout_eligible']:raise RuntimeError('Ineligible; test must remain unused.')
    assert not (D/'test-lock.json').exists() and not (D/'test-fits.json').exists()
    files=('test-cases.json','frozen.json','probe-summary.json','selection.json','dose-summary.json')
    save(D/'test-lock.json',{'eligible':True,'hashes':{f:sha(D/f) for f in files},
        'margin_deg':S['chosen']['margin_deg'],'gain':{str(q['seed']):q['gain'] for q in Q['rows']}})
    bundle(P/'R77B-test-locked.zip',[(D/x,'run/'+x) for x in ('test-lock.json',*files)])

def open_lock():
    z=D/'test-lock.json'
    if not z.exists():raise RuntimeError('Test locked; no eligibility and durable decision recorded.')
    q=load(z)
    assert q['eligible'] and load(D/'dose-summary.json')['holdout_eligible']
    assert all(sha(D/f)==h for f,h in q['hashes'].items())
    return q

def main():
    S=argparse.ArgumentParser()
    S.add_argument('stage',choices=('freeze','prepare-probe','preflight','probe','falsify','prepare-cal',
        'cal','choose','dose','lock-test','prepare-test','test'))
    S.add_argument('--block',type=int)
    S.add_argument('--seed',type=int,choices=SEEDS)
    S.add_argument('--workers',type=int,default=NWORK)
    c=S.parse_args()
    if c.stage=='freeze':freeze()
    if c.stage.startswith('prepare-'):prepare(c.stage.removeprefix('prepare-'))
    if c.stage=='preflight':preflight()
    if c.stage in ('probe','cal','test'):block(c.stage,c.block,c.workers)
    if c.stage=='falsify':falsify()
    if c.stage=='choose':choose()
    if c.stage=='dose':dose(c.seed)
    if c.stage=='lock-test':lock_test()

if __name__=='__main__':main()
