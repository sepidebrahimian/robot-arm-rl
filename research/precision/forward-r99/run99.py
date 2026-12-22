"""Fresh immutable stages for a single total-command projection intervention; no training."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,io,json,zipfile
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import policy99 as p
from policy99 import t,a
import bank99 as b
import run_r94 as prev
P=p.P;W=p.W;D=P/'run'
LOAD=lambda x:json.loads(Path(x).read_text());SAVE=t.jsonsave;SHA=t.sha
CTX=('zero','deterministic','hard_reset')
SOURCE=('PROTOCOL.md','policy99.py','bank99.py','run99.py','analyze99.py')
S94=W/'r94/run/validation-selection.json';S96=W/'r96b/run/selection.json';A98=W/'r98/R98-final-manifest.json';A96=W/'r96b/R96b-final-manifest.json'
def atomic_json(path,obj):
    tmp=path.with_suffix('.partial');SAVE(tmp,obj);os.replace(tmp,path)
def bank(phase):return LOAD(D/f'{phase}-cases.json')
def named():return 'ddpg_'+str(LOAD(S94)['named_validation_median_seed'])
def families():return ['analytical',*['ddpg_'+k for k in LOAD(S94)['actors']]]
def role(par,L):return par+'__'+('identity' if L==p.IDENTITY else 's'+str(round(L*1000)))
def decode(k):
    if k in CTX:return None,None
    par,s=k.rsplit('__',1)
    assert par in families()
    if s=='original':return par,'original'
    L=p.IDENTITY if s=='identity' else int(s[1:])/1000
    assert L in (*p.LEVELS,p.IDENTITY)
    return par,L
def dev_roles():return [*CTX,*[role(par,L) for par in ('analytical',named()) for L in (p.IDENTITY,*p.LEVELS)]]
def test_roles():
    L=LOAD(D/'selection.json')['common_slack']
    return [*CTX,*[role(par,v) for par in families() for v in (p.IDENTITY,L)]]
def marked(name,path):
    mark=LOAD(D/f'durable-{name}.json')
    assert mark['sha256']==SHA(path) and mark['drive_id']
def freeze():
    f=D/'frozen.json';assert not f.exists()
    marked('r98',A98)
    assert LOAD(S96)['accuracy_first'] in p.b.GRID
    old=p.p.m.rc.historical()
    for name in ('r77c','r78a','r78b','r79','r80','r81','r82','r83','r84','r85','r86','r87','r88','r89','r90','r91','r92','r93','r94','r95','r96b','r97'):
        old[name]={q.stem:LOAD(q) for q in (W/name/'run').glob('*-cases.json')}
        assert old[name],name
    rc=p.p.m.rc
    history=[rc.signature(r) for i in old.values() for r in i.values()]
    B={phase:b.bank(phase) for phase in ('fixture','dev','test')}
    signatures={k:rc.signature(v[0]) for k,v in B.items()}
    for phase,x in signatures.items():
        others=history+[v for k,v in signatures.items() if k!=phase]
        assert all(not(l&h) for i in others for l,h in zip(x,i)),phase
    assert {k:len(v[0]) for k,v in B.items()}=={'fixture':112,'dev':336,'test':1008}
    for phase,(rows,qa) in B.items():SAVE(D/f'{phase}-cases.json',rows)
    SAVE(D/'split-audit.json',dict(archive_studies=sorted(old),historical_signatures=len(history),physical_tape_reference_signatures_disjoint=True,stages={k:dict(cases=len(v[0]),routeqa=v[1]) for k,v in B.items()}))
    F=dict(protocol_version='R99-R100-total-command-projection-v1',source_sha={n:SHA(P/n) for n in SOURCE},banks={k:SHA(D/f'{k}-cases.json') for k in B},split_sha=SHA(D/'split-audit.json'),frozen_r94_selection_sha=SHA(S94),frozen_r96b_selection_sha=SHA(S96),r96b_manifest_sha=SHA(A96),r98_manifest_sha=SHA(A98),algebra=p.algebra(),levels=p.LEVELS,dev_roles=dev_roles(),test_rule='same dev-selected slack across fixed analytical and five frozen actors, each identity and projection, common zero/t30/hard, no training or selection on test')
    assert len(F['dev_roles'])==13
    atomic_json(f,F)
    z=P/'R99-protocol-frozen.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as Z:
        for n in SOURCE:Z.write(P/n,n)
        for n in ('frozen.json','split-audit.json','fixture-cases.json','dev-cases.json','test-cases.json'):Z.write(D/n,'run/'+n)
    print('FROZEN',SHA(z),z.stat().st_size,flush=True)
def verify_frozen():
    F=LOAD(D/'frozen.json')
    assert all(SHA(P/n)==h for n,h in F['source_sha'].items())
    assert all(SHA(D/f'{k}-cases.json')==h for k,h in F['banks'].items())
    assert SHA(D/'split-audit.json')==F['split_sha'] and SHA(S94)==F['frozen_r94_selection_sha'] and SHA(S96)==F['frozen_r96b_selection_sha'] and SHA(A96)==F['r96b_manifest_sha'] and SHA(A98)==F['r98_manifest_sha']
    return F
def fit(phase,w):
    verify_frozen();marked('freeze',P/'R99-protocol-frozen.zip')
    if phase=='dev':marked('preflight',P/'R99-preflight.zip')
    if phase=='test':
        marked('selection',P/'R99-development-selection.zip');marked('r99',P/'R99-final-manifest.json')
    path=D/f'{phase}-fits.json';assert not path.exists()
    rows=bank(phase);controls={x['pair']:x for x in rows if x['delay']==0 and x['stimulus']=='sham'}
    assert len(controls)==b.N[phase]*4 and len(rows)==len(controls)*14
    p.p.bind()
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork')) as E:
        fits=dict(E.map(prev.fit_one,[x for _,x in sorted(controls.items())],chunksize=2))
    atomic_json(path,{c['id']:fits[c['pair']] for c in rows})
    print('FIT',phase,len(controls),SHA(path),flush=True)
MODELS={};FITS={};DET=None
def init(fits,actors,det):
    global FITS,MODELS,DET
    FITS=fits;MODELS={name:t.actor(W/'r94'/v['file'],v['sha']) for name,v in actors.items()};DET=det;p.p.bind()
def actor_catalog(phase):
    actors={'ddpg_'+k:v for k,v in LOAD(S94)['actors'].items()}
    return actors if phase=='test' else {named():actors[named()]}
def roll(pair):
    c,k,probe=pair;fit=FITS[c['id']]['fit'];par,L=decode(k)
    if L=='original':
        if par=='analytical':
            res=p.b.simulate(c,fit,LOAD(S96)['accuracy_first'],MODELS,DET);p.b.audit(c,res,fit,MODELS,DET)
        else:
            res=p.e.sim(c,fit,par,model=MODELS[par]);p.e.check(c,*res,fit,model=MODELS[par])
        M,T,V,E,U=res;M.update(arm=k,role_base='ddpg')
        return M,T,V,E,U,np.full((200,len(p.COL)),np.nan)
    res=p.simulation(c,fit,k,MODELS,DET,par,L)
    M,T,V,E,U,Z=res
    if probe:p.replay(c,res,fit,MODELS,DET,par,L)
    else:p.p.s.validate(c,M|{'arm':p.p.FORECAST[M['role_base']]},T,V)
    M.update(quality=a.quality(c,M,T,U),archive_exact_replay=probe)
    return M,T,V,E,U,Z
def preflight(w):
    verify_frozen();marked('freeze',P/'R99-protocol-frozen.zip')
    cases=bank('fixture');fits=LOAD(D/'fixture-fits.json');sel=LOAD(S94)
    roles=('zero','analytical__original',role('analytical',p.IDENTITY),role('analytical',.05),named()+'__original',role(named(),p.IDENTITY),role(named(),.05))
    checks=0;replay=0;clip=0
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork'),initializer=init,initargs=(fits,actor_catalog('fixture'),sel['deterministic_code'])) as pool:
        for idx,c in enumerate(cases):
            R=list(pool.map(roll,[(c,k,True) for k in roles]))
            assert all(x[0]['complete'] for x in R)
            for i,j in [(1,2),(4,5)]:
                for x,y in zip(R[i][1:5],R[j][1:5]):p.p.q.bits(x,y)
                checks+=1
            replay+=sum(x[0]['steps'] for x in R)
            clip+=sum(int(np.sum(abs(R[i][5][:,2]-R[i][5][:,0])>1e-14)) for i in (3,6))
            if idx%28==0:print('FIXTURE',idx,flush=True)
    assert checks==224 and clip>100
    F=dict(complete_rollouts=len(cases)*len(roles),exact_identity_pairs=checks,replayed_decisions=replay,active_projection_holds=clip)
    atomic_json(D/'preflight.json',F)
    z=P/'R99-preflight.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as Z:
        for n in ('frozen.json','preflight.json','fixture-fits.json'):Z.write(D/n,'run/'+n)
    print('PREFLIGHT_DONE',F,SHA(z),flush=True)
def parts(phase):
    rows=sorted(bank(phase),key=lambda c:(c['route']['family'],c['delay'],c['pair'],c['stimulus']))
    roles=dev_roles() if phase=='dev' else test_roles()
    assert len(roles)==(13 if phase=='dev' else 15)
    task=[(c,k, j%20==0) for j,c in enumerate(rows) for k in roles]
    return [task[j:j+84] for j in range(0,len(task),84)]
def run(phase,w):
    verify_frozen();marked('freeze',P/'R99-protocol-frozen.zip')
    if phase=='dev':marked('preflight',P/'R99-preflight.zip')
    if phase=='test':
        marked('selection',P/'R99-development-selection.zip');marked('r99',P/'R99-final-manifest.json')
    fits=LOAD(D/f'{phase}-fits.json');sel=LOAD(S94);actors=actor_catalog(phase)
    prefix=P/'dev' if phase=='dev' else W/'r100'/'raw';blocks=parts(phase)
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork'),initializer=init,initargs=(fits,actors,sel['deterministic_code'])) as pool:
        for j,block in enumerate(blocks):
            z=prefix/(f'R99-dev-part-{j:03}.zip' if phase=='dev' else f'R100-test-part-{j:03}.zip')
            if z.exists():
                with zipfile.ZipFile(z) as Z:
                    meta=json.loads(Z.read('metadata.json'))
                    assert [(r['case_id'],r['arm']) for r in meta['rows']]==[(c['id'],k) for c,k,_ in block]
                    assert meta['frozen_sha']==SHA(D/'frozen.json') and meta['fits_sha']==SHA(D/f'{phase}-fits.json')
                continue
            R=list(pool.map(roll,block,chunksize=2))
            M=[q[0] for q in R];T,V,E,U,Z=[np.stack([q[i] for q in R]) for i in (1,2,3,4,5)]
            assert len(M)==len(block)
            meta=dict(phase=phase,part=j,rows=M,frozen_sha=SHA(D/'frozen.json'),fits_sha=SHA(D/f'{phase}-fits.json'),selection_sha=SHA(D/'selection.json') if phase=='test' else None,physical_columns=p.p.m.COL,controller_columns=p.p.s.A_COL,plant_columns=p.p.prior.COL,residual_columns=p.p.COL,projection_columns=list(p.COL))
            buf=io.BytesIO();np.savez_compressed(buf,physical=T,controller=V,plant=E,residual=U,projection=Z)
            tmp=z.with_suffix('.partial')
            with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as f:
                f.writestr('metadata.json',json.dumps(meta,allow_nan=False));f.writestr('traces.npz',buf.getvalue())
            assert tmp.stat().st_size<10_000_000;os.replace(tmp,z)
            print('PART_READY',phase,j+1,len(blocks),len(M),sum(r['complete'] for r in M),z.stat().st_size,SHA(z),flush=True)
    print('RUN_DONE',phase,len(blocks),flush=True)
def rows(phase):
    result=[]
    for j,block in enumerate(parts(phase)):
        path=(P/'dev'/f'R99-dev-part-{j:03}.zip') if phase=='dev' else (W/'r100'/'raw'/f'R100-test-part-{j:03}.zip')
        with zipfile.ZipFile(path) as Z:
            meta=json.loads(Z.read('metadata.json'))
            assert [(r['case_id'],r['arm']) for r in meta['rows']]==[(c['id'],k) for c,k,_ in block]
            assert meta['frozen_sha']==SHA(D/'frozen.json') and meta['fits_sha']==SHA(D/f'{phase}-fits.json')
            if phase=='test':assert meta['selection_sha']==SHA(D/'selection.json')
            result+=meta['rows']
    assert len({(r['case_id'],r['arm']) for r in result})==len(result)
    return result
def rate_flag(f):return f['rule'].startswith(('issued:','delivered:')) and any(x in f['rule'] for x in ('p95_rate','chatter'))
def flags(base,arm):
    g=a.guard(base,arm)
    return [f for cell in g['cells'] for f in cell['guard_failures']]
def target(R,g=None):return [r for r in R if (r['posture'],r['delay'])==a.PRIMARY and r['stimulus']=='step' and (g is None or r['group']==g)]
def err(R,w,g=None):return float(np.mean([a.score(r,w,1) for r in target(R,g)]))
def retain(ref,par,child,w):
    gain=err(ref,w)-err(par,w)
    return ((err(ref,w)-err(child,w))/gain) if gain>0 else None
def select():
    verify_frozen();assert not (D/'selection.json').exists()
    X=rows('dev');roles=defaultdict(list)
    for r in X:roles[r['arm']].append(r)
    assert set(roles)==set(dev_roles()) and all(len(rr)==336 for rr in roles.values())
    stat={};parent=roles[role('analytical',p.IDENTITY)];ref=roles['deterministic']
    for par in ('analytical',named()):
        base=roles[role(par,p.IDENTITY)]
        pf={q:flags(roles[q],base) for q in ('zero','deterministic')}
        for L in (p.IDENTITY,*p.LEVELS):
            k=role(par,L);R=roles[k]
            f={q:flags(roles[q],R) for q in ('zero','deterministic')}
            rc={q:sum(rate_flag(x) for x in f[q]) for q in f}
            pnc={q:sum(x['rule']=='terminal-band' for x in pf[q]) for q in pf}
            nc={q:sum(x['rule']=='terminal-band' for x in f[q]) for q in f}
            ret={w:retain(ref,base,R,w) for w in ('late','full')}
            harm={g:err(R,'late',g)-err(base,'late',g) for g in ('tip-up','tip-down')}
            sig=lambda z:(z['posture'],z['physical_delay_ms'],z['group'],z['rule'])
            new_nonrate={q:sorted({sig(z) for z in f[q] if not rate_flag(z)}-{sig(z) for z in pf[q] if not rate_flag(z)}) for q in f}
            eligible=all(r['complete'] for r in R) and all(v is not None and v>=.7 for v in ret.values()) and max(harm.values())<=.10 and all(nc[q]<=pnc[q] for q in nc) and rc['zero']<sum(rate_flag(x) for x in pf['zero']) and not any(new_nonrate.values())
            stat[k]=dict(slack=L,rate_count=rc,terminal_count=nc,flags={q:len(f[q]) for q in f},retention=ret,signed_late_harm=harm,new_nonrate_cells=new_nonrate,late=err(R,'late'),full=err(R,'full'),acceptable_for_dev=bool(eligible))
    eligible=[L for L in p.LEVELS if stat[role('analytical',L)]['acceptable_for_dev']]
    def rank(L):
        z=stat[role('analytical',L)]
        return sum(z['rate_count'].values()),sum(z['flags'].values()),z['late']+.5*z['full'],L
    chosen=min(eligible,key=rank) if eligible else .05
    S=dict(common_slack=chosen,dev_acceptance=bool(eligible),fallback_contextual=not bool(eligible),rank=stat,source='analytical fresh dev only; named actor descriptive',qualification_fits_not_opened=not (D/'test-fits.json').exists())
    assert S['qualification_fits_not_opened'];atomic_json(D/'selection.json',S)
    z=P/'R99-development-selection.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as Z:
        for n in ('frozen.json','selection.json','dev-fits.json','preflight.json'):Z.write(D/n,'run/'+n)
    print('SELECTED',chosen,S['dev_acceptance'],stat[role('analytical',chosen)],SHA(z),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['freeze','fit','preflight','run','select']);ap.add_argument('--phase',choices=['fixture','dev','test']);ap.add_argument('--workers',type=int,default=8);args=ap.parse_args()
    if args.action=='freeze':freeze()
    elif args.action=='fit':fit(args.phase,args.workers)
    elif args.action=='preflight':preflight(args.workers)
    elif args.action=='run':run(args.phase,args.workers)
    else:select()
