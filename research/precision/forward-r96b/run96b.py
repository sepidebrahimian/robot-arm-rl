"""Fresh locked banks; non-learning candidate development, then explicitly released qualification."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,hashlib,io,json,zipfile
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import policy96b as p
from policy96b import t,a
import bank96b as b
import run_r94 as prev
P=p.P;W=p.W;D=P/'run'
LOAD=lambda x:json.loads(Path(x).read_text())
SAVE=t.jsonsave
SHA=t.sha
CTX=('zero','deterministic','hard_reset','strong')
SOURCE=('PROTOCOL.md','policy96b.py','bank96b.py','run96b.py')
SELECTION=W/'r94/run/validation-selection.json'
def atomic_json(path,obj):
    tmp=path.with_suffix('.partial');SAVE(tmp,obj);os.replace(tmp,path)
def bank(phase):return LOAD(D/f'{phase}-cases.json')
def freeze():
    f=D/'frozen.json';assert not f.exists()
    old=p.p.m.rc.historical()
    for name in ('r77c','r78a','r78b','r79','r80','r81','r82','r83','r84','r85','r86','r87','r88','r89','r90','r91','r92','r93','r94','r95'):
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
    F=dict(protocol_version='R96b-comparator-v1',source_sha={n:SHA(P/n) for n in SOURCE},banks={k:SHA(D/f'{k}-cases.json') for k in B},split_sha=SHA(D/'split-audit.json'),frozen_r94_selection_sha=SHA(SELECTION),algebra=p.algebra(),grid=p.GRID,dev_roles=['zero','deterministic',*p.GRID],test_role_rule='risk-first and accuracy-first fixed development selections + zero/t30/hard_reset/strong/five same frozen actors, no retune')
    atomic_json(f,F)
    z=P/'R96b-protocol-frozen.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as Z:
        for n in SOURCE:Z.write(P/n,n)
        for n in ('frozen.json','split-audit.json','fixture-cases.json','dev-cases.json','test-cases.json'):Z.write(D/n,'run/'+n)
    print('FROZEN',SHA(z),z.stat().st_size,flush=True)
def verify_frozen():
    F=LOAD(D/'frozen.json')
    assert all(SHA(P/n)==h for n,h in F['source_sha'].items())
    assert all(SHA(D/f'{k}-cases.json')==h for k,h in F['banks'].items())
    assert SHA(D/'split-audit.json')==F['split_sha'] and SHA(SELECTION)==F['frozen_r94_selection_sha']
    return F
def marked(name,path):
    mark=LOAD(D/f'durable-{name}.json')
    assert mark['sha256']==SHA(path) and mark['drive_id']
def fit(phase,w):
    verify_frozen();marked('freeze',P/'R96b-protocol-frozen.zip')
    if phase=='dev':marked('preflight',P/'R96b-preflight.zip')
    if phase=='test':marked('selection',P/'R96b-development-selection.zip')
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
def roll(pair):
    c,k,probe=pair;fit=FITS[c['id']]['fit']
    res=p.simulate(c,fit,k,MODELS,DET)
    M,T,V,E,U=res
    if probe:p.audit(c,res,fit,MODELS,DET)
    else:p.p.s.validate(c,M|{'arm':p.p.FORECAST[M['role_base']]},T,V)
    M.update(quality=a.quality(c,M,T,U),archive_exact_replay=probe)
    return M,T,V,E,U
def preflight(w):
    verify_frozen();marked('freeze',P/'R96b-protocol-frozen.zip')
    cases=bank('fixture');fits=LOAD(D/'fixture-fits.json');sel=LOAD(SELECTION)
    roles=('zero','deterministic','det_00','det_39')
    checks=0;replay=0;nonzero=0
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork'),initializer=init,initargs=(fits,{},sel['deterministic_code'])) as pool:
        for idx,c in enumerate(cases):
            R=list(pool.map(roll,[(c,k,True) for k in roles]))
            assert all(x[0]['complete'] for x in R)
            for x,y in zip(R[1][1:],R[2][1:]):p.p.q.bits(x,y)
            checks+=1;replay+=sum(x[0]['steps'] for x in R);nonzero+=int(np.sum(abs(R[3][4][:,0])>0))
            if idx%28==0:print('FIXTURE',idx,flush=True)
    assert checks==112 and nonzero>100
    F=dict(complete_rollouts=checks*len(roles),exact_det00_t30_pairs=checks,replayed_decisions=replay,det39_active_holds=nonzero,physical_no_change=True)
    atomic_json(D/'preflight.json',F)
    z=P/'R96b-preflight.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as Z:
        for n in ('frozen.json','preflight.json','fixture-fits.json'):Z.write(D/n,'run/'+n)
    print('PREFLIGHT_DONE',F,SHA(z),flush=True)
def test_roles():
    S=LOAD(D/'selection.json')
    return list(dict.fromkeys([*CTX,S['risk_first'],S['accuracy_first'],*['ddpg_'+k for k in LOAD(SELECTION)['actors']]]))
def parts(phase):
    rows=sorted(bank(phase),key=lambda c:(c['route']['family'],c['delay'],c['pair'],c['stimulus']))
    roles=['zero','deterministic',*p.GRID] if phase=='dev' else test_roles()
    # Contiguous chunks of 84 paired role-rows, each retained before going further.
    task=[(c,k, j%20==0) for j,c in enumerate(rows) for k in roles]
    return [task[j:j+84] for j in range(0,len(task),84)]
def run(phase,w):
    verify_frozen();marked('freeze',P/'R96b-protocol-frozen.zip')
    if phase=='dev':marked('preflight',P/'R96b-preflight.zip')
    if phase=='test':marked('selection',P/'R96b-development-selection.zip')
    fits=LOAD(D/f'{phase}-fits.json');sel=LOAD(SELECTION);actors={} if phase=='dev' else {'ddpg_'+k:v for k,v in sel['actors'].items()}
    prefix=P/('dev' if phase=='dev' else 'raw')
    blocks=parts(phase)
    with ProcessPoolExecutor(max_workers=w,mp_context=get_context('fork'),initializer=init,initargs=(fits,actors,sel['deterministic_code'])) as pool:
        for j,block in enumerate(blocks):
            z=prefix/f'R96b-{phase}-part-{j:03}.zip'
            if z.exists():
                with zipfile.ZipFile(z) as Z:
                    meta=json.loads(Z.read('metadata.json'))
                    assert [(r['case_id'],r['arm']) for r in meta['rows']]==[(c['id'],k) for c,k,_ in block]
                    assert meta['frozen_sha']==SHA(D/'frozen.json') and meta['fits_sha']==SHA(D/f'{phase}-fits.json')
                continue
            R=list(pool.map(roll,block,chunksize=2))
            M=[q[0] for q in R];T,V,E,U=[np.stack([q[i] for q in R]) for i in (1,2,3,4)]
            assert len(M)==len(block)
            meta=dict(phase=phase,part=j,rows=M,frozen_sha=SHA(D/'frozen.json'),fits_sha=SHA(D/f'{phase}-fits.json'),selection_sha=SHA(D/'selection.json') if phase=='test' else None,physical_columns=p.p.m.COL,controller_columns=p.p.s.A_COL,plant_columns=p.p.prior.COL,residual_columns=p.p.COL)
            buf=io.BytesIO();np.savez_compressed(buf,physical=T,controller=V,plant=E,residual=U)
            tmp=z.with_suffix('.partial')
            with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as Z:
                Z.writestr('metadata.json',json.dumps(meta,allow_nan=False));Z.writestr('traces.npz',buf.getvalue())
            assert tmp.stat().st_size<10_000_000;os.replace(tmp,z)
            print('PART_READY',phase,j+1,len(blocks),len(M),sum(r['complete'] for r in M),z.stat().st_size,SHA(z),flush=True)
    print('RUN_DONE',phase,len(blocks),flush=True)
def rows(phase):
    result=[]
    for j,block in enumerate(parts(phase)):
        path=P/('dev' if phase=='dev' else 'raw')/f'R96b-{phase}-part-{j:03}.zip'
        with zipfile.ZipFile(path) as Z:
            meta=json.loads(Z.read('metadata.json'))
            assert [(r['case_id'],r['arm']) for r in meta['rows']]==[(c['id'],k) for c,k,_ in block]
            assert meta['frozen_sha']==SHA(D/'frozen.json') and meta['fits_sha']==SHA(D/f'{phase}-fits.json')
            result+=meta['rows']
    assert len({(r['case_id'],r['arm']) for r in result})==len(result)
    return result
def select():
    verify_frozen();assert not (D/'selection.json').exists()
    X=rows('dev');roles=defaultdict(list)
    for r in X:roles[r['arm']].append(r)
    assert all(len(rr)==336 for rr in roles.values())
    stat={}
    for k,R in roles.items():
        if k=='zero':continue
        g=a.guard(roles['zero'],R);pr=[r for r in R if (r['posture'],r['delay'])==a.PRIMARY and r['stimulus']=='step']
        assert len(pr)==12
        late=float(np.mean([a.score(r,'late',1) for r in pr]));full=float(np.mean([a.score(r,'full',1) for r in pr]))
        stat[k]=dict(flags=g['flag_total'],categories=g['classes'],late=late,full=full,target_loss=late+.5*full)
    rr=min(p.GRID,key=lambda k:(stat[k]['flags'],stat[k]['target_loss'],k))
    aa=min(p.GRID,key=lambda k:(stat[k]['target_loss'],stat[k]['flags'],k))
    S=dict(risk_first=rr,accuracy_first=aa,rank=stat,source='fresh development only',qualification_fits_not_opened=not (D/'test-fits.json').exists())
    assert S['qualification_fits_not_opened'];atomic_json(D/'selection.json',S)
    z=P/'R96b-development-selection.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as Z:
        for n in ('frozen.json','selection.json','dev-fits.json','preflight.json'):Z.write(D/n,'run/'+n)
    print('SELECTED',rr,stat[rr],aa,stat[aa],SHA(z),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['freeze','fit','preflight','run','select']);ap.add_argument('--phase',choices=['fixture','dev','test']);ap.add_argument('--workers',type=int,default=8);args=ap.parse_args()
    if args.action=='freeze':freeze()
    elif args.action=='fit':fit(args.phase,args.workers)
    elif args.action=='preflight':preflight(args.workers)
    elif args.action=='run':run(args.phase,args.workers)
    else:select()
