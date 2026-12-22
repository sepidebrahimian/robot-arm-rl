"""Frozen archival prefix replay only; never advance real plant. Perturb one input at a time."""
from pathlib import Path
import sys,json,hashlib,io,zipfile,csv
import numpy as np
P=Path(__file__).resolve().parent;W=P.parent;R=W/'r94';sys.path.insert(0,str(R))
import plant94 as p
import train94 as t
import analysis94 as a
p.bind()
def save(name,rows):
    with (P/'run'/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def guard_audit():
    from collections import defaultdict,Counter
    lookup=defaultdict(list)
    path=R/'run/validation-case-metrics.jsonl'
    sel=json.loads((R/'run/validation-selection.json').read_text())
    assert t.sha(path)==sel['validation_case_metrics_sha']
    for l in path.open():
        row=json.loads(l);lookup[row['arm']].append(row)
    result=[]
    for arm,rank in sel['all_prespecified_validation_ranks'].items():
        if not arm.startswith('ddpg_'):continue
        g=a.guard(lookup['zero'],lookup[arm]);assert g['flag_total']==rank['guard_flags'],(arm,g['flag_total'],rank['guard_flags'])
        for key,value in sorted(g['classes'].items()):result.append(dict(arm=arm,category=key,flags=value,total=g['flag_total']))
    save('R96a-checkpoint-guard-categories.csv',result)
def prefix(m,T,V,U,c,fit,model):
    ref,tape,base,z0=p.prior.initial(c);d=c['delay'];n=m['steps']
    ctrl=p.s.Causal(ref,z0+tape[0],fit,d,'filter80')
    H=hashlib.sha256();conf=0.;last=0.;X=[]
    for k in range(n):
        ts=T[k-1,0] if k else 0.
        orig,_=ctrl.issue(k,ts)
        bu=np.clip(orig,-1.,1.)*p.s.CAP
        dd=np.array(ctrl.tele[-1][5:7],dtype=np.float64)
        _,conf,_=p.evidence.confidence(conf,dd[1])
        y=ctrl.y[-1];ps=ctrl.lanes[d].est.physical()
        inertia=p.q.dynamics.model_terms(y[:2],y[2:],ps)[0]
        ray=inertia[:,1]/inertia[1,1]
        l,h=p.scalar_range(bu,ray)
        f=p.feature(y,ref.at(ts),ps,d,dd,dd[1]-last,conf,ctrl.sent,bu,l,h)
        H.update(f.tobytes()); X.append(f.copy()); last=dd[1]
        # Verify frozen actor at every observed prefix and reproduce its archived issued command.
        pred=float(model.predict(f,deterministic=True)[0][0]);assert pred==U[k,0],(m['case_id'],k,pred,U[k,0])
        u,x=p.allocate(orig,bu,ray,l,h,pred)
        issued=np.clip(u,-1.,1.)*p.s.CAP
        p.q.bits(issued,T[k,7:9])
        ctrl.seal_preview(k,issued);ctrl.ingest(k,issued,T[k,37:41].copy())
        p.q.bits(np.array(ctrl.tele[-1]),V[k])
    assert H.hexdigest()==m['actor_input_feature_sha256']
    return np.array(X)
def run():
    guard_audit()
    sel=json.loads((R/'run/validation-selection.json').read_text()); models={f'ddpg_{k}':t.actor(R/v['file'],v['sha']) for k,v in sel['actors'].items()}
    cases={c['id']:c for c in json.loads((R/'run/test-cases.json').read_text())};fits=json.loads((R/'run/test-fits.json').read_text())
    result=[];episode_count=0; prefix_count=0
    for z in sorted(R.glob('R94-test-block-??.zip')):
        with zipfile.ZipFile(z) as f:
            meta=json.loads(f.read(next(x for x in f.namelist() if x.startswith('run/test-') and x.endswith('.json'))))
            with np.load(io.BytesIO(f.read(next(x for x in f.namelist() if x.endswith('.npz')))),allow_pickle=False) as data:
                A,V,U=(data[k] for k in ('physical','controller','residual'))
        for i,m in enumerate(meta['rows']):
            if m['arm'] not in models or m['delay']!=2 or m['noise']!='mild' or m['group'] not in ('sham0','shamL','tip-up','tip-down'):continue
            c=cases[m['case_id']]; model=models[m['arm']]
            X=prefix(m,A[i],V[i],U[i],c,fits[c['id']]['fit'],model)
            episode_count+=1;prefix_count+=len(X)
            # Fixed normalized ±0.10 coordinate probes, clipping exactly to legal input numerical range.
            # Evidence has actual domain [-1,1]; other coordinates were clipped [-10,10] in feature().
            y0=np.asarray(model.predict(X,deterministic=True)[0]).ravel()
            assert np.max(abs(y0-U[i,:,0]))<2e-6 # batched float kernels may differ from exact single predictions.
            s=m['event_step'];N=len(X)
            for col in (5,7,11,15,16):
                low,high=(-1.,1.) if col==16 else (-10.,10.)
                x1=X.copy(); x2=X.copy()
                x1[:,col]=np.clip(x1[:,col]+.1,low,high)
                x2[:,col]=np.clip(x2[:,col]-.1,low,high)
                y1=np.asarray(model.predict(x1,deterministic=True)[0]).ravel();y2=np.asarray(model.predict(x2,deterministic=True)[0]).ravel()
                dh=x1[:,col]-x2[:,col]; slope=(y1-y2)/dh
                for win,lo,hi in [('before',0,s),('early',s,s+15),('late',s+15,s+35),('tail',s+35,N)]:
                    sl=slice(lo,hi)
                    result.append(dict(case=m['case_id'],arm=m['arm'],route=m['route'],posture=m['posture'],group=m['group'],window=win,feature=p.FEATURES[col],holds=hi-lo,mean_signed_slope=float(slope[sl].mean()),mean_abs_slope=float(abs(slope[sl]).mean()),frac_positive=float(np.mean(slope[sl]>0)),mean_abs_change=float(np.mean((abs(y1[sl]-y0[sl])+abs(y2[sl]-y0[sl]))/2)),unperturbed_abs=float(abs(y0[sl]).mean())))
        print(z.name,episode_count,prefix_count,flush=True)
    assert episode_count==360 and prefix_count==72000,(episode_count,prefix_count)
    save('R96a-input-sensitivity.csv',result)
    (P/'run'/'sensitivity-audit.json').write_text(json.dumps(dict(episodes=episode_count,verified_archived_feature_hashes=episode_count,actual_physical_advances=0,verified_issued_decisions=prefix_count,perturbations='±0.1 in normalized coordinates separately, fixed observed prefix, not independent realizable inputs or causal intervention',selection='all 18 routes, fixed40, mild, four step/sham groups, all five actors'),indent=2))
if __name__=='__main__':run()
