"""Audit R17 frozen inputs, selection, and independent trace-derived metrics."""
import csv,json
from pathlib import Path
import numpy as np
from r17 import ROOT,SEEDS,NOISES,SPECS,CAP,digest

def read(p):return json.loads(Path(p).read_text())
f=read(ROOT/'freeze.json')
assert f['protocol']==digest(Path(__file__).with_name('R17_PROTOCOL.md'))
assert f['code']==digest(Path(__file__).with_name('r17.py'))
sets={}
for split,(_,n) in SPECS.items():
    p=ROOT/f'{split}.csv';assert f['cases'][split]==digest(p)
    with p.open() as handle:
        rows=list(csv.DictReader(handle))
    sets[split]={tuple(row[k] for k in ('m1_kg','m2_kg','b1_nm_s_rad','b2_nm_s_rad','mp_kg')) for row in rows}
    assert len(sets[split])==len(rows)==3*n
assert not any(sets[a]&sets[b] for i,a in enumerate(sets) for b in list(sets)[i+1:])
result=read(ROOT/'result.json')
hashes=[]
for s in SEEDS:
    p=ROOT/f'lock-{s}.json';d=read(p)
    assert result['frozen_lock_sha256'][str(s)]==digest(p)
    modelpath=ROOT/'teacher-33.zip' if s==33 else Path(f'runs/context-r15/{s}/teacher-only.zip')
    assert digest(modelpath)==d['model_sha256'];hashes.append(digest(modelpath))
    for arm,a in d['arms'].items():
        checked=[]
        for h in a['history']:
            assert np.all(np.abs(h['v'])<=CAP)
            c={}
            for n in NOISES:
                ct=[r['joint_score_deg'] for r in d['tune_classic'][n] if r['stratum']=='C']
                cc=[100 if not r['complete'] else r['joint_score_deg'] for r in h['tune_records'][n] if r['stratum']=='C']
                c[n]=np.mean(cc)/np.mean(ct)
            np.testing.assert_allclose([c[n] for n in NOISES],[h['c_relative'][n] for n in NOISES])
            checked.append(h['completion']==2*3*SPECS['tune'][1] and max(c.values())<=1)
        assert [h['eligible'] for h in a['history']]==checked
        ok=[h for h in a['history'] if h['eligible']]
        key=lambda h:(h['rmse_deg'],h['round'])
        found=min(ok,key=key) if ok else min(a['history'],key=lambda h:(-h['completion'],max(h['c_relative'].values()),*key(h)))
        assert a['selected']['round']==found['round']
assert len(set(hashes))==3
total=0
for n,suite in result['screen'].items():
    checks={'classic':suite['classic']}
    for s,a in suite['policies'].items():
        checks.update({f'{s}-{k}':v for k,v in a['records'].items()})
    for label,rr in checks.items():
        bycase={}
        with (ROOT/f'trace-{n}-{label}.csv').open() as fh:
            for t in csv.DictReader(fh):
                bycase.setdefault((t['case'],int(t['start'])),[]).append(t)
        assert len(bycase)==len(rr)==36
        for r in rr:
            trace=bycase[(r['case'],r['start'])]
            err=[[float(z[k]) for k in ('error1_deg','error2_deg')] for z in trace]
            tau=[[float(z[k]) for k in ('torque1_nm','torque2_nm')] for z in trace]
            assert np.all(np.abs(tau)<=np.array([20,8])+1e-10)
            assert len(trace)==r['n']
            if r['complete']:
                np.testing.assert_allclose(r['joint_score_deg'],np.sqrt(np.mean(np.square(err),axis=0)).mean(),atol=1e-12)
                np.testing.assert_allclose(r['effort_nm2_s'],.02*np.sum(np.square(tau)),atol=1e-10)
                assert trace[-1]['truncated']=='True' and trace[-1]['terminated']=='False'
            else:
                assert r['joint_score_deg'] is None and trace[-1]['terminated']=='True'
            total+=1
assert total==720
print('Verified:',total,'screen rollouts from independent trace recomputation, 3 independent initial model hashes, disjoint physical parameters and tune-only selection.')
