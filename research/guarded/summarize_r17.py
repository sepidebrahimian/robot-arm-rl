"""Write a compact machine-readable R17 summary without private run artifacts."""
import json
from pathlib import Path
import numpy as np
from r17 import ROOT,SEEDS,NOISES,SPECS,digest
def read(p):return json.loads(Path(p).read_text())
raw=read(ROOT/'result.json')
assert tuple(raw['screen'])==NOISES
o={'study':'R17 frozen friction-targeted development comparison','phase_gate_passed':{},'case_freeze':read(ROOT/'freeze.json'),'initial_policies':{},'classical':{},'screen':{},'execution_sha256':digest(ROOT/'result.json')}
for s in SEEDS:
    lock=read(ROOT/f'lock-{s}.json')
    o['initial_policies'][str(s)]={'model_sha256':lock['model_sha256'],'fixed_training_scales_deg':lock['scales'],'selection':{a:q['selected'] for a,q in lock['arms'].items()}}
for n,a in raw['screen'].items():
    b=a['classic']
    o['classical'][n]={'completed':sum(r['complete'] for r in b),'attempted':len(b),'rmse_deg':float(np.mean([r['joint_score_deg'] for r in b])),
      'stratum_rmse_deg':{g:float(np.mean([r['joint_score_deg'] for r in b if r['stratum']==g])) for g in 'BCD'}}
    o['screen'][n]={s:v['summary'] for s,v in a['policies'].items()}
for arm in ('raw','balanced'):
    o['phase_gate_passed'][arm]=all(o['screen'][n][str(s)][arm]['claim_gate'] for n in NOISES for s in SEEDS)
Path('research/results/R17-balanced-return-screen.json').write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
print(json.dumps(o,separators=(',',':')))
