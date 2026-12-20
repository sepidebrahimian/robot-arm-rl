import json, hashlib
from pathlib import Path
import numpy as np
from stable_baselines3 import DDPG
import torch
import guarded_pilot as g
from robot_arm_rl.scenarios import read_scenarios
torch.set_num_threads(1)
root=Path('runs/guarded-r16'); e=json.loads((root/'result.json').read_text())
tr,tu,sc=(read_scenarios(root/(x+'.csv')) for x in ('train','tune','screen'))
pairs=lambda rows:set((r.values,r.offsets_deg) for r in rows)
assert pairs(tr).isdisjoint(pairs(tu)) and pairs(tr).isdisjoint(pairs(sc)) and pairs(tu).isdisjoint(pairs(sc))
assert len(e['models'])==2
for s,d in e['models'].items():
 model=Path(f'runs/context-r15/{s}/teacher-only.zip')
 assert hashlib.sha256(model.read_bytes()).hexdigest()==d['init_sha256']
 assert d['RL_completion']==24
 picked=min(d['history'],key=lambda x:(-x['tune_completion'],x['tune_penalized_mean'],x['round']))
 assert picked==d['selected'] and np.all(np.abs(picked['v'])<=g.CAP+1e-12)
 pred,c=g.evaluate(DDPG.load(model,device='cpu'),sc[:3],np.array(picked['v']))
 assert c==3; np.testing.assert_allclose(pred,d['screen_per_case_RL'][:3],rtol=0,atol=1e-8)
print("R16: disjoint train/tune/screen, decisions consistent with preregistration; six reopened rollouts match.")
