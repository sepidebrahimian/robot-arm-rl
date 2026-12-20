"""Generate exact trace-specific witnesses and practical interpretation, no training."""
import json,sys
from pathlib import Path
import numpy as np
p=Path(sys.argv[1]);b=p.parent
d=json.loads((p/'episodes.json').read_text());s=json.loads((p/'summary.json').read_text())
cols=('joint_score_deg','return','discounted_return','discounted_track','discounted_effort','discounted_penalty','mean_E','mean_V','mean_U')
summary={}
notes=[]
for left,right in [('adaptive','classic'),('101-td3','101-ddpg'),('202-td3','202-ddpg'),('303-td3','303-ddpg')]:
 by={}
 for x,y in zip(d[left],d[right]):
  if not (x['complete'] and y['complete']):continue
  name=x['stratum'];data=dict(case=x['case'],start=x['start'],left={k:x[k] for k in cols},right={k:y[k] for k in cols})
  dx=x['joint_score_deg']-y['joint_score_deg'];dy=x['discounted_return']-y['discounted_return']
  data['discounted_discordant']=bool(dx*dy>0 and abs(dx)>1e-10 and abs(dy)>1e-10)
  by.setdefault(name,[]).append(data)
 items={k:dict(n=len(v),discounted_discordant=sum(x['discounted_discordant'] for x in v),witnesses=[x for x in v if x['discounted_discordant']]) for k,v in by.items()}
 summary[f'{left}/{right}']=items
for l in (k for k in s if k not in ('classic','adaptive','303-td3-final-diagnostic')):
 notes.append([l,*[s[l]['pairs'][m]['discounted_higher_left'] for m in ('classic','adaptive')]])
summary['RL_discounted_return_wins_vs_classical_coverage_matched']=notes
(p/'rank_witnesses.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
print(json.dumps({k:{g:(x['n'],x['discounted_discordant']) for g,x in item.items()} if isinstance(item,dict) else item for k,item in summary.items()}))
