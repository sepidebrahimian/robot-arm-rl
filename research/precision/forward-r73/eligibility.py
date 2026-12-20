"""Descriptive post-holdout attribution of eligibility failures; no recommit or tuning."""
import csv,gzip,json
from pathlib import Path
import numpy as np
from audit import macro
P=Path(__file__).parent;D=P/'run'
V={r['case']['id']:r for r in json.loads((D/'scores.json').read_text()) if r['case']['plant']=='viscDown'}
with (P/'R73-eligibility.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['case','noise_stratum','tier','k','baseline_eligible','speed_eligible','projected_smin','unprojected_smin','information_floor_met','condition_ratio','condition_gate_met','signed_eligible','whitening_shoulder','whitening_elbow'])
 for ln in gzip.open(D/'test-raw.jsonl.gz','rt'):
  r=json.loads(ln);i=r['case_id']
  if i not in V:continue
  z=V[i];j0=z['judgment']['signed']['first_information'];A,U,S=macro(np.asarray(r['y']),np.asarray(r['u']))
  c=z['case'];cl=z['cal'];sig=np.asarray(cl['sigma']);eligible_base=cl['sv']>=5 and cl['cond']<=20
  for s in z['features']:
   k=s['k'];j=k//5-1
   if not j0<=k<=j0+40 or s['sv'] is None:continue
   vgate=bool(np.all(np.sqrt(np.mean(S[j-7:j+1]**2,axis=0))>=.18))
   X=(A[j-7:j+1]/sig[None,:,None]).reshape(-1,5)
   before=float(np.linalg.svd(X[:,[2,3]],compute_uv=False)[-1])
   w.writerow([i,c['noise'],c['tier'],k,eligible_base,vgate,s['sv'],before,s['sv']>=5,s['cond'],s['cond']<=20,s['signed'] is not None,*sig])
