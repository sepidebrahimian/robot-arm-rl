from pathlib import Path
import json
p=Path(__file__).resolve().parent
r=json.loads((p/'R30-validation-summary.json').read_text());s=json.loads((p/'R30-summary.json').read_text())
s['C_by_route_noise']={k:{m:{z:v[z] for z in ('rmse_deg','effort_nm2_s','completed','rms_filter_shift_rads','rms_to_nominal','rms_to_adaptive','rms_delta_derivative_Nm')} for m,v in group.items()} for k,group in r['summary'].items() if k.endswith('-C')}
s['C_plant_cluster_comparisons']=[a for a in r['paired'] if a['stratum']=='C']
s['scope']='Model-based derivative-feedback causal EMA velocity only, no reinforcement learning. Selection and independent confirmation controlled by the preregistered gate. This is simulation, not hardware.'
s['historical_alignment']=json.loads((p/'freeze.json').read_text())['historical_case_sha256']
(p/'R30-compact-validation.json').write_text(json.dumps(s,indent=2,allow_nan=False)+'\n')
