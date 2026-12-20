"""Read-only post-hoc check, not a simulator or controller change."""
import csv, gzip, hashlib, json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
LIMIT=2.40; DT=.02; ERR=.75; MASS=.05; EPS=1.e-12
def window(t,ok,min_start=.25,seconds=.20):
    for i in np.flatnonzero((t>=min_start)&(t<=LIMIT)):
        j=np.searchsorted(t,t[i]+seconds-EPS)
        if j<len(t) and t[j]<=LIMIT+EPS and ok[i:j+1].all():
            return float(t[i]),int(j)
    return None,None
rows=[]; checked=0; sources={}
for tag in ('49','50'):
 path=P.parent/f'r{tag}'/'run'/'traces.jsonl.gz'
 sources[tag]=hashlib.sha256(path.read_bytes()).hexdigest()
 for raw in map(json.loads,gzip.open(path,"rt")):
    if raw["kind"]!='test':continue
    checked+=1
    ev=raw["event"];z=raw["trace"];t=np.array([q['t'] for q in z])-ev["t"]
    err=np.rad2deg(np.array([q['q'] for q in z])); m=np.array([q['post'][-1] for q in z])
    target=ev["load_after"]; baseline=ev["load_before"]
    ok=np.max(abs(err),axis=1)<=ERR+EPS
    recovered,_=window(t,ok)
    assert (recovered is None)==raw["metrics"]["recovery_censored"]
    if recovered is not None:assert abs(recovered-raw["metrics"]["recovery"])<=EPS
    if abs(target-baseline)<=EPS:continue
    mask=(t>=.25)&(t<=LIMIT+EPS)
    mass_t,j=window(t,np.abs(m-target)<=MASS+EPS)
    late=(t>1+1e-9)&(t<=LIMIT+1e-9)
    jfails=(abs(err[mask])>ERR+EPS)
    em=np.sqrt(np.mean(err[late]**2,axis=0))
    if recovered is None:
       miss="dwell_too_short" if np.any(ok[mask]) else "never_both_inside"
       bottleneck=int(np.argmax(np.mean(jfails,axis=0))+1)
    else:miss="recovered";bottleneck=0
    rows.append(dict(experiment=tag,case=raw['case_id'],arm=raw['method'],direction='up' if target>baseline else 'down',
       result=miss,rmse_late_q1=float(em[0]),rmse_late_q2=float(em[1]),angle_recovery_t=recovered,dominant_joint=bottleneck,
       excess1=float(np.mean(jfails[:,0])),excess2=float(np.mean(jfails[:,1])),
       tip_end=float(m[-1]),tip_target=target,tip_mae_late=float(np.mean(abs(m[late]-target))),tip_steady_start_t=mass_t,
       rms_angle_after_tip_steady=float(np.sqrt(np.mean(err[(np.arange(len(t))>=j)&(t<=LIMIT+EPS)]**2))) if j is not None else None))
assert checked==216 and len(rows)==144
with (P/'R51-recovery-diagnostic.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
group=[]
for tag in ('49','50'):
 for arm in sorted({r['arm'] for r in rows if r['experiment']==tag}):
  for direction in ('up','down','all'):
   a=[r for r in rows if r['experiment']==tag and r['arm']==arm and (direction=='all' or r['direction']==direction)]
   fails=[r for r in a if r['result']!='recovered']
   group.append(dict(experiment=tag,arm=arm,direction=direction,n=len(a),recover=len(a)-len(fails),
      never_inside=sum(r['result']=='never_both_inside' for r in a),short_dwell=sum(r['result']=='dwell_too_short' for r in a),
      joint2_dominant=sum(r['dominant_joint']==2 for r in fails),
      mass_steady=sum(r['tip_steady_start_t'] is not None for r in a),mass_steady_without_angle_recovery=sum(r['tip_steady_start_t'] is not None for r in fails),
      median_tip_mae_late=float(np.median([r['tip_mae_late'] for r in a]))))
(P/'R51-recovery-diagnostic.json').write_text(json.dumps(dict(posthoc=True,source_sha256=sources,threshold_deg=ERR,tip_tolerance_kg=MASS,verified_episodes=checked,rows=group),indent=2)+'\n')
for r in group:
 if r['direction']=='all':print(r)
