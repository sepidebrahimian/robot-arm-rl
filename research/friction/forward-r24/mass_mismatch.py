"""Exploratory post-primary sensitivity, no selection changes, frozen design only."""
from pathlib import Path
import numpy as np
from dataclasses import replace
import csv,json,argparse
from r24 import P,basis,reg,platform_base
from robot_arm_rl.dynamics import load_nominal
a=argparse.ArgumentParser()
a.add_argument('--config',type=Path,required=True)
a.add_argument('--run',type=Path,required=True)
z=a.parse_args();d=z.run
record=list(csv.DictReader((d/'heldout_recovery.csv').open()))
packed=np.load(d/'all_traces.npz')
t=np.arange(0,P['period_s'],P['dt_s']);b=basis(P['period_s'],t,P['harmonics'])
nominal=replace(load_nominal(z.config),b1=0,b2=0)
true=[replace(nominal,m1=nominal.m1*(1+i*.02),m2=nominal.m2*(1-i*.02)) for i in (-1,1)]
new_rows=[];rng=np.random.default_rng(240102);sc=P['eval_draws_per_pair'];noise=rng.normal(size=(P['n_pairs'],sc,2*len(t)))*.02
lo,hi=map(np.asarray,(P['theta_lower'],P['theta_upper']))
for raw in record:
 if raw['noise_sd_nm']!='0.02':continue
 n,j=map(int,(raw['pair'],raw['draw']))
 m=raw['method'];w=packed[f'{n}_{m}_coef'];wh=packed[f'{n}_{j}_holdout_coef']
 x=reg(b[1]@w);y=reg(b[1]@wh)
 theta=np.array([float(raw[k]) for k in ('b1_true','fc1_true','b2_true','fc2_true')])
 # True rigid masses differ; only nominal rigid terms are subtracted.
 actual=platform_base(b,w,true[j%2])[0]
 nominal_part=packed[f'{n}_{m}_trace'][:,-2:]
 observed=(actual-nominal_part).ravel()+x@theta+noise[n,j]
 fit=np.linalg.lstsq(x,observed,rcond=None)[0]
 new_rows.append([n,m,j,j%2,float(np.sqrt(np.mean(((fit-theta)/(hi-lo))**2))),float(np.sqrt(np.mean((y@(fit-theta))**2))),int(np.any(fit<0)),*fit])
with (d/'mass_mismatch_recovery.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['pair','method','draw','mass_pattern','normed_parameter_rmse','holdout_torque_rmse_nm','estimate_has_negative','b1_est','fc1_est','b2_est','fc2_est']);w.writerows(new_rows)
out={}
for j,k in ((4,'normed_parameter_rmse'),(5,'holdout_torque_rmse_nm')):
 xy=[np.array([np.mean([r[j] for r in new_rows if r[0]==n and r[1]==m]) for n in range(30)]) for m in ('random','optimized')]
 out[k]={'random_median':float(np.median(xy[0])),'optimized_median':float(np.median(xy[1])),'paired_reduction_median_pct':float(np.median(100*(1-xy[1]/xy[0])))}
out['negative_estimate_counts']={m:sum(r[6] for r in new_rows if r[1]==m) for m in ('random','optimized')}
out['fits']=len(new_rows);out['mass_mismatch']=.02;out['noise_sd_nm']=.02
(d/'mass_mismatch_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
print(json.dumps(out,indent=2))
