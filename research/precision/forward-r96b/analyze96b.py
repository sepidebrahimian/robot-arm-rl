"""Prespecified qualification analysis. No action selection or retuning."""
from collections import defaultdict
from pathlib import Path
import csv,json
import numpy as np
import run96b as r
import policy96b as p
from policy96b import a,t
P=r.P;D=r.D
BOOT=65536;SEED=960277
def paired(rows,ref,cand,window,j):
    by=defaultdict(list)
    for x in rows:by[x['zero']['route']].append(a.score(x[cand],window,j)-a.score(x[ref],window,j))
    names=sorted(by);N=len(names);assert N==12
    z=np.array([np.mean(by[k]) for k in names])
    sample=np.random.default_rng(SEED).integers(0,N,(BOOT,N))
    interval=np.quantile(z[sample].mean(axis=1),[.0125,.9875])
    return dict(cand_minus_ref=float(z.mean()),interval_97p5=interval.tolist(),candidate_better_routes=int(sum(z<0)),route_values=dict(zip(names,z.tolist())),leave_one_min_max=[float(((z.sum()-z)/(N-1)).min()),float(((z.sum()-z)/(N-1)).max())],reference_mean=float(np.mean([a.score(x[ref],window,j) for x in rows])),candidate_mean=float(np.mean([a.score(x[cand],window,j) for x in rows])))
def csvout(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def analyze():
    r.verify_frozen();r.marked('selection',P/'R96b-development-selection.zip')
    X=r.rows('test');role=r.test_roles();T=a.rows_by_case(X,role)
    assert len(T)==1008
    target=[x for x in T if (x['zero']['posture'],x['zero']['delay'])==a.PRIMARY and x['zero']['stimulus']=='step']
    assert len(target)==48
    flat={k:[x[k] for x in T] for k in role}
    gs={};flags=[]
    for ref in ('zero','deterministic'):
        for k in role:
            if k==ref:continue
            g=a.guard(flat[ref],flat[k]);gs[(ref,k)]=g['flag_total']
            for cell in g['cells']:
                for f in cell['guard_failures']:flags.append(dict(reference=ref,candidate=k,**f))
    if flags:csvout(D/'R96b-guard-failures.csv',flags)
    candidates=list(dict.fromkeys([r.LOAD(D/'selection.json')['risk_first'],r.LOAD(D/'selection.json')['accuracy_first']]))
    comparison={};cmpcsv=[]
    for k in candidates:
        comparison[k]={}
        for ref in role:
            if ref==k:continue
            windows={f'{w}_J{j+1}':paired(target,ref,k,w,j) for w in ('early','late','full') for j in (0,1)}
            signed={g:{f'{w}_J{j+1}':paired([x for x in target if x['zero']['group']==g],ref,k,w,j) for w in ('early','late','full') for j in (0,1)} for g in ('tip-up','tip-down')}
            upper=windows['late_J2']['interval_97p5'][1];full=windows['full_J2']['interval_97p5'][1]
            absolute_flags=[gs[(q,k)] for q in ('zero','deterministic')]
            sign_ok=all(signed[g]['late_J2']['interval_97p5'][1]<=.10 for g in signed)
            burden=ref in ('zero','deterministic') or all(gs.get((q,k),0)<=gs.get((q,ref),0) for q in ('zero','deterministic'))
            acc=upper<=.10 and full<=.05 and sign_ok
            comparison[k][ref]=dict(all_window_joint=windows,signed=signed,practical_target_noninferiority=acc,all_absolute_hard_guards=(max(absolute_flags)==0),practical_noninferiority_with_protection=bool(acc and max(absolute_flags)==0 and burden) if ref.startswith('ddpg_') else None)
            for w,x in windows.items():cmpcsv.append(dict(candidate=k,reference=ref,window_joint=w,delta=x['cand_minus_ref'],lower=x['interval_97p5'][0],upper=x['interval_97p5'][1],positive_candidate_routes=x['candidate_better_routes'],reference_mean=x['reference_mean'],candidate_mean=x['candidate_mean']))
    csvout(D/'R96b-paired-target.csv',cmpcsv)
    allcase=[]
    for M in X:
        allcase.append(dict(case=M['case_id'],arm=M['arm'],route=M['route'],posture=M['posture'],delay=M['delay'],group=M['group'],complete=M['complete'],**{f'{w}_J{j+1}_deg':a.score(M,w,j) for w in ('early','late','full') for j in (0,1)},terminal=M['quality']['terminal_band'],abs_residual_J1=M['quality']['mean_abs_residual_Nm'][0],abs_residual_J2=M['quality']['mean_abs_residual_Nm'][1]))
    csvout(D/'R96b-case-metrics-reader.csv',allcase)
    out=dict(qualification_cases=len(T),physical_rollouts=len(X),complete_rollouts=sum(x['complete'] for x in X),guard_counts={f'{ref}/{k}':v for (ref,k),v in gs.items()},comparison=comparison,holdout_reused_for_tuning=False,no_new_training=True,no_claim_all_deterministic=True)
    t.jsonsave(D/'R96b-summary.json',out);print('QUALIFICATION_ANALYSIS_DONE',len(X),flush=True)
if __name__=='__main__':analyze()
