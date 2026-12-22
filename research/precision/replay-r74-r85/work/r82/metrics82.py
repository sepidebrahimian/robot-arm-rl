"""Declared episode, issuance-segment, recipient-transition and causal evidence metrics."""
import numpy as np
from plan82 import OBS_BAND_DEG,EARLY_N,LATE_END,READY

def score(md,X,c):
    n=md['steps'];x=X[:n];y=np.rad2deg(x[:,1:3])
    si=np.arange(n)
    rmse=lambda V:np.sqrt(np.mean(V**2,axis=0)).tolist() if len(V)>0 else None
    r=X[0,10]
    end=(x[:,0]>=3.80-1e-10)
    final=bool(end.sum()==11 and np.max(np.abs(y[end]))<=OBS_BAND_DEG+1e-12)
    dt=x[:,9];cmd=x[:,7:9];deliv=x[:,17:19];o=x[:,19].astype(int)
    issue=x[:,24].astype(int);age=x[:,42].astype(int);selected=x[:,10].astype(int)
    assert np.isin(selected,[0,1,2]).all()
    du=np.diff(cmd,axis=0) if n>1 else np.zeros((1,2))
    changes=[int(k) for k,_ in c['schedule'][1:]]
    starts=changes or [int(c['event_step'])]
    rows=[]
    for s in starts:
        early=(si>=s)&(si<s+EARLY_N)
        late=(si>=s+EARLY_N)&(si<s+LATE_END)
        end_segment=(si>=s+LATE_END-10)&(si<s+LATE_END)
        arrival_idx=np.flatnonzero(o>=s)
        first=int(arrival_idx[0]) if len(arrival_idx)>0 else None
        after_actual=None if first is None else rmse(y[(si>=first)&(si<first+EARLY_N)])
        rows.append(dict(issue_or_placebo_step=s,first_post_marker_command_origin_arrived=first,
             issue_transient_rmse=rmse(y[early]),actual_delivery_aligned_transient_rmse=after_actual,
             settled_segment_rmse=rmse(y[late]),settled_complete=bool(late.sum()==LATE_END-EARLY_N),
             recovery_band=bool(end_segment.sum()==10 and np.max(np.abs(y[end_segment]))<=OBS_BAND_DEG+1e-12),
             switches_first20=int(np.sum(x[(si>=s)&(si<s+20),15])),
             held_steps_first15=int(np.sum(x[early,22])),ignored_packets_first15=int(np.sum(x[early,21]))))
    def avg(key):
        V=[a[key] for a in rows if a[key] is not None]
        return np.mean(V,axis=0).tolist() if V else None
    stable=(si>=READY)&(o>=0)
    for s in changes:stable&=~((si>=s)&(si<s+READY))
    empirical=np.bincount(issue[stable],minlength=3)
    matched_issue=int(np.sum((selected==issue)&stable));matched_age=int(np.sum((selected==age)&stable))
    return md|dict(full_rmse=rmse(y),late_rmse=avg('settled_segment_rmse'),
           transient_issue_rmse=avg('issue_transient_rmse'),transient_actual_rmse=avg('actual_delivery_aligned_transient_rmse'),
           final_band=final,recovery_rate=float(np.mean([a['recovery_band'] for a in rows])),
           last_time_s=float(x[-1,0]),final_window_rmse=rmse(y[end]),final_speed_rms_rad_s=rmse(x[end,5:7]),
           command_effort_Nm2_s=np.sum(dt[:,None]*cmd**2,axis=0).tolist(),
           delivered_effort_Nm2_s=np.sum(dt[:,None]*deliv**2,axis=0).tolist(),
           mean_abs_delta_command_Nm=np.mean(abs(du),axis=0).tolist(),sumsq_delta_command_Nm2=np.sum(du**2,axis=0).tolist(),
           near_cap_sent=np.mean(abs(cmd)>=np.array([19.8,7.92]),axis=0).tolist(),
           near_cap_delivered=np.mean(abs(deliv)>=np.array([19.8,7.92]),axis=0).tolist(),
           actual_age_hist=np.bincount(age[age>=0],minlength=3).tolist(),
           never_received_intervals=int(np.sum(age<0)),hold_intervals=int(np.sum(x[:,22])),
           ignored_packets=int(np.sum(x[:,21])),mode_switches=int(np.sum(x[:,15])),
           abstentions=int(np.sum(x[:,16])),steady_decisions=int(np.sum(stable)),steady_issued_label_matches=matched_issue,
           steady_delivered_age_matches=matched_age,steady_true_label_hist=empirical.tolist(),
           timing_windows=rows,placebo_id=c.get('placebo_id'))
