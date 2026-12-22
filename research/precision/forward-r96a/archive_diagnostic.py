"""Read-only retrospective analysis of existing R94/R95 arrays; no plant execution."""
import argparse, csv, hashlib, io, json, math, zipfile
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
P=Path(__file__).resolve().parent
W=P.parent
OUT=P/'run'
GAMMA=math.exp(-.02/.10)
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''): h.update(x)
    return h.hexdigest()
def first(mask,start):
    q=np.flatnonzero(mask[start:])
    return int(q[0]) if len(q) else -1
def band(x):
    v=x-x.mean()
    f=np.fft.rfftfreq(len(v),.02)
    a=np.abs(np.fft.rfft(v))**2/len(v)**2
    a[1:]*=2
    if len(v)%2==0:a[-1]/=2
    assert np.isclose(a.sum(),np.mean(v*v),atol=1e-14)
    return float(a[(f>=10)&(f<=25)].sum())
def metrics(x):
    return [float(x.mean()),float(abs(x).mean()),float(np.mean(np.abs(np.diff(x)))) if len(x)>1 else 0.,float(np.mean(x[1:]*x[:-1]<0)) if len(x)>1 else 0.]
def csvout(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def analyze():
    allrows=[];wins=[]; hashes=[]; counts=Counter(); seen=set(); casegate={}; casezero={}; parity=Counter(); max_ev_error=0.; max_submit_error=0.
    paths=[(94,x) for x in sorted((W/'r94').glob('R94-test-block-??.zip'))]+[(95,x) for x in sorted((W/'r95'/'raw').glob('R95-test-block-*.zip'))]
    assert len(paths)==144,len(paths)
    for version,path in paths:
        hashes.append(dict(version=version,archive=path.name,bytes=path.stat().st_size,sha256=digest(path)))
        with zipfile.ZipFile(path) as z:
            meta=json.loads(z.read(next(a for a in z.namelist() if a.endswith('metadata.json') or (a.startswith('run/test-') and a.endswith('.json')))))
            with np.load(io.BytesIO(z.read(next(a for a in z.namelist() if a.endswith('.npz')))),allow_pickle=False) as data:
                a=data['physical']; c=data['controller']; u=data['r94-residual' if version==95 else 'residual']; g=data['causal-gate'] if version==95 else None
                if version==95: a,c,u,g=(q.transpose(1,2,0) for q in (a,c,u,g))
        assert a.shape==(len(meta['rows']),200,43)
        assert meta['physical_columns'][19]=='origin_issued_index' and meta['residual_columns'][9]=='actual_increment_tau2' and meta['controller_columns'][6]=='post_update_DOB_J2_Nm'
        for i,m in enumerate(meta['rows']):
            n=m['steps']; s=m['event_step']; d=m['delay']; arm=m['arm']; key=(version,m['case_id'],arm)
            assert key not in seen;seen.add(key);counts[version,arm]+=1
            assert m['complete'] and n==200
            aa,cc,uu=a[i,:n],c[i,:n],u[i,:n]; rr=uu[:,8:10]; ev=cc[:,6]; err=np.rad2deg(aa[:,1:3])
            assert np.isfinite(aa[:,[1,2,7,8,17,18,19]]).all() and np.isfinite(cc[:,6]).all() and np.isfinite(uu).all()
            ij=aa[:,19].astype(int)
            assert np.array_equal(ij,np.arange(n)-d) or np.array_equal(ij,np.maximum(-1,np.arange(n)-d)),(path.name,key,ij[:4])
            rc=np.zeros_like(rr); valid=ij>=0;rc[valid]=rr[ij[valid]]
            assert np.array_equal(aa[valid,17:19],aa[ij[valid],7:9])
            scalars=dict(version=version,case=m['case_id'],arm=arm,route=m['route'],posture=m['posture'],noise=m['noise'],delay=d,group=m['group'],stimulus=m['stimulus'],direction=m['direction'],event=s)
            base=rr[:,1]; sm=metrics(base)
            row=scalars|dict(signed_J2_Nm=sm[0],abs_J2_Nm=sm[1],mean_abs_delta_J2_Nm=sm[2],sign_flip_fraction=sm[3],band10_25_J2_Nm2=band(base),abs_J1_Nm=float(abs(rr[:,0]).mean()),rmse_J2_deg=float(np.sqrt(np.mean(err[:,1]**2))),rmse_J1_deg=float(np.sqrt(np.mean(err[:,0]**2))))
            X=None
            if version==95 and m.get('has_actor_multiplier_trace'):
                X=g[i,:n]; prop,gate,submitted,ev_saved=X.T
                reconstructed=[]; ee=0.
                for v in ev:
                    drive=math.copysign(min(1.,max(0.,(abs(float(v))-.4)/.4)),float(v))
                    ee=GAMMA*ee+(1.-GAMMA)*drive
                    reconstructed.append(float(np.float32(ee)))
                reconstructed=np.asarray(reconstructed)
                max_ev_error=max(max_ev_error,float(abs(reconstructed-ev_saved).max()))
                assert np.array_equal(reconstructed,ev_saved)
                if arm.endswith('_gated'): assert np.array_equal(gate,np.clip((abs(ev_saved)-.5)/.5,0,1))
                if arm.endswith('_always'): assert np.all(gate==1)
                max_submit_error=max(max_submit_error,float(abs(prop*gate-submitted).max()))
                assert np.array_equal(prop*gate,submitted) and np.array_equal(submitted,uu[:,0])
                assert np.all(rr[gate==0]==0)
                row|=dict(gate_zero_all=bool(np.all(gate==0)),gate_zero_frac=float(np.mean(gate==0)),gate_under_half=float(np.mean(gate<.5)),gate_first_nonzero_holds=first(gate>0,s),gate_first_gt70_holds=first(gate>.7,s),pre_gate_nonzero=bool(np.any(gate[:s]>0)),event_gate=float(gate[s]),first_innov_ge60_holds=first(abs(ev)>.6,s),first_evidence_gt50_holds=first(abs(ev_saved)>.5,s))
                if arm.endswith('_gated') and row['gate_zero_all']:casegate[(m['case_id'],arm)]=hashlib.sha256(aa.tobytes()+cc.tobytes()).hexdigest()
            else:
                row|={x:None for x in ('gate_zero_all','gate_zero_frac','gate_under_half','gate_first_nonzero_holds','gate_first_gt70_holds','pre_gate_nonzero','event_gate','first_innov_ge60_holds','first_evidence_gt50_holds')}
            if version==95 and arm=='zero':casezero[m['case_id']]=hashlib.sha256(aa.tobytes()+cc.tobytes()).hexdigest()
            allrows.append(row)
            for win,lo,hi in [('before',0,s),('early',s,s+15),('late',s+15,s+35),('tail',s+35,n)]:
                sl=slice(lo,hi); assert hi<=n and hi>lo
                x=rr[sl,1]; signed,absolute,ch,flips=metrics(x)
                rec=scalars|dict(window=win,holds=hi-lo,signed_J2_Nm=signed,abs_J2_Nm=absolute,sign_flip_fraction=flips,mean_abs_delta_J2_Nm=ch,delivered_own_component_J2_abs_Nm=float(abs(rc[sl,1]).mean()),rmse_J2_deg=float(np.sqrt(np.mean(err[sl,1]**2))),rmse_J1_deg=float(np.sqrt(np.mean(err[sl,0]**2))),mean_abs_DOB_J2=float(abs(ev[sl]).mean()),frac_DOB_J2_gt60=float(np.mean(abs(ev[sl])>.6)),raw_proposal_signed=None,raw_proposal_abs=None,gate_zero_frac=None,gate_under_half=None,gate_mean=None,evidence_abs_mean=None)
                if X is not None:rec|=dict(raw_proposal_signed=float(prop[sl].mean()),raw_proposal_abs=float(abs(prop[sl]).mean()),gate_zero_frac=float(np.mean(gate[sl]==0)),gate_under_half=float(np.mean(gate[sl]<.5)),gate_mean=float(gate[sl].mean()),evidence_abs_mean=float(abs(ev_saved[sl]).mean()))
                wins.append(rec)
        print(version,path.name,len(allrows),flush=True)
    for (cid,arm),h in casegate.items():
        parity['checked']+=1;parity['exact']+=int(h==casezero[cid])
    assert parity['checked']==parity['exact']
    assert len(allrows)==9072+19152 and len(wins)==len(allrows)*4
    csvout(OUT/'R96a-case-diagnostic.csv',allrows);csvout(OUT/'R96a-window-diagnostic.csv',wins)
    rank=json.loads((W/'r94/run/validation-selection.json').read_text())
    ranks=[dict(role=k,**{n:v for n,v in x.items() if n.startswith('J2_') or n=='guard_flags'}) for k,x in rank['all_prespecified_validation_ranks'].items() if k.startswith('ddpg_')]
    csvout(OUT/'R96a-checkpoint-ranks.csv',ranks)
    summary=dict(analysis_only=True,archives=len(hashes),source_hashes=hashes,episode_rows=len(allrows),window_rows=len(wins),role_counts={f'{v}:{r}':n for (v,r),n in counts.items()},zero_gate_complete_trace_parity=dict(parity),max_evidence_reconstruction_error=max_ev_error,max_submit_error=max_submit_error,checkpoint_rank_source_sha=digest(W/'r94/run/validation-selection.json'))
    (OUT/'R96a-audit.json').write_text(json.dumps(summary,indent=2))
    print('DONE',summary['episode_rows'],dict(parity),flush=True)
if __name__=='__main__':analyze()
