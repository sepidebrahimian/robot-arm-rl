"""Draft archive-only group accounting, no controller/plant code execution."""
import json, csv, io, zipfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import decompose98 as q
P=q.P;D=q.D;R=q.R
def main():
    manifest=R/'R97-final-manifest.json';receipt=json.loads((D/'durable-r97.json').read_text())
    assert q.sha(manifest)==receipt['sha256'] and receipt['drive_id']
    frozen=json.loads((D/'frozen.json').read_text())
    proof=json.loads((D/'durable-freeze.json').read_text())
    assert proof['sha256']==q.sha(P/'R98-protocol-frozen.zip') and proof['drive_id']
    for name,val in frozen['source_sha'].items():assert q.sha(P/name)==val
    assert q.sha(manifest)==frozen['r97_manifest_sha']
    m=json.loads(manifest.read_text())
    assert m['all_raw_sha_parent_acl_verified'] and m['test_raw_count']==180
    raw=m['test_raw'];assert len(raw)==180
    artifacts={x['file']:x['sha256'] for x in m['artifacts']}
    for name in ('run/R97-guard-failures.csv','run/R97-case-metrics-reader.csv'):
        assert q.sha(R/name)==artifacts[name],name
    seen=set();rows=[];checks=[];shards=[]
    for j,item in enumerate(raw):
        path=R/'raw'/item['file'];assert q.sha(path)==item['sha256']
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            meta=json.loads(z.read('metadata.json'))
            assert meta['part']==j and meta['phase']=='test'
            with np.load(io.BytesIO(z.read('traces.npz')),allow_pickle=False) as dat:
                T,U,Z=(dat[k] for k in ('physical','residual','slew'))
                for i,M in enumerate(meta['rows']):
                    key=M['case_id'],M['arm'];assert key not in seen;seen.add(key)
                    out,chk=q.build_row(M,T[i],U[i],Z[i]);rows+=out;checks.append(chk)
        shards.append(dict(file=path.name,sha256=q.sha(path),rows=len(meta['rows'])))
        if j%20==0:print('AUDIT',j+1,len(raw),len(seen),flush=True)
    assert len(seen)==15120 and len(rows)==30240
    frozen_rows=pd.read_csv(R/'run/R97-case-metrics-reader.csv')
    assert seen==set(zip(frozen_rows.case,frozen_rows.arm))
    a=pd.DataFrame(rows);a.to_csv(D/'R98-case-joint-accounting.csv',index=False)
    keys=['arm','posture','delay','group','joint']
    num=[k for k in a.select_dtypes(include=['number','bool']).columns if k not in ('delay','joint')]
    g=a.groupby(keys,sort=True)[num].mean().reset_index()
    sizes=a.groupby(keys,sort=True).size().reset_index(name='matched_cases')
    g=g.merge(sizes,on=keys,validate='one_to_one')
    for sig in ('issued','delivered'):
        den=g[sig+'_total_ms'].replace(0,np.nan)
        for tag in ('base','residual','cross'):
            g[sig+'_'+tag+'_share']=g[sig+'_'+tag+'_ms']/den
    den=g.geometry_total_ms.replace(0,np.nan)
    for tag in ('action','change','cross'):g['geometry_'+tag+'_share']=g['geometry_'+tag+'_ms']/den
    g.to_csv(D/'R98-cell-accounting.csv',index=False)
    # Matched child-parent differences: pair exact case IDs, not independent samples.
    pp=[]
    for child in sorted(set(a.arm)):
        if '__l' not in child:continue
        parent=child.split('__')[0]+'__identity'
        left=a[a.arm==parent].sort_values(['case','joint']).reset_index(drop=True)
        right=a[a.arm==child].sort_values(['case','joint']).reset_index(drop=True)
        assert np.array_equal(left[['case','joint']].to_numpy(),right[['case','joint']].to_numpy())
        k=['posture','delay','group','joint']
        for field in ('issued_total_ms','issued_base_ms','issued_residual_ms','issued_cross_ms','delivered_total_ms','geometry_action_ms','geometry_change_ms','geometry_cross_ms','signed_residual_late','abs_residual_late','terminal'):
            d=right[k].copy();d['delta']=right[field].astype(float)-left[field].astype(float)
            z=d.groupby(k,sort=True).delta.agg(['mean','count']).reset_index()
            z['role']=child;z['parent']=parent;z['metric']=field;pp.append(z)
    pd.concat(pp,ignore_index=True).to_csv(D/'R98-paired-cell-differences.csv',index=False)
    f=pd.read_csv(R/'run/R97-guard-failures.csv')
    f=f[f.rule.str.contains(r'(?:p95_rate|chatter)')].copy()
    f['joint']=f.rule.str.extract(r':J([12])$')[0].astype(int)
    f['signal']=f.rule.str.split(':').str[0];f['delay']=f.physical_delay_ms//20;f['arm']=f.candidate
    ff=f.merge(g,on=keys,how='left',validate='many_to_one',suffixes=('','_audit'))
    assert len(ff)==len(f) and not ff.issued_total_ms.isna().any()
    ff.to_csv(D/'R98-flagged-cell-accounting.csv',index=False)
    result=dict(archived_episode_count=len(seen),joint_rows=len(a),cell_count=len(g),rate_chatter_flag_rows=len(ff),checks={k:max(x[k] for x in checks) for k in checks[0]},all_raw_sha_and_identity_checked=True,all_issued_delivered_chatter_and_p95_recomputed=True,new_physical_rollouts=0,all_shards=shards,scope='Retrospective descriptive accounting. No efficacy re-selection or causal claim.')
    (D/'R98-summary.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))
    print('ARCHIVE_ACCOUNTING_DONE',len(seen),len(rows),len(g),len(ff),flush=True)
if __name__=='__main__':main()
