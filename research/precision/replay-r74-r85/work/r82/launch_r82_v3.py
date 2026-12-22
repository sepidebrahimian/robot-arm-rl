"""One exact fixture-comparison normalization; freezes and production study remain untouched."""
from hashlib import sha256
import inspect
from pathlib import Path
import sys
import textwrap
import launch_r82_v2

runner=launch_r82_v2.runner
P=runner.P
if len(sys.argv)>1 and sys.argv[1]=='preflight':
    records=[]
    original=textwrap.dedent(inspect.getsource(runner.preflight))
    needle="            np.testing.assert_array_equal(k,T[:n,19]);np.testing.assert_array_equal(W,T[:n,23])"
    patch="""            legacy_raw=np.asarray(k,dtype=int)
            fresh_raw=T[:n,19].astype(int)
            empty=legacy_raw<0
            indices=np.flatnonzero(empty)
            assert np.array_equal(indices,np.arange(d))
            np.testing.assert_array_equal(legacy_raw[empty],np.arange(-d,0))
            np.testing.assert_array_equal(fresh_raw[empty],-np.ones(d,dtype=int))
            np.testing.assert_array_equal(fresh_raw[~empty],legacy_raw[~empty])
            np.testing.assert_array_equal(np.where(empty,-1,legacy_raw),fresh_raw)
            q.bits(Y[empty],np.zeros((d,2),dtype=np.float64))
            q.bits(T[:n,17:19][empty],np.zeros((d,2),dtype=np.float64))
            np.testing.assert_array_equal(T[:n,42][empty],-np.ones(d,dtype=int))
            np.testing.assert_array_equal(T[:n,42][~empty],np.arange(n)[~empty]-fresh_raw[~empty])
            np.testing.assert_array_equal(W,T[:n,23])
            _r82_origin_records.append(dict(case_id=c['id'],constant_delay_holds=d,full_raw_legacy_origin=legacy_raw.tolist(),
                full_raw_receiver_origin=fresh_raw.tolist(),exact_nonnegative_indices=int(np.sum(~empty)),
                cold_rows=[dict(decision=int(j),end_time_s=float(T[j,0]),raw_legacy_origin=int(legacy_raw[j]),
                    raw_receiver_origin=int(fresh_raw[j]),actual_received_age=int(T[j,42]),
                    legacy_delivered_Nm=Y[j].tolist(),R82_delivered_Nm=T[j,17:19].tolist()) for j in indices],
                exact_true_state_and_upstream_delivered_torque=True))"""
    assert original.count(needle)==1
    modified=original.replace(needle,patch,1)
    ns=vars(runner).copy();ns['_r82_origin_records']=records
    exec(compile(modified,str(P/'run_r82.py')+':QA_ONLY_receipt_sentinel','exec'),ns)
    runner.preflight=ns['preflight']
    try:runner.main()
    finally:
        J=P/'R82-cold-origin-parity.json'
        f=P/'run'/'preflight.json'
        info={'original_function_sha256':sha256(original.encode()).hexdigest(),
              'comparison_only_function_sha256':sha256(modified.encode()).hexdigest(),
              'new_production_semantics':False,'qualified_unchanged_other_tests':bool(f.exists() and runner.load(f)['qualified']),
              'physical_scope':'Each exact R79 constant-delay physical fixture; original no-source offsets retained, normalization only for equality.',
              'matches':records,'preflight_sha256':runner.sha(f) if f.exists() else None}
        runner.save(J,info)
        if info['qualified_unchanged_other_tests']:
            assert len(records)==12
            runner.bundle(P/'R82-cold-origin-parity.zip',[(J,J.name),(f,'run/'+f.name),
                                                         (P/'R82-qa-origin-normalization.zip','R82-qa-origin-normalization.zip')])
        print('R82_QA_ORIGIN_EVIDENCE',len(records),info['qualified_unchanged_other_tests'],runner.sha(J),flush=True)
elif __name__=='__main__':runner.main()
