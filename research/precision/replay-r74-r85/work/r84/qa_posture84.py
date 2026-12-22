"""QA-only metadata on copied case rows in the raw exposure audit."""
import run_r84 as R

RAW={'R84-fixture-block-00.zip':'091bbb644c414c487ddcc6b74168355dd1153e8066e4a602f2269287a26541fb',
     'R84-fixture-block-01.zip':'3ee786d689c0091050a8ee17c8377ba6983aaae5a5e78a683df17dd919348b9f'}
native_read_all=R.read_all
def with_posture_alias(stage,*a,**k):
    """Do not modify a file, source row or policy; only add equivalent routing metadata to temporary audit copies."""
    source=R.cases
    def audit_cases(k):
        old=source(k)
        assert all('posture' not in row and row['route']['posture'] in ('gravity-loaded','near-vertical') for row in old)
        new=[row|{'posture':row['route']['posture']} for row in old]
        assert all({x:v for x,v in b.items() if x!='posture'}==a for a,b in zip(old,new,strict=True))
        return new
    R.cases=audit_cases
    try:return native_read_all(stage,*a,**k)
    finally:R.cases=source

def qualify_with_metadata_only():
    expected={f:R.sha(R.p/f) for f in RAW};assert expected==RAW
    frozen=R.sha(R.D/'frozen.json')
    R.qualify()
    H=R.fixture_lock()
    assert H['qualified'] and H['freeze_sha']==frozen
    assert {k:R.sha(R.p/k) for k in RAW}==RAW
    Q=R.D/'fixture-metadata-overlay.json'
    R.save(Q,dict(qualification_original_control_and_assertions_unchanged=True,source_freeze=frozen,
        untouched_raw_fixture_sha256=RAW,first_attempt_read_only_error="KeyError: 'posture' at the exposure-table metadata lookup",
        only_alias="case['posture'] = case['route']['posture'], temporarily copied within read_all",
        no_case_bank_or_metrics_changed=True,no_effective_simulations_repeat=True,
        originally_embedded_posture_proven_equal_and_other_fields_verbatim=True,
        independent_logged_holds=H['fixtures']['independent_exact_command_holds']))
    R.bundle(R.p/'R84-preflight-with-edge.zip',[(R.p/'R84-preflight.zip','R84-preflight.zip'),
        (R.p/'R84-execution-edge.zip','R84-execution-edge.zip'),(Q,'run/'+Q.name)])
